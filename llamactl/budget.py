"""The shared memory budget: who holds the GPUs and whether a load fits (SPEC 22.5).

On small cards two engines loading at once is the usual failure, so admission accounts for
every resident model, not only the router's. `need` prices a load (measured residency,
the planner's estimate, or file size); `Budget.admit` evicts idle residents in
least-recently-used order until free VRAM covers it, or explains in one sentence what
holds the memory. Machines without a GPU skip the budget entirely.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

from . import config, hardware, planner
from .config import Config, PRESET_SEP
from .engines.base import Residency
from .gateway import GatewayError
from .gguf import ModelInfo
from .hardware import Runner
from .render import gb

if TYPE_CHECKING:
    from .calibration import Calibration
    from .config import Profile
    from .hub import HubModel

RESIDENCY_FILE = config.CONFIG_DIR / "residency.json"
"""Measured footprints of non-router upstreams, by served name."""

IDLE_MIN_S = 30.0
"""A resident younger than this (or in flight) is busy and never evicted."""


@dataclass(frozen=True)
class Footprint:
    """A launch's memory need or a resident's measured hold, in bytes.

    Attributes:
        vram: Device memory.
        ram: System memory.
        source: "measured" (a tune or a started-process delta), "reported" (the engine
            said so) or "estimated" (planner or file size).
    """

    vram: int
    ram: int
    source: str


class ResidencyStore:
    """Persisted measured footprints (`residency.json`), by served name.

    Written by the supervisor when a managed upstream starts and its VRAM delta is known;
    plain atomic JSON, not secret.

    Args:
        path: The JSON file (the state dir's `residency.json`).
        clock: Wall clock for the record timestamps.
    """

    def __init__(self, path: Path | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.path = path if path is not None else RESIDENCY_FILE
        self._clock = clock
        self._lock = threading.Lock()

    def _load(self) -> dict[str, Any]:
        """The file's records; {} when missing or corrupt."""
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def get(self, served: str) -> Footprint | None:
        """The stored measured footprint of `served`, or None."""
        raw = self._load().get(served)
        if not isinstance(raw, dict):
            return None
        return Footprint(int(raw.get("vram") or 0), int(raw.get("ram") or 0), "measured")

    def record(self, served: str, vram: int, ram: int) -> None:
        """Store a measured footprint (source "measured") for `served`."""
        with self._lock:
            data = self._load()
            data[served] = {"vram": int(vram), "ram": int(ram), "ts": self._clock()}
            payload = json.dumps(data, indent=1) + "\n"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(payload)
            os.replace(tmp, self.path)


def need(cfg: Config, served: str, model: "HubModel | None",
         store: ResidencyStore | None,
         plan_footprint: Callable[[str, str], tuple[int, int]] | None) -> Footprint:
    """The memory a load of `served` will hold, with its source.

    llama.cpp-family names (no ``/``): the preset's tuned `measured` wins; otherwise the
    planned footprint of the preset's profile ("estimated"). Non-router names: the
    supervisor's stored measurement, else 1.2x the hub model's file size as VRAM.

    Args:
        cfg: The live config.
        served: Served name (``alias``, ``alias@preset`` or ``<engine>/<alias>``).
        model: The hub entry for `served` when known (the size fallback).
        store: Measured footprints recorded at upstream start.
        plan_footprint: (model path, preset name) -> (vram, ram) for llama.cpp models.

    Returns:
        The footprint; a size estimate when nothing better exists (0 without `model`).
    """
    if "/" not in served:
        alias, _, preset_name = served.partition(PRESET_SEP)
        path = next((p for p, ent in cfg.models.items() if ent.alias == alias), None)
        preset = cfg.preset(path, preset_name or None) if path is not None else None
        measured = preset.measured if preset is not None else None
        if measured is not None and measured.ok and (measured.vram_used or measured.ram_used):
            return Footprint(measured.vram_used, measured.ram_used, "measured")
        if path is not None and plan_footprint is not None:
            try:
                vram, ram = plan_footprint(path, preset_name)
            except Exception:
                pass                    # unreadable GGUF falls back to the size estimate
            else:
                return Footprint(vram, ram, "estimated")
    else:
        recorded = store.get(served) if store is not None else None
        if recorded is not None:
            return recorded
    if model is not None and model.size:
        return Footprint(model.size * 12 // 10, 0, "estimated")
    return Footprint(0, 0, "estimated")


def split_footprint(info: ModelInfo, prof: "Profile", host: hardware.Host,
                    calibration: "Calibration | None",
                    headroom_pct: float) -> tuple[int, int]:
    """(vram, ram) of a launch under `prof`, split the way the planner places it.

    The budget total is the planner's; the split follows the profile's placement:
    ``cpu_only``/``gpu_layers 0`` goes to RAM, a partial layer count splits weights by
    layer, ``n_cpu_moe`` keeps expert bytes in RAM (dense tensors, KV, compute and
    overhead stay on GPU), and ``auto`` (llama.cpp places the layers) fills usable VRAM
    first. vram + ram always equals the calibrated total.

    Args:
        info: Model metadata.
        prof: The preset's launch profile.
        host: Host snapshot (usable VRAM for the ``auto`` clamp).
        calibration: Measured data correcting estimates, or None.
        headroom_pct: Configured headroom percentage for the ``auto`` clamp.

    Returns:
        (vram bytes, ram bytes).
    """
    b = planner.estimate_budget(info, prof, host, calibration)
    total = b.total()
    if prof.cpu_only or prof.gpu_layers == "0":
        return 0, total
    try:
        layers = int(prof.gpu_layers)
    except (TypeError, ValueError):
        layers = -1                                     # "all" / "auto"
    if 0 < layers < info.n_layer:
        gpu_weights = info.size * layers // info.n_layer
    else:
        gpu_weights = max(0, info.size - planner.expert_ram_bytes(info, prof))
    vram = round((gpu_weights + b.kv + b.compute + b.overhead) * b.scale)
    if prof.gpu_layers == "auto":                       # llama.cpp fits layers to free VRAM
        usable = max(0, host.vram_total - planner.headroom_bytes(host.vram_total, headroom_pct))
        vram = min(vram, usable)
    return vram, total - vram


def vram_probe(bin_dir: str | os.PathLike | None = None,
               runner: Runner = subprocess.run, clock: Callable[[], float] = time.monotonic,
               cache_s: float = 2.0) -> Callable[[], tuple[int, int] | None]:
    """A cached (vram_total, vram_free) probe over the gateway's GPU devices.

    Prefers the fast ``nvidia-smi`` query and falls back to
    ``llama-server --list-devices``; returns None when there is no GPU, which disables
    the budget entirely.

    Args:
        bin_dir: Folder holding llama-server.
        runner: subprocess.run compatible callable.
        clock: Monotonic timer (injectable).
        cache_s: Seconds a probe result is reused (the driver settles slowly anyway).

    Returns:
        A callable returning ``(total, free)`` bytes or None.
    """
    state = {"at": float("-inf"), "value": None}

    def probe() -> tuple[int, int] | None:
        """(vram_total, vram_free) summed over devices, or None without GPUs."""
        now = clock()
        if now - state["at"] < cache_s:
            return state["value"]
        state["at"] = now
        devices = hardware.nvidia_smi_devices(runner) or \
            hardware.list_devices(bin_dir, runner)
        state["value"] = (sum(d.total for d in devices), sum(d.free for d in devices)) \
            if devices else None
        return state["value"]
    return probe


def _mem_available() -> int:
    """``/proc/meminfo`` MemAvailable in bytes; 0 when unreadable."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 0


def _stack_names(cfg: Config) -> set[str]:
    """The served names the active stack reserves ("" = none)."""
    stack = cfg.stacks.get(cfg.active_stack)
    return set(stack.served_names(cfg)) if stack is not None else set()


def _pool_bytes(item: Footprint | Residency, shared: bool) -> int:
    """Charge shared RAM once when both measurements capture the same allocation."""
    if not shared:
        return item.vram
    if item.source == "measured":
        return max(item.ram, item.vram)
    return item.ram + item.vram


class Budget:
    """VRAM admission: evict the idle until the planned load fits.

    Every external effect is injected — the VRAM probe, the residents list and the
    unload action — so tests never touch a device. A probe returning None (no GPU)
    turns every `admit` into a no-op.

    Args:
        probe: ``() -> (vram_total, vram_free) | None``; see `vram_probe`.
        ram_probe: ``() -> free system RAM in bytes``; ``/proc/meminfo``
            MemAvailable by default — used for managed-start RAM deltas.
        shared_ram: Live (total, available) RAM on Android, when supported.
        residents: ``() -> list[Residency]``, each carrying ``idle_s`` (busy/in-flight
            residents report ~0) and ``owned`` (llamactl loaded it).
        unload: Evict one `Residency` (router unload, upstream stop or engine unload);
            returns False to skip it (e.g. a lease started while candidates were picked).
        clock: Monotonic timer.
        sleep: Settle wait between probe polls.
        settle_s: Longest wait for free VRAM to rise after an eviction.
        warn: Where the non-strict admission's explanation goes; stderr by default,
            which lands in the gateway log.
    """

    def __init__(self, probe: Callable[[], tuple[int, int] | None],
                 residents: Callable[[], list[Residency]],
                 unload: Callable[[Residency], bool],
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 settle_s: float = 10.0,
                 warn: Callable[[str], None] | None = None,
                 ram_probe: Callable[[], int] = _mem_available,
                 shared_ram: Callable[[], tuple[int, int]] | None = None) -> None:
        self._probe, self._residents, self._unload = probe, residents, unload
        self._clock, self._sleep, self._settle = clock, sleep, settle_s
        self._warn = warn or (lambda msg: print(f"warning: {msg}", file=sys.stderr))
        self._ram_probe = ram_probe
        self._shared_ram = shared_ram
        self._lock = threading.Lock()

    def free_vram(self) -> int | None:
        """Free VRAM now (None without a GPU), for start-delta measurements."""
        probed = self._probe()
        return probed[1] if probed is not None else None

    def free_ram(self) -> int:
        """Free system RAM now (bytes), for managed-start RAM deltas."""
        return self._ram_probe()

    def admit(self, cfg: Config, target: str, need: Footprint, *,
              replaced: Sequence[str] = (), strict: bool) -> list[str]:
        """Evict idle residents until the load fits usable VRAM or Android shared RAM.

        Args:
            cfg: Live config (`gateway.evict`, `headroom_pct`, `active_stack`).
            target: Served name being loaded; never evicted.
            need: The load's footprint.
            replaced: Served names the router will drop itself (their VRAM counts as
                free for this admission — e.g. the LRU model over `models_max`).
            strict: Refuse the load when it still does not fit after evictions.
                Non-strict callers (llama.cpp loads — llama.cpp's own fit/spill may
                still manage what foreign processes left free) get the explanation as
                a warning instead; only foreign memory must never block them.

        Returns:
            The served names evicted ([] when nothing had to move).

        Raises:
            GatewayError: `strict` and it still does not fit — one sentence naming
                what holds the memory and the setting that would free it.
        """
        with self._lock:
            ram_probe = self._shared_ram if cfg.android_optimizations else None
            probe = ram_probe or self._probe
            shared = ram_probe is not None
            probed = probe()
            if probed is None or not probed[0]:
                return []                    # No known pool to check.
            total, free = probed
            headroom = planner.headroom_bytes(total, cfg.headroom_pct)
            required = _pool_bytes(need, shared)
            residents = self._residents()
            rep = set(replaced)
            credit = sum(_pool_bytes(r, shared) for r in residents if r.served in rep)
            evicted: list[str] = []
            skipped: set[str] = set()
            if required <= free - headroom + credit:
                return evicted
            candidates = list(self._candidates(cfg, target, rep, residents))
            # Unloading everything evictable would still not make room: move nothing.
            reachable = required <= free - headroom + credit + sum(_pool_bytes(r, shared) for r in candidates)
            for r in candidates if reachable else ():
                if self._unload(r):
                    evicted.append(r.served)
                    free = self._settle_free(free, probe)
                    if required <= free - headroom + credit:
                        return evicted
                else:
                    skipped.add(r.served)   # went busy between the snapshot and now
            message = self._explain(cfg, target, required, residents, rep,
                                    evicted, skipped, free, shared)
            if strict:
                raise GatewayError(message)
            self._warn(message)
            return evicted

    def _settle_free(self, before: int, probe: Callable[[], tuple[int, int] | None]) -> int:
        """Free memory after an eviction: poll until it rises or settle passes."""
        deadline = self._clock() + self._settle
        free = before
        while True:
            probed = probe()
            if probed is not None and probed[1] > free:
                return probed[1]
            if self._clock() >= deadline:
                return probed[1] if probed is not None else free
            self._sleep(min(0.5, deadline - self._clock()))

    def _why_not(self, cfg: Config, r: Residency, stack: set[str]) -> str:
        """Why `r` cannot be evicted ("" when it can)."""
        if r.served in stack:
            return "in the active stack"
        if r.idle_s <= IDLE_MIN_S:
            return "busy"
        if cfg.gateway.evict == "never":
            return "gateway.evict=never"
        if cfg.gateway.evict == "owned" and not r.owned:
            return "not loaded by llamactl"
        return ""

    def _candidates(self, cfg: Config, target: str, rep: set[str],
                    residents: Sequence[Residency]) -> list[Residency]:
        """Evictable residents, least-recently-used first."""
        stack = _stack_names(cfg)
        out = [r for r in residents
               if r.served != target and r.served not in rep
               and not self._why_not(cfg, r, stack)]
        out.sort(key=lambda r: -r.idle_s)
        return out

    def _explain(self, cfg: Config, target: str, required: int,
                 residents: Sequence[Residency], rep: set[str], evicted: list[str],
                 skipped: set[str], free: int, shared: bool) -> str:
        """The one-sentence explanation: the need, the free, and who holds the rest."""
        stack = _stack_names(cfg)
        holders = [(r, self._why_not(cfg, r, stack) or
                    ("busy" if r.served in skipped else ""))
                   for r in residents
                   if r.served != target and r.served not in rep
                   and r.served not in evicted]
        holders = [(r, why) for r, why in holders if why]
        holders.sort(key=lambda item: -_pool_bytes(item[0], shared))
        held = "; ".join(f"{r.served} holds {gb(_pool_bytes(r, shared))} ({why})"
                         for r, why in holders[:3]) or "nothing evictable is loaded"
        if any(why == "not loaded by llamactl" for _, why in holders):
            hint = "set gateway.evict=any or unload it"
        elif cfg.gateway.evict == "never":
            hint = "set gateway.evict=owned or unload models first"
        else:
            hint = "unload one of the loaded models"
        pool = "shared RAM" if shared else "VRAM"
        return (f"cannot load {target}: needs ~{gb(required)} {pool}, "
                f"{gb(free)} free; {held} — {hint}")
