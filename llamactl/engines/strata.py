"""Strata managed adapter (SPEC 22.8).

Strata's control CLI owns the server lifecycle: ``strata launch ... --no-tui``
starts the engine in the background — fetching the right engine build and the
model pack itself on first launch — ``strata launch --status`` reports it, and
``strata launch --stop`` stops it (verified against docs/INSTALL.md). There is
exactly one Strata server at a time (its own launch lease refuses a second),
so llamactl launches `strata` synchronously rather than tracking a pid: the
recorded ``{ref, port, url}`` lives in a state file and the port's health
probe decides whether it is still ours.

llamactl installs only the backend-neutral control tarball
(``strata-control-*``); the CUDA/HIP/Metal engine and model packs download on
first ``launch``. Packs (``*.pack``) are scanned in ``engines.strata.models_dir``.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from ..config import CONFIG_DIR, LOG_DIR, Config, EngineSettings, Preset
from ..gateway import GatewayError
from ..hardware import Host
from ..metrics import UsageSniffer
from ..schema import Group, Kind, Setting
from ..sessions import SessionStore, next_free_port
from ..serving import STATE_READY, http_health
from ..tuner import health_timeout
from .base import EngineInfo, EngineModel, Residency, Upstream, validate_settings
from .managed import engine_bin

NAME = "strata"

CAPS = frozenset({"chat", "responses", "messages"})
"""Verified API surface: /v1/chat/completions, /v1/responses, /v1/messages."""

OS_RESERVE = 10 * 2**30
"""Strata's own RAM rule: RAM must hold the experts plus ~10 GB for the OS."""

RECOMMENDED_VRAM = 12 * 2**30
"""12 GB+ VRAM recommended; 8 GB community builds exist but are slower."""


class Strata:
    """The Strata control CLI as a managed engine.

    Args:
        run: ``subprocess.run`` compatible launcher for ``strata`` commands.
        health: URL probe returning "ready"/"loading"/"down".
        alive: unused (Strata owns the daemon pid); kept for symmetry.
        sleep: Sleep function (health polling).
        clock: Monotonic clock.
        state_file: Launch registry; None uses ``config/strata_upstreams.json``.
        sessions: Standalone-session store consulted for free ports.
    """

    name = NAME
    tier = "managed"

    def __init__(self, *, run: Callable[..., Any] = subprocess.run,
                 health: Callable[[str], str] = http_health,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 state_file: Path | None = None,
                 sessions: Callable[[], SessionStore] =
                 lambda: SessionStore(persist=False)) -> None:
        self._run, self._health = run, health
        self._sleep, self._clock = sleep, clock
        self._state_file = state_file or CONFIG_DIR / f"{NAME}_upstreams.json"
        self._sessions = sessions

    # -- state ----------------------------------------------------------------

    def _state(self) -> dict | None:
        """The recorded launch ``{ref, served, port, url, started}``, or None."""
        try:
            data = json.loads(self._state_file.read_text())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("url") else None

    def _put(self, entry: dict) -> None:
        """Persist the launch record."""
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._state_file.write_text(json.dumps(entry, indent=1) + "\n")

    def _drop(self) -> None:
        """Forget the launch record."""
        self._state_file.unlink(missing_ok=True)

    def _exe(self, cfg: Config) -> Path | None:
        """The ``strata`` binary: ``engines.strata.bin``/``bin_dir`` or our install."""
        d = engine_bin(cfg, NAME, "strata")
        return d / "strata" if d is not None else None

    # -- the Engine protocol ---------------------------------------------------

    def detect(self, cfg: Config) -> EngineInfo | None:
        """The configured or llamactl-installed ``strata``, versioned by its
        bundle's ``VERSION`` file (``--version`` output as a fallback)."""
        exe = self._exe(cfg)
        if exe is None:
            return None
        version = ""
        try:
            version = (exe.parent.parent / "VERSION").read_text().strip()
        except OSError:
            pass
        if not version:
            try:
                r = self._run([str(exe), "--version"], capture_output=True,
                              text=True, timeout=15)
                if r.returncode == 0:
                    version = next((ln.strip() for ln in
                                    (r.stdout or "").splitlines() if ln.strip()), "")
            except (OSError, subprocess.SubprocessError):
                pass
        return EngineInfo(self.name, version[:80], str(exe), self.tier, CAPS, ())

    def models(self, cfg: Config) -> list[EngineModel]:
        """``*.pack`` files in ``engines.strata.models_dir`` (text, MoE packs)."""
        block = cfg.engines.get(NAME, EngineSettings())
        if not block.models_dir:
            return []
        root = Path(block.models_dir).expanduser()
        out: list[EngineModel] = []
        if not root.is_dir():
            return out
        for p in sorted(root.rglob("*.pack")):
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            out.append(EngineModel(self.name, str(p), "text", size, (p,), CAPS))
        return out

    def settings(self) -> list[Setting]:
        """Strata launch settings (names verified against docs/INSTALL.md)."""
        return list(SETTINGS)

    def fit(self, cfg: Config, model: EngineModel, host: Host) -> tuple[str, str] | None:
        """The Strata RAM rule: pack + ~10 GB OS reserve must fit RAM.

        Strata keeps all experts in RAM and hot experts on the GPU, so the gate
        is RAM, not VRAM; VRAM below ~12 GB only slows it.
        """
        from ..hub import FIT_FITS, FIT_SPILLS, FIT_TOO_BIG

        size = model.size
        if size <= 0:
            return None
        gb = 2**30
        need = size + OS_RESERVE
        note = "" if host.vram_total >= RECOMMENDED_VRAM \
            else "; under ~12 GB VRAM runs slower"
        if need <= host.ram_free:
            return FIT_FITS, (f"strata: {size // gb} GB pack + 10 GB OS fits "
                              f"{host.ram_free // gb} GB free RAM{note}")
        if need <= host.ram_total:
            return FIT_SPILLS, (f"strata: fits RAM ({host.ram_total // gb} GB) "
                                f"but not free RAM ({host.ram_free // gb} GB){note}")
        return FIT_TOO_BIG, (f"strata: needs {need // gb} GB RAM "
                             f"(pack + 10 GB OS); host has {host.ram_total // gb} GB")

    def upstream(self, cfg: Config, model: EngineModel, preset: Preset) -> Upstream:
        """A launch of `model` on a loopback port; start runs ``strata launch``.

        Raises:
            GatewayError: Strata is not installed, or a different pack is live.
        """
        exe = self._exe(cfg)
        if exe is None:
            raise GatewayError(f"{NAME} is not installed "
                               f"(llamactl engines install {NAME})")
        state = self._state()
        live = state is not None and self._health(state["url"]) == STATE_READY
        if live and state["ref"] == model.ref:
            return Upstream(state["url"], "", start=lambda: None,
                            stop=lambda: self._stop(cfg))
        if live:
            raise GatewayError(
                f"{state['served']} is running; Strata serves one model at a "
                f"time — unload it first")
        self._drop()                     # stale record or a dead server
        taken = {p for p in (self._state_ports())}
        port = next_free_port(taken)
        url = f"http://127.0.0.1:{port}"
        ent = cfg.models.get(f"{NAME}:{model.ref}")
        alias = (ent.alias if ent is not None and ent.alias else
                 Path(model.ref).stem)
        served = f"{NAME}/{alias}"
        argv = [str(exe), "launch", *self._source(model, preset),
                "--port", str(port), "--access", "local", "--yes", "--no-tui",
                *self._flags(preset)]
        log = LOG_DIR / f"{NAME}-{port}.log"

        def start() -> None:
            """Launch the background server via the CLI; wait for /v1/models."""
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            r = self._run(argv, capture_output=True, text=True)
            log.write_text((r.stdout or "") + (r.stderr or ""))
            if r.returncode != 0:
                tail = "\n".join(((r.stderr or "") + (r.stdout or ""))
                                 .splitlines()[-5:])
                raise GatewayError(f"strata launch exited {r.returncode}: "
                                   f"{tail} (log: {log})")
            self._put({"ref": model.ref, "served": served, "port": port,
                       "url": url, "started": self._clock()})
            deadline = self._clock() + health_timeout(model.size)
            while self._clock() < deadline:
                if self._health(url) == STATE_READY:
                    return
                self._sleep(0.5)
            self._stop(cfg)
            raise GatewayError(f"{served} did not answer within the model-load "
                               f"timeout (log: {log})")

        def stop() -> None:
            """``strata launch --stop``; forgets the record."""
            self._stop(cfg)

        return Upstream(url, "", start=start, stop=stop)

    def load(self, cfg: Config, served: str) -> None:
        """No router to load into; the server starts on first use.

        Raises:
            GatewayError: Always.
        """
        raise GatewayError(f"{served} starts on first use through the supervisor; "
                           f"{NAME} has no router to load into")

    def unload(self, cfg: Config, served: str) -> None:
        """Stop the running server when it is the tracked `served` name."""
        state = self._state()
        if state is not None and state.get("served") == served:
            self._stop(cfg)

    def resident(self, cfg: Config) -> list[Residency]:
        """The tracked launch while its port still answers, estimated footprints."""
        state = self._state()
        if state is None or self._health(state["url"]) != STATE_READY:
            return []
        from ..budget import ResidencyStore

        fp = ResidencyStore().get(state["served"])
        if fp is not None:
            vram, ram, source = fp.vram, fp.ram, fp.source
        else:
            try:
                size = Path(state["ref"]).stat().st_size
            except OSError:
                size = 0
            vram, ram, source = min(size, RECOMMENDED_VRAM), size, "estimated"
        return [Residency(self.name, state["served"], vram, ram, source, 0.0, True)]

    def usage(self, content_type: str) -> UsageSniffer:
        """The standard OpenAI `usage` sniffer for one forwarded response."""
        return UsageSniffer(content_type)

    # -- helpers ----------------------------------------------------------------

    def _stop(self, cfg: Config) -> None:
        """Run ``strata launch --stop`` and forget the record (best effort)."""
        exe = self._exe(cfg)
        if exe is not None:
            try:
                self._run([str(exe), "launch", "--stop"], capture_output=True,
                          text=True, timeout=120)
            except (OSError, subprocess.SubprocessError):
                pass
        self._drop()

    def _state_ports(self) -> set[int]:
        """Ports held by the tracked launch and standalone sessions."""
        taken = set()
        state = self._state()
        if state is not None:
            taken.add(int(state.get("port", 0)))
        try:
            taken |= self._sessions()._ports()
        except Exception:
            pass
        taken.discard(0)
        return taken

    def _source(self, model: EngineModel, preset: Preset) -> list[str]:
        """The launch source flags: the pack path, or a preset's catalog
        ``family``/``model`` names when set (Strata's own downloaded packs)."""
        s = validate_settings(self, preset.settings)
        if s.get("family") or s.get("model"):
            out = (["--family", str(s["family"])] if s.get("family") else []) + \
                  (["--model", str(s["model"])] if s.get("model") else [])
            return out
        return ["--model-path", model.ref]

    def _flags(self, preset: Preset) -> list[str]:
        """Validated preset settings rendered as launch flags."""
        s = validate_settings(self, preset.settings)
        out: list[str] = []
        for key, flag in (("context", "--context"), ("parallel", "--parallel")):
            v = s.get(key)
            if v not in (None, "", 0, -1):
                out += [flag, str(v)]
        extra = str(s.get("extra_args") or "").strip()
        if extra:
            out += extra.split()
        return out


SETTINGS: tuple[Setting, ...] = (
    Setting("context", "--context", Kind.INT, "context",
            "Max context in tokens",
            "Passed with --context.", Group.MEMORY, 0, minimum=0, maximum=1048576),
    Setting("parallel", "--parallel", Kind.INT, "parallel",
            "Parallel request slots",
            "Passed with --parallel.", Group.MEMORY, 0, minimum=0, maximum=64),
    Setting("family", "--family", Kind.STR, "model family",
            "Catalog family to launch instead of --model-path",
            "Passed with --family (e.g. qwen).", Group.MEMORY, ""),
    Setting("model", "--model", Kind.STR, "model pack",
            "Catalog pack name to launch instead of --model-path",
            "Passed with --model (e.g. q2_0).", Group.MEMORY, ""),
    Setting("extra_args", "", Kind.STR, "extra args",
            "Additional strata launch flags, space separated",
            "Appended verbatim to the launch command line.", Group.SERVER, ""),
)
