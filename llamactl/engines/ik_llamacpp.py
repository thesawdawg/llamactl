"""ik_llama.cpp as a managed engine: one single-model llama-server per model.

ik_llama.cpp is a llama.cpp fork with no router mode (verified against its
``examples/server``: the router model-management endpoints do not exist), so every
model gets its own process. The supervisor starts it through `upstream` on first
use, adopts a process a supervisor restart left running, and stops it on unload
or idle reaping. Its served names are ``ik_llamacpp/<alias>`` and presets are the
shared path-keyed llama.cpp-family ones, rendered for the ik dialect (it lacks
``-fit``, ``--load-mode``, ``--cache-reuse``, ``--sleep-idle-seconds`` and
``--no-op-offload`` and adds ``-rtr``, ``-amb``, ``-no-ooae``, ``-no-fmoe`` and
``-cuda`` — see `schema.Setting.engines`).

Detection is location-based only: ik's ``--version`` prints the same
``version: N (sha)`` shape as mainline, so the engine is found through the
``engines.ik_llamacpp`` config block or llamactl's own install
(``data/engines/ik_llamacpp/current``) — never ``PATH``, which holds the
mainline binary. A *running* ik server identifies itself with the
``Server: ik_llama.cpp`` response header.
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

from .. import library, schema
from ..command import build_command
from ..config import CONFIG_DIR, DATA_DIR, LOG_DIR, Config, Preset
from ..gateway import GatewayError, log_reason, terminate_group
from ..gguf import GGUFError
from ..sessions import SessionStore, next_free_port, pid_alive
from ..serving import STATE_READY, http_health
from ..tuner import ServerRunner, classify_failure, health_timeout
from .base import EngineInfo, EngineModel, Residency, Upstream
from .llamacpp import KIND_CAPS, SERVER_CAPS, LlamaCpp

NAME = "ik_llamacpp"
"""Config and engine key of ik_llama.cpp."""

STATE_FILE = CONFIG_DIR / "ik_upstreams.json"
"""Tracked managed processes, so a supervisor restart can adopt or stop them."""


def bin_dir(cfg: Config) -> Path | None:
    """The folder holding ik's ``llama-server``, or None when it is not installed.

    Sources, in order: the ``engines.ik_llamacpp`` config block's ``bin`` file
    or ``bin_dir``, then llamactl's own install
    (``data/engines/ik_llamacpp/current/bin``).

    Args:
        cfg: Global config.

    Returns:
        The binary's folder, or None.
    """
    block = cfg.engines.get(NAME)
    candidates: list[Path] = []
    if block is not None:
        if block.bin:
            candidates.append(Path(block.bin).expanduser())
        if block.bin_dir:
            candidates.append(Path(block.bin_dir).expanduser() / "llama-server")
    candidates.append(DATA_DIR / "engines" / NAME / "current" / "bin" / "llama-server")
    return next((p.parent for p in candidates if p.is_file()), None)


@dataclass
class _Proc:
    """One tracked ik llama-server process (a row of `STATE_FILE`).

    Attributes:
        ref: Model file the process serves.
        served: Served name (``ik_llamacpp/<alias>``).
        pid: Process id (0 until launched).
        port: Loopback port it listens on.
        url: Base URL.
        key: Per-launch ``--api-key`` the supervisor forwards with.
        log: Log file path.
        started: Unix time of the launch.
    """

    ref: str
    served: str
    pid: int
    port: int
    url: str
    key: str
    log: str
    started: float


class IkLlamaCpp(LlamaCpp):
    """ik_llama.cpp: GGUF models served by managed single-model processes.

    Args:
        popen: ``subprocess.Popen`` compatible launcher.
        health: ``/health`` probe returning "ready", "loading" or "down".
        alive: Reports a process id as running.
        sleep: Sleep function (health polling).
        clock: Monotonic clock.
        state_file: Process registry; a supervisor restart adopts what it lists.
        sessions: Standalone-session store, used to avoid port clashes.
        store: Measured footprints recorded at upstream starts; None uses
            ``budget.ResidencyStore`` (imported lazily: `budget` itself
            imports ``engines.base``).
        locate/run/read_info/gateway/read_only: Forwarded to `LlamaCpp`
            (``gateway`` is unused: ik has no router to delegate to).
    """

    name = NAME
    tier = "managed"

    def __init__(self, *, popen: Callable[..., Any] = subprocess.Popen,
                 health: Callable[[str], str] = http_health,
                 alive: Callable[[int], bool] = pid_alive,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 state_file: Path = STATE_FILE,
                 sessions: Callable[[], SessionStore] = lambda: SessionStore(persist=False),
                 store: Callable[[], Any] | None = None,
                 **kw: Any) -> None:
        super().__init__(**kw)
        self._popen, self._health = popen, health
        self._alive, self._sleep, self._clock = alive, sleep, clock
        self._state_file = Path(state_file)
        self._sessions = sessions
        self._store = store

    # -- detection and catalog -----------------------------------------------------

    def detect(self, cfg: Config) -> EngineInfo | None:
        """The configured or llamactl-installed ik binary, with its version.

        Only explicit locations count: a ``PATH`` lookup would find mainline's
        identical-named ``llama-server``.

        Returns:
            The info, or None when ik is not installed.
        """
        d = bin_dir(cfg)
        if d is None:
            return None
        found = replace(cfg, bin_dir=str(d))
        return EngineInfo(self.name, ServerRunner(found, run=self._run).build(),
                          str(d / "llama-server"), self.tier, SERVER_CAPS, ())

    def models(self, cfg: Config) -> list[EngineModel]:
        """The GGUFs of the shared folders plus the engine's own ``models_dir``."""
        dirs = list(cfg.model_dirs)
        block = cfg.engines.get(NAME)
        if block is not None and block.models_dir:
            dirs.append(block.models_dir)
        out: list[EngineModel] = []
        for path in library.discover_models(dirs):
            try:
                info = self._read_info(path)
            except (GGUFError, OSError):
                continue
            kind = "decision" if info.is_decision else "embed" if info.is_embedding else "text"
            out.append(EngineModel(self.name, str(path), kind, info.size, (path,),
                                   KIND_CAPS[kind]))
        return out

    def settings(self) -> list[schema.Setting]:
        """The launch settings ik understands (shared ones plus its own flags)."""
        return schema.for_engine(NAME)

    # -- process registry ----------------------------------------------------------

    def _entries(self) -> list[_Proc]:
        """Every tracked process, dead or alive; [] on a missing/corrupt file."""
        try:
            raw = json.loads(self._state_file.read_text())
        except (OSError, ValueError):
            return []
        return [_Proc(**e) for e in raw if isinstance(e, dict)] if isinstance(raw, list) else []

    def _save(self, entries: list[_Proc]) -> None:
        """Write the registry (the supervisor is the only writer; last wins)."""
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._state_file.write_text(
            json.dumps([asdict(e) for e in entries], indent=1) + "\n")

    def _put(self, proc: _Proc) -> None:
        """Record `proc`, replacing entries of its model (dead ones included)."""
        self._save([e for e in self._entries() if e.ref != proc.ref] + [proc])

    def _drop(self, ref: str) -> None:
        """Forget every entry of a model."""
        entries = [e for e in self._entries() if e.ref != ref]
        if len(entries) != len(self._entries()):
            self._save(entries)

    def _kill(self, entry: _Proc) -> None:
        """Terminate a tracked process's group and forget it."""
        self._drop(entry.ref)
        if self._alive(entry.pid):
            terminate_group(entry.pid)

    def _live(self, ref: str) -> _Proc | None:
        """The healthy tracked process for `ref`; prunes dead or wedged entries."""
        entry = next((e for e in self._entries() if e.ref == ref), None)
        if entry is None:
            return None
        if not self._alive(entry.pid):
            self._drop(ref)
            return None
        if self._health(entry.url) != STATE_READY:
            self._kill(entry)            # alive but unreachable: wedged, relaunch it
            return None
        return entry

    def _taken(self) -> set[int]:
        """Ports not to hand to a new process: tracked ones plus session ports."""
        taken = {e.port for e in self._entries()}
        try:
            taken |= self._sessions()._ports()
        except Exception:
            pass
        return taken

    def _alias_of(self, cfg: Config, ref: str) -> str:
        """The configured alias of a model file, else its file stem."""
        ent = cfg.models.get(ref)
        return ent.alias if ent is not None and ent.alias else Path(ref).stem

    # -- the Engine protocol ---------------------------------------------------------

    def upstream(self, cfg: Config, model: EngineModel, preset: Preset) -> Upstream:
        """The single-model server for `model`: adopt a live one or launch fresh.

        The process binds loopback only, takes a free port and a per-launch API
        key, and gets the model's preset rendered for the ik dialect; its alias is
        set so ``/v1/models`` and responses read naturally.

        Args:
            cfg: Global config (``engines.ik_llamacpp`` locates the binary).
            model: The hub's engine model (``ref`` is the GGUF path).
            preset: The shared preset to launch under.

        Returns:
            The upstream; ``start`` launches and waits for ``/health``.

        Raises:
            GatewayError: When ik is not installed or no port is free.
        """
        d = bin_dir(cfg)
        if d is None:
            raise GatewayError(
                "ik_llama.cpp is not installed (llamactl engines install ik_llamacpp)")
        live = self._live(model.ref)
        if live is not None:
            return Upstream(live.url, f"Bearer {live.key}",
                            start=lambda: None, stop=lambda: self._kill(live))
        port = next_free_port(self._taken())
        key = secrets.token_urlsafe(24)
        url = f"http://127.0.0.1:{port}"
        alias = self._alias_of(cfg, model.ref)
        served = f"{NAME}/{alias}"
        prof = preset.profile.merged(host="127.0.0.1", api_key=key, alias=alias)
        argv = build_command(replace(cfg, bin_dir=str(d)), model.ref, prof, port,
                             engine=self.name)

        def start() -> None:
            """Launch the process and wait for ``/health``; the log tells why it failed."""
            log = LOG_DIR / f"ik-{alias}-{port}.log"
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with log.open("ab") as fh:
                p = self._popen(argv, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
            proc = _Proc(model.ref, served, p.pid, port, url, key, str(log),
                         self._clock())
            self._put(proc)
            timeout = health_timeout(model.size)
            deadline = self._clock() + timeout
            while self._clock() < deadline:
                if not self._alive(p.pid):
                    self._drop(proc.ref)
                    raise GatewayError(f"{served} exited: "
                                       f"{classify_failure(log_reason(log))} (log: {log})")
                if self._health(url) == STATE_READY:
                    return
                self._sleep(0.5)
            self._kill(proc)
            raise GatewayError(f"{served} did not answer /health within {timeout:.0f}s "
                               f"(log: {log})")

        def stop() -> None:
            """Stop the tracked process (its pid is read from the registry)."""
            entry = next((e for e in self._entries() if e.ref == model.ref), None)
            if entry is not None:
                self._kill(entry)

        return Upstream(url, f"Bearer {key}", start=start, stop=stop)

    def load(self, cfg: Config, served: str) -> None:
        """ik has no router to load into: managed models start through `upstream`.

        Raises:
            GatewayError: Always.
        """
        raise GatewayError(f"{served} starts on first use through the supervisor; "
                           "ik_llama.cpp has no router to load into")

    def unload(self, cfg: Config, served: str) -> None:
        """Stop the tracked process serving `served` (a stray after a restart)."""
        for e in self._entries():
            if e.served == served:
                self._kill(e)

    def resident(self, cfg: Config) -> list[Residency]:
        """The tracked live processes, measured footprints where recorded."""
        from ..budget import ResidencyStore        # budget imports engines.base

        store = (self._store or ResidencyStore)()
        out: list[Residency] = []
        for e in self._entries():
            if not self._alive(e.pid):
                continue
            fp = store.get(e.served)
            if fp is not None:
                vram, ram, source = fp.vram, fp.ram, fp.source
            else:
                try:
                    vram = os.path.getsize(e.ref) * 12 // 10
                except OSError:
                    vram = 0
                ram, source = 0, "estimated"
            out.append(Residency(self.name, e.served, vram, ram, source, 0.0, True))
        return out
