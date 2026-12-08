"""Shared base for managed single-purpose servers (SPEC 22.8).

sd-server, whisper-server and audiocpp_server are all the same shape: a
binary under a ``engines.<name>`` block or llamactl's own install, a folder
of model files, and one managed process per served model (or one shared
process for audio.cpp's multi-model config). `ManagedServer` implements the
whole `Engine` protocol over `procs.ProcBook`; a concrete engine supplies
its binary name, model scan, settings and argv.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from ..config import CONFIG_DIR, DATA_DIR, LOG_DIR, Config, Preset
from ..gateway import GatewayError, log_reason
from ..schema import Setting
from ..sessions import SessionStore, next_free_port, pid_alive
from ..serving import STATE_READY, http_health
from ..tuner import classify_failure, health_timeout
from .base import EngineInfo, EngineModel, Residency, Upstream, validate_settings
from .procs import Proc, ProcBook


def engine_bin(cfg: Config, name: str, binary: str) -> Path | None:
    """The folder holding a managed engine's `binary`, or None.

    Sources, in order: the ``engines.<name>`` config block's ``bin`` file or
    ``bin_dir``, then llamactl's own install (``data/engines/<name>/current``,
    ``bin/`` first since ik's layout nests it).

    Args:
        cfg: Global config.
        name: Engine key (``engines.KNOWN``).
        binary: Executable file name, or a glob pattern (``koboldcpp-*``) for
            engines whose release file name varies by backend.

    Returns:
        The binary's folder, or None.
    """
    block = cfg.engines.get(name)
    if block is not None and block.bin:
        p = Path(block.bin).expanduser()
        if p.is_file():
            return p.parent
    dirs: list[Path] = []
    if block is not None and block.bin_dir:
        dirs.append(Path(block.bin_dir).expanduser())
    root = DATA_DIR / "engines" / name / "current"
    dirs += [root / "bin", root]
    for d in dirs:
        if glob_match(d, binary) is not None:
            return d
    return None


def glob_match(folder: Path, pattern: str) -> Path | None:
    """The first file in `folder` matching `pattern` (exact name or glob)."""
    if "*" in pattern:
        return next((p for p in sorted(folder.glob(pattern)) if p.is_file()), None)
    p = folder / pattern
    return p if p.is_file() else None


class ManagedServer:
    """The `Engine` protocol for a managed media/engine process.

    Class attributes a concrete engine sets:
        name: Engine key (``engines.KNOWN``).
        binary: Executable file name inside the bin dir.
        install: Engine name for the ``engines install`` hint ("" = no recipe).
        caps: Endpoint capabilities the engine serves (`EngineInfo.caps`).
        max_concurrent: Requests the process serves at once (``Upstream``).

    Args:
        popen: ``subprocess.Popen`` compatible launcher.
        health: ``/health`` probe returning "ready"/"loading"/"down".
        alive: Reports a process id as running.
        sleep: Sleep function (health polling).
        clock: Monotonic clock.
        state_file: Process registry; None uses ``config/<name>_upstreams.json``.
        sessions: Standalone-session store consulted for free ports.
        run: ``subprocess.run`` compatible (``--version`` probe).
    """

    name = ""
    tier = "managed"
    binary = ""
    install = ""
    caps: frozenset[str] = frozenset()
    max_concurrent = 0

    def __init__(self, *, popen: Callable[..., Any] = subprocess.Popen,
                 health: Callable[[str], str] = http_health,
                 alive: Callable[[int], bool] = pid_alive,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 state_file: Path | None = None,
                 sessions: Callable[[], SessionStore] = lambda: SessionStore(persist=False),
                 run: Callable[..., Any] = subprocess.run) -> None:
        self._popen, self._health = popen, health
        self._alive, self._sleep, self._clock = alive, sleep, clock
        self._run = run
        self._book = ProcBook(
            state_file or CONFIG_DIR / f"{self.name}_upstreams.json",
            alive=alive, health=health, clock=clock, sessions=sessions)

    # -- hooks a concrete engine fills in -----------------------------------------

    def scan(self, cfg: Config) -> list[EngineModel]:
        """The model files this engine can serve (the hub's `models()`)."""
        raise NotImplementedError

    def settings(self) -> list[Setting]:
        """The engine-scoped settings a preset profile may hold."""
        return []

    def argv(self, cfg: Config, model: EngineModel, preset: Preset,
             alias: str, port: int) -> list[str]:
        """The launch argv for `model` under `preset` on `port` (loopback only)."""
        raise NotImplementedError

    def proc_ref(self, model: EngineModel) -> str:
        """The ProcBook key for a model's process (its own ref, or a shared tag)."""
        return model.ref

    def reuse(self, ref: str) -> Proc | None:
        """The live process `upstream` may adopt (per-model by default)."""
        return self._book.live(ref)

    def launch_env(self, cfg: Config) -> dict[str, str] | None:
        """The environment for the launched process; None inherits the parent's."""
        return None

    def missing_hint(self) -> str:
        """The fix text inside the "not installed" `GatewayError`."""
        return (f"llamactl engines install {self.install}" if self.install
                else f"set engines.{self.name}.bin_dir")

    def estimate(self, entry: Proc) -> tuple[int, int]:
        """(vram, ram) estimate for a tracked process with no measurement."""
        try:
            return os.path.getsize(entry.ref) * 12 // 10, 0
        except OSError:
            return 0, 0

    # -- the Engine protocol -------------------------------------------------------

    def bin_dir(self, cfg: Config) -> Path | None:
        """The folder holding this engine's binary (see `engine_bin`)."""
        return engine_bin(cfg, self.name, self.binary)

    def exe(self, cfg: Config) -> Path | None:
        """The binary itself, resolving `binary` when it is a glob pattern."""
        d = self.bin_dir(cfg)
        return glob_match(d, self.binary) if d is not None else None

    def detect(self, cfg: Config) -> EngineInfo | None:
        """The configured or llamactl-installed binary, with its `--version` line."""
        exe = self.exe(cfg)
        if exe is None:
            return None
        binary = str(exe)
        version = ""
        try:
            r = self._run([binary, "--version"], capture_output=True, text=True,
                          timeout=15)
            if r.returncode == 0:
                version = next((ln.strip() for ln in
                                (r.stdout or "").splitlines() if ln.strip()), "")
        except (OSError, subprocess.SubprocessError):
            pass
        return EngineInfo(self.name, version[:80], binary, self.tier,
                          self.caps, ())

    def models(self, cfg: Config) -> list[EngineModel]:
        """The model files `scan` found (delegated; kept for the protocol)."""
        return self.scan(cfg)

    def upstream(self, cfg: Config, model: EngineModel, preset: Preset) -> Upstream:
        """The process serving `model`: adopt a live one or launch fresh.

        The process binds loopback only on a free port; these servers have no
        API-key support, so the gateway forwards without an auth header.

        Args:
            cfg: Global config (``engines.<name>`` locates the binary).
            model: The hub's engine model.
            preset: The model's preset (`settings` rendered into argv).

        Returns:
            The upstream; ``start`` launches and waits for ``/health``.

        Raises:
            GatewayError: When the engine is not installed or no port is free.
        """
        d = self.bin_dir(cfg)
        if d is None:
            raise GatewayError(f"{self.name} is not installed "
                               f"({self.missing_hint()})")
        ref = self.proc_ref(model)
        live = self.reuse(ref)
        if live is not None:
            return Upstream(live.url, "", start=lambda: None,
                            stop=lambda: self._book.kill(live),
                            max_concurrent=self.max_concurrent)
        port = next_free_port(self._book.taken_ports())
        url = f"http://127.0.0.1:{port}"
        alias = self._alias_of(cfg, model.ref)
        served = f"{self.name}/{alias}"
        argv = self.argv(cfg, model, preset, alias, port)

        def start() -> None:
            """Launch the process and wait for ``/health``; the log tells why it failed."""
            log = LOG_DIR / f"{self.name}-{alias}-{port}.log"
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with log.open("ab") as fh:
                p = self._popen(argv, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True,
                                env=self.launch_env(cfg))
            proc = Proc(ref, served, p.pid, port, url, "", str(log), self._clock())
            self._book.put(proc)
            timeout = health_timeout(model.size)
            deadline = self._clock() + timeout
            while self._clock() < deadline:
                if not self._alive(p.pid):
                    self._book.drop(proc.ref)
                    raise GatewayError(f"{served} exited: "
                                       f"{classify_failure(log_reason(log))} (log: {log})")
                if self._health(url) == STATE_READY:
                    return
                self._sleep(0.5)
            self._book.kill(proc)
            raise GatewayError(f"{served} did not answer /health within {timeout:.0f}s "
                               f"(log: {log})")

        def stop() -> None:
            """Stop the tracked process (its pid is read from the registry)."""
            entry = next((e for e in self._book.entries() if e.ref == ref), None)
            if entry is not None:
                self._book.kill(entry)

        return Upstream(url, "", start=start, stop=stop,
                        max_concurrent=self.max_concurrent)

    def load(self, cfg: Config, served: str) -> None:
        """There is no router to load into: managed models start on first use.

        Raises:
            GatewayError: Always.
        """
        raise GatewayError(f"{served} starts on first use through the supervisor; "
                           f"{self.name} has no router to load into")

    def unload(self, cfg: Config, served: str) -> None:
        """Stop the tracked process serving `served` (a stray after a restart)."""
        for e in self._book.entries():
            if e.served == served:
                self._book.kill(e)

    def resident(self, cfg: Config) -> list[Residency]:
        """The tracked live processes, measured footprints where recorded."""
        from ..budget import ResidencyStore        # budget imports engines.base

        store = ResidencyStore()
        out: list[Residency] = []
        for e in self._book.entries():
            if not self._alive(e.pid):
                continue
            fp = store.get(e.served)
            vram, ram, source = ((fp.vram, fp.ram, fp.source) if fp is not None
                                 else (*self.estimate(e), "estimated"))
            out.append(Residency(self.name, e.served, vram, ram, source, 0.0, True))
        return out

    # -- helpers --------------------------------------------------------------------

    def _alias_of(self, cfg: Config, ref: str) -> str:
        """The configured alias of a model file, else its file stem."""
        ent = cfg.models.get(ref)
        return ent.alias if ent is not None and ent.alias else Path(ref).stem

    def _setting_flags(self, preset: Preset, table: Iterable[tuple[str, str]]) -> list[str]:
        """Validated preset settings rendered as ``flag value`` pairs from
        `table` (``(setting key, flag)`` entries; the value is appended)."""
        s = validate_settings(self, preset.settings)
        out: list[str] = []
        for key, flag in table:
            v = s.get(key)
            if v in (None, "", 0, -1):
                continue
            out += [flag, str(v)]
        return out
