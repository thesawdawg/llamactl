"""A registry of managed single-model upstream processes (SPEC 22.8).

Managed engines with no router mode — ik_llama.cpp, sd-server, whisper-server,
audiocpp_server — run one OS process per served model (or one shared process
for a multi-model server). `ProcBook` persists them in a state file so a
supervisor restart can adopt or stop what is still running, and hands out
loopback ports that tracked and standalone sessions do not already hold.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from ..gateway import terminate_group
from ..sessions import SessionStore, pid_alive
from ..serving import STATE_READY, http_health


@dataclass
class Proc:
    """One tracked managed process (a row of the state file).

    Attributes:
        ref: What the process serves (a model path, or a shared-server tag).
        served: Served name clients call.
        pid: Process id.
        port: Loopback port it listens on.
        url: Base URL.
        key: Per-launch API key the supervisor forwards with.
        log: Log file path.
        started: Monotonic clock value at launch.
    """

    ref: str
    served: str
    pid: int
    port: int
    url: str
    key: str
    log: str
    started: float


class ProcBook:
    """Tracked managed processes for one engine, persisted in a state file.

    Args:
        path: The engine's state file (missing or corrupt reads as empty).
        alive: Reports a process id as running.
        health: ``/health`` probe returning "ready"/"loading"/"down".
        clock: Monotonic clock recorded at launches.
        sessions: Standalone-session store consulted for free ports; None
            skips it.
    """

    def __init__(self, path: Path, *,
                 alive: Callable[[int], bool] = pid_alive,
                 health: Callable[[str], str] = http_health,
                 clock: Callable[[], float] = time.monotonic,
                 sessions: Callable[[], SessionStore] | None =
                 lambda: SessionStore(persist=False)) -> None:
        self._path = Path(path)
        self._alive, self._health, self._clock = alive, health, clock
        self._sessions = sessions

    def entries(self) -> list[Proc]:
        """Every tracked process, dead or alive; [] on a missing/corrupt file."""
        try:
            raw = json.loads(self._path.read_text())
        except (OSError, ValueError):
            return []
        return [Proc(**e) for e in raw
                if isinstance(e, dict)] if isinstance(raw, list) else []

    def save(self, entries: list[Proc]) -> None:
        """Write the registry (the supervisor is the only writer; last wins)."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps([asdict(e) for e in entries], indent=1) + "\n")

    def put(self, proc: Proc) -> None:
        """Record `proc`, replacing entries of its ref (dead ones included)."""
        self.save([e for e in self.entries() if e.ref != proc.ref] + [proc])

    def drop(self, ref: str) -> None:
        """Forget every entry of a ref."""
        entries = [e for e in self.entries() if e.ref != ref]
        if len(entries) != len(self.entries()):
            self.save(entries)

    def kill(self, entry: Proc) -> None:
        """Terminate a tracked process's group and forget it."""
        self.drop(entry.ref)
        if self._alive(entry.pid):
            terminate_group(entry.pid)

    def live(self, ref: str) -> Proc | None:
        """The healthy tracked process for `ref`; prunes dead or wedged entries."""
        entry = next((e for e in self.entries() if e.ref == ref), None)
        if entry is None:
            return None
        if not self._alive(entry.pid):
            self.drop(ref)
            return None
        if self._health(entry.url) != STATE_READY:
            self.kill(entry)             # alive but unreachable: wedged, relaunch
            return None
        return entry

    def live_any(self) -> Proc | None:
        """The first healthy tracked process — for one shared multi-model server."""
        for e in self.entries():
            if self.live(e.ref) is not None:
                return e
        return None

    def taken_ports(self) -> set[int]:
        """Ports not to hand to a new process: tracked ones plus session ports."""
        taken = {e.port for e in self.entries()}
        if self._sessions is not None:
            try:
                taken |= self._sessions()._ports()
            except Exception:
                pass
        return taken
