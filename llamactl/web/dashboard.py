"""Read-only overview projections; never serialize core objects directly."""
from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from pathlib import Path
from threading import Lock
import time
from typing import Generic, Literal, TypedDict, TypeVar
from urllib.parse import urlsplit

from .. import hardware, metrics, network, serving
from ..config import Config
from ..gateway import Gateway, GatewayError
from ..sessions import SessionStore

T = TypeVar("T")
_BUCKET = 300
_BUCKETS = 6


class Memory(TypedDict):
    total: int
    free: int


class DeviceMemory(Memory):
    id: str
    name: str


class Hardware(TypedDict):
    ram: Memory | None
    devices: list[DeviceMemory]


class ServiceRow(TypedDict):
    name: str
    state: str


class Serving(TypedDict):
    gateway: str
    urls: list[str]
    models: list[ServiceRow] | None
    sessions: list[ServiceRow]


class TrafficBucket(TypedDict):
    at: int
    requests: int
    errors: int
    tokens: int
    tps: float | None


class RecentRequest(TypedDict):
    at: float
    status: int
    ms: int


class Traffic(TypedDict):
    buckets: list[TrafficBucket]
    recent: list[RecentRequest]


class Sample(TypedDict, Generic[T]):
    state: Literal["current", "stale", "unavailable"]
    at: float | None
    data: T | None


class Snapshot(TypedDict):
    hardware: Sample[Hardware]
    serving: Sample[Serving]
    traffic: Sample[Traffic]


class Source(Generic[T]):
    """Cache one probe and avoid duplicating work across browser tabs."""

    def __init__(self, read: Callable[[float], T | None], interval: float) -> None:
        self.read = read
        self.interval = interval
        self.lock = Lock()
        self.next_attempt = -float("inf")
        self.sample: Sample[T] = {"state": "unavailable", "at": None, "data": None}

    def get(self, clock: Callable[[], float], monotonic: Callable[[], float]) -> Sample[T]:
        """Keep a last good timestamp on failure; don't queue requests behind a slow probe."""
        if not self.lock.acquire(blocking=False):
            return self.sample
        try:
            if monotonic() >= self.next_attempt:
                try:
                    data = self.read(clock())
                except (OSError, ValueError, TypeError, KeyError, GatewayError):
                    data = None
                finally:
                    self.next_attempt = monotonic() + self.interval
                if data is not None:
                    self.sample = {"state": "current", "at": clock(), "data": data}
                elif self.sample["data"] is not None:
                    self.sample = {**self.sample, "state": "stale"}
            return self.sample
        finally:
            self.lock.release()


class Dashboard:
    """Collect the three overview sources with independent refresh intervals."""

    def __init__(self, memory: Callable[[], Hardware | None], serve: Callable[[], Serving | None],
                 traffic: Callable[[float], Traffic | None], *,
                 clock: Callable[[], float] = time.time,
                 monotonic: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.monotonic = monotonic
        self.hardware = Source(lambda _: memory(), 20)
        self.serving = Source(lambda _: serve(), 4)
        self.traffic = Source(traffic, 10)

    def request_activity(self) -> Sample[Traffic]:
        """Share the bounded traffic cache with the Serving diagnostics panel."""
        return self.traffic.get(self.clock, self.monotonic)

    def snapshot(self) -> Snapshot:
        """Return a snapshot without starting inference or persisting state."""
        clocks = self.clock, self.monotonic
        return {"serving": self.serving.get(*clocks), "hardware": self.hardware.get(*clocks),
                "traffic": self.request_activity()}


def hardware_data(bin_dir: str) -> Hardware | None:
    """Read available RAM and devices directly, without restamping cached core data."""
    total, free = hardware.read_memory()
    ram: Memory | None = {"total": total, "free": free} if 0 <= free <= total and total else None
    devices = hardware.list_devices(bin_dir)
    rows: list[DeviceMemory] = [{"id": d.id, "name": d.name, "total": d.total, "free": d.free}
                                for d in devices if d.backend != "metal" and 0 <= d.free <= d.total
                                and d.total > 0]
    return {"ram": ram, "devices": rows} if ram is not None or rows else None


def _origin(url: str) -> str | None:
    """Reconstruct an HTTP(S) origin without userinfo, paths, queries or fragments."""
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    address = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{address}" + (f":{port}" if port is not None else "")


def serving_data(snap: serving.ServingSnapshot) -> Serving:
    """Publish names and status, not argv, raw errors, paths or credentials."""
    state = serving.gateway_state(snap)
    label = {"stopped": "Offline", "running": "Ready"}.get(state, state.capitalize())
    base = _origin(snap.status.url) if snap.status.running else None
    urls = [] if base is None else [url for raw in network.client_urls_for(base, snap.status.host)
                                    if (url := _origin(raw)) is not None]
    models: list[ServiceRow] | None = None if snap.models is None else [
        {"name": model.name, "state": model.state} for model in snap.models]
    return {"gateway": label, "urls": urls, "models": models,
            "sessions": [{"name": s.name, "state": snap.health.get(s.id, "unknown")}
                         for s in snap.sessions]}


def traffic_data(path: Path, at: float) -> Traffic | None:
    """Bucket recorded gateway traffic and publish only numeric request-log metadata."""
    if not path.is_file():
        return None
    # read_recent treats unreadable files like an empty iterator; don't publish false zeros.
    with path.open("rb"):
        pass
    last = int(at) // _BUCKET * _BUCKET
    start = last - (_BUCKETS - 1) * _BUCKET
    groups: list[list[metrics.RequestRecord]] = [[] for _ in range(_BUCKETS)]
    recent: list[RecentRequest] = []
    for rec in metrics.read_recent(path, start):
        if not isfinite(rec.ts) or not start <= rec.ts <= at:
            continue
        if not isfinite(rec.gen_tps):
            rec.gen_tps = 0
        groups[int(rec.ts - start) // _BUCKET].append(rec)
        recent.append({"at": rec.ts, "status": rec.status, "ms": rec.ms})
    buckets: list[TrafficBucket] = []
    for index, records in enumerate(groups):
        totals = metrics.aggregate(records, by="day")["totals"]
        buckets.append({"at": start + index * _BUCKET, "requests": totals["requests"],
                        "errors": totals["errors"], "tokens": totals["total_tokens"],
                        "tps": totals["gen_tps"]})
    return {"buckets": buckets, "recent": list(reversed(recent[-8:]))}


def local_dashboard() -> Dashboard:
    """Attach local read-only sources; re-read saved configuration when probing."""
    def read_serving() -> Serving:
        gateway = Gateway(Config.load(), read_only=True)
        return serving_data(serving.gather(gateway, SessionStore(persist=False)))

    def read_traffic(at: float) -> Traffic | None:
        """Do not report a historical log as current when collection is disabled."""
        return traffic_data(metrics.REQUESTS_FILE, at) if Config.load().gateway.metrics else None

    return Dashboard(lambda: hardware_data(Config.load().bin_dir), read_serving, read_traffic)
