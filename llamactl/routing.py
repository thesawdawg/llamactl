"""Supervisor request routing: served names, capabilities and upstreams (SPEC 22.4).

A request whose model is a llama.cpp served name (no ``/``) — or has no model at all —
stays on the private router's unchanged admission path. ``<engine>/<alias>`` names
resolve through the hub to the engine that serves the model; `Upstreams` owns each
non-router upstream's lifecycle: managed processes start on first use and stop after
``gateway.sleep_idle`` idle seconds, attached engines get a ``load`` when the served
name is not resident.
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping, Sequence

from . import budget, credentials, engines as engines_mod, hub
from .config import Config, Preset
from .engines import EngineStatus
from .engines.base import Engine, Upstream
from .hub import HubModel

if TYPE_CHECKING:
    from .gateway import GatewayError  # noqa: F401   (referenced in docstrings only)

CAP_PATHS: dict[str, str] = {
    "/v1/chat/completions": "chat",
    "/v1/completions": "completions",
    "/v1/responses": "responses",
    "/v1/messages": "messages",
    "/v1/embeddings": "embed",
    "/v1/systemone": "systemone",
    "/v1/images/generations": "images",
    "/v1/images/edits": "image_edits",
    "/v1/audio/speech": "speech",
    "/v1/audio/transcriptions": "transcribe",
}
"""Endpoint path -> the engine capability that serves it (non-router engines get only
these mapped endpoints)."""


class RouteNotFound(LookupError):
    """A ``<engine>/<alias>`` name no enabled engine serves (HTTP 404)."""


class RouteForbidden(Exception):
    """A non-router name refused while a stack preset is active (HTTP 403)."""


def request_model(content_type: str, body: bytes) -> str | None:
    """The ``model`` field of a request body, whatever its framing.

    A JSON body (labelled ``application/json``, or unlabelled when it parses as a JSON
    object) reads ``data.model``; ``multipart/form-data`` reads the ``model`` form
    field through the stdlib email parser. Anything else — or an unparseable body —
    yields None, so the caller falls back to router default selection.

    Args:
        content_type: The request's Content-Type header ("" when absent).
        body: Raw request bytes.

    Returns:
        The model name, or None.
    """
    ct = (content_type or "").lower()
    if "application/json" in ct or not ct.split(";", 1)[0].strip():
        try:
            data = json.loads(body)
        except ValueError:
            return None
        model = data.get("model") if isinstance(data, dict) else None
        return model if isinstance(model, str) else None
    if "multipart/form-data" in ct:
        try:
            message = BytesParser(policy=policy.HTTP).parsebytes(
                b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body)
            for part in message.iter_parts():
                if part.get_param("name", header="content-disposition") == "model":
                    value = part.get_content()
                    if isinstance(value, str) and value.strip():
                        return value.strip()
        except (ValueError, TypeError, LookupError):
            pass
    return None


def rewrite_model(content_type: str, body: bytes, name: str) -> bytes:
    """`body` with its ``model`` field replaced by `name`.

    Engines take their own ref (``gpt-oss:20b``) while clients send the public served
    name (``ollama/gpt-oss-20b``); the supervisor rewrites the request before
    forwarding. JSON object bodies are re-serialised with every other field kept;
    ``multipart/form-data`` bodies get a surgical replacement of the ``model`` form
    part's content so binary file parts pass through untouched. Anything else comes
    back unchanged.

    Args:
        content_type: The request's Content-Type header ("" when absent).
        body: Raw request bytes.
        name: The engine-native model name.

    Returns:
        The rewritten body, or `body` unchanged.
    """
    ct = (content_type or "").lower()
    if "multipart/form-data" in ct:
        return _rewrite_multipart(content_type, body, name)
    if "application/json" not in ct and ct.split(";", 1)[0].strip():
        return body
    try:
        data = json.loads(body)
    except ValueError:
        return body
    if not isinstance(data, dict):
        return body
    data["model"] = name
    return json.dumps(data).encode()


_MODEL_PART = re.compile(rb'name="?model"?')


def _rewrite_multipart(content_type: str, body: bytes, name: str) -> bytes:
    """The multipart `body` with the ``model`` form part's value replaced.

    Parts are split on the declared boundary (which per RFC 2046 cannot occur
    inside content) and only the part whose Content-Disposition names ``model``
    is rebuilt; every other byte — binary file parts included — survives.

    Args:
        content_type: The Content-Type carrying the ``boundary`` parameter.
        body: Raw request bytes.
        name: The replacement model name (latin-1 encodable).

    Returns:
        The rewritten body, or `body` when no boundary/model part is found.
    """
    m = re.search(r'boundary="?([^";]+)"?', content_type)
    if not m:
        return body
    try:
        sep = b"--" + m.group(1).encode("latin-1")
        payload = name.encode("latin-1")
    except UnicodeEncodeError:
        return body
    parts = body.split(sep)
    if len(parts) < 3:
        return body
    out = [parts[0]]
    for part in parts[1:]:
        head, delim, _ = part.partition(b"\r\n\r\n")
        if delim and b"content-disposition" in head.lower() \
                and _MODEL_PART.search(head):
            # head keeps its leading CRLF; the part's trailing CRLF precedes
            # the next boundary, so the replacement is value + CRLF.
            out.append(head + b"\r\n\r\n" + payload + b"\r\n")
        else:
            out.append(part)
    return sep.join(out)


def auth_header(route: "Route", upstream: Upstream,
                get_key: Callable[[str], str] = credentials.get_key) -> str:
    """The ``Authorization`` value for a non-router upstream ("" for none).

    The upstream's own header wins; otherwise the engine's stored key from
    ``secrets.json``. The gateway's key is never forwarded to a third-party engine.

    Args:
        route: The resolved route (its engine picks the stored key).
        upstream: The acquired upstream.
        get_key: Stored-key reader, injectable in tests.

    Returns:
        The header value, or "".
    """
    if upstream.auth_header:
        return upstream.auth_header
    key = get_key(route.engine)
    return f"Bearer {key}" if key else ""


@dataclass(frozen=True)
class Route:
    """A resolved non-router route: which engine serves `served`."""

    engine: str
    served: str
    model: HubModel


class RouteTable:
    """The served names that leave the llama.cpp router, rebuilt with the hub.

    Args:
        cfg: The config the hub was built against (the active-stack restriction).
        hub_models: Every `HubModel`; entries with ``<engine>/<alias>`` served names
            whose chosen engine is enabled and implemented become routes.
        engines: Detected, enabled, implemented engines by name.
    """

    def __init__(self, cfg: Config, hub_models: Sequence[HubModel],
                 engines: Mapping[str, Engine]) -> None:
        self.cfg = cfg
        self.models = tuple(hub_models)
        self.engines = dict(engines)
        self._routes = {m.served: m for m in hub_models
                        if "/" in m.served and m.engine in self.engines}

    def resolve(self, name: str | None) -> Route | None:
        """The route for a request's model name, or None for the router path.

        Args:
            name: The request's ``model`` field; None or a bare alias stays on the
                llama.cpp router.

        Returns:
            The route for a ``<engine>/<alias>`` name.

        Raises:
            RouteNotFound: The name is prefixed but no route serves it.
            RouteForbidden: A stack is active; non-router models are not served.
        """
        if not name or "/" not in name:
            return None
        model = self._routes.get(name)
        if model is None:
            names = sorted(self._routes)
            raise RouteNotFound(f"no model matches '{name}'"
                              + (". Available: " + ", ".join(names) if names else ""))
        if self.cfg.active_stack:
            raise RouteForbidden(
                f"{name} is not served while stack '{self.cfg.active_stack}' is active")
        return Route(model.engine, name, model)

    def check_capability(self, route: Route, path: str) -> None:
        """Whether `route` may serve `path`; non-router engines only get `CAP_PATHS`.

        Args:
            route: The resolved route.
            path: Request path (query stripped).

        Raises:
            ValueError: The endpoint is unmapped or beyond the model's capabilities,
                naming the endpoints the model does serve.
        """
        if (cap := CAP_PATHS.get(path)) is not None and cap in route.model.caps:
            return
        served = [p for p, c in CAP_PATHS.items() if c in route.model.caps]
        raise ValueError(f"'{route.served}' cannot serve {path} "
                         f"(it serves: {', '.join(served) or 'no mapped endpoints'})")

    def non_router(self) -> tuple[str, ...]:
        """Every non-router served name, for the merged ``/v1/models`` listing."""
        return tuple(self._routes)


@dataclass
class _Slot:
    """One live upstream: its lease count, idle clock and concurrency gate."""

    upstream: Upstream
    route: Route
    managed: bool
    sem: threading.Semaphore | None
    inflight: int = 0
    last_used: float = 0.0


class Upstreams:
    """The live non-router upstreams: started on first use, reaped when idle.

    Managed engines run their `Upstream.start` once per served name and get `stop`
    after `gateway.sleep_idle` idle seconds (0 = never). Attached engines `load` the
    served name unless `resident` already lists it. `Upstream.max_concurrent` > 0
    serialises leases on a per-upstream semaphore; a queued lease counts as in flight,
    so an upstream with waiters is never reaped.

    Args:
        cfg: Live config (replaced when the route table rebuilds).
        engines: Detected engines by name (replaced likewise).
        clock: Monotonic timer, injectable for tests.
        budget: The shared memory `Budget`, or None for no admission control.
        store: Measured footprints recorded at managed upstream starts.
        plan_footprint: (model path, preset name) -> (vram, ram) planner split.
    """

    def __init__(self, cfg: Config, engines: Mapping[str, Engine],
                 clock: Callable[[], float] = time.monotonic,
                 budget: "Budget | None" = None,
                 store: "ResidencyStore | None" = None,
                 plan_footprint: Callable[[str, str], tuple[int, int]] | None = None
                 ) -> None:
        self.cfg = cfg
        self.engines = dict(engines)
        self._clock = clock
        self.budget = budget
        self.store = store
        self.plan_footprint = plan_footprint
        # Reentrant: `budget.admit` inside `_open` probes `residents()`/`stop()`,
        # which re-enter this lock on the same thread.
        self._lock = threading.RLock()
        self._slots: dict[str, _Slot] = {}

    def acquire(self, route: Route) -> Upstream:
        """The upstream serving `route`, starting it on first use.

        Args:
            route: The resolved route.

        Returns:
            The upstream to forward to; `release` ends the lease.

        Raises:
            GatewayError, OSError: Whatever `upstream()`/`start()`/`load()` raises.
        """
        with self._lock:
            slot = self._slots.get(route.served)
            if slot is None:
                slot = self._open(route)
                self._slots[route.served] = slot
            slot.inflight += 1
            slot.last_used = self._clock()
        if slot.sem is not None:
            slot.sem.acquire()
        return slot.upstream

    def _open(self, route: Route) -> _Slot:
        """Start or attach the upstream for `route` (called under the lock)."""
        engine = self.engines[route.engine]
        preset = self.cfg.preset(route.model.key) or Preset()
        upstream = engine.upstream(self.cfg, route.model.engine_model, preset)
        managed = engine.tier == "managed"
        if self.budget is not None:
            footprint = budget.need(self.cfg, route.served, route.model,
                                    self.store, self.plan_footprint)
            # Managed upstreams place the model themselves, so they are strict;
            # attached engines place their own and get the warning instead.
            self.budget.admit(self.cfg, route.served, footprint,
                              strict=managed)
        before = (self.budget.free_vram(), self.budget.free_ram()) \
            if managed and self.budget is not None else None
        if managed:
            upstream.start()
            self._record_delta(route.served, before)
        elif route.served not in {r.served for r in engine.resident(self.cfg)}:
            engine.load(self.cfg, route.served)
        sem = threading.Semaphore(upstream.max_concurrent) \
            if upstream.max_concurrent > 0 else None
        return _Slot(upstream, route, managed, sem)

    def _record_delta(self, served: str,
                      before: tuple[int | None, int] | None) -> None:
        """Persist the VRAM/RAM a managed start actually used, when read both sides."""
        if before is None or self.budget is None or self.store is None:
            return
        vram_before, ram_before = before
        vram_after, ram_after = self.budget.free_vram(), self.budget.free_ram()
        vram = max(0, vram_before - vram_after) \
            if vram_before is not None and vram_after is not None else 0
        ram = max(0, ram_before - ram_after)
        self.store.record(served, vram, ram)

    def release(self, route: Route) -> None:
        """End a lease: refresh the idle clock and free the concurrency slot.

        Args:
            route: The route `acquire` served (a missing slot is ignored).
        """
        with self._lock:
            slot = self._slots.get(route.served)
            if slot is None:
                return
            slot.inflight -= 1
            slot.last_used = self._clock()
        if slot.sem is not None:
            slot.sem.release()

    def slot(self, served: str) -> tuple[int, float] | None:
        """(in-flight count, last-used time) of a live upstream, or None.

        The budget's residents view uses this to mark in-flight upstreams busy and to
        report idle time, and to flag upstreams llamactl itself opened as owned.
        """
        with self._lock:
            slot = self._slots.get(served)
            return (slot.inflight, slot.last_used) if slot is not None else None

    def stop(self, served: str) -> str | None:
        """Drop one upstream's slot; stop it when it is a managed process.

        The inflight check runs under the same lock as `acquire`, so a slot that took
        a lease since the caller picked it is reported "busy" and kept.

        Args:
            served: The served name to unload.

        Returns:
            "stopped" for a managed stop, "attached" for a dropped attached slot (the
            caller runs the engine's `unload`), "busy" when a request is in flight
            (slot kept), None when there was no slot at all.
        """
        with self._lock:
            slot = self._slots.get(served)
            if slot is None:
                return None
            if slot.inflight:
                return "busy"
            self._slots.pop(served)
        if slot.managed:
            try:
                slot.upstream.stop()
            except Exception:
                pass
            return "stopped"
        return "attached"

    def reap(self, now: float) -> list[str]:
        """Stop managed upstreams idle longer than `gateway.sleep_idle` (0 = never).

        Args:
            now: Current time on the same clock as `acquire`.

        Returns:
            The served names stopped.
        """
        idle = self.cfg.gateway.sleep_idle
        if not idle:
            return []
        stopped: list[_Slot] = []
        names: list[str] = []
        with self._lock:
            for served, slot in list(self._slots.items()):
                if not slot.managed or slot.inflight or now - slot.last_used < idle:
                    continue
                del self._slots[served]
                stopped.append(slot)
                names.append(served)
        for slot in stopped:
            try:
                slot.upstream.stop()
            except Exception:                    # shutdown must never break the reaper
                pass
        return names

    def stop_all(self) -> None:
        """Stop every managed upstream; called on supervisor shutdown."""
        with self._lock:
            slots = list(self._slots.values())
            self._slots.clear()
        for slot in slots:
            if not slot.managed:
                continue
            try:
                slot.upstream.stop()
            except Exception:
                pass


def _mtime(config_file: Path) -> int:
    """The config file's mtime in ns, or 0 when it does not exist."""
    try:
        return config_file.stat().st_mtime_ns
    except OSError:
        return 0


class RouteCache:
    """detect -> hub -> `RouteTable`, rebuilt on config change or `interval` seconds.

    The supervisor holds one instance for its lifetime. Detection or hub errors are
    reported through `report` and leave the previous table in place; `upstreams`
    persists across rebuilds so live upstreams are never orphaned.

    Args:
        config_file: The config the supervisor watches (its mtime forces a rebuild,
            which re-reads the file itself rather than trusting the passed config).
        cfg: The config to build with until the file is re-read.
        clock: Monotonic timer (injectable).
        detect: Engine detection; `engines.detect_all` by default.
        build: Hub build; `hub.build` by default.
        interval: Minimum seconds between rebuild checks (default 30).
        report: Failure sink (a line each); stderr by default.
    """

    def __init__(self, config_file: Path, cfg: Config, *,
                 clock: Callable[[], float] = time.monotonic,
                 detect: Callable[[Config], Sequence[EngineStatus]] = engines_mod.detect_all,
                 build: Callable[..., Sequence[HubModel]] = hub.build,
                 interval: float = 30.0,
                 report: Callable[[str], None] | None = None) -> None:
        self._file, self._clock, self._interval = config_file, clock, interval
        self._detect, self._build = detect, build
        self._report = report or (lambda line: print(line, file=sys.stderr))
        self._lock = threading.Lock()
        self._table: RouteTable | None = None
        self.upstreams = Upstreams(cfg, {}, clock)
        self._seen_mtime = -1
        self._checked = 0.0

    def current(self, cfg: Config) -> RouteTable:
        """The route table, rebuilding when due; never raises on probe errors.

        Args:
            cfg: The supervisor's live config (used unless the file was re-read).

        Returns:
            The table — empty until the first successful build.
        """
        with self._lock:
            now = self._clock()
            mtime = _mtime(self._file)
            if mtime == self._seen_mtime and now - self._checked < self._interval:
                return self._table or RouteTable(cfg, (), {})
            self._checked = now
            try:
                if mtime != self._seen_mtime:
                    cfg = Config.from_dict(json.loads(self._file.read_text()))
                    self._seen_mtime = mtime
                named = {s.name: s.engine for s in self._detect(cfg)
                         if s.engine is not None}
                models = self._build(cfg, list(named.values()), None, assess_fit=False)
            except Exception as exc:
                self._report(f"llamactl: route rebuild failed: {exc}")
                return self._table or RouteTable(cfg, (), {})
            self.upstreams.cfg = cfg
            self.upstreams.engines = named
            self._table = RouteTable(cfg, models, named)
            return self._table
