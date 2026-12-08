"""Detached admission controller for the public gateway and its private router.

Only this process admits model loads or refreshes the private router's presets.
Inference responses stream outside the admission lock, preserving concurrent clients.
"""
from __future__ import annotations

import hmac
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import SplitResult, parse_qs, urlsplit

import httpx

from . import budget as budget_mod, config, gateway, hardware, hub as hub_mod, routing
from .calibration import Calibration
from .config import PRESET_SEP, Config
from .engines import llamacpp as llamacpp_engine
from .engines.base import Residency
from .gateway import FAILED, LOADED, LOADING, SLEEPING, UNLOADED, Gateway, GatewayError
from .gguf import ModelInfoCache, read_model_info
from .metrics import MetricsLog, RequestRecord, UsageSniffer, excluded, new_record

# Answered without the API key, like llama-server does, so health checks need no secret.
PUBLIC_PATHS = frozenset({"/health", "/v1/health"})
HOP_HEADERS = frozenset({"connection", "keep-alive", "proxy-authenticate",
                         "proxy-authorization", "te", "trailer", "transfer-encoding",
                         "upgrade", "host", "x-llamactl-control"})


def _llamactl_block(model: hub_mod.HubModel) -> dict[str, Any]:
    """The ``llamactl`` detail object a merged ``/v1/models`` entry carries."""
    return {"engine": model.engine, "kind": model.kind, "caps": sorted(model.caps)}


class BackendGateway(Gateway):
    """Gateway operations addressed directly to the private router.

    Args:
        cfg: Initial configuration snapshot.
        backend_url: Private router URL.
        api_key: Key captured at launch, independent of later config changes.
    """

    def __init__(self, cfg: Config, backend_url: str, api_key: str,
                 http: Callable[..., Any] = httpx.Client) -> None:
        self.backend_url = backend_url
        self.api_key = api_key
        # `Gateway.__init__` asks `_saved_presets` for pending changes, so the
        # desired text must exist first; the controller replaces it anyway.
        self.desired_text: str = gateway.render_presets(cfg, models=cfg.stack_models())
        super().__init__(cfg, http=http)
        self._backend_mode = True

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Request the private router without traversing the public proxy.

        Args:
            method: HTTP verb.
            path: Router endpoint.
            **kwargs: Arguments forwarded to httpx.

        Returns:
            Router response.

        Raises:
            GatewayError: If the private router cannot be reached.
        """
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            with self._http(base_url=self.backend_url, headers=headers,
                              timeout=gateway.HTTP_TIMEOUT) as client:
                return client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise GatewayError(f"private router unavailable: {exc}") from exc

    def _saved_presets(self) -> str:
        """Return the controller's current desired configuration.

        Returns:
            Desired INI, without replacing live definitions.
        """
        return self.desired_text


class AdmissionController:
    """Serialize configuration reconciliation and model load admission.

    Args:
        backend: Private router operations, injectable in tests.
        config_file: Persisted user configuration.
        initial: Initial desired preset INI.
        clock: Monotonic timer for bounded model loading.
        sleep: Injectable delay between load checks.
    """

    def __init__(self, backend: BackendGateway, config_file: Path, initial: str,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.backend = backend
        self.config_file = config_file
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.active: dict[str, int] = {}
        self.loading: set[str] = set()
        self._clock, self._sleep = clock, sleep
        self._config_mtime = self._mtime()
        self.backend.desired_text = initial
        self.last_used: dict[str, float] = {}
        """Last finished lease (or load completion) per served name, on `self._clock`."""
        self.admit: Callable[[str], None] | None = None
        """Budget hook run just before an actual router load (wired in `run` only)."""
        self.admit_sleeping = False
        """Require admission for a sleeping model before forwarding a request to wake it."""
        self.residency: Callable[[], list[Residency]] | None = None
        """Residents snapshot behind the `residency` control action (wired in `run`)."""

    def _mtime(self) -> int:
        """Return the current config revision, or zero when absent.

        Returns:
            File modification time in nanoseconds.
        """
        try:
            return self.config_file.stat().st_mtime_ns
        except OSError:
            return 0

    def refresh(self, presets: str | None = None) -> None:
        """Refresh desired definitions without changing a running process.

        Args:
            presets: Explicit parent-rendered INI, preserving support filtering.

        Raises:
            GatewayError: If newly saved configuration cannot be read.
        """
        revision = self._mtime()
        if presets is not None:
            self.backend.desired_text = presets
            self._config_mtime = revision
        elif revision and revision != self._config_mtime:
            try:
                cfg = Config.from_dict(json.loads(self.config_file.read_text()))
            except (OSError, ValueError, TypeError) as exc:
                raise GatewayError(f"cannot read saved presets: {exc}") from exc
            cfg.android_optimizations = self.backend.cfg.android_optimizations
            self.backend.cfg = cfg
            self.backend.desired_text = gateway.render_presets(
                cfg, models=cfg.stack_models())
            self._config_mtime = revision

    def control(self, action: str, model: str = "", presets: str | None = None) -> dict[str, Any]:
        """Perform a management operation inside the admission boundary.

        Args:
            action: Sync, reload, load, unload or residency.
            model: Served name for model operations.
            presets: Explicit desired definitions for reload.

        Returns:
            Native router model list after the operation (the residency snapshot for
            ``residency``).

        Raises:
            GatewayError: On invalid operations or router errors.
        """
        # Residency reads live state and may probe engines; it must not queue behind
        # the admission lock that leases wait on.
        if action == "residency":
            report = self.residency() if self.residency is not None else []
            return {"residents": [asdict(r) for r in report]}
        if action == "load" and model:
            if "/" in model:
                return self._engine_control(action, model)
            # `_prepare` synchronizes itself; keeping it outside the lock lets budget
            # admission (which can wait for driver settle) run without holding it.
            self._prepare(model)
            with self.lock:
                return self.backend._call("GET", "/models")
        with self.lock:
            self.refresh(presets)
            if action == "reload":
                self.backend.reload()
            elif action == "sync":
                self.backend.synchronize()
            elif action == "unload" and model:
                if "/" in model:
                    return self._engine_control(action, model)
                self.backend.unload(model)
            else:
                raise GatewayError("invalid gateway control action")
            return self.backend._call("GET", "/models")

    def _engine_control(self, action: str, model: str) -> dict[str, Any]:
        """Load or unload a non-router model through the route table's upstreams.

        A load takes and releases a lease: the managed upstream starts (blocking
        until it answers) and stays open for future requests. An unload drops its
        slot and, for a resident with no slot (a stray after a restart), asks the
        engine to stop it.

        Args:
            action: "load" or "unload".
            model: ``<engine>/<alias>`` served name.

        Returns:
            ``{"model", "engine", "loaded"}``.

        Raises:
            GatewayError: No route serves the name, routing is unavailable, or the
                upstream refuses to start/stop.
        """
        routes = getattr(self, "routes", None)
        if routes is None:
            raise GatewayError(f"'{model}' needs the supervisor's engine routing")
        cfg_now = self.backend.cfg
        table = routes.current(cfg_now)
        try:
            route = table.resolve(model)
        except routing.RouteNotFound as e:
            raise GatewayError(f"unknown model '{model}'") from e
        except routing.RouteForbidden as e:
            raise GatewayError(str(e)) from e
        if route is None:
            raise GatewayError(f"'{model}' is not an engine model")
        if action == "load":
            upstream = routes.upstreams.acquire(route)
            routes.upstreams.release(route)
            return {"model": route.served, "engine": route.engine, "loaded": True}
        outcome = routes.upstreams.stop(route.served)
        if outcome == "busy":
            raise GatewayError(f"'{model}' has a request in flight; try again")
        if outcome != "stopped":
            engine = table.engines.get(route.engine)
            if engine is not None:
                engine.unload(cfg_now, route.served)
        return {"model": route.served, "engine": route.engine, "loaded": False}

    def _ready(self, model: str, reserve: bool) -> str:
        """Lease bookkeeping for a ready model (called under the condition lock)."""
        if reserve:
            self.active[model] = self.active.get(model, 0) + 1
        return model

    def _prepare(self, model: str | None, reserve: bool = False) -> str:
        """Apply pending definitions before admitting an on-demand model load.

        Args:
            model: Requested served name, or None for router default selection.
            reserve: Count an active lease on the returned model, atomically with the
                loaded check (control actions pass False and never hold a lease).

        Returns:
            Resolved served name with its model loaded.

        Raises:
            GatewayError: If model load fails or exceeds its deadline.
        """
        ready_states = (LOADED,) if self.admit_sleeping else (LOADED, SLEEPING)
        with self.condition:
            self.refresh()
            models = self.backend.synchronize()
            if model is None and len(models) == 1:
                model = models[0].name
            if model is None:
                raise GatewayError("select a model explicitly when the gateway has multiple models")
            item = next((item for item in models if item.name == model), None)
            if item is None:
                raise GatewayError(f"unknown model '{model}'")
            if item.state in ready_states:
                return self._ready(model, reserve)
            deadline = self._clock() + 1800
            # Reserving a loaded model before forwarding closes the admission/HTTP gap.
            # A cold load could evict it, so defer cold loads until leased work finishes.
            while self.active or self.loading:
                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise GatewayError("model load is waiting for active gateway requests")
                self.condition.wait(timeout=min(remaining, 0.1))
                models = self.backend.synchronize()
                item = next((item for item in models if item.name == model), None)
                if item is not None and item.state in ready_states:
                    return self._ready(model, reserve)
            self.refresh()
            models = self.backend.synchronize()
            item = next((item for item in models if item.name == model), None)
            if item is None:
                raise GatewayError(f"unknown model '{model}'")
            if item.state in ready_states:
                return self._ready(model, reserve)
            do_load = item.state not in (LOADING, SLEEPING)
            check_memory = do_load or item.state == SLEEPING
            self.loading.add(model)
        try:
            # The budget may evict idle residents and wait for the driver to settle;
            # it must run outside the condition lock that other leases queue on, but
            # after `self.loading` reserved this load so no other _prepare slips in.
            if check_memory and self.admit is not None:
                self.admit(model)
            with self.condition:
                if do_load:
                    self.backend.load(model)
                while self._clock() < deadline:
                    snapshot = self.backend._parse(self.backend._call("GET", "/models"))
                    item = next((item for item in snapshot if item.name == model), None)
                    if item is None or item.state == FAILED:
                        raise GatewayError(f"model '{model}' failed to load")
                    if item.state in (LOADED, SLEEPING):
                        self.last_used[model] = self._clock()
                        return self._ready(model, reserve)
                    self.condition.wait(timeout=0.05)
                raise GatewayError(f"model '{model}' did not load within 1800 seconds")
        finally:
            with self.condition:
                self.loading.discard(model)
                self.condition.notify_all()

    @contextmanager
    def lease(self, model: str | None) -> Iterator[str]:
        """Reserve a loaded model across forwarding without locking inference.

        Args:
            model: Explicit served name, or a unique default.

        Yields:
            The resolved served name while the request owns an active admission
            reservation.

        Raises:
            GatewayError: If the requested model cannot be admitted.
        """
        # `_prepare` reserves the lease itself, atomically with the loaded check;
        # calling it outside `self.condition` lets budget admission run unlocked.
        name = self._prepare(model, reserve=True)
        try:
            yield name
        finally:
            with self.condition:
                self.active[name] -= 1
                if not self.active[name]:
                    del self.active[name]
                self.last_used[name] = self._clock()
                self.condition.notify_all()


class SupervisorServer(ThreadingHTTPServer):
    """Threaded public gateway server with one shared admission controller."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], controller: AdmissionController,
                 api_key: str, control_token: str, backend_url: str,
                 metrics: MetricsLog | None = None,
                 routes: routing.RouteCache | None = None) -> None:
        """Bind the gateway's public address.

        Args:
            address: Public host and port.
            controller: Shared model admission state.
            api_key: API key captured at gateway launch.
            control_token: Private local management credential.
            backend_url: Private router URL.
            metrics: Request-metrics sink; the default writes ``requests.jsonl`` in the
                state directory.
            routes: Non-router route table; the default rebuilds one from config and
                engine detection.
        """
        self.controller = controller
        self.api_key, self.control_token = api_key, control_token
        self.backend_url = backend_url
        self.metrics = metrics if metrics is not None else MetricsLog()
        self.routes = routes if routes is not None else \
            routing.RouteCache(config.CONFIG_FILE, controller.backend.cfg)
        controller.routes = self.routes         # engine load/unload control actions
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, SupervisorHandler)


class SupervisorHandler(BaseHTTPRequestHandler):
    """Authenticate, admit and stream one public gateway request."""

    server: SupervisorServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        """Avoid recording request bodies, query credentials or API keys.

        Args:
            format: Standard HTTP log template.
            *args: Formatting values.
        """

    def _json(self, status: int, body: dict[str, Any]) -> None:
        """Send a framed JSON response.

        Args:
            status: HTTP status code.
            body: Serializable response object.
        """
        payload = json.dumps(body).encode()
        self.response_started = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.close_connection = True

    def _body(self) -> bytes:
        """Read a length-framed or chunked body without imposing a prompt-size cap.

        Returns:
            Request body with chunk framing removed.

        Raises:
            ValueError: On malformed framing.
        """
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            pieces: list[bytes] = []
            while True:
                size = int(self.rfile.readline().split(b";", 1)[0], 16)
                if size < 0:
                    raise ValueError("negative chunk size")
                if not size:
                    while self.rfile.readline().strip():
                        pass
                    return b"".join(pieces)
                part = self.rfile.read(size)
                if len(part) != size or self.rfile.read(2) != b"\r\n":
                    raise ValueError("incomplete HTTP chunk")
                pieces.append(part)
        size = int(self.headers.get("Content-Length", "0"))
        if size < 0:
            raise ValueError("negative content length")
        result = self.rfile.read(size)
        if len(result) != size:
            raise ValueError("incomplete HTTP body")
        return result

    def _authorized(self) -> bool:
        """Check launch-time API credentials before any model operation.

        Returns:
            Whether the request may access the gateway.
        """
        expected = f"Bearer {self.server.api_key}"
        return not self.server.api_key or hmac.compare_digest(
            self.headers.get("Authorization", ""), expected)

    def _handle(self) -> None:
        """Route management requests or admit and forward public inference.

        Every forwarded request — inference or not — leaves one metrics record;
        ``/__llamactl/`` control calls are internal and are never recorded.

        Returns:
            None.
        """
        self.response_started = False
        if not self._authorized() and not (self.command in ("GET", "HEAD")
                                           and urlsplit(self.path).path in PUBLIC_PATHS):
            return self._json(401, {"error": "invalid API key"})
        rec: RequestRecord | None = None
        started = time.monotonic()
        try:
            body = self._body()
            parsed = urlsplit(self.path)
            content_type = self.headers.get("Content-Type", "")
            data = self._request_data(content_type, body, parsed)
            if parsed.path.startswith("/__llamactl/"):
                token = self.headers.get("X-Llamactl-Control", "")
                if not token or not hmac.compare_digest(token, self.server.control_token):
                    return self._json(403, {"error": "private gateway control"})
                if self.command != "POST" or parsed.path != "/__llamactl/control":
                    return self._json(404, {"error": "unknown control endpoint"})
                result = self.server.controller.control(str(data.get("action", "")),
                           str(data.get("model", "")), data.get("presets"))
                return self._json(200, result)
            # The settings refresh on the next admission, so metrics toggles apply live.
            gw = self.server.controller.backend.cfg.gateway
            if gw.metrics and not excluded(parsed.path, gw.metrics_exclude):
                rec = new_record(self.command, parsed.path, self.headers, data,
                                 self.client_address[0])
                rec.engine = "llamacpp"
                if not gw.metrics_users:
                    rec.user = rec.user_id = rec.chat_id = rec.client = ""
            if parsed.path == "/models" and "reload" in parse_qs(parsed.query):
                if rec is not None:
                    rec.status = 200
                return self._json(200, self.server.controller.control("reload"))
            if parsed.path in ("/models/load", "/models/unload") and self.command == "POST":
                action = "load" if parsed.path.endswith("/load") else "unload"
                if rec is not None:
                    rec.status = 200
                return self._json(200, self.server.controller.control(action, str(data.get("model", ""))))
            if self.command == "GET" and parsed.path == "/v1/models":
                return self._forward_models(rec)
            if self.command == "POST":
                model = routing.request_model(content_type, body)
                table = route = None
                if model and "/" in model:      # llama.cpp names never touch the route table
                    table = self.server.routes.current(self.server.controller.backend.cfg)
                    route = table.resolve(model)
                if route is None or table is None:
                    with self.server.controller.lease(model) as served:
                        if rec is not None:
                            rec.model = served
                        self._forward(body, rec)
                else:
                    self._route_forward(route, table, parsed.path, body, rec, content_type)
            else:
                self._forward(body, rec)
        except routing.RouteNotFound as exc:
            if not self.response_started:
                if rec is not None:
                    rec.status = 404
                self._json(404, {"error": str(exc)})
        except routing.RouteForbidden as exc:
            if not self.response_started:
                if rec is not None:
                    rec.status = 403
                self._json(403, {"error": str(exc)})
        except (ValueError, TypeError) as exc:
            if not self.response_started:
                if rec is not None:
                    rec.status = 400
                self._json(400, {"error": str(exc)})
        except GatewayError as exc:
            if not self.response_started:
                if rec is not None:
                    rec.status = 503
                self._json(503, {"error": str(exc)})
        except (httpx.HTTPError, OSError) as exc:
            if rec is not None and not rec.status:
                rec.status = 502
            if not self.response_started and not self.wfile.closed:
                try:
                    self._json(502, {"error": f"gateway forwarding failed: {type(exc).__name__}"})
                except OSError:
                    pass
            self.close_connection = True
        finally:
            if rec is not None:
                rec.ms = int((time.monotonic() - started) * 1000)
                self.server.metrics.append(rec)

    def _request_data(self, content_type: str, body: bytes,
                      parsed: SplitResult) -> dict[str, Any]:
        """The request body parsed as a JSON object, for the endpoints that still need it.

        Management endpoints (``/__llamactl/``, ``/models`` reload/load/unload) and
        bodies labelled JSON parse strictly — an unparseable body stays a 400 as before.
        Unlabelled inference bodies parse leniently; other content types yield {} and
        their model name comes from `routing.request_model` instead.

        Args:
            content_type: The request's Content-Type header.
            body: Raw request bytes.
            parsed: The split request URL.

        Returns:
            The body as a dict ({} for absent, non-dict or non-JSON bodies).
        """
        if not body:
            return {}
        management = parsed.path.startswith("/__llamactl/") or \
            parsed.path in ("/models/load", "/models/unload") or \
            (parsed.path == "/models" and "reload" in parse_qs(parsed.query))
        ct = content_type.lower()
        if management or "application/json" in ct:
            raw = json.loads(body)
            return raw if isinstance(raw, dict) else {}
        if not ct.split(";", 1)[0].strip():
            try:
                raw = json.loads(body)
            except ValueError:
                return {}
            return raw if isinstance(raw, dict) else {}
        return {}

    def _route_forward(self, route: routing.Route, table: routing.RouteTable,
                       path: str, body: bytes, rec: RequestRecord | None,
                       content_type: str = "") -> None:
        """Forward a ``<engine>/<alias>`` request to its engine's upstream.

        Args:
            route: The resolved route.
            table: The route table it came from (for the engine's usage sniffer).
            path: Request path without the query.
            body: Decoded HTTP request body.
            rec: The request's metrics record.
            content_type: The request's Content-Type (model-rewrite decisions).

        Raises:
            ValueError: When the path is beyond the model's capabilities (400).
            GatewayError: When the upstream cannot start or load (503, its message).
            httpx.HTTPError, OSError: Forwarding failures (the existing 502 path).
        """
        table.check_capability(route, path)
        ref = route.model.engine_model.ref
        if ref != route.served:
            body = routing.rewrite_model(content_type, body, ref)
        upstreams = self.server.routes.upstreams
        try:
            upstream = upstreams.acquire(route)
        except (GatewayError, OSError) as exc:
            raise GatewayError(str(exc)) from exc
        if rec is not None:
            rec.model = route.served
            rec.engine = route.engine
        try:
            engine = table.engines[route.engine]
            self._forward(body, rec, base_url=upstream.url.rstrip("/"),
                          auth=routing.auth_header(route, upstream),
                          sniffer=engine.usage)
        finally:
            upstreams.release(route)

    def _forward_models(self, rec: RequestRecord | None) -> None:
        """GET /v1/models: the router's list merged with non-router served names.

        The router answers first — its ``/models`` stays unchanged; a 200 JSON object
        with a ``data`` list gains a ``llamactl`` block on router entries and one
        appended entry per non-router hub model (none while a stack is active). Any
        other response passes through untouched.
        """
        headers = {key: value for key, value in self.headers.items()
                   if key.lower() not in HOP_HEADERS and key.lower() != "content-length"}
        started = time.monotonic()
        with httpx.Client(timeout=gateway.HTTP_TIMEOUT) as client:
            response = client.request("GET", self.server.backend_url + self.path,
                                      headers=headers)
        data: Any = None
        if response.status_code == 200:
            try:
                data = response.json()
            except ValueError:
                data = None
        if isinstance(data, dict) and isinstance(data.get("data"), list):
            payload = json.dumps(self._merged_models(data)).encode()
        else:
            payload = response.content
        self.send_response(response.status_code)
        self.response_started = True
        if rec is not None:
            rec.status = response.status_code
            rec.ttfb_ms = int((time.monotonic() - started) * 1000)
        for key, value in response.headers.items():
            if key.lower() not in HOP_HEADERS and key.lower() != "content-length":
                self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.close_connection = True

    def _merged_models(self, data: dict[str, Any]) -> dict[str, Any]:
        """The router's /v1/models object plus the non-router hub entries."""
        table = self.server.routes.current(self.server.controller.backend.cfg)
        by_served = {m.served: m for m in table.models}
        for entry in data["data"]:
            if isinstance(entry, dict):
                model = by_served.get(entry.get("id"))
                if model is not None and "/" not in model.served:
                    entry["llamactl"] = _llamactl_block(model)
        if not table.cfg.active_stack:
            known = {e.get("id") for e in data["data"] if isinstance(e, dict)}
            for served in table.non_router():
                if served not in known:
                    model = by_served[served]
                    data["data"].append({"id": served, "object": "model",
                                         "owned_by": model.engine, "created": 0,
                                         "llamactl": _llamactl_block(model)})
        return data

    def _forward(self, body: bytes, rec: RequestRecord | None, *,
                 base_url: str | None = None, auth: str | None = None,
                 sniffer: Callable[[str], UsageSniffer] = UsageSniffer) -> None:
        """Stream the upstream response without holding the model admission lock.

        Args:
            body: Decoded HTTP request body.
            rec: The request's metrics record (None when metrics or this route are off);
                gets the status, time-to-first-byte and whatever usage the response
                reports.
            base_url: Upstream base URL; the private router when None.
            auth: None forwards the client's headers untouched (the router path);
                otherwise the client's Authorization and x-api-key are dropped and
                this value becomes the Authorization header ("" sends none) — the
                gateway's own key never reaches a third-party engine.
            sniffer: Usage-sniffer factory for the response content type.

        Raises:
            httpx.HTTPError: If the upstream request fails.
            OSError: If the client disconnects.
        """
        headers = {key: value for key, value in self.headers.items()
                   if key.lower() not in HOP_HEADERS and key.lower() != "content-length"}
        if auth is not None:
            headers = {key: value for key, value in headers.items()
                       if key.lower() not in ("authorization", "x-api-key")}
            if auth:
                headers["Authorization"] = auth
        sniff: UsageSniffer | None = None
        started = time.monotonic()
        with httpx.Client(timeout=httpx.Timeout(None, connect=10)) as client:
            with client.stream(self.command, (base_url or self.server.backend_url)
                               + self.path, headers=headers, content=body) as response:
                self.send_response(response.status_code)
                self.response_started = True
                if rec is not None:
                    rec.status = response.status_code
                    sniff = sniffer(response.headers.get("content-type", ""))
                for key, value in response.headers.items():
                    if key.lower() not in HOP_HEADERS:
                        self.send_header(key, value)
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in response.iter_raw():
                    if sniff is not None and rec is not None:
                        if not rec.ttfb_ms:
                            rec.ttfb_ms = int((time.monotonic() - started) * 1000)
                        sniff.feed(chunk)
                    self.wfile.write(chunk)
                    self.wfile.flush()
        if sniff is not None and rec is not None:
            for key, value in sniff.finish().items():
                setattr(rec, key, value)
        self.close_connection = True

    do_GET = _handle
    do_POST = _handle
    do_PUT = _handle
    do_DELETE = _handle
    do_OPTIONS = _handle
    do_HEAD = _handle


def _replaced(controller: AdmissionController) -> list[str]:
    """The router model a `models_max` load will drop itself: the LRU loaded one."""
    cfg_now = controller.backend.cfg
    if not cfg_now.gateway.models_max:
        return []
    try:
        loaded = [m for m in controller.backend.models()
                  if m.state in (LOADED, SLEEPING)]
    except GatewayError:
        return []
    if len(loaded) < cfg_now.gateway.models_max:
        return []
    lru = min(loaded, key=lambda m: controller.last_used.get(m.name, 0.0))
    return [lru.name]


def _hub_model(server: "SupervisorServer", cfg_now: Config,
               served: str) -> "hub_mod.HubModel | None":
    """The hub entry for a served name (the alias part of ``alias@preset``), or None."""
    try:
        table = server.routes.current(cfg_now)
    except Exception:
        return None
    alias = served.partition(PRESET_SEP)[0]
    return next((m for m in table.models if m.served in (served, alias)), None)


def _residents(server: "SupervisorServer", store: budget_mod.ResidencyStore,
               plan_footprint: Callable[[str, str], tuple[int, int]]) -> list[Residency]:
    """Everything holding GPU memory: router models plus every engine's residents.

    Router models come from the router's own list (loaded or sleeping, owned by
    llamactl); other engines report `resident` themselves, with `owned` set when an
    `Upstreams` slot loaded or started the name. `idle_s` is seconds since the last
    finished lease (0 for in-flight residents, large for never-used ones).
    """
    controller = server.controller
    cfg_now = controller.backend.cfg
    now = time.monotonic()
    ups = server.routes.upstreams
    out: list[Residency] = []
    try:
        models = controller.backend.models()
    except GatewayError:
        models = []
    for m in models:
        if m.state not in (LOADED, SLEEPING):
            continue
        fp = budget_mod.need(cfg_now, m.name, _hub_model(server, cfg_now, m.name),
                             store, plan_footprint)
        if cfg_now.android_optimizations and hardware.is_android() and m.state == SLEEPING:
            fp = budget_mod.Footprint(0, 0, "estimated")
        busy = controller.active.get(m.name, 0) > 0
        idle = 0.0 if busy else now - controller.last_used.get(m.name, 0.0)
        out.append(Residency("llamacpp", m.name, fp.vram, fp.ram, fp.source, idle, True))
    for name, eng in ups.engines.items():
        if name == llamacpp_engine.NAME:
            continue                    # router residents come from the router's own list
        try:
            theirs = eng.resident(cfg_now)
        except Exception:
            continue                    # an unanswering engine hides its residents
        for r in theirs:
            slot = ups.slot(r.served)
            idle = r.idle_s if slot is None else (0.0 if slot[0] else now - slot[1])
            out.append(Residency(r.engine, r.served, r.vram, r.ram, r.source, idle,
                                 r.owned or slot is not None))
    return out


def _unload(server: "SupervisorServer", resident: Residency) -> bool:
    """Drop one resident for the budget: router unload, upstream stop, engine unload.

    Admission runs outside the admission lock, so a lease may have started since the
    candidate list was read; residents that went busy are re-checked here and skipped.

    Args:
        server: The supervisor whose controller and upstreams own the resident.
        resident: The resident `Budget.admit` picked for eviction.

    Returns:
        True when the resident was actually dropped, False when it went busy.
    """
    controller = server.controller
    if resident.engine == llamacpp_engine.NAME:
        with controller.condition:
            if controller.active.get(resident.served, 0):
                return False            # a lease started while candidates were picked
        controller.backend.unload(resident.served)
        return True
    ups = server.routes.upstreams
    outcome = ups.stop(resident.served)
    if outcome == "busy":
        return False                    # an upstream request is in flight
    if outcome != "stopped":            # "attached" or None: engine.unload frees it
        engine = ups.engines.get(resident.engine)
        if engine is not None:
            engine.unload(controller.backend.cfg, resident.served)
    return True


def _wire_budget(server: "SupervisorServer") -> None:
    """Attach the shared memory budget to the controller and the upstreams.

    Wired only from `run`: a controller or `Upstreams` built without it admits
    nothing, exactly as before. `residents`/`unload` become the `residency` control
    action's source too.
    """
    controller = server.controller
    store = budget_mod.ResidencyStore()
    probe = budget_mod.vram_probe(controller.backend.cfg.bin_dir)
    host = hardware.detect(controller.backend.cfg.bin_dir)
    info_cache = ModelInfoCache(writable=False)
    calibration = Calibration.load()
    ups = server.routes.upstreams

    def plan_footprint(path: str, preset_name: str) -> tuple[int, int]:
        """Planned (vram, ram) split of a llama.cpp launch under its preset's profile."""
        info = info_cache.get(Path(path))
        if info is None:
            info = read_model_info(Path(path))
            info_cache.put(info)
        cfg_now = controller.backend.cfg
        preset = cfg_now.preset(path, preset_name or None)
        prof = preset.profile if preset is not None else cfg_now.default_profile
        return budget_mod.split_footprint(info, prof, host, calibration,
                                          cfg_now.headroom_pct)

    def residents() -> list[Residency]:
        return _residents(server, store, plan_footprint)

    def residency_report() -> list[Residency]:
        """`residents` behind the control action, route table refreshed first.

        `upstreams.engines` fills lazily on the first prefixed request; a `ps`
        query is the other place engines are probed, so it forces a build.
        Admission keeps the cheaper `residents`, which uses what is cached.
        """
        server.routes.current(controller.backend.cfg)
        return residents()

    def admit_load(model: str) -> None:
        """Budget check before a real `backend.load`: evict idle residents."""
        cfg_now = controller.backend.cfg
        footprint = budget_mod.need(cfg_now, model,
                                    _hub_model(server, cfg_now, model),
                                    store, plan_footprint)
        # On Android, spilling weights still consumes the same physical RAM.
        shared.admit(cfg_now, model, footprint, replaced=_replaced(controller),
                     strict=cfg_now.android_optimizations and host.android)

    shared = budget_mod.Budget(probe, residents, lambda r: _unload(server, r),
                               shared_ram=hardware.read_memory if host.android else None)
    controller.admit = admit_load
    controller.admit_sleeping = host.android and controller.backend.cfg.android_optimizations
    controller.residency = residency_report
    ups.budget, ups.store, ups.plan_footprint = shared, store, plan_footprint


def run(launch_file: Path) -> int:
    """Run the detached public supervisor and its private llama.cpp router.

    Args:
        launch_file: Private startup snapshot created by Gateway.start.

    Returns:
        The router exit status, or zero after requested shutdown.
    """
    launch = json.loads(launch_file.read_text())
    cfg = Config.from_dict(launch["config"])
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    argv = list(launch["argv"])
    argv[argv.index("--host") + 1] = "127.0.0.1"
    argv[argv.index("--port") + 1] = str(port)
    backend_url = f"http://127.0.0.1:{port}"
    backend = BackendGateway(cfg, backend_url, cfg.gateway.api_key)
    initial = gateway.PRESETS_FILE.read_text()
    controller = AdmissionController(backend, config.CONFIG_FILE, initial)
    server = SupervisorServer((launch["host"], int(launch["port"])), controller,
                              cfg.gateway.api_key, launch["control_token"], backend_url,
                              MetricsLog())
    _wire_budget(server)
    try:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL)
    except OSError:
        server.server_close()
        raise
    state = gateway.GatewayState(os.getpid(), f"http://{gateway.network.probe_host(launch['host'])}:"
                                f"{launch['port']}", str(gateway.LOG_DIR / gateway.LOG_NAME),
                                time.time(), launch["host"], gateway._preset_sections(initial),
                                backend_url, cfg.gateway.api_key, launch["control_token"],
                                launch.get("log_offset", 0))
    try:
        with gateway._runtime_lock():
            state.save()
    except OSError:
        process.terminate()
        server.server_close()
        raise

    def shutdown(signum: int, frame: Any) -> None:
        """Stop accepting requests after a process-group shutdown signal.

        Args:
            signum: Received signal.
            frame: Interrupted frame.
        """
        threading.Thread(target=server.shutdown, daemon=True).start()

    def watch() -> None:
        """Stop the public gateway if the private router exits."""
        process.wait()
        server.shutdown()

    reaped = threading.Event()

    def reap() -> None:
        """Stop managed upstreams idle past ``gateway.sleep_idle``, until shutdown."""
        while not reaped.wait(5):
            server.routes.upstreams.reap(time.monotonic())

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    threading.Thread(target=watch, daemon=True).start()
    threading.Thread(target=reap, daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.1)
    finally:
        reaped.set()
        server.routes.upstreams.stop_all()
        server.server_close()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return process.returncode or 0


if __name__ == "__main__":
    raise SystemExit(run(Path(sys.argv[1])))
