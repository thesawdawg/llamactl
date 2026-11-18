"""Phase 34 supervisor routing: model names, routes, upstreams and merged models."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from llamactl import credentials, routing
from llamactl.config import Config
from llamactl.engines import EngineInfo, EngineStatus
from llamactl.engines.base import EngineModel, Residency, Upstream
from llamactl.gateway_supervisor import AdmissionController, BackendGateway, SupervisorServer
from llamactl.hub import HubModel
from llamactl.metrics import MetricsLog, RequestRecord, UsageSniffer, aggregate, read
from test_gateway import env, started, two_models  # noqa: F401  (fixtures)
from test_gateway_supervisor import ImmediateRouter, running_server


def _hub_model(served: str, engine: str = "fake", kind: str = "transcribe",
               caps: frozenset[str] = frozenset({"transcribe"})) -> HubModel:
    """A `HubModel` for a store-style non-router engine (or a llamacpp entry)."""
    em = EngineModel(engine, f"ref-{served}", kind, 0, (), caps)
    alias = served.split("/")[-1]
    return HubModel(key=f"{engine}:ref-{alias}", alias=alias,
                    served=served if "/" in served else alias, kind=kind, size=0,
                    format="", paths=(), engines=(engine,), engine=engine, caps=caps,
                    fit="unknown", fit_source="", fit_reason="", present=True,
                    engine_model=em)


class _Engine:
    """An `Engine` double: scripted upstream/residency, records `load` calls."""

    def __init__(self, name: str = "fake", tier: str = "attached",
                 upstream: Upstream | None = None,
                 resident: list[Residency] | None = None) -> None:
        self.name, self.tier = name, tier
        self._upstream = upstream or Upstream("http://127.0.0.1:1", "",
                                              lambda: None, lambda: None)
        self._resident = list(resident or [])
        self.loaded: list[str] = []
        self.upstream_calls = 0

    def models(self, cfg: Config) -> list[EngineModel]:
        """No models; the hub is injected separately."""
        return []

    def upstream(self, cfg: Config, model: EngineModel, preset: Any) -> Upstream:
        """The scripted upstream."""
        self.upstream_calls += 1
        return self._upstream

    def resident(self, cfg: Config) -> list[Residency]:
        """The scripted residency list."""
        return list(self._resident)

    def load(self, cfg: Config, served: str) -> None:
        """Record the load."""
        self.loaded.append(served)

    def unload(self, cfg: Config, served: str) -> None:
        """A no-op."""

    def usage(self, content_type: str) -> UsageSniffer:
        """The default sniffer."""
        return UsageSniffer(content_type)


def _route(model: HubModel) -> routing.Route:
    """The `Route` `RouteTable.resolve` would return for `model`."""
    return routing.Route(model.engine, model.served, model)


def _multipart(parts: list[tuple[str, bytes, str]]) -> tuple[str, bytes]:
    """(content-type, body) for parts of (name, value, filename-or-"")."""
    boundary = "BOUNDARY-xyz"
    out = []
    for name, value, filename in parts:
        head = f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
        if filename:
            head += f'; filename="{filename}"\r\nContent-Type: application/octet-stream'
        out.append(head.encode() + b"\r\n\r\n" + value + b"\r\n")
    out.append(f"--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", b"".join(out)


# ----------------------------------------------------------------------- request_model

def test_request_model_json_multipart_and_other() -> None:
    """JSON reads ``model``; multipart reads the field; anything else yields None."""
    body = json.dumps({"model": "fake/whis", "x": 1}).encode()
    assert routing.request_model("application/json", body) == "fake/whis"
    assert routing.request_model("application/json; charset=utf-8", body) == "fake/whis"
    assert routing.request_model("", body) == "fake/whis"      # unlabelled JSON
    assert routing.request_model("application/json", b"{not json") is None
    assert routing.request_model("", b"[1,2]") is None         # not a JSON object
    ct, mp = _multipart([("model", b"fake/whis", ""),
                         ("file", b"\x00\x01AUDIO\xff", "a.wav")])
    assert routing.request_model(ct, mp) == "fake/whis"
    assert routing.request_model(ct, b"garbage") is None
    assert routing.request_model("text/plain", body) is None


def test_rewrite_model_json_and_passthrough() -> None:
    """JSON objects get ``model`` replaced; any other body comes back unchanged."""
    body = json.dumps({"model": "fake/whis", "messages": [1], "n": 2}).encode()
    out = json.loads(routing.rewrite_model("application/json", body, "ref-x"))
    assert out == {"model": "ref-x", "messages": [1], "n": 2}
    ct, mp = _multipart([("model", b"fake/whis", ""),
                         ("file", b"\x00\x01AUDIO\xff--x", "a.wav")])
    out = routing.rewrite_model(ct, mp, "ref-x")
    assert routing.request_model(ct, out) == "ref-x"
    assert b"\x00\x01AUDIO\xff--x" in out                # binary content untouched
    assert out.endswith(b"--BOUNDARY-xyz--\r\n")
    assert routing.rewrite_model("application/json", b"{not json", "ref-x") == b"{not json"
    assert routing.rewrite_model("application/json", b"[1]", "ref-x") == b"[1]"


# ------------------------------------------------------------------------- RouteTable

def test_route_table_passthrough_unknown_capability_and_stack() -> None:
    """Bare names stay on the router; prefixed names resolve or fail clearly."""
    cfg = Config()
    model = _hub_model("fake/whis")
    table = routing.RouteTable(cfg, [model], {"fake": _Engine()})
    assert table.resolve(None) is None
    assert table.resolve("qwen3-8b") is None                 # no '/' -> router
    route = table.resolve("fake/whis")
    assert route is not None and route.engine == "fake" and route.model is model
    with pytest.raises(routing.RouteNotFound, match="other/x.*fake/whis"):
        table.resolve("other/x")
    table.check_capability(route, "/v1/audio/transcriptions")
    with pytest.raises(ValueError, match="transcriptions"):
        table.check_capability(route, "/v1/chat/completions")
    with pytest.raises(ValueError, match="cannot serve"):
        table.check_capability(route, "/v1/unmapped")
    cfg.active_stack = "focus"
    with pytest.raises(routing.RouteForbidden, match="focus"):
        table.resolve("fake/whis")
    assert table.resolve("qwen3-8b") is None                 # router path unaffected


# -------------------------------------------------------------------------- Upstreams

def test_upstreams_managed_start_reap_and_stop_all() -> None:
    """A managed upstream starts once, reaps after sleep_idle and stops on shutdown."""
    cfg = Config()
    cfg.gateway.sleep_idle = 60
    now = [100.0]
    events: list[str] = []
    up = Upstream("http://up", "", lambda: events.append("start"),
                  lambda: events.append("stop"))
    engine = _Engine(tier="managed", upstream=up)
    ups = routing.Upstreams(cfg, {"fake": engine}, clock=lambda: now[0])
    route = _route(_hub_model("fake/m"))
    assert ups.acquire(route) is up and events == ["start"]
    ups.release(route)
    assert engine.upstream_calls == 1
    now[0] += 30
    assert ups.reap(now[0]) == []                            # not yet idle enough
    now[0] += 31
    assert ups.reap(now[0]) == ["fake/m"] and events == ["start", "stop"]
    ups.acquire(route)                                       # re-opened on next use
    assert events == ["start", "stop", "start"] and engine.upstream_calls == 2
    ups.stop_all()
    assert events == ["start", "stop", "start", "stop"]


def test_upstreams_attached_loads_only_when_not_resident() -> None:
    """An attached engine loads a served name once, and not when already resident."""
    cfg = Config()
    model = _hub_model("fake/m")
    route = _route(model)
    resident = _Engine(resident=[Residency("fake", "fake/m", 0, 0, "reported", 0, False)])
    ups = routing.Upstreams(cfg, {"fake": resident})
    ups.acquire(route)
    assert resident.loaded == []
    absent = _Engine()
    ups = routing.Upstreams(cfg, {"fake": absent})
    ups.acquire(route)
    ups.release(route)
    ups.acquire(route)
    assert absent.loaded == ["fake/m"]                       # loaded on first use only


def test_upstreams_max_concurrent_serialises() -> None:
    """`max_concurrent=1` upstreams serve one request at a time."""
    cfg = Config()
    up = Upstream("http://up", "", lambda: None, lambda: None, max_concurrent=1)
    ups = routing.Upstreams(cfg, {"fake": _Engine(tier="managed", upstream=up)})
    route = _route(_hub_model("fake/m"))
    events: list[tuple[str, str]] = []

    def worker(tag: str) -> None:
        """Hold the upstream briefly, recording the lease order."""
        ups.acquire(route)
        events.append(("acquire", tag))
        time.sleep(0.05)
        events.append(("release", tag))
        ups.release(route)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(worker, "a")
        time.sleep(0.01)                                     # 'a' wins the slot
        second = executor.submit(worker, "b")
        first.result(timeout=5)
        second.result(timeout=5)
    assert events == [("acquire", "a"), ("release", "a"),
                      ("acquire", "b"), ("release", "b")]


def test_acquire_lets_budget_probe_slots() -> None:
    """`budget.admit` runs under the upstreams lock; a `slot` probe must re-enter it."""
    ups = routing.Upstreams(Config(), {"fake": _Engine()})
    seen: list[tuple[int, float] | None] = []

    class ProbingBudget:
        """A budget whose admission consults `Upstreams.slot` (as `_residents` does)."""

        def admit(self, cfg: Config, served: str, footprint: Any, **kw: Any) -> list:
            seen.append(ups.slot(served))
            return []

    ups.budget = ProbingBudget()                # type: ignore[assignment]
    done: list[Any] = []
    t = threading.Thread(target=lambda: done.append(
        ups.acquire(_route(_hub_model("fake/whis")))), daemon=True)
    t.start()
    t.join(10)
    assert done, "acquire deadlocked when the budget probed upstream slots"
    assert seen == [None]                       # the slot is not registered until open


def test_route_cache_keeps_previous_table_on_failure(tmp_path: Path) -> None:
    """A detect/build failure is reported and the old table stays in place."""
    cfg = Config()
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(cfg.to_dict()))
    model = _hub_model("fake/m")
    fake = _Engine()
    lines: list[str] = []
    detect = lambda c: [EngineStatus("fake", "Fake", True, True,
                                     EngineInfo("fake", "", "", "attached", frozenset()),
                                     False, (), fake)]
    good = routing.RouteCache(cfg_file, cfg, detect=detect,
                              build=lambda *a, **k: [model], interval=0,
                              report=lines.append)
    table = good.current(cfg)
    assert table.resolve("fake/m") is not None
    good._detect = lambda c: (_ for _ in ()).throw(RuntimeError("probe broke"))
    assert good.current(cfg).resolve("fake/m") is not None   # previous table kept
    assert any("probe broke" in line for line in lines)


# ------------------------------------------------------------- supervisor integration


class _Echo(BaseHTTPRequestHandler):
    """A fake engine HTTP endpoint recording the last request's headers and body."""

    last_headers: dict[str, str] = {}
    last_body: bytes = b""

    def log_message(self, format: str, *args: Any) -> None:
        """Keep fake requests out of test output."""

    def _send(self, body: bytes) -> None:
        """Write one framed JSON response."""
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Answer ``/v1/models`` like the private router would."""
        self._send(json.dumps({"object": "list", "data": [
            {"id": "qwen3-8b", "object": "model"}]}).encode())

    def do_POST(self) -> None:
        """Echo a fixed transcription and record what arrived."""
        type(self).last_headers = dict(self.headers)
        type(self).last_body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self._send(json.dumps({"text": "hello"}).encode())


@pytest.fixture
def routed(env: SimpleNamespace) -> SimpleNamespace:
    """A supervisor with a fake attached engine serving ``fake/whis``.

    Args:
        env: The isolated gateway fixture.

    Returns:
        Controller, config and a `RouteCache` over injected detect/build.
    """
    started(env)
    env.cfg.save()
    router = ImmediateRouter(env.cfg_dir / "gateway.ini")
    backend = BackendGateway(env.cfg, "http://private", "", http=router)
    controller = AdmissionController(backend, env.cfg_dir / "config.json",
                                     (env.cfg_dir / "gateway.ini").read_text())
    fake = _Engine()
    detect = lambda c: [EngineStatus("fake", "Fake", True, True,
                                     EngineInfo("fake", "1.0", "", "attached",
                                                frozenset({"transcribe"})),
                                     True, (), fake)]
    build = lambda *a, **k: [_hub_model("qwen3-8b", engine="llamacpp", kind="text",
                                        caps=frozenset({"chat"})),
                             _hub_model("fake/whis")]
    routes = routing.RouteCache(env.cfg_dir / "config.json", env.cfg,
                                detect=detect, build=build, interval=0)
    return SimpleNamespace(env=env, controller=controller, routes=routes, engine=fake)


def test_supervisor_forwards_prefixed_model_with_engine_key(
        routed: SimpleNamespace, tmp_path: Path) -> None:
    """A ``<engine>/<alias>`` request reaches the engine: auth swapped, bytes intact."""
    engine_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Echo)
    log = MetricsLog(tmp_path / "requests.jsonl")
    credentials.set_key("fake", "engine-key")
    with running_server(engine_srv) as engine_url:
        routed.engine._upstream = Upstream(engine_url, "", lambda: None, lambda: None)
        public = SupervisorServer(("127.0.0.1", 0), routed.controller,
                                  "api-secret", "control-secret", "http://unused",
                                  log, routed.routes)
        with running_server(public) as url:
            ct, body = _multipart([("model", b"fake/whis", ""),
                                   ("file", b"\x00\x01AUDIO\xff", "a.wav")])
            with httpx.Client(base_url=url) as client:
                response = client.post("/v1/audio/transcriptions", content=body,
                                       headers={"Content-Type": ct,
                                                "Authorization": "Bearer api-secret",
                                                "x-api-key": "api-secret"})
                assert response.status_code == 200
                assert response.json() == {"text": "hello"}
    headers = {k.lower(): v for k, v in _Echo.last_headers.items()}
    assert routing.request_model(ct, _Echo.last_body) == "ref-fake/whis"
    assert b"\x00\x01AUDIO\xff" in _Echo.last_body            # binary bytes intact
    assert headers.get("authorization") == "Bearer engine-key"
    assert "x-api-key" not in headers and "api-secret" not in str(headers)
    assert routed.engine.loaded == ["fake/whis"]
    records = list(read(log.path))
    assert len(records) == 1
    assert (records[0].model, records[0].engine, records[0].status) == \
        ("fake/whis", "fake", 200)


def test_supervisor_rewrites_model_to_engine_ref(
        routed: SimpleNamespace, tmp_path: Path) -> None:
    """A ``<engine>/<alias>`` JSON request reaches the engine with ``model`` = its ref."""
    engine_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Echo)
    with running_server(engine_srv) as engine_url:
        routed.engine._upstream = Upstream(engine_url, "", lambda: None, lambda: None)
        public = SupervisorServer(("127.0.0.1", 0), routed.controller,
                                  "api-secret", "control-secret", "http://unused",
                                  MetricsLog(tmp_path / "requests.jsonl"), routed.routes)
        with running_server(public) as url:
            with httpx.Client(base_url=url) as client:
                response = client.post("/v1/audio/transcriptions",
                                       json={"model": "fake/whis", "keep": 1},
                                       headers={"Authorization": "Bearer api-secret"})
                assert response.status_code == 200
    assert json.loads(_Echo.last_body) == {"model": "ref-fake/whis", "keep": 1}


def test_supervisor_merges_v1_models(routed: SimpleNamespace) -> None:
    """GET /v1/models gains ``llamactl`` blocks and the non-router entries."""
    native = ThreadingHTTPServer(("127.0.0.1", 0), _Echo)
    with running_server(native) as backend_url:
        public = SupervisorServer(("127.0.0.1", 0), routed.controller,
                                  "", "control-secret", backend_url,
                                  MetricsLog(), routed.routes)
        with running_server(public) as url:
            with httpx.Client(base_url=url) as client:
                data = client.get("/v1/models").json()["data"]
    by_id = {e["id"]: e for e in data}
    assert by_id["qwen3-8b"]["llamactl"]["engine"] == "llamacpp"
    assert by_id["fake/whis"]["owned_by"] == "fake"
    assert by_id["fake/whis"]["llamactl"] == {"engine": "fake", "kind": "transcribe",
                                             "caps": ["transcribe"]}


def test_stats_by_engine_aggregates_records() -> None:
    """``stats --by engine`` groups under each record's engine (router = llamacpp)."""
    records = [RequestRecord(engine="llamacpp", total_tokens=5),
               RequestRecord(engine="fake", total_tokens=3),
               RequestRecord(total_tokens=1)]
    groups = {g["key"]: g for g in aggregate(records, "engine")["groups"]}
    assert set(groups) == {"llamacpp", "fake"}
    assert groups["llamacpp"]["total_tokens"] == 6
    assert groups["fake"]["total_tokens"] == 3
