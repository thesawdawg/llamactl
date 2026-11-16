"""Ollama (phase 36): the attached engine against recorded daemon fixtures."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import httpx
import pytest

from llamactl import engines
from llamactl.config import Config, EngineSettings
from llamactl.engines import ollama
from llamactl.engines.ollama import Ollama

FIXTURES = Path(__file__).parent / "fixtures" / "engines" / "ollama"

Requests = list[tuple[str, str, Any]]
"""Captured requests as (method, path, decoded-JSON-or-None)."""


def _fixture(name: str) -> Any:
    """One recorded daemon payload."""
    return json.loads((FIXTURES / name).read_text())


def _engine(routes: dict[tuple[str, str], Any],
            requests: Requests | None = None,
            clock: Callable[[], float] = time.time) -> Ollama:
    """An `Ollama` over a MockTransport keyed by (method, path)."""
    def handler(request: httpx.Request) -> httpx.Response:
        key = (request.method, request.url.path)
        if requests is not None:
            requests.append((request.method, request.url.path,
                             json.loads(request.content) if request.content else None))
        body = routes[key]
        if isinstance(body, Exception):
            raise body
        return httpx.Response(200, json=body)
    return Ollama(client=httpx.Client(transport=httpx.MockTransport(handler),
                                      base_url="http://ollama.test"),
                  clock=clock)


def _cfg(url: str = "") -> Config:
    """A config with the ollama block enabled (default URL unless given)."""
    return Config(engines={"ollama": EngineSettings(url=url)})


def test_detect_reports_version_url_and_caps() -> None:
    """`/api/version` becomes the EngineInfo; an unreachable daemon reports None."""
    eng = _engine({("GET", "/api/version"): _fixture("version.json")})
    info = eng.detect(_cfg("http://ollama.test"))
    assert info is not None
    assert (info.name, info.version, info.location, info.tier) == \
        ("ollama", "0.40.15", "http://ollama.test", "attached")
    assert info.caps == ollama.SERVER_CAPS and info.problems == ()

    down = _engine({("GET", "/api/version"): httpx.ConnectError("refused")})
    assert down.detect(_cfg()) is None


def test_detect_all_missing_hint_names_ollama_serve(
        isolated: SimpleNamespace) -> None:
    """A silent daemon is reported with its start command and configured URL."""
    down = _engine({("GET", "/api/version"): httpx.ConnectError("refused")})
    statuses = engines.detect_all(
        _cfg("http://ollama.test:9999"),
        implemented={"llamacpp": lambda: SimpleNamespace(
            name="llamacpp", tier="managed", detect=lambda c: None),
            "ollama": lambda: down})
    by_name = {s.name: s for s in statuses}
    assert by_name["ollama"].problems == (
        "Ollama is not answering at http://ollama.test:9999; "
        "start it with `ollama serve`",)


def test_models_kinds_and_served_map() -> None:
    """`/api/tags` models get refs, sizes and kinds; the served map records aliases."""
    requests: Requests = []
    eng = _engine({("GET", "/api/tags"): _fixture("tags.json")}, requests)
    [m] = eng.models(_cfg())
    assert (m.engine, m.ref, m.kind) == ("ollama", "clef-flash:latest", "decision")
    assert m.size == 10578965269 and m.files == ()
    assert m.caps == frozenset({"systemone"})
    assert eng._served == {"ollama/clef-flash-latest": "clef-flash:latest"}
    assert eng._refs == {"clef-flash:latest": "ollama/clef-flash-latest"}
    # 0.40.15 tags carry capabilities themselves: no /api/show was needed.
    assert requests == [("GET", "/api/tags", None)]


def test_show_cached_per_name_and_digest() -> None:
    """Entries without tag capabilities call `/api/show` once per (name, digest)."""
    tags = _fixture("tags.json")
    tags["models"][0].pop("capabilities")
    requests: Requests = []
    eng = _engine({("GET", "/api/tags"): tags,
                   ("POST", "/api/show"): _fixture("show_clef-flash.json")}, requests)
    cfg = _cfg()
    [m1] = eng.models(cfg)
    [m2] = eng.models(cfg)
    shows = [r for r in requests if r[1] == "/api/show"]
    assert shows == [("POST", "/api/show", {"model": "clef-flash:latest"})]
    assert m1.kind == m2.kind == "decision"


def test_resident_is_reported_and_unowned() -> None:
    """`/api/ps` splits `size_vram` off `size`; idle approximates the 5 min expiry."""
    ps = _fixture("ps.json")
    expires = datetime.fromisoformat(ps["models"][0]["expires_at"]).timestamp()
    eng = _engine({("GET", "/api/ps"): ps}, clock=lambda: expires - 120.0)
    [r] = eng.resident(_cfg())
    assert (r.engine, r.served) == ("ollama", "ollama/clef-flash-latest")
    assert (r.vram, r.ram) == (12905537862, 0)
    assert (r.source, r.owned) == ("reported", False)
    assert r.idle_s == pytest.approx(180.0)      # 300 - 120


def test_load_and_unload_keep_alive_bodies() -> None:
    """`/api/embed` carries the idle keep_alive, -1 for never-sleep and 0 to drop."""
    requests: Requests = []
    eng = _engine({("POST", "/api/embed"): {"embeddings": []}}, requests)
    cfg = _cfg()
    cfg.gateway.sleep_idle = 600
    eng.load(cfg, "clef-flash:latest")
    eng.unload(cfg, "clef-flash:latest")
    cfg.gateway.sleep_idle = 0
    eng.load(cfg, "clef-flash:latest")
    assert [r[2] for r in requests] == [
        {"model": "clef-flash:latest", "keep_alive": "600s"},
        {"model": "clef-flash:latest", "keep_alive": 0},
        {"model": "clef-flash:latest", "keep_alive": -1}]


def test_served_names_resolve_to_refs() -> None:
    """`load` accepts ``ollama/<alias>``; a fresh engine fetches the catalog lazily."""
    requests: Requests = []
    eng = _engine({("GET", "/api/tags"): _fixture("tags.json"),
                   ("POST", "/api/embed"): {"embeddings": []}}, requests)
    cfg = _cfg()
    eng.models(cfg)
    eng.load(cfg, "ollama/clef-flash-latest")
    assert requests[-1][2]["model"] == "clef-flash:latest"

    requests.clear()
    fresh = _engine({("GET", "/api/tags"): _fixture("tags.json"),
                     ("POST", "/api/embed"): {"embeddings": []}}, requests)
    fresh.unload(cfg, "ollama/clef-flash-latest")     # map cold: tags fetched on demand
    assert requests[-1][2] == {"model": "clef-flash:latest", "keep_alive": 0}


def test_delete_calls_api_delete() -> None:
    """`delete` issues `DELETE /api/delete` with the engine ref."""
    requests: Requests = []
    eng = _engine({("DELETE", "/api/delete"): {}}, requests)
    eng.delete(_cfg(), "clef-flash:latest")
    assert requests == [("DELETE", "/api/delete", {"model": "clef-flash:latest"})]


def test_upstream_and_usage(isolated: SimpleNamespace) -> None:
    """The upstream is the daemon URL with a stored-key bearer header when set."""
    from llamactl import credentials
    credentials.set_key("ollama", "secret")
    eng = _engine({})
    upstream = eng.upstream(Config(), None, None)
    assert upstream.url == ollama.DEFAULT_URL
    assert upstream.auth_header == "Bearer secret"
    upstream.start(); upstream.stop()            # no-ops for an attached engine
    assert eng.usage("application/json") is not None


async def test_store_deletion_confirms_then_deletes(
        ui_env: SimpleNamespace) -> None:
    """The store flow calls `DELETE` only after the modal's explicit confirmation."""
    from textual.widgets import Button

    from fakes import wait_for
    from llamactl.engines.base import EngineModel
    from llamactl.hub import HubModel
    from llamactl.screens.delete_model import DeleteModelScreen
    from test_ui_models import ready
    from test_ui_shell import SIZE, make_app

    calls: list[str] = []

    class FakeEngine:
        """An attached engine recording delete calls."""

        name, tier = "ollama", "attached"

        def delete(self, cfg: Config, ref: str) -> None:
            calls.append(ref)

    ref = "clef-flash:latest"
    em = EngineModel("ollama", ref, "decision", 10, (), frozenset({"systemone"}))
    model = HubModel(key=f"ollama:{ref}", alias="clef-flash-latest",
                     served="ollama/clef-flash-latest", kind="decision", size=10,
                     format="", paths=(), engines=("ollama",), engine="ollama",
                     caps=em.caps, fit="unknown", fit_source="", fit_reason="",
                     present=True, engine_model=em)
    ui_env.add_model()
    ui_env.cfg.models[model.key] = ui_env.cfg.entry(model.key)
    app = make_app(ui_env)
    async with app.run_test(size=SIZE) as pilot:
        await ready(pilot, app)
        app.delete_store_model(model, {"ollama": FakeEngine()})
        assert await wait_for(pilot, lambda: isinstance(app.screen, DeleteModelScreen))
        app.screen.query_one("#delete_cancel", Button).press()
        assert await wait_for(pilot, lambda: not isinstance(app.screen, DeleteModelScreen))
        assert calls == []                          # cancelling deletes nothing
        app.delete_store_model(model, {"ollama": FakeEngine()})
        assert await wait_for(pilot, lambda: isinstance(app.screen, DeleteModelScreen))
        app.screen.query_one("#delete_confirm", Button).press()
        assert await wait_for(pilot, lambda: not app._deleting_models)
    assert calls == [ref]
    assert model.key not in ui_env.cfg.models
