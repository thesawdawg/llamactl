"""Engine-first TUI: the persisted session engine, its gates and the model filter."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from fakes import FakeGateway, FakeRunner, FakeStore, FakeSupport, runner_factory
from fakes import wait_for as _wait
from llamactl import engines as engines_mod
from llamactl.app import LlamaCtl
from llamactl.config import Config
from llamactl.engines import EngineStatus
from llamactl.engines.base import EngineInfo
from llamactl.hardware import Host
from llamactl.sessions import Session


def _app(cfg: Config, **kw) -> LlamaCtl:
    """An app over fakes; `kw` reaches the LlamaCtl constructor."""
    return LlamaCtl(cfg=cfg, gateway=kw.pop("gateway", FakeGateway(cfg)),
                    store=kw.pop("store", FakeStore()),
                    runner_factory=runner_factory(FakeRunner()),
                    support=kw.pop("support", FakeSupport()),
                    health=lambda url: "ready", build=lambda: "b1", **kw)


def _status(name: str, found: bool = True) -> EngineStatus:
    """A detected (or missing) engine status."""
    info = EngineInfo(name, "v1", f"/bin/{name}", "managed", (), ()) if found else None
    return EngineStatus(name, engines_mod.KNOWN.get(name, name), True, True, info, False)


def test_tui_engine_roundtrip() -> None:
    """The session engine persists in the config."""
    raw = Config(tui_engine="ik_llamacpp").to_dict()
    assert raw["tui_engine"] == "ik_llamacpp"
    assert Config.from_dict(raw).tui_engine == "ik_llamacpp"
    assert "tui_engine" not in Config().to_dict()


def test_engine_defaults_to_llamacpp(ui_env: SimpleNamespace) -> None:
    """No saved choice means the session runs llamacpp."""
    app = _app(ui_env.cfg)
    assert app.engine == "llamacpp"
    ui_env.cfg.tui_engine = "ik_llamacpp"
    assert app.engine == "ik_llamacpp"


async def test_set_engine_refused_by_session(ui_env: SimpleNamespace,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """With an alive session the engine does not switch and the config stays."""
    monkeypatch.setattr(engines_mod, "detect_all", lambda cfg: [_status("llamacpp")])
    ui_env.cfg.tui_engine = "llamacpp"
    alive = Session("s1", "m", "http://x", 0, "/l", external=True, started=time.time())
    app = _app(ui_env.cfg, store=FakeStore([alive]))
    async with app.run_test():
        app.set_engine("ik_llamacpp")
    assert app.engine == "llamacpp" and ui_env.cfg.tui_engine == "llamacpp"


async def test_set_engine_saves(ui_env: SimpleNamespace,
                                monkeypatch: pytest.MonkeyPatch) -> None:
    """With nothing loaded the switch applies, persists and refreshes views."""
    from llamactl.config import EngineSettings
    monkeypatch.setattr(engines_mod, "detect_all", lambda cfg: [_status("llamacpp")])
    ui_env.cfg.tui_engine = "llamacpp"
    ui_env.cfg.engines["ollama"] = EngineSettings(url="http://o:11434")
    app = _app(ui_env.cfg)
    async with app.run_test() as pilot:
        app.set_engine("ollama")
        assert await _wait(pilot, lambda: app.engine == "ollama")
    assert app.cfg.tui_engine == "ollama"


async def test_maybe_pick_engine_pushes_picker(ui_env: SimpleNamespace,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """First run with usable engines pushes the picker; a saved choice skips it."""
    from llamactl.screens.engine_picker import EnginePickerScreen
    monkeypatch.setattr(engines_mod, "detect_all",
                        lambda cfg: [_status("llamacpp"), _status("ik_llamacpp")])
    app = _app(ui_env.cfg)
    async with app.run_test() as pilot:
        assert await _wait(pilot, lambda: isinstance(app.screen, EnginePickerScreen))

    ui_env.cfg.tui_engine = "llamacpp"
    app2 = _app(ui_env.cfg)
    async with app2.run_test() as pilot:
        await pilot.pause()
        assert not isinstance(app2.screen, EnginePickerScreen)


async def test_picker_waits_for_the_host(ui_env: SimpleNamespace,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Detection finishing before the host snapshot defers the picker; it opens once
    RAM/VRAM are known, so card verdicts never see a 0-resource host."""
    from llamactl.screens.engine_picker import EnginePickerScreen
    monkeypatch.setattr(engines_mod, "detect_all",
                        lambda cfg: [_status("llamacpp"), _status("ik_llamacpp")])
    app = _app(ui_env.cfg)
    async with app.run_test() as pilot:
        assert await _wait(pilot, lambda: isinstance(app.screen, EnginePickerScreen)
                           or app._engine_pending is not None)
        if not isinstance(app.screen, EnginePickerScreen):
            # Detection won the race: the picker is parked until the host lands.
            app._host_update(ui_env.host)
            assert await _wait(pilot, lambda: isinstance(app.screen, EnginePickerScreen))


def test_visible_filters_to_session_engine(ui_env: SimpleNamespace,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """A model row is shown only when the session engine is among its candidates."""
    from llamactl.views.models import ModelsView
    v = ModelsView()
    v._engines = {"/m/a.gguf": ("llamacpp", "ik_llamacpp"), "/m/b.gguf": ("llamacpp",)}
    app = _app(ui_env.cfg)
    monkeypatch.setattr(ModelsView, "app", property(lambda self: app))
    assert v._visible("/m/a.gguf") and v._visible("/m/b.gguf")
    ui_env.cfg.tui_engine = "ik_llamacpp"
    assert v._visible("/m/a.gguf") and not v._visible("/m/b.gguf")
    ui_env.cfg.tui_engine = "ollama"
    assert not v._visible("/m/a.gguf")


async def test_ik_preset_editor_no_llamacpp_fields(ui_env: SimpleNamespace) -> None:
    """Under ik the editor has no fit/load_mode fields; recompute and Apply plan must not
    index them (KeyError 'fit' crash when opening advanced settings)."""
    from llamactl.screens.preset_editor import PresetEditor
    m = ui_env.add_model()
    app = _app(ui_env.cfg)
    async with app.run_test() as pilot:
        assert await _wait(pilot, lambda: str(m) in app.infos)
        ed = PresetEditor(ui_env.cfg, ui_env.cfg.default_profile, ui_env.host,
                          app.infos[str(m)], "t", engine="ik_llamacpp")
        app.push_screen(ed)
        await pilot.pause()
        assert "fit" not in ed.fields and "load_mode" not in ed.fields
        ed.action_apply_plan()


def test_tune_gate_for_non_family(ui_env: SimpleNamespace,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Tuning refuses engines without a llama.cpp-family dialect."""
    ui_env.cfg.tui_engine = "koboldcpp"
    app = _app(ui_env.cfg)
    app.host = Host(ram_total=int(30e9))
    msgs: list[str] = []
    monkeypatch.setattr(app, "fail", msgs.append)
    app.open_tune("/m/a.gguf", "chat")
    assert msgs and "llama.cpp-family" in msgs[0]
