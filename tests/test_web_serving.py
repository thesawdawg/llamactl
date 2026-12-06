"""Gateway web controls against fake core services and scratch configuration."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from llamactl.config import Config
from llamactl.gateway import GatewayModel, GatewayStatus
from llamactl.serving import ServingSnapshot
from llamactl.sessions import Session


def test_gateway_actions_use_known_targets_and_require_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    """No unknown model, unconfirmed disruption, or unprotected LAN start reaches core."""
    from llamactl.web import serving_controls as controls

    cfg = Config()
    calls: list[tuple[str, str]] = []
    available = [GatewayModel("demo", "unloaded"), GatewayModel("ready-model", "loaded")]

    def reload_saved() -> None:
        calls.append(("refresh", "gateway"))
        available.append(GatewayModel("new-preset", "unloaded"))

    gateway = SimpleNamespace(
        state=object(),
        status=lambda: GatewayStatus(True, "http://127.0.0.1:8080", True),
        start=lambda: calls.append(("start", "gateway")),
        stop=lambda: calls.append(("stop", "gateway")) or True,
        models=lambda: available,
        load=lambda name: calls.append(("load", name)),
        unload=lambda name: calls.append(("unload", name)),
        reload=reload_saved,
    )
    manager = controls.ServingControls(load=lambda: cfg)
    monkeypatch.setattr(controls, "Gateway", lambda *_args, **_kwargs: gateway)
    for body in ({"action": "load", "model": "missing"}, {"action": "stop"},
                 {"action": "unload", "model": "ready-model", "confirm": "other"}):
        with pytest.raises(controls.ServingError):
            manager.act(body)
    cfg.gateway.host = "0.0.0.0"
    with pytest.raises(controls.ServingError, match="API key"):
        manager.act({"action": "start"})
    assert not calls
    cfg.gateway.host = "127.0.0.1"
    manager.act({"action": "start"})
    manager.act({"action": "load", "model": "demo"})
    manager.act({"action": "unload", "model": "ready-model", "confirm": "ready-model"})
    with pytest.raises(controls.ServingError, match="not listed"):
        manager.act({"action": "load", "model": "new-preset"})
    manager.act({"action": "refresh-models"})
    manager.act({"action": "load", "model": "new-preset"})
    manager.act({"action": "stop", "confirm": "gateway"})
    assert calls == [("start", "gateway"), ("load", "demo"), ("unload", "ready-model"),
                     ("refresh", "gateway"), ("load", "new-preset"), ("stop", "gateway")]


def test_stack_activation_reloads_only_a_running_gateway(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Require the current confirmed stack and keep already-saved config on reload failure."""
    from llamactl.config import ModelEntry, Preset, StackSelection
    from llamactl.gateway import GatewayError
    from llamactl.hardware import Host
    from llamactl.web import serving_controls as controls
    from llamactl.web.stacks import StackWorkspace

    model = tmp_path / "demo.gguf"
    model.touch()
    cfg = Config(model_dirs=[str(tmp_path)])
    cfg.models[str(model)] = ModelEntry("demo", "agent", {"agent": Preset(intent="agent")})
    cfg.stacks["work"] = StackSelection(str(model))
    workspace = StackWorkspace(lambda: cfg, lambda _: Host(), lambda _: {model: "demo"})
    manager = controls.ServingControls(load=lambda: cfg, stacks=workspace)
    writes: list[str] = []
    monkeypatch.setattr(Config, "save", lambda saved: writes.append(saved.active_stack))
    gateway = SimpleNamespace(state=None, reload=lambda: pytest.fail("offline gateway reloaded"))
    monkeypatch.setattr(controls, "Gateway", lambda *_args, **_kwargs: gateway)

    revision = workspace.saved_revision(cfg, "work")
    activation = {"action": "activate-stack", "stack": "work", "confirm": "work", "revision": revision}
    with pytest.raises(controls.ServingError, match="Confirm"):
        manager.act({**activation, "confirm": "other"})
    assert not writes
    assert "next gateway start" in manager.act(activation)
    assert writes == ["work"]
    with pytest.raises(controls.ServingError, match="changed"):
        manager.act(activation)

    def broken_reload() -> None:
        raise GatewayError("private details")

    gateway.state, gateway.reload = object(), broken_reload
    result = manager.act({**activation, "action": "deactivate-stack",
                          "revision": workspace.saved_revision(cfg, "work")})
    assert "saved" in result and "reload failed" in result and "private details" not in result
    assert writes == ["work", ""]

    reloads: list[str] = []
    gateway.reload = lambda: reloads.append(cfg.active_stack)
    assert "definitions refreshed" in manager.act({
        **activation, "revision": workspace.saved_revision(cfg, "work"),
    })
    assert reloads == ["work"]


def test_serving_page_projection_distinguishes_saved_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Publish states and a pending marker without returning engine arguments."""
    from llamactl.web import serving_controls as controls

    model = GatewayModel("demo", "loaded", args=("private",))
    snapshot = ServingSnapshot(GatewayStatus(True, "http://127.0.0.1:8080", True), models=(model,))
    monkeypatch.setattr(controls, "Gateway", lambda *_args, **_kwargs: SimpleNamespace(
        pending_names=frozenset({"demo"})))
    monkeypatch.setattr(controls, "gather", lambda *_args: snapshot)
    manager = controls.ServingControls(load=Config)
    assert manager.snapshot()["models"] == [{"name": "demo", "state": "loaded", "pending": True}]


def test_standalone_actions_use_saved_presets_and_managed_instance_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Force local bind and stop only the confirmed, still-current managed instance."""
    from llamactl.config import ModelEntry, Preset, Profile
    from llamactl.web import serving_controls as controls

    path = tmp_path / "demo.gguf"
    (tmp_path / "llama-server").touch()
    cfg = Config(bin_dir=str(tmp_path))
    cfg.models[str(path)] = ModelEntry("demo", "speed", {
        "speed": Preset(intent="speed", profile=Profile(host="0.0.0.0")),
    })
    managed = Session("demo-8081", "demo", "http://127.0.0.1:8081", pid=44, started=10.0)
    attached = Session("private-external-id", "attached", "http://127.0.0.1:9000", external=True)
    calls: list[object] = []

    def launch(_cfg: Config, model: str, preset: str, *, host: str) -> Session:
        calls.append((model, preset, host))
        return managed

    manager = controls.ServingControls(load=lambda: cfg)
    store = SimpleNamespace(sessions=[managed, attached], launch_server=launch, stop=calls.append)
    monkeypatch.setattr(controls, "SessionStore", lambda **_kwargs: store)
    monkeypatch.setattr(controls.library, "discover_models", lambda _: [path])
    monkeypatch.setattr(controls, "Gateway", lambda *_args, **_kwargs: SimpleNamespace(pending_names=frozenset()))
    monkeypatch.setattr(controls, "gather", lambda *_args: ServingSnapshot(
        GatewayStatus(False, "http://127.0.0.1:8080"), sessions=tuple(store.sessions)))

    view = manager.snapshot()
    token = view["sessions"][0]["target"]
    assert token and view["sessions"][1]["target"] is None and "private-external-id" not in str(view)
    assert view["standalone"] == [{"model": "demo", "preset": "speed"}]
    start = {"action": "start-standalone", "model": "demo", "preset": "speed"}
    for body in ({**start, "model": str(path)}, {**start, "host": "0.0.0.0"},
                 {"action": "stop-standalone", "target": token, "confirm": "wrong"}):
        with pytest.raises(controls.ServingError):
            manager.act(body)
    assert not calls
    manager.act(start)
    stop = {"action": "stop-standalone", "target": token, "confirm": token}
    store.sessions = [Session(managed.id, managed.name, managed.url, pid=55, started=20.0)]
    with pytest.raises(controls.ServingError):
        manager.act(stop)
    store.sessions = [managed, attached]
    manager.act(stop)
    assert calls == [(str(path), "speed", "127.0.0.1"), managed]
