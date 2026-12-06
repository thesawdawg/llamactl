"""Exercise the browser model catalog and planner against synthetic local files."""
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import MINI_KVS, gguf_blob
from llamactl.config import Config, ModelEntry, Preset
from llamactl.hardware import Host


def test_library_plan_uses_shared_rules_and_only_scanned_models(tmp_path: Path) -> None:
    """List configured GGUFs, expose saved preset summaries, and reject arbitrary paths."""
    from llamactl.web.models import ModelWorkspace, WorkspaceError

    root = tmp_path / "models"
    root.mkdir()
    inside = root / "demo.gguf"
    outside = tmp_path / "other.gguf"
    for path in (inside, outside):
        with path.open("wb") as handle:
            handle.write(gguf_blob(MINI_KVS))
            handle.truncate(64 << 20)
    cfg = Config(model_dirs=[str(root)])
    cfg.models[str(inside)] = ModelEntry("demo", "speed", {"speed": Preset(intent="speed")})
    workspace = ModelWorkspace(load=lambda: cfg, detect=lambda _: Host(
        ram_total=16 << 30, ram_free=12 << 30, cpu_cores=8, cpu_threads=8))

    assert workspace.catalog() == [{"alias": "demo", "file": "demo.gguf"}]
    detail = workspace.plan("demo", None)
    assert detail["alias"] == "demo" and detail["architecture"] == "testarch"
    assert detail["active"] == "speed" and detail["presets"][0]["name"] == "speed"
    assert "speed" in [intent["key"] for intent in detail["intents"]]
    speed = workspace.plan("demo", "speed")["plan"]
    assert speed["intent"] == "speed" and speed["ctx_per_slot"] > 0 and speed["reasons"]
    assert str(tmp_path) not in str(detail)
    with pytest.raises(WorkspaceError, match="Model not found"):
        workspace.plan(str(outside), None)
    with pytest.raises(WorkspaceError, match="Intent unavailable"):
        workspace.plan("demo", "embed")


def test_preset_updates_validate_and_keep_activation_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject non-allowlisted edits and stale forms, preserving unrelated preset state."""
    from llamactl.web.models import ModelWorkspace, WorkspaceError

    model = tmp_path / "demo.gguf"
    cfg = Config()
    cfg.models[str(model)] = ModelEntry("demo", "chat", {
        "chat": Preset(intent="chat"), "speed": Preset(intent="speed"),
    })
    workspace = ModelWorkspace(load=lambda: cfg)
    monkeypatch.setattr(workspace, "_scan", lambda _: {model: "demo"})
    saves: list[str] = []
    monkeypatch.setattr(Config, "save", lambda _: saves.append("save"))
    revision = workspace.preset_rows(cfg.models[str(model)])[1]["revision"]
    for fields, version in (({"api_key": "not-allowed"}, revision), ({"ctx_size": "invalid"}, revision),
                            ({"ctx_size": "8192"}, "stale")):
        with pytest.raises(WorkspaceError):
            workspace.update_preset("demo", "speed", "edit", version, fields)
    assert not saves
    rows = workspace.update_preset("demo", "speed", "edit", revision, {"ctx_size": "8192"})
    assert rows[1]["context"] == 8192 and cfg.models[str(model)].active == "chat"
    workspace.update_preset("demo", "speed", "activate", rows[1]["revision"], {})
    assert cfg.models[str(model)].active == "speed" and len(saves) == 2


def test_accepted_tune_can_create_first_preset_and_reject_stale_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use fake measurements and persist only a still-current accepted result."""
    from llamactl import actions, tuner
    from llamactl.config import Profile
    from llamactl.measure import Measurement
    from llamactl.web.models import ModelWorkspace
    from llamactl.web.tuning import TuneJobError

    model = tmp_path / "demo.gguf"
    model.write_bytes(gguf_blob(MINI_KVS))
    cfg = Config()

    class FakeRunner:
        def measure(self, model: Path, profile: Profile,
                    cancel: Callable[[], bool] | None = None) -> Measurement:
            return Measurement(ok=True)

    runner = FakeRunner()
    workspace = ModelWorkspace(load=lambda: cfg, detect=lambda _: Host(), runner=lambda _: runner)
    monkeypatch.setattr(workspace, "_scan", lambda _: {model: "demo"})
    result = tuner.TuneResult("speed", tuner.Candidate(Profile(ctx_size=8192), 8192, "CPU"),
                              Measurement(ok=True), ok=True)
    monkeypatch.setattr(actions, "search_tune", lambda *args, **kwargs: result)
    saves: list[str] = []
    monkeypatch.setattr(Config, "save", lambda _: saves.append("save"))
    benchmark = workspace.prepare_tune("demo", "speed")
    measured = benchmark.search(lambda _: None, lambda: False)
    assert not cfg.models and not saves
    benchmark.accept(measured)
    preset = cfg.preset(str(model), "speed")
    assert preset is not None and preset.source == "tuned" and preset.profile.ctx_size == 8192
    assert saves == ["save"]
    with pytest.raises(TuneJobError, match="changed"):
        benchmark.accept(measured)


def test_saved_stack_tuning_reserves_partner_and_rechecks_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tune a member against reduced memory and reject acceptance after a partner edit."""
    from fakes import make_host, make_info
    from llamactl import actions, tuner
    from llamactl.config import Profile, StackSelection
    from llamactl.measure import Measurement
    from llamactl.web import models
    from llamactl.web.tuning import TuneJobError

    model, partner = tmp_path / "text.gguf", tmp_path / "decision.gguf"
    model.touch()
    partner.touch()
    infos = {model: make_info(model), partner: replace(make_info(partner), architecture="clef")}
    monkeypatch.setattr(models, "read_model_info", infos.__getitem__)
    cfg = Config()
    cfg.models[str(model)] = ModelEntry("text", "agent", {"agent": Preset(intent="agent")})
    cfg.models[str(partner)] = ModelEntry("decide", "decision", {
        "decision": Preset(intent="decision", profile=Profile(gpu_layers="0", ctx_size=512)),
    })
    cfg.stacks["pair"] = StackSelection(str(model), "agent", str(partner), "decision")
    host = make_host()
    result = tuner.TuneResult("agent", tuner.Candidate(Profile(ctx_size=2048), 2048, "CPU"),
                              Measurement(ok=True), ok=True)

    def search(*args: object, **kwargs: object) -> tuner.TuneResult:
        effective = args[2]
        assert isinstance(effective, Host) and effective.ram_free < host.ram_free
        return result

    class FakeRunner:
        def measure(self, model: Path, profile: Profile,
                    cancel: Callable[[], bool] | None = None) -> Measurement:
            return Measurement(ok=True)

    monkeypatch.setattr(actions, "search_tune", search)
    monkeypatch.setattr(Config, "save", lambda _: pytest.fail("stale candidate was saved"))
    monkeypatch.setattr(models.ModelWorkspace, "_scan", staticmethod(lambda _: {model: "text", partner: "decide"}))
    workspace = models.ModelWorkspace(load=lambda: cfg, detect=lambda _: host, runner=lambda _: FakeRunner())
    revision = workspace.stacks.saved_revision(cfg, "pair")
    benchmark = workspace.prepare_stack_tune("pair", "text", revision)
    measured = benchmark.search(lambda _: None, lambda: False)
    previous = cfg.models[str(partner)].presets["decision"]
    cfg.models[str(partner)].presets["decision"] = Preset(intent="decision")
    with pytest.raises(TuneJobError, match="changed"):
        benchmark.accept(measured)

    cfg.models[str(partner)].presets["decision"] = previous
    saves: list[str] = []
    monkeypatch.setattr(Config, "save", lambda current: saves.append(current.active_stack))
    benchmark.accept(measured)
    tuned = cfg.preset(str(model), "agent")
    assert tuned is not None and tuned.source == "tuned" and tuned.profile.ctx_size == 2048
    assert cfg.preset(str(partner), "decision") == previous and saves == [""]
