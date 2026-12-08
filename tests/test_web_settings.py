"""Test browser setup against isolated config and inert fixture paths."""
from pathlib import Path

import pytest

from llamactl.config import Config


def test_settings_validate_atomically_and_preserve_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save only allowlisted fields, refuse stale forms, and never return secrets."""
    from llamactl.web.settings import Settings, SettingsError

    cfg = Config()
    cfg.gateway.api_key = "fixture-credential"
    saves: list[Config] = []
    monkeypatch.setattr(Config, "save", lambda draft: saves.append(draft))
    settings = Settings(load=lambda: saves[-1] if saves else cfg)
    original = settings.snapshot()
    assert not original["onboarded"] and "fixture-credential" not in str(original)
    binary = tmp_path / "llama-server"
    binary.touch()
    fields = {"bin_dir": str(tmp_path), "model_dirs": [str(tmp_path)], "default_intent": "speed",
              "gateway_port": "8081", "gateway_metrics": True}
    for invalid in ({**fields, "api_key": "anything"}, {**fields, "gateway_port": "0"},
                    {**fields, "model_dirs": [str(tmp_path / "missing")]}):
        with pytest.raises(SettingsError):
            settings.update({"revision": original["revision"], "fields": invalid})
    assert not saves and not cfg.onboarded
    result = settings.update({"revision": original["revision"], "fields": fields})
    assert result["onboarded"] and result["gateway_port"] == 8081 and len(saves) == 1
    assert saves[0].default_intent == "speed" and saves[0].gateway.api_key == "fixture-credential"
    with pytest.raises(SettingsError, match="changed"):
        settings.update({"revision": original["revision"], "fields": fields})
