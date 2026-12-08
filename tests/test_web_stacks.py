"""Browser stack planning uses shared placement rules without touching saved state."""

from dataclasses import replace
from pathlib import Path

import pytest

from fakes import make_host, make_info
from llamactl.config import Config


def test_stack_workspace_recommends_and_plans_exact_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Project compatible pairs and handle solo plans using aliases, never client paths."""
    from llamactl.web import stacks

    llm, partner = tmp_path / "llm.gguf", tmp_path / "decision.gguf"
    infos = {llm: make_info(str(llm), size=int(5e9)),
             partner: replace(make_info(str(partner), size=int(1e9)), architecture="clef")}
    cfg = Config()
    monkeypatch.setattr(stacks, "read_model_info", infos.__getitem__)
    workspace = stacks.StackWorkspace(lambda: cfg, lambda _: make_host(16e9),
                                      lambda _: {llm: "text", partner: "decide"}, lambda: None)
    assert workspace.catalog() == {"generative": ["text"], "decision": ["decide"]}
    automatic = workspace.plan("text", "auto", None)
    exact = workspace.plan("text", "pair", "decide")
    assert exact["choice"] == automatic["choice"]
    choice = exact["choice"]
    assert choice is not None and [m["alias"] for m in choice["members"]] == ["text", "decide"]
    assert choice["combined_bytes"] == sum(m["memory_bytes"] for m in choice["members"])
    solo = workspace.plan("text", "solo", None)["choice"]
    assert solo is not None and len(solo["members"]) == 1
    assert str(tmp_path) not in str(exact)
    assert not cfg.models
    with pytest.raises(stacks.StackError, match="not available"):
        workspace.plan("text", "pair", str(partner))

    saves: list[Config] = []
    monkeypatch.setattr(Config, "save", lambda staged: saves.append(staged))
    with pytest.raises(stacks.StackError, match="changed"):
        workspace.save("reviewed", "text", "pair", "decide", "invalid")
    assert not saves
    review = exact["review"]
    assert review

    def refuse_save(_: Config) -> None:
        raise OSError("test write failure")

    with monkeypatch.context() as fail:
        fail.setattr(Config, "save", refuse_save)
        with pytest.raises(OSError, match="write failure"):
            workspace.save("reviewed", "text", "pair", "decide", review)
    assert not cfg.models and not cfg.stacks
    workspace.save("reviewed", "text", "pair", "decide", review)
    assert len(saves) == 1
    assert cfg.active_stack == "" and cfg.stack is None
    [saved] = workspace.saved()
    assert saved == {"name": "reviewed", "model": "text", "partner": "decide", "active": False,
                     "revision": saved["revision"]}
    assert workspace.saved_revision(cfg, "reviewed") == saved["revision"]
    cfg.active_stack = "reviewed"
    assert workspace.saved_revision(cfg, "reviewed") != saved["revision"]
    cfg.active_stack = ""
    with pytest.raises(stacks.StackError, match="already exists"):
        workspace.save("reviewed", "text", "pair", "decide", review)
    assert len(saves) == 1
