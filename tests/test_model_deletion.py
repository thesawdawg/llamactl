"""Exact model deletion and recovery over temporary files and fake servers."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from fakes import FakeGateway, FakeStore
from llamactl.actions import ActionError
from llamactl.config import Config, Preset, Profile
from llamactl.deletion import ModelDeletion, StoreDeletion
from llamactl.engines.base import EngineModel
from llamactl.gateway import LOADED, GatewayError, GatewayModel
from llamactl.hub import HubModel
from llamactl.sessions import Session


def make(tmp_path: Path, name: str = "edge.gguf") -> tuple[Path, Config, FakeGateway, ModelDeletion]:
    """Create a model and isolated removal service.

    Args:
        tmp_path: Temporary model folder.
        name: Selected file name.

    Returns:
        Model path, configuration, fake router and deletion service.
    """
    path = tmp_path / name
    path.write_bytes(b"weights")
    cfg = Config(model_dirs=[str(tmp_path)])
    cfg.set_preset(str(path), Preset("chat", Profile()))
    gw = FakeGateway(cfg)
    return path, cfg, gw, ModelDeletion(cfg, gw, FakeStore())


def test_exact_shard_review_and_deletion_retains_other_files(tmp_path: Path) -> None:
    """Review is read-only and execution deletes only the exact selected split set.

    Args:
        tmp_path: Temporary model folder.

    Returns:
        None.
    """
    path, cfg, gw, removal = make(tmp_path, "edge[1]-00001-of-00002.gguf")
    second = tmp_path / "edge[1]-00002-of-00002.gguf"
    second.write_bytes(b"second")
    retained = [tmp_path / "edge[1]-Q8.gguf", tmp_path / "edge[1]-00003-of-00002.gguf",
                tmp_path / "mmproj.gguf"]
    for item in retained:
        item.write_bytes(b"keep")
    plan = removal.prepare(path)
    assert [file.path for file in plan.files] == [path, second]
    assert path.exists() and second.exists() and cfg.preset(str(path)) is not None
    assert removal.execute(plan) == 2
    assert not path.exists() and not second.exists()
    assert all(item.read_bytes() == b"keep" for item in retained)
    assert not list(tmp_path.glob(".llamactl-delete-*"))
    assert gw.called("reload")


def test_file_replacement_after_review_is_refused(tmp_path: Path) -> None:
    """A stale review cannot authorize deletion of a changed model file.

    Args:
        tmp_path: Temporary model folder.

    Returns:
        None.
    """
    path, _, _, removal = make(tmp_path)
    plan = removal.prepare(path)
    path.write_bytes(b"replacement contents")
    with pytest.raises(ActionError, match="changed after review"):
        removal.execute(plan)
    assert path.read_bytes() == b"replacement contents"


def test_gateway_reload_failure_restores_every_filename(tmp_path: Path) -> None:
    """A router error before unlinking leaves the original model intact.

    Args:
        tmp_path: Temporary model folder.

    Returns:
        None.
    """
    path, _, gw, removal = make(tmp_path)
    plan = removal.prepare(path)
    gw.errors["reload"] = GatewayError("router unavailable")
    with pytest.raises(ActionError, match="No files deleted"):
        removal.execute(plan)
    assert path.read_bytes() == b"weights"
    assert not list(tmp_path.glob(".llamactl-delete-*"))


def test_live_gateway_and_standalone_models_are_refused(tmp_path: Path) -> None:
    """Both current names and captured file arguments protect running models.

    Args:
        tmp_path: Temporary model folder.

    Returns:
        None.
    """
    path, _, gw, removal = make(tmp_path)
    gw.start()
    gw.states["old-alias"] = GatewayModel("old-alias", LOADED, args=("-m", str(path)))
    with pytest.raises(ActionError, match="unload old-alias"):
        removal.prepare(path)
    gw.stop()
    removal.store.sessions.append(Session("id", "different-name", "http://localhost:1",
                                           os.getpid(), model_files=[str(path)]))
    with pytest.raises(ActionError, match="stop standalone"):
        removal.prepare(path)
    assert path.exists()


def test_draft_dependency_blocks_deletion(tmp_path: Path) -> None:
    """An unrelated preset's draft dependency must be changed before deleting its file.

    Args:
        tmp_path: Temporary model folder.

    Returns:
        None.
    """
    path, cfg, _, removal = make(tmp_path)
    cfg.set_preset(str(tmp_path / "main.gguf"), Preset("chat", Profile(draft_model=str(path))))
    with pytest.raises(ActionError, match="references this file"):
        removal.prepare(path)
    assert path.exists()
    cfg.models[str(tmp_path / "main.gguf")].presets["chat"].profile = Profile(
        extra_args=f"--model-draft {path}")
    with pytest.raises(ActionError, match="references this file"):
        removal.prepare(path)


def test_symlink_deletion_retains_target_and_outside_paths_are_refused(tmp_path: Path) -> None:
    """Deletion of a listed link never follows it to remove shared weights.

    Args:
        tmp_path: Temporary model folder.

    Returns:
        None.
    """
    path, cfg, _, removal = make(tmp_path)
    link = tmp_path / "edge-link.gguf"
    link.symlink_to(path)
    plan = removal.prepare(link)
    assert plan.size == 0 and plan.files[0].symlink
    removal.execute(plan)
    assert path.read_bytes() == b"weights" and not link.exists()
    cfg.model_dirs = [str(tmp_path / "different")]
    with pytest.raises(ActionError, match="configured model folders"):
        removal.prepare(path)


def _hub_store_model(engine: str = "ollama") -> HubModel:
    """A pathless hub entry as an attached-store model produces."""
    ref = "clef-flash:latest"
    em = EngineModel(engine, ref, "decision", 10, (), frozenset({"systemone"}))
    return HubModel(key=f"{engine}:{ref}", alias="clef-flash-latest",
                    served=f"{engine}/clef-flash-latest", kind="decision", size=10,
                    format="", paths=(), engines=(engine,), engine=engine,
                    caps=em.caps, fit="unknown", fit_source="", fit_reason="",
                    present=True, engine_model=em)


def test_store_deletion_prepares_review_then_deletes() -> None:
    """`prepare` builds the confirmation manifest without touching the store;
    `execute` makes the engine's delete call only afterwards."""
    calls: list[str] = []

    class FakeEngine:
        """An attached engine recording delete calls."""

        name, tier = "ollama", "attached"

        def delete(self, cfg: Config, ref: str) -> None:
            calls.append(ref)

    store = StoreDeletion(Config(), {"ollama": FakeEngine()})
    plan = store.prepare(_hub_store_model())
    assert (plan.engine, plan.ref, plan.served) == \
        ("ollama", "clef-flash:latest", "ollama/clef-flash-latest")
    assert calls == []                                # review never deletes
    store.execute(plan)
    assert calls == ["clef-flash:latest"]


def test_store_deletion_names_the_engines_own_command() -> None:
    """Attached stores without a delete hook refuse, naming their own command."""
    class BareEngine:
        """An attached engine with no deletion API."""

        name, tier = "lmstudio", "attached"

    store = StoreDeletion(Config(), {"lmstudio": BareEngine()})
    with pytest.raises(ActionError, match="lms rm"):
        store.prepare(_hub_store_model("lmstudio"))
