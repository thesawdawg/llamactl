"""Model discovery and name resolution."""
from __future__ import annotations

from pathlib import Path

import pytest

from llamactl import library
from llamactl.config import Config, Preset, Profile
from llamactl.library import discover_models, resolve_model

from conftest import gguf_blob


def _paths(*names: str) -> list[Path]:
    return [Path("/models") / n for n in names]


@pytest.fixture
def models() -> list[Path]:
    return _paths("Qwen3-8B-Q4_K_M.gguf", "Qwen3-14B-Q4_K_M.gguf", "llama-3.1-8b.gguf",
                  "Mistral-7B-Instruct.gguf")


def test_discover(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "MIN_MODEL_BYTES", 10)
    sub = tmp_path / "sub"
    sub.mkdir()
    big = gguf_blob([]) + b"\0" * 64
    (tmp_path / "a.gguf").write_bytes(big)
    (sub / "b.gguf").write_bytes(big)
    (tmp_path / "tiny.gguf").write_bytes(b"x")                       # below the size floor
    (tmp_path / "vision-mmproj-f16.gguf").write_bytes(big)            # projector, not a model
    (tmp_path / "m-00001-of-00002.gguf").write_bytes(big)
    (tmp_path / "m-00002-of-00002.gguf").write_bytes(big)             # non-first shard
    (tmp_path / "notes.txt").write_bytes(big)
    found = discover_models([str(tmp_path), str(tmp_path / "missing")])
    assert [p.name for p in found] == ["a.gguf", "m-00001-of-00002.gguf", "b.gguf"]


def test_exact_alias_wins_over_stem_and_substring(models: list[Path]) -> None:
    cfg = Config()
    cfg.entry(str(models[2])).alias = "qwen3-8b"      # alias equals the prefix of another stem
    assert resolve_model("qwen3-8b", models, cfg) == models[2]


def test_exact_stem(models: list[Path]) -> None:
    assert resolve_model("Qwen3-14B-Q4_K_M", models, Config()) == models[1]


def test_derived_alias_matches_without_entry(models: list[Path]) -> None:
    cfg = Config()
    assert resolve_model("qwen3-14b-q4_k_m", models, cfg) == models[1]
    assert cfg.models == {}                            # resolution never mutates the config


def test_configured_alias(models: list[Path]) -> None:
    cfg = Config()
    cfg.entry(str(models[3])).alias = "tiny"
    assert resolve_model("tiny", models, cfg) == models[3]


def test_unique_substring_case_insensitive(models: list[Path]) -> None:
    assert resolve_model("MISTRAL", models, Config()) == models[3]
    assert resolve_model("3.1", models, Config()) == models[2]
    assert resolve_model("14b", models, Config()) == models[1]


def test_substring_matches_alias_too(models: list[Path]) -> None:
    cfg = Config()
    cfg.entry(str(models[3])).alias = "writer"
    assert resolve_model("writ", models, cfg) == models[3]


def test_ambiguous_lists_candidates(models: list[Path]) -> None:
    with pytest.raises(LookupError) as e:
        resolve_model("qwen3", models, Config())
    msg = str(e.value)
    assert "ambiguous" in msg and "qwen3-8b-q4_k_m" in msg and "qwen3-14b-q4_k_m" in msg
    assert "mistral" not in msg


def test_ambiguous_same_stem_in_two_dirs() -> None:
    ms = [Path("/a/m.gguf"), Path("/b/m.gguf")]
    cfg = Config()
    cfg.entry(str(ms[0])).alias, cfg.entry(str(ms[1])).alias = "x", "y"
    with pytest.raises(LookupError) as e:
        resolve_model("m", ms, cfg)
    assert "/a/m.gguf" in str(e.value) and "/b/m.gguf" in str(e.value)


def test_missing_lists_available(models: list[Path]) -> None:
    with pytest.raises(LookupError) as e:
        resolve_model("gemma", models, Config())
    msg = str(e.value)
    assert "no model matches 'gemma'" in msg and "mistral-7b-instruct" in msg


def test_missing_truncates_long_lists() -> None:
    ms = [Path(f"/m/model{i:02d}.gguf") for i in range(30)]
    with pytest.raises(LookupError) as e:
        resolve_model("zzz", ms, Config())
    assert "(18 more)" in str(e.value)


def test_no_models_and_empty_query() -> None:
    with pytest.raises(LookupError, match="no models found"):
        resolve_model("x", [], Config())
    with pytest.raises(LookupError, match="empty"):
        resolve_model("  ", _paths("a.gguf"), Config())


def test_aliases_avoid_configured_ones() -> None:
    ms = [Path("/a/m.gguf"), Path("/b/m.gguf")]
    cfg = Config()
    cfg.set_preset(str(ms[1]), Preset("custom", Profile()))      # /b/m.gguf owns alias "m"
    assert library.aliases_for(ms, cfg) == {ms[0]: "m-2", ms[1]: "m"}
    assert resolve_model("m", ms, cfg) == ms[1]


def test_adapter_discovery_uses_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Large arbitrary-named adapters and tiny adapters both stay out of base discovery."""
    from conftest import kv_str

    small = tmp_path / "delta.gguf"
    large = tmp_path / "custom.gguf"
    data = gguf_blob([kv_str("adapter.type", "lora"), kv_str("general.type", "adapter")])
    small.write_bytes(data)
    large.write_bytes(data + bytes(1024))
    monkeypatch.setattr(library, "MIN_MODEL_BYTES", len(data) + 1)
    assert discover_models([str(tmp_path)]) == []
    assert discover_models([str(tmp_path)], kind="lora") == [large, small]


def test_projectors_fit_the_model_width_and_same_name_comes_first(tmp_path: Path) -> None:
    """A projector of another width is hidden; the one shipped with the model leads."""
    from conftest import kv_str, kv_u32
    from llamactl.adapters import projectors_for
    from test_ui import _info

    def projector(file: str, name: str, width: int) -> Path:
        path = tmp_path / file
        path.write_bytes(gguf_blob([kv_str("general.architecture", "clip"),
                                    kv_str("general.type", "mmproj"), kv_str("general.name", name),
                                    kv_u32("clip.vision.projection_dim", width)]))
        return path

    other = projector("a-other.gguf", "x", 4096)
    mine = projector("b-mmproj.gguf", "m", 4096)
    projector("c-wrong.gguf", "m", 2048)
    found = projectors_for([str(tmp_path)], _info())       # n_embd 4096, name "m"
    assert [(c.path, c.match) for c in found] == [(mine, True), (other, False)]
    assert discover_models([str(tmp_path)]) == []


def test_drafts_share_the_vocabulary_generate_text_and_are_small(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only small text models with the target's vocabulary are offered, same family first."""
    from dataclasses import replace
    from conftest import kv_arr_str, kv_str, kv_u32
    from llamactl.adapters import drafts_for
    from test_ui import _info

    def model(file: str, family: str, tokenizer: str = "gpt2", extra: tuple = (),
              pad: int = 0) -> Path:
        path = tmp_path / file
        path.write_bytes(gguf_blob([kv_str("general.architecture", "qwen"),
                                    kv_str("general.basename", family),
                                    kv_str("tokenizer.ggml.model", tokenizer),
                                    kv_arr_str("tokenizer.ggml.tokens", ["a", "b", "c"]),
                                    *extra]) + bytes(pad))
        return path

    monkeypatch.setattr(library, "MIN_MODEL_BYTES", 1)
    target = model("target.gguf", "Qwen")
    other = model("a-other.gguf", "Other")
    same = model("b-same.gguf", "Qwen")
    model("c-wrong-vocab.gguf", "Qwen", tokenizer="llama")
    model("d-embed.gguf", "Qwen", extra=(kv_u32("qwen.pooling_type", 1),))
    model("e-big.gguf", "Qwen", pad=6000)                    # over half the target
    found = drafts_for([str(tmp_path)], replace(_info(), path=target, size=10_000))
    assert [(c.path, c.match) for c in found] == [(same, True), (other, False)]
