"""Focused regression checks for cache estimates and configuration explanations."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from conftest import MINI_KVS, gguf_blob, kv_arr_i32, kv_str, kv_u32
from fakes import make_info
from llamactl.cache import CacheLayout
from llamactl.calibration import Calibration, Trial
from llamactl.command import extra_setting_overrides
from llamactl.config import Preset, Profile
from llamactl.gguf import ModelInfoCache, read_model_info
from llamactl.goals import TuningGoals
from llamactl.guidance import context_guidance, measurement_guidance, runtime_allocation
from llamactl.intents import by_key
from llamactl.measure import Measurement, WorkloadMeasurement
from llamactl.modelrows import speed_label
from llamactl.planner import estimate_budget
from llamactl.tuner import logged_kv_bytes
from fakes import make_host


def test_gguf_retains_cache_layout_and_source_through_disk_cache(tmp_path: Path) -> None:
    """Old caches refresh and per-layer metadata survives a new cache round trip.

    Args:
        tmp_path: Isolated scratch directory.

    Returns:
        None.
    """
    model = tmp_path / "model.gguf"
    model.write_bytes(gguf_blob(MINI_KVS + [
        kv_arr_i32("testarch.attention.head_count_kv", [2, 0, 2, 0]),
        kv_u32("testarch.full_attention_interval", 2),
        kv_str("general.source.url", "https://example.org/model"),
    ]))
    info = read_model_info(model)
    cache = ModelInfoCache(tmp_path / "cache.json")
    cache.put(info)
    restored = ModelInfoCache(cache.cache_file).get(model)
    assert restored == info
    assert restored.memory_metadata["attention.head_count_kv"] == [2, 0, 2, 0]
    assert restored.source_url == "https://example.org/model"


def test_hybrid_context_cost_excludes_recurrent_layers_and_keeps_state() -> None:
    """A 33-layer hybrid has eight attention caches, plus context-independent state.

    Returns:
        None.
    """
    info = replace(make_info(), architecture="qwen35", n_layer=33, n_head_kv=4,
                   head_dim_k=256, head_dim_v=256, memory_metadata={
                       "full_attention_interval": 4, "ssm.inner_size": 4096,
                       "ssm.state_size": 128, "ssm.conv_kernel": 4, "ssm.group_count": 16})
    small = estimate_budget(info, Profile(ctx_size=8192, parallel=1), make_host())
    large = estimate_budget(info, Profile(ctx_size=16384, parallel=1), make_host())
    assert large.kv - small.kv == 8 * 4 * (256 + 256) * 2 * 8192
    assert small.kv > small.kv_attention > 0
    assert "8 of 33" in small.cache_description and "f32 state" in small.cache_description


def test_window_and_shared_layers_do_not_allocate_full_context() -> None:
    """Window limits and shared KV change capacity; --swa-full restores full windows.

    Returns:
        None.
    """
    info = replace(make_info(), architecture="gemma3", n_layer=6, memory_metadata={
        "attention.sliding_window": 1024, "attention.shared_kv_layers": 1})
    profile = Profile(ctx_size=16384, parallel=1)
    limited = CacheLayout(info).estimate(profile)
    full = CacheLayout(info).estimate(profile.merged(extra_args="--swa-full"))
    assert limited.attention < full.attention
    assert full.attention == 5 * 8 * (128 + 128) * 2 * 16384
    assert "1 layers reuse" in limited.description


def test_mla_uses_stored_latent_dimensions_instead_of_expanded_heads() -> None:
    """MLA key_length_mla describes attention heads, not the stored latent row.

    Returns:
        None.
    """
    info = replace(make_info(), n_head_kv=1, head_dim_k=576, memory_metadata={
        "attention.key_length_mla": 192, "attention.value_length_mla": 128})
    cache = CacheLayout(info).estimate(Profile(ctx_size=4096))
    assert cache.attention == 32 * 576 * 2 * 4096
    assert "K-only" in cache.description


def test_cache_log_comparison_ignores_duplicate_summary_and_survives_json(tmp_path: Path) -> None:
    """Per-device KV buffers sum once and architecture discrepancy data is persisted.

    Args:
        tmp_path: Isolated scratch directory.

    Returns:
        None.
    """
    log = tmp_path / "trial.log"
    log.write_text("llama_kv_cache: CUDA0 KV buffer size = 10.00 MiB\n"
                   "llama_kv_cache: CPU KV buffer size = 2.00 MiB\n"
                   "llama_kv_cache: size = 12.00 MiB\n")
    used = logged_kv_bytes(log)
    assert used == 12 * 1024 ** 2
    trial = Trial("synthetic", 1, "chat", {}, 1, "GPU", "cuda",
                  Measurement(ok=True, kv_bytes=used), "qwen35", 8 * 1024 ** 2)
    restored = Trial.from_dict(trial.to_dict())
    assert restored == trial
    assert "1.50×" in Calibration([restored]).kv_warning("qwen35")
    assert Calibration([restored]).kv_warning("other") == ""


@pytest.mark.parametrize("ceiling,expected", [(0, "32,768"), (65536, "65,536"),
                                            (262144, "capped by GGUF")])
def test_context_guidance_resolves_draft_and_inherited_bounds(ceiling: int, expected: str) -> None:
    """Purpose inheritance and explicit goals remain separate from metadata limits.

    Args:
        ceiling: Draft context goal.
        expected: Resolved explanation fragment.

    Returns:
        None.
    """
    info = make_info(ctx_train=131072)
    assert expected in context_guidance(info, by_key["chat"], TuningGoals(max_context=ceiling))


def test_speed_labels_and_coverage_distinguish_streaming_from_effective() -> None:
    """A fast decoder cannot be mistaken for a passing effective-output benchmark.

    Returns:
        None.
    """
    w = WorkloadMeasurement("95%", 2048, 128, 8, 500, 30, 50000, 3)
    measured = Measurement(ok=True, gen_tps=30, effective_tps=16,
                           workloads=(w,), benchmark_level="full")
    assert speed_label(Preset("chat", Profile(), "tuned", measured)) == "16.0 effective TPS"
    text = measurement_guidance(Measurement.from_dict(measured.to_dict()))
    assert "30.0 TPS" in text and "52,048" in text and "1 active" in text
    assert "3 sample" in text and "128 output" in text
    assert "generation TPS" in speed_label(Preset(
        "chat", Profile(), "tuned", Measurement(ok=True, gen_tps=30)))


def test_runtime_and_extra_argument_guidance_preserve_scope_and_mask_keys() -> None:
    """Runtime summaries use captured settings and argument conflicts identify visible fields.

    Returns:
        None.
    """
    assert "8,192 tokens/request" in runtime_allocation("ctx-size = 32768\nparallel = 4")
    assert "not captured" in runtime_allocation("")
    assert extra_setting_overrides(Profile(extra_args="--ctx-size 4096 --api-key secret")) == {
        "Context size": "4096", "API key": "Set"}
