"""Reviewed model settings, baseline measurements and optimizer permissions."""
from __future__ import annotations

import pytest

from llamactl import actions, tuner
from llamactl.calibration import Calibration
from llamactl.config import Config, Preset, Profile
from llamactl.goals import TuningGoals, TuningPolicy
from llamactl.intents import by_key
from test_tuner import Scripted, _host, _info, ok


def test_matching_preset_and_draft_seed_every_trial_without_mutating_config() -> None:
    """A reviewed draft survives tuning, and the active sibling preset stays separate.

    Returns:
        None.
    """
    info, host, cfg = _info(1e9, 4, 1, 65536), _host(), Config()
    saved = Profile(ctx_size=8192, parallel=2, threads=3, threads_batch=5,
                    cache_type_k="q4_0", cache_type_v="q4_0", flash_attn="on",
                    batch_size=256, ubatch_size=64, temp=.4, extra_args="--jinja")
    cfg.set_preset(str(info.path), Preset("chat", saved, "edited"))
    cfg.set_preset(str(info.path), Preset("agent", Profile(temp=.9)), activate=True)
    base, source = actions.tuning_profile(cfg, info, host, by_key["chat"])
    assert base == saved and base is not saved and "Saved chat" in source
    draft = base.merged(batch_size=512)
    runner = Scripted(lambda profile: ok(vram=2, effective_tps=25))
    result = actions.search_tune(cfg, info, host, by_key["chat"], runner, Calibration(),
                                goals=TuningGoals(max_context=16384), base=draft,
                                policy=TuningPolicy(False, False, False))
    assert result.ok and result.baseline_profile == draft
    assert runner.profiles[0] == draft and result.baseline is result.trials[0].measurement
    assert len({tuner.profile_key(p) for p in runner.profiles}) == len(runner.profiles)
    assert all(p.parallel == 2 and p.threads == 3 and p.threads_batch == 5
               and p.cache_type_k == "q4_0" and p.batch_size == 512
               and p.temp == .4 and p.extra_args == "--jinja" for p in runner.profiles)
    assert result.best.ctx_per_slot == 16384
    assert cfg.preset(str(info.path), "chat").profile.batch_size == 256
    assert cfg.models[str(info.path)].active == "agent"


def test_missing_target_uses_new_plan_instead_of_active_sibling() -> None:
    """New purposes use planned defaults and explicitly resolve automatic allocations.

    Returns:
        None.
    """
    info, cfg = _info(1e9, 4, 1, 65536), Config(default_profile=Profile(temp=.2))
    cfg.set_preset(str(info.path), Preset("agent", Profile(temp=.9)))
    profile, source = actions.tuning_profile(cfg, info, _host(), by_key["chat"])
    assert profile.temp == .2 and profile.ctx_size > 0 and profile.parallel == 1
    assert "No chat preset" in source


def test_baseline_can_remain_winner_when_replanning_is_slower() -> None:
    """A passing existing configuration cannot be displaced by a failing candidate.

    Returns:
        None.
    """
    base = Profile(ctx_size=8192, parallel=1, threads=3)
    runner = Scripted(lambda p: ok(vram=2, effective_tps=30 if p.threads == 3 else 5))
    result = tuner.tune(by_key["chat"], _info(1e9, 4, 1, 32768), _host(), base, runner,
                        goals=TuningGoals(max_context=8192), baseline=True, max_trials=3)
    assert runner.profiles[0] == base
    assert result.ok and result.best.profile == base and result.measurement.effective_tps == 30


def test_baseline_outside_ceiling_does_not_bound_another_configuration() -> None:
    """An oversized baseline is compared, but cannot win outside the selected ceiling.

    Returns:
        None.
    """
    base = Profile(ctx_size=65536, parallel=1)
    runner = Scripted(lambda p: ok(vram=2, effective_tps=5 if p.ctx_size > 8192 else 30))
    result = tuner.tune(by_key["chat"], _info(1e9, 4, 1, 65536), _host(), base, runner,
                        goals=TuningGoals(max_context=8192), baseline=True)
    assert runner.profiles[0].ctx_size == 65536
    assert result.ok and result.best.ctx_per_slot == 8192
    assert result.baseline.effective_tps == 5


def test_identical_baseline_is_reused_and_counts_toward_budget() -> None:
    """No duplicate launch is needed when the reviewed profile equals the next plan.

    Returns:
        None.
    """
    info, host, cfg = _info(1e9, 4, 1, 32768), _host(), Config()
    goals = TuningGoals(max_context=8192)
    base, _ = actions.tuning_profile(cfg, info, host, by_key["chat"], goals=goals)
    runner = Scripted(lambda p: ok(vram=2, effective_tps=30))
    result = actions.search_tune(cfg, info, host, by_key["chat"], runner, Calibration(),
                                goals=goals, base=base, trials=1)
    assert result.ok and len(runner.profiles) == 1 and len(result.trials) == 1


@pytest.mark.parametrize("extra", ["--ctx-size 8192", "-np 2", "--gpu-layers 2",
                                   "--no-cont-batching", "--model other.gguf", "--api-key secret"])
def test_conflicting_extras_refused_before_any_launch(extra: str) -> None:
    """Free-form overrides cannot make the benchmark differ from reviewed settings.

    Args:
        extra: Conflicting launch arguments.

    Returns:
        None.
    """
    info, runner = _info(1e9, 4, 1, 32768), Scripted(lambda p: ok())
    with pytest.raises(actions.ActionError):
        actions.search_tune(Config(), info, _host(), by_key["chat"], runner, Calibration(),
                            base=Profile(ctx_size=8192, parallel=1, extra_args=extra), force=True)
    assert runner.profiles == []


def test_tensor_overrides_require_fixed_placement() -> None:
    """Manual placement stays available when the user disables automatic placement.

    Returns:
        None.
    """
    profile = Profile(override_tensor="ffn_down_exps=CPU")
    assert actions.tune_refusal(Config(), "/m", "chat", base=profile)
    assert actions.tune_refusal(Config(), "/m", "chat", base=profile,
                                policy=TuningPolicy(placement=False)) is None
