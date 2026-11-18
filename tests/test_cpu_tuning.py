"""CPU-only execution cannot inherit GPU capacity or offload during tuning."""
from __future__ import annotations

from dataclasses import replace

import pytest

from llamactl import actions, planner
from llamactl.calibration import Calibration
from llamactl.command import CPU_ONLY_OPTIONS, build_command, effective_profile, preset_items
from llamactl.config import Config, Profile
from llamactl.goals import TuningGoals
from llamactl.intents import by_key
from test_tuner import Scripted, _host, _info, ok


def test_cpu_profile_roundtrip_and_both_launch_formats_disable_offload() -> None:
    """CPU-only isolation survives saving and applies to standalone and gateway launches.

    Returns:
        None.
    """
    profile = Profile.from_dict(Profile(cpu_only=True, gpu_layers="all", device="CUDA0",
                                        n_cpu_moe=7, override_tensor="x=CUDA0").to_dict())
    effective = effective_profile(profile)
    assert effective.gpu_layers == "0" and effective.device == "none" and effective.fit == "off"
    assert effective.n_cpu_moe == 0 and effective.override_tensor == ""
    argv = build_command(Config(), "/fake/model.gguf", profile, 8080)
    assert argv[argv.index("-ngl") + 1] == "0" and argv[argv.index("-dev") + 1] == "none"
    items = dict(preset_items(profile))
    assert items["n-gpu-layers"] == "0" and items["device"] == "none"
    assert all(items[key] == value for key, value in CPU_ONLY_OPTIONS)
    assert "--no-op-offload" in argv and "--no-kv-offload" in argv
    assert not Profile().cpu_only
    host = _host()
    budget = planner.estimate_budget(_info(1e9, 4, 1, 32768), profile, host)
    assert budget.cpu_only and not budget.fits_vram(host)
    assert planner.verdict(budget, host) == "CPU"
    default, _ = actions.tuning_profile(Config(), _info(1e9, 4, 1, 32768),
                                         host.for_cpu(), by_key["chat"])
    assert default.cpu_only


def test_cpu_search_on_gpu_host_uses_ram_and_never_returns_to_gpu() -> None:
    """GPU free memory and headroom cannot affect a CPU search or its calibration backend.

    Returns:
        None.
    """
    host, info = _host(), _info(1e9, 4, 1, 32768)
    host.gpus = [replace(device, free=0) for device in host.gpus]
    runner = Scripted(lambda profile: ok(vram=0, effective_tps=25))
    base = Profile(cpu_only=True, ctx_size=4096, parallel=1, threads=3)
    result = actions.search_tune(Config(), info, host, by_key["chat"], runner, Calibration(),
                                base=base, goals=TuningGoals(max_context=8192))
    assert result.ok and all(trial.backend == "cpu" for trial in result.trials)
    assert all(p.cpu_only and p.gpu_layers == "0" and p.device == "none"
               and p.fit == "off" and p.n_cpu_moe == 0 for p in runner.profiles)
    assert host.gpus and host.vram_free == 0  # detected host was not mutated
    assert result.best.profile.cpu_only
    tiny = replace(host, ram_free=int(.1e9))          # other processes hold the RAM
    with pytest.raises(actions.ActionError, match="free RAM"):
        actions.search_tune(Config(), info, tiny, by_key["chat"], runner, Calibration(), base=base)


def test_cpu_mode_refuses_extra_gpu_overrides() -> None:
    """Free-form flags cannot silently re-enable projector, draft or compute offload.

    Returns:
        None.
    """
    for extra in ("--device-draft CUDA0", "--op-offload", "--mmproj-device CUDA0"):
        with pytest.raises(ValueError, match="CPU-only mode"):
            effective_profile(Profile(cpu_only=True, extra_args=extra))
