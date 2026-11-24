"""Optimal settings: the largest context that keeps the generation floor."""
from __future__ import annotations

from dataclasses import replace

from llamactl import intents, optimal
from llamactl.config import Profile
from test_planner import _gpu_host, _info


def _moe():
    """A 20 GB MoE (256 experts, 8 routed) that only fits a 16 GB card with experts in RAM."""
    info = _info(20e9, 40, 4, 262144, experts=256)
    return replace(info, expert_used=8, dense_bytes=int(2e9), expert_bytes=(int(0.45e9),) * 40)


def test_cpu_fraction_and_speed_fall_with_experts_in_ram() -> None:
    info, host = _moe(), _gpu_host(16.0)
    on_gpu = optimal.speed_of(info, Profile(), host).tps
    split = optimal.speed_of(info, Profile(n_cpu_moe=30), host).tps
    assert optimal.cpu_fraction(info, Profile()) == 0 and optimal.cpu_fraction(info, Profile(n_cpu_moe=30)) > 0.1
    assert split < on_gpu


def test_higher_floor_never_gives_a_larger_context() -> None:
    info, host = _moe(), _gpu_host(16.0)
    agent = intents.by_key["agent"]
    low = optimal.recommend(info, host, agent, Profile(), 10, None, floor=1)
    high = optimal.recommend(info, host, agent, Profile(), 10, None, floor=5000)
    assert low.met and low.ctx_per_slot >= high.ctx_per_slot
    assert not high.met and any("tok/s" in w for w in high.warnings)
    assert [s.title for s in low.steps][0] == "Goal" and low.steps[-1].title == "Expected speed"
