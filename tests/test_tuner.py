"""Tuner search: candidate stepping, scoring, progress/cancel, saving, preflight (fake Runner)."""
from __future__ import annotations

import dataclasses
import json
import statistics
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest

from llamactl import intents, planner
from llamactl.calibration import Calibration, Trial
from llamactl.config import Config, Preset, Profile
from llamactl.goals import TuningGoals
from llamactl.gguf import ModelInfo
from llamactl.hardware import Device, Host
from llamactl.measure import ERR_ARGS, ERR_OOM, Measurement
from llamactl import actions
from llamactl.tuner import (HOW_CTX_DOWN, HOW_KV_Q8, HOW_MOE_BACK, HOW_MORE_RAM, HOW_PLAN,
                            HOW_SPILL, HOW_THREADS, Candidate, SearchSpace, TrialEvent,
                            TuneResult, oversize_note, preflight, slow_prompt_note, tune)

GB = 1e9


def _info(size: float, n_layer: int, n_head_kv: int, ctx: int, path: str = "m.gguf",
          pooling: int = -1, n_embd: int = 4096, head_dim: int = 128) -> ModelInfo:
    return ModelInfo(path=Path(path), size=int(size), architecture="x", name="m", n_layer=n_layer,
                     n_embd=n_embd, n_head=32, n_head_kv=n_head_kv, head_dim_k=head_dim,
                     head_dim_v=head_dim, ctx_train=ctx, expert_count=0, file_type=0, sharded=1,
                     parameter_count=0, pooling_type=pooling)


def _host(vram_gb: float = 16, ram_gb: float = 24, threads: int = 16) -> Host:
    gpus = [Device.of("CUDA0", "G0", int(vram_gb * GB), int(vram_gb * GB))] if vram_gb else []
    return Host(gpus=gpus, ram_total=int(ram_gb * GB), ram_free=int(ram_gb * GB),
                cpu_threads=threads, cpu_cores=8)


def ok(vram: float = 9.0, gen: float = 50.0, prompt: float = 1000.0, **kw) -> Measurement:
    kw.setdefault("effective_tps", gen / 2)      # passes the default 20 TPS floor at gen 50
    return Measurement(ok=True, vram_used=int(vram * GB), gen_tps=gen, prompt_tps=prompt,
                       load_s=5.0, at="2026-11-09T10:00:00+00:00", build="b1", **kw)


def oom() -> Measurement:
    return Measurement(error=f"{ERR_OOM}: cudaMalloc failed", build="b1")


class Scripted:
    """A Runner whose answers come from a function of the profile; records every call."""

    def __init__(self, answer: Callable[[Profile], Measurement]) -> None:
        self.answer, self.profiles = answer, []

    def measure(self, model: Path, profile: Profile, cancel=None) -> Measurement:
        self.profiles.append(profile)
        return self.answer(profile)

    @property
    def shape(self) -> list[tuple[int, str, str]]:
        """(ctx_size, cache type, gpu_layers) per call."""
        return [(p.ctx_size, p.cache_type_k, p.gpu_layers) for p in self.profiles]


@pytest.fixture
def dense8b() -> ModelInfo:
    return _info(8.5e9, 32, 8, 131072)


@pytest.fixture
def dense27b() -> ModelInfo:
    return _info(12e9, 64, 8, 131072, n_embd=5120)


def _run(intent: str, info: ModelInfo, host: Host, runner: Scripted, **kw) -> TuneResult:
    return tune(intents.by_key[intent], info, host, Profile(), runner, **kw)


def test_android_tune_trials_vary_decode_and_batch_threads_independently() -> None:
    """An opted-in CPU tune compares eligible thread counts without changing context."""
    info = _info(1e9, 12, 4, 8192)
    host = Host(android=True, cpu_available=6, cpu_performance=2, cpu_threads=8,
                cpu_cores=8, ram_total=8 << 30, ram_free=6 << 30)
    cfg = Config(android_optimizations=True)
    base = Profile(ctx_size=4096, parallel=1, threads=2, threads_batch=6, cpu_only=True)
    runner = Scripted(lambda p: ok(0, gen=60 if (p.threads, p.threads_batch) == (3, 2) else
                                   55 if p.threads == 3 else 50))
    result = actions.search_tune(cfg, info, host, intents.by_key["speed"], runner, Calibration(),
                                 trials=8, base=base, goals=TuningGoals(max_context=4096))
    counts = [(p.threads, p.threads_batch) for p in runner.profiles]
    assert counts[0] == (2, 6) and (3, 6) in counts and (3, 2) in counts
    assert all(0 < decode <= 6 and 0 < batch <= 6 for decode, batch in counts)
    assert all(p.ctx_size == 4096 for p in runner.profiles)
    assert result.best is not None and result.best.profile.threads_batch == 2


# --------------------------------------------------------------------------- stepping down



def test_step_down_candidates_directly(dense8b: ModelInfo) -> None:
    host = _host()
    space = SearchSpace(intents.by_key["chat"], dense8b, host)
    c = space.from_plan(planner.plan(space.intent, dense8b, host, Profile()))
    seq = [c]
    while (n := space.down(seq[-1])) is not None:
        seq.append(n)
    assert [x.how for x in seq] == [HOW_PLAN, HOW_CTX_DOWN, HOW_KV_Q8, HOW_SPILL]
    assert [x.ctx_per_slot for x in seq] == [16384, 8192, 8192, 8192]
    assert seq[2].profile.cache_type_v == "q8_0" and seq[2].profile.flash_attn == "on"
    assert seq[3].verdict == "GPU+CPU"


def test_no_q8_step_for_speed_and_no_spill_without_second_pool(dense8b: ModelInfo) -> None:
    host = _host()
    speed = SearchSpace(intents.by_key["speed"], dense8b, host)
    c = speed.from_plan(planner.plan(speed.intent, dense8b, host, Profile()))
    assert [x.how for x in _chain(speed, c)] == [HOW_PLAN, HOW_SPILL]   # 8192 -> 4096 -> ...
    uni = _host()
    uni.gpus = [Device.of("Metal", "M", int(16 * GB), int(16 * GB))]
    uni.unified = True
    sp = SearchSpace(intents.by_key["chat"], dense8b, uni)
    c = sp.from_plan(planner.plan(sp.intent, dense8b, uni, Profile()))
    assert HOW_SPILL not in [x.how for x in _chain(sp, c)]


def _chain(space: SearchSpace, first: Candidate) -> list[Candidate]:
    """Distinct step kinds on the way down (ctx steps collapsed)."""
    out, cur = [first], first
    while (n := space.down(cur)) is not None:
        if n.how != HOW_CTX_DOWN:
            out.append(n)
        cur = n
    return out


def test_failure_that_is_not_about_memory_stops_at_one_trial(dense8b: ModelInfo) -> None:
    runner = Scripted(lambda p: Measurement(error=f"{ERR_ARGS}: -fit"))
    r = _run("chat", dense8b, _host(), runner)
    assert len(runner.profiles) == 1 and not r.ok and r.best is None and r.measurement is None
    assert len(r.trials) == 1 and "unknown argument" in r.message

    runner = Scripted(lambda p: Measurement(error="load failed: unknown model architecture"))
    assert len(_run("chat", dense8b, _host(), runner).trials) == 1













def test_never_repeats_an_identical_profile(dense27b: ModelInfo) -> None:
    host = _host(16, threads=16)
    runner = Scripted(lambda p: ok(14))
    _run("agent", dense27b, host, runner, max_trials=10)
    keys = [json.dumps(p.to_dict(), sort_keys=True) for p in runner.profiles]
    assert len(keys) == len(set(keys))



def test_trial_cap(dense8b: ModelInfo) -> None:
    runner = Scripted(lambda p: oom())
    assert len(_run("chat", dense8b, _host(), runner, max_trials=2).trials) == 2
    runner = Scripted(lambda p: oom())
    r = _run("chat", dense8b, _host(), runner, max_trials=0)
    assert runner.profiles == [] and not r.ok and r.trials == []


# --------------------------------------------------------------------------- scoring

def _cand(space: SearchSpace, ctx: int, kv: str = "f16") -> Candidate:
    prof = Profile(ctx_size=ctx, parallel=1, cache_type_k=kv, cache_type_v=kv)
    return space.candidate(prof, HOW_PLAN)







def test_plan_that_cannot_fit_is_not_launched(dense8b: ModelInfo) -> None:
    runner = Scripted(lambda p: ok())
    r = _run("chat", _info(80e9, 80, 8, 131072), _host(6, ram_gb=16), runner)
    assert not r.ok and r.trials == [] and runner.profiles == []
    assert "does not fit" in r.message


# --------------------------------------------------------------------------- trials, progress, cancel

def test_trials_record_the_uncalibrated_estimate(dense8b: ModelInfo) -> None:
    """The factor must never compound: estimated_total is Budget.raw_total()."""
    cal = Calibration([Trial("/x", 1.0, "chat", {}, 1000, "GPU", "cuda",
                             Measurement(ok=True, vram_used=1400))])
    assert cal.factor("cuda") == pytest.approx(1.4)
    host = _host()
    runner = Scripted(lambda p: ok(10))
    r = _run("chat", dense8b, host, runner, calibration=cal)
    t = r.trials[0]
    raw = planner.estimate_budget(dense8b, runner.profiles[0], host).raw_total()
    plan = planner.plan(intents.by_key["chat"], dense8b, host, Profile(), calibration=cal)
    assert t.estimated_total == raw and plan.budget.total() == round(raw * 1.4)
    assert (t.model, t.intent, t.backend, t.verdict) == ("m.gguf", "chat", "cuda", "GPU")
    assert t.profile == runner.profiles[0].to_dict() and t.measurement == r.measurement


def test_trial_carries_the_model_mtime(tmp_path: Path, dense8b: ModelInfo) -> None:
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")
    info = _info(8.5e9, 32, 8, 131072, path=str(f))
    r = _run("chat", info, _host(), Scripted(lambda p: ok()))
    assert r.trials[0].mtime == f.stat().st_mtime and r.trials[0].model == str(f)



def test_cancel_between_trials(dense27b: ModelInfo) -> None:
    runner = Scripted(lambda p: ok(11))            # would step up to 16384 next
    polled: list[int] = []

    def cancel() -> bool:
        polled.append(len(runner.profiles))
        return len(runner.profiles) >= 1           # after the first trial

    r = _run("chat", dense27b, _host(16), runner, cancel=cancel, max_trials=10)
    assert len(runner.profiles) == 1 and polled == [0, 1]
    assert r.cancelled and r.ok and r.message.startswith("cancelled; ")
    assert r.best.ctx_per_slot == 8192


def test_cancel_before_anything_ran(dense8b: ModelInfo) -> None:
    runner = Scripted(lambda p: ok())
    r = _run("chat", dense8b, _host(), runner, cancel=lambda: True)
    assert runner.profiles == [] and r.cancelled and not r.ok
    assert r.message == "cancelled before any trial ran"


def test_keyboard_interrupt_keeps_the_trials_so_far(dense27b: ModelInfo) -> None:
    calls: list[Profile] = []

    def answer(p: Profile) -> Measurement:
        calls.append(p)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return ok(11)

    r = _run("chat", dense27b, _host(16), Scripted(answer), max_trials=10)
    assert len(calls) == 2 and len(r.trials) == 1       # the interrupted trial is dropped
    assert r.cancelled and r.ok and r.message.startswith("cancelled; ")


def test_keyboard_interrupt_in_the_first_trial(dense8b: ModelInfo) -> None:
    def answer(p: Profile) -> Measurement:
        raise KeyboardInterrupt

    r = _run("chat", dense8b, _host(), Scripted(answer))
    assert r.cancelled and not r.ok and r.trials == []
    assert r.message == "cancelled before any trial ran"






def test_tune_then_calibrate_feeds_the_next_plan(isolated: SimpleNamespace,
                                                 dense8b: ModelInfo) -> None:
    host = _host()
    est = planner.plan(intents.by_key["chat"], dense8b, host, Profile()).budget.raw_total()
    runner = Scripted(lambda p: ok(est * 1.2 / GB))
    r = _run("chat", dense8b, host, runner)
    cal = Calibration()
    actions.record_tune(r, cal)
    ratios = [ratio for t in r.trials if (ratio := t.ratio()) is not None]
    assert ratios and Calibration.load().factor("cuda") == pytest.approx(
        statistics.median(ratios), rel=1e-3)


# --------------------------------------------------------------------------- preflight

def _plan(info: ModelInfo, host: Host, intent: str = "chat"):
    return planner.plan(intents.by_key[intent], info, host, Profile())


def test_preflight_ok_and_refusals(dense8b: ModelInfo, dense27b: ModelInfo) -> None:
    host = _host()
    plan = _plan(dense8b, host)
    assert preflight(plan, host) is None
    busy = _host()
    busy.gpus = [Device.of("CUDA0", "G0", int(16 * GB), int(4 * GB))]          # another model loaded
    msg = preflight(plan, busy)
    assert msg and "free VRAM" in msg and "4.0 GB" in msg and "unload" in msg
    # a small shortfall is tolerated: the estimate is not exact
    need = plan.budget.total()
    almost = _host()
    almost.gpus = [Device.of("CUDA0", "G0", int(16 * GB), int(need * 0.95))]
    assert preflight(plan, almost) is None


def test_preflight_by_verdict(dense27b: ModelInfo) -> None:
    host = _host()
    spill = _plan(dense27b, host, "agent")
    assert spill.verdict == "GPU+CPU" and preflight(spill, host) is None
    low = _host()
    low.ram_free = int(2 * GB)                          # other processes hold the memory
    low.gpus = [Device.of("CUDA0", "G0", int(16 * GB), int(6 * GB))]
    assert "free VRAM + RAM" in preflight(spill, low) and "held by other" in preflight(spill, low)
    small = _host(ram_gb=2)                             # the baseline is bigger than the machine
    assert preflight(spill, small) is None and "steps down" in oversize_note(spill, small)
    cpu = _host(0)
    cplan = _plan(_info(4e9, 32, 8, 8192), cpu)
    assert cplan.verdict == "CPU" and preflight(cplan, cpu) is None
    cpu.ram_free = int(2 * GB)
    assert "free RAM" in preflight(cplan, cpu)
    no = _plan(_info(80e9, 80, 8, 131072), _host(6, ram_gb=16))
    assert no.verdict == "NO" and "more than this machine has" in preflight(no, _host(6, ram_gb=16))


def test_a_trial_cancelled_in_flight_is_neither_recorded_nor_stepped_down_from(
        dense27b: ModelInfo) -> None:
    from llamactl.measure import ERR_CANCELLED

    runner = Scripted(lambda p: Measurement(error=f"{ERR_CANCELLED}: stopped while loading"))
    events: list = []
    r = _run("chat", dense27b, _host(16), runner, progress=events.append, cancel=lambda: False,
             max_trials=10)
    assert len(runner.profiles) == 1                    # no step-down trial followed
    assert r.cancelled and not r.ok and r.trials == []
    assert [e.phase for e in events] == ["start", "done"] and events[1].measurement.cancelled


def test_cancel_callable_is_handed_to_the_runner(dense8b: ModelInfo) -> None:
    seen: list = []

    class Spy(Scripted):
        def measure(self, model, profile, cancel=None):
            seen.append(cancel)
            return super().measure(model, profile, cancel)

    cancel = lambda: False  # noqa: E731
    _run("chat", dense8b, _host(), Spy(lambda p: ok()), cancel=cancel)
    assert seen and all(c is cancel for c in seen)


def _moe48() -> ModelInfo:
    return dataclasses.replace(_info(12e9, 48, 4, 262144), expert_count=128,
                               expert_bytes=tuple([int(0.2e9)] * 48), dense_bytes=int(2e9))


def test_moe_out_of_memory_moves_experts_to_ram_and_explains_the_split() -> None:
    """The plan runs out of memory; experts move to RAM in big steps until one fits."""
    def answer(p: Profile) -> Measurement:
        return oom() if p.n_cpu_moe < 13 else ok(14.3, gen=60 - p.n_cpu_moe)

    events: list[TrialEvent] = []
    runner = Scripted(answer)
    r = tune(intents.by_key["agent"], _moe48(), _host(16), Profile(), runner,
             goals=TuningGoals(max_context=32768, min_effective_tps=10), progress=events.append)
    assert [p.n_cpu_moe for p in runner.profiles] == [1, 7, 13, 13]    # +6, +6, threads
    assert HOW_MORE_RAM in [e.summary.split(":")[0] for e in events]
    assert runner.profiles[-1].threads == 16                           # the threads variant
    assert r.ok and r.best.profile.n_cpu_moe == 13
    assert "1 ran out of memory; 7 ran out of memory" in r.why


def test_moe_split_with_slack_moves_experts_back_to_the_gpu() -> None:
    """After the context search, measured slack brings expert layers back to the GPU."""
    def answer(p: Profile) -> Measurement:
        vram = 15.4 - 0.2 * p.n_cpu_moe             # each layer in RAM frees 0.2 GB
        return oom() if vram > 15 else ok(vram, gen=60 - p.n_cpu_moe)

    runner = Scripted(answer)
    r = tune(intents.by_key["agent"], _moe48(), _host(16), Profile(), runner,
             goals=TuningGoals(max_context=32768, min_effective_tps=10))
    assert [p.n_cpu_moe for p in runner.profiles][:3] == [1, 7, 5]     # oom, fits, back to 5
    assert r.ok and r.best.how == HOW_MOE_BACK and r.best.profile.n_cpu_moe == 5


def test_slow_prompt_note_fires_only_for_ram_moe_work(dense8b: ModelInfo) -> None:
    """The lighter-suite hint applies to MoE models with work planned off the GPU."""
    moe = dataclasses.replace(dense8b, expert_count=8)
    assert slow_prompt_note(moe, Profile(n_cpu_moe=4), "normal")
    assert slow_prompt_note(moe, Profile(gpu_layers="auto"), "full")
    assert not slow_prompt_note(moe, Profile(n_cpu_moe=4), "quick")
    assert not slow_prompt_note(moe, Profile(gpu_layers="all"), "normal")
    assert not slow_prompt_note(dense8b, Profile(n_cpu_moe=4), "normal")


def test_spill_check_ignores_faster_trials_at_a_smaller_context(dense8b: ModelInfo) -> None:
    """A smaller context is expected to be faster; only a larger one is evidence of a spill."""
    space = SearchSpace(intents.by_key["agent"], dense8b, _host(24))
    small, large = _cand(space, 8192), _cand(space, 65536)
    history = [(small, ok(10, gen=90.0)), (large, ok(12, gen=20.0))]
    assert space.reject_reason(large, history[1][1], history) == ""
    assert space.reject_reason(small, ok(10, gen=20.0), [(large, ok(12, gen=90.0))]).startswith("spilled")
