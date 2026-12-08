"""Verify tuning job transitions without starting llama-server."""
from collections.abc import Callable
from threading import Event
from time import monotonic, sleep

import pytest

from llamactl.config import Profile
from llamactl.measure import Measurement, WorkloadMeasurement
from llamactl.tuner import Candidate, TrialEvent, TuneResult
from llamactl.web.tuning import Benchmark, JobView, TuneJobs, TuneJobError


def test_tuning_requires_explicit_accept_and_can_cancel() -> None:
    """A benchmark can be kept, accepted once, or cancelled without committing a preset."""
    jobs = TuneJobs()
    started, finish = Event(), Event()
    accepted: list[TuneResult] = []
    measured = Measurement(ok=True, workloads=(WorkloadMeasurement("Short", prompt_tokens=12),))
    profile = Profile(ctx_size=8192)
    result = TuneResult("speed", Candidate(profile, 8192, "CPU"), measured, ok=True,
                        baseline=measured, baseline_profile=Profile(ctx_size=4096))

    def prepare() -> Benchmark:
        def search(progress: Callable[[TrialEvent], None], cancelled: Callable[[], bool]) -> TuneResult:
            progress(TrialEvent(1, 2, "start", "benchmark"))
            started.set()
            while not finish.wait(0.01) and not cancelled():
                pass
            return result
        return Benchmark(search, accepted.append)

    def wait_for(identifier: str, state: str) -> JobView:
        until = monotonic() + 2
        while monotonic() < until:
            snapshot = jobs.get(identifier)
            if snapshot is not None and snapshot["state"] == state:
                return snapshot
            sleep(0.01)
        pytest.fail(f"job did not reach {state}")

    try:
        job = jobs.start("demo", "speed", prepare)["id"]
        assert started.wait(2)
        progress = wait_for(job, "running")["progress"]
        assert progress is not None and progress["trial"] == 1
        with pytest.raises(TuneJobError):
            jobs.start("demo", "speed", prepare)
        jobs.action(job, "cancel")
        wait_for(job, "cancelled")
        assert not accepted
        finish.set()
        job = jobs.start("demo", "speed", prepare)["id"]
        ready = wait_for(job, "ready")
        candidate, baseline = ready["candidate"], ready["baseline"]
        assert candidate is not None and candidate["workloads"][0]["label"] == "Short"
        assert baseline is not None and baseline["context"] == 4096 and not accepted
        assert jobs.action(job, "keep")["state"] == "kept" and not accepted
        job = jobs.start("demo", "speed", prepare)["id"]
        wait_for(job, "ready")
        assert jobs.action(job, "accept")["state"] == "accepted" and accepted == [result]
        with pytest.raises(TuneJobError):
            jobs.action(job, "accept")
        job = jobs.start("demo", "speed", lambda: Benchmark(
            lambda _progress, _cancel: TuneResult("speed", None, None), accepted.append))["id"]
        wait_for(job, "failed")
        with pytest.raises(TuneJobError):
            jobs.action(job, "accept")
        assert accepted == [result]
    finally:
        jobs.close()
