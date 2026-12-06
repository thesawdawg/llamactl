"""Manage one local benchmark and hold its result until an explicit decision."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from math import isfinite
from secrets import token_hex
from threading import Event, Lock, Thread
from typing import Literal, TypedDict

from ..config import Profile
from ..measure import Measurement
from ..tuner import TrialEvent, TuneResult

State = Literal["running", "cancelling", "cancelled", "ready", "failed", "kept", "accepted"]


class Progress(TypedDict):
    trial: int
    limit: int
    phase: str


class Workload(TypedDict):
    label: str
    tokens: int
    latency_ms: float | None
    input_tps: float | None
    output_tps: float | None


class Comparison(TypedDict):
    context: int
    slots: int
    gpu_layers: str
    threads: int
    effective_tps: float | None
    output_tps: float | None
    workloads: list[Workload]


class Tier(TypedDict):
    min_context: int
    min_gen_tps: float | None
    min_effective_tps: float | None
    min_prompt_tps: float | None


class JobView(TypedDict):
    id: str
    model: str
    intent: str
    state: State
    progress: Progress | None
    baseline: Comparison | None
    candidate: Comparison | None
    stretch: Tier | None
    fallback: Comparison | None
    message: str


class TuneJobError(Exception):
    """Safe error text for a rejected local tuning action."""


@dataclass(frozen=True)
class Benchmark:
    """The shared-core benchmark and a separate, explicit persistence action."""

    search: Callable[[Callable[[TrialEvent], None], Callable[[], bool]], TuneResult]
    accept: Callable[[TuneResult], None]


@dataclass
class _Job:
    model: str
    intent: str
    id: str = field(default_factory=lambda: token_hex(16))
    cancel: Event = field(default_factory=Event)
    state: State = "running"
    progress: Progress | None = None
    result: TuneResult | None = None
    accept: Callable[[TuneResult], None] | None = None
    message: str = "Preparing local benchmark."

    def view(self) -> JobView:
        """Project results without raw process output, paths, or launch arguments."""
        result = self.result
        return {"id": self.id, "model": self.model, "intent": self.intent, "state": self.state,
                "progress": self.progress, "message": self.message,
                "baseline": _comparison(result.baseline_profile, result.baseline) if result else None,
                "candidate": _comparison(result.best.profile if result.best else None,
                                         result.measurement) if result else None,
                "stretch": asdict(result.stretch) if result and result.stretch else None,
                "fallback": _comparison(result.fallback.profile if result.fallback else None,
                                        result.fallback_measurement) if result else None}


def _positive(value: float) -> float | None:
    """Return a finite positive measurement or leave it unavailable."""
    return round(value, 2) if isfinite(value) and value > 0 else None


def _comparison(profile: Profile | None, measurement: Measurement | None) -> Comparison | None:
    """Return reviewable settings and workload measurements, never extra arguments."""
    if profile is None:
        return None
    workloads: list[Workload] = [{"label": row.label, "tokens": row.occupancy_tokens,
                                 "latency_ms": _positive(row.request_s * 1000),
                                 "input_tps": _positive(row.prompt_tps),
                                 "output_tps": _positive(row.gen_tps)}
                                for row in measurement.workloads] if measurement and measurement.ok else []
    ok = measurement is not None and measurement.ok
    return {"context": profile.ctx_size, "slots": profile.parallel, "gpu_layers": profile.gpu_layers,
            "threads": profile.threads,
            "effective_tps": _positive(measurement.effective_tps) if ok else None,
            "output_tps": _positive(measurement.gen_tps) if ok else None,
            "workloads": workloads}


class TuneJobs:
    """Serialize hardware benchmarks and keep at most one result in memory."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._job: _Job | None = None
        self._worker: Thread | None = None
        self._closed = False

    def start(self, model: str, intent: str, prepare: Callable[[], Benchmark]) -> JobView:
        """Start a worker; never silently replace an unreviewed candidate."""
        with self._lock:
            if self._closed or (self._job and self._job.state in ("running", "cancelling", "ready")):
                raise TuneJobError("Finish or dismiss the current tune before starting another.")
            job = self._job = _Job(model, intent)
            self._worker = Thread(target=self._run, args=(job, prepare), name="llamactl-web-tune")
            self._worker.start()
            return job.view()

    def _run(self, job: _Job, prepare: Callable[[], Benchmark]) -> None:
        """Run search off the request thread and publish a terminal state after cleanup."""
        def progress(event: TrialEvent) -> None:
            with self._lock:
                job.progress = {"trial": event.index, "limit": event.total, "phase": event.phase}
                if not job.cancel.is_set():
                    job.message = "Benchmark in progress."

        benchmark = None
        result = None
        message = "No candidate met the tuning goals. The preset was not changed."
        try:
            if not job.cancel.is_set():
                benchmark = prepare()
            if benchmark is not None and not job.cancel.is_set():
                result = benchmark.search(progress, job.cancel.is_set)
        except TuneJobError as error:
            message = str(error)
        except Exception:
            # Core failures may contain local paths, arguments or credentials.
            message = "Benchmark failed. Try the CLI or TUI for diagnostics."
        with self._lock:
            if job.cancel.is_set() or (result is not None and result.cancelled):
                job.state, job.message = "cancelled", "Tune cancelled. The preset was not changed."
            elif benchmark and result and result.ok and result.best and result.measurement and result.measurement.ok:
                job.result, job.accept = result, benchmark.accept
                job.state, job.message = "ready", "Candidate ready. Review it before saving."
            else:
                job.result = result
                job.state, job.message = "failed", message

    def get(self, identifier: str | None = None) -> JobView | None:
        """Return the current job (or a specific current ID if supplied)."""
        with self._lock:
            if identifier is not None and (not self._job or self._job.id != identifier):
                raise TuneJobError("That tuning job is no longer available.")
            return self._job.view() if self._job else None

    def action(self, identifier: str, action: str) -> JobView:
        """Cancel a running job or decide what to do with its completed candidate."""
        with self._lock:
            job = self._job
            if self._closed or job is None or job.id != identifier:
                raise TuneJobError("That tuning job is no longer available.")
            if action == "cancel" and job.state in ("running", "cancelling"):
                job.cancel.set()
                job.state, job.message = "cancelling", "Stopping the benchmark…"
            elif action == "keep" and job.state == "ready":
                job.state, job.message = "kept", "Kept the saved preset."
                job.accept = None
            elif action == "accept" and job.state == "ready" and job.accept and job.result:
                job.accept(job.result)
                job.state, job.message = "accepted", "Candidate saved for the next load."
                job.accept = None
            else:
                raise TuneJobError("That action is not available for this job.")
            return job.view()

    def close(self) -> None:
        """Signal cancellation and let the runner clean up its benchmark process."""
        with self._lock:
            self._closed = True
            if self._job:
                self._job.cancel.set()
            worker = self._worker
        if worker is not None:
            worker.join()
