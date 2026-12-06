"""Measured tuning: launch candidate plans for real, keep the best, and learn from the numbers.

The pure part (`SearchSpace`, `pick_winner`, `tune_goals`) decides which profile to try next
from what the previous trials measured: context grows from the plan while every speed goal
passes, a failure bounds it and the context is bisected (never below the intent's minimum),
with placement replanned and corrected by measured VRAM at each probe. Memory failures walk
the placement ladder first (on a MoE model more experts to RAM, `--n-cpu-moe`, auto-fit off).
A headroom check plus a spill check on the generation speed keep a driver silently falling
back to system memory from counting as fitting. Once the context search ends, speed variants
of the winner run at its context: the all-GPU form, MoE experts back toward the GPU (fewer
experts in RAM is faster), and every logical core for a GPU+CPU winner. The only parts that touch
processes or HTTP are behind the `Runner` protocol;
`ServerRunner` is the real one, with every subprocess, HTTP, clock and device-memory call
injectable so tests never start llama.cpp.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import httpx

from . import hardware, planner
from .calibration import TUNED, Calibration, Trial
from .command import build_command, effective_profile
from .config import LOG_DIR, Config, Preset, Profile
from .decision import DecisionBenchmark
from .gateway import terminate_group
from .gguf import ModelInfo
from .goals import StretchTier, TuningGoals, TuningPolicy
from .hardware import Device, Host
from .intents import KV_NEVER, Intent
from .measure import (ERR_ARGS, ERR_BENCH, ERR_CANCELLED, ERR_LOAD, ERR_OOM, ERR_TIMEOUT,
                      Measurement, WorkloadMeasurement)
from .planner import F16, GB, Q8, VERDICT_CPU, VERDICT_GPU, VERDICT_NO, VERDICT_SPILL, Plan
from .sessions import next_free_port, pid_alive
from .support import SupportChecker, unknown_arch

LOOPBACK = "127.0.0.1"
SPEED_INTENT = "speed"

# How a candidate was derived (shown in progress events).
HOW_PLAN, HOW_CTX_DOWN, HOW_KV_Q8, HOW_SPILL = "plan", "ctx down", "q8_0 KV", "spill"
HOW_ALL_GPU, HOW_CTX_UP, HOW_THREADS = "all GPU", "ctx up", "threads"
HOW_MORE_RAM, HOW_MOE_BACK = "more experts to RAM", "experts back to GPU"
HOW_BISECT = "ctx bisect"
HOW_STRETCH = "stretch"

CTX_STEP = 4096             # context probes are multiples of this
SPEED_TOLERANCE = 0.05      # extra context beyond the target may cost at most ~5% speed
SPILL_RATIO = 1 / 3         # below this share of the family best a trial probably spilled
MOE_EXTRA_TRIALS = 3        # MoE models get this many launches beyond --trials for the split
DEFAULT_TRIALS = 10         # launches per tune: baseline, context search and speed variants
STRETCH_TRIALS = 5          # extra launches per stretch tier: its context, placement ladder, bisection
STRETCH_INTERVAL = 8192     # stretch bisection stops at this gap (each probe is a long launch)

# ServerRunner timing (seconds).
HEALTH_BASE = 60.0        # health timeout = HEALTH_BASE + HEALTH_PER_GB per GB of model file,
HEALTH_PER_GB = 20.0      # capped at HEALTH_MAX: ~50 MB/s covers a cold read from a slow disk
HEALTH_MAX = 1800.0
POLL_INTERVAL = 0.5
REQUEST_TIMEOUT = 5.0
BENCH_TIMEOUT = 300.0
STOP_GRACE = 15.0         # SIGTERM first; SIGKILL when the group is still alive after this
GONE_WAIT = 10.0          # after SIGKILL, how long to wait for the process to disappear
VERSION_TIMEOUT = 20.0
LOG_TAIL_BYTES = 65536
PREFLIGHT_MARGIN = 0.9    # refuse only when free memory is below 90% of the budget

# Constrained-tune workload model: a turn is its new input (delta) plus generation over
# a prefix already in the KV cache — how chat and coding harnesses actually behave.
TURN_TOKENS = 2048        # turn delta over a cached prefix; at/below it a turn is cold
WARMUP_TOKENS = 2048      # one discarded request so kernel init and clock ramp stay out
WARMUP_PREDICT = 8
PRIME_PREDICT = 1         # prefix priming/eviction generates one token to settle the slot
NEAR_FLOOR = 1.15         # within 15% of an enabled floor: retest, keep the median of 3
PRIME_BUDGET_S = 60.0     # one cached-prefix prime stays under ~60 s of prompt processing
RESAMPLE_TURN_S = 30.0    # near-floor retesting only while one extra turn costs under ~30 s
SETTLE_MAX = 4.0          # seconds to wait for device memory release after a stop
SETTLE_POLL = 0.25
CTX_BISECT_TOL = 0.05     # stop bisecting once the open interval is within ~5% of hi

BENCH_PROMPT_TOKENS = 2048  # benchmark prompt length cap; shorter contexts get half of theirs
_BENCH_PARA = (
    "Field note {n}: the survey party reached marker {n} shortly after dawn, found frost on "
    "the tripod and fresh mud on the level, argued briefly about the missing sandwiches, "
    "checked the theodolite twice for safety, logged the bearing, the time and the weather, "
    "and agreed the rest of the ridge could wait until the fog lifted off the valley.")
EMBED_TEXT = " ".join(["The quick brown fox jumps over the lazy dog near the quiet riverbank."] * 8)


def bench_prompt(ctx_per_slot: int) -> str:
    """A deterministic benchmark prompt for a generative trial.

    Args:
        ctx_per_slot: Context each slot gets; the prompt aims for about
            ``min(BENCH_PROMPT_TOKENS, ctx_per_slot // 2)`` tokens.

    Returns:
        Varied numbered paragraphs of ~80 tokens each, joined by blank lines (tokens are
        approximated as a quarter of the character count).
    """
    want = max(1, min(BENCH_PROMPT_TOKENS, ctx_per_slot // 2))
    parts: list[str] = []
    while sum(len(p) for p in parts) // 4 < want:
        parts.append(_BENCH_PARA.format(n=len(parts) + 1))
    return "\n\n".join(parts)


_OOM_RE = re.compile(
    r"out of memory|failed to allocate|unable to allocate|cudamalloc failed|"
    r"insufficient memory|not enough memory|bad_alloc|outofdevicememory|"
    r"failed to fit params|cannot allocate memory|alloc_buffer", re.I)
_ARGS_RE = re.compile(r"invalid argument|unknown argument|unrecognized (?:argument|option)|"
                      r"unknown option|error while handling argument", re.I)


# --------------------------------------------------------------------------- data

@dataclass(frozen=True)
class Candidate:
    """A profile to try, with the context and verdict it implies.

    Attributes:
        profile: The settings to launch.
        ctx_per_slot: Context each slot gets (``ctx_size`` divided by the slots).
        verdict: "GPU" when the whole model is on the GPU, "GPU+CPU" when layers or experts
            may sit in RAM, "CPU" for a GPU-less run.
        how: How it was derived (``HOW_*``).
    """

    profile: Profile
    ctx_per_slot: int
    verdict: str
    how: str = HOW_PLAN

    @property
    def summary(self) -> str:
        """One line for progress displays, e.g. ``ctx down: 8192 ctx, f16 KV, GPU``."""
        threads = (f", {self.profile.threads} decode / {self.profile.threads_batch} batch threads"
                   if self.how == HOW_THREADS else "")
        return (f"{self.how}: {self.ctx_per_slot} ctx, {self.profile.cache_type_k} KV, "
                f"{self.verdict}{threads}")


@dataclass(frozen=True)
class TrialEvent:
    """Progress report of the search.

    Attributes:
        index: 1-based number of the trial.
        total: Most trials that can still happen (the trial budget); the search may stop
            earlier.
        phase: "start" before the launch, "done" after it.
        summary: Profile summary (`Candidate.summary`).
        measurement: The result on "done", else None.
        note: On "done", why the trial did not count as fitting (`SearchSpace.reject_reason`);
            "" when it did, and always "" for a trial that did not load.
        n_cpu_moe: The candidate's ``--n-cpu-moe`` (0 when not a MoE split).
        eta_s: On "start", the most time the tune can still take in seconds: the mean
            duration of the trials so far times the launches left, this one included;
            0.0 before the first trial finished.
    """

    index: int
    total: int
    phase: str
    summary: str
    measurement: Measurement | None = None
    note: str = ""
    n_cpu_moe: int = 0
    eta_s: float = 0.0


@dataclass(frozen=True)
class TuneResult:
    """Outcome of a tune.

    Attributes:
        intent: Intent key that was tuned.
        best: The winning candidate, None when nothing loaded.
        measurement: The winner's measurement, None when nothing loaded.
        trials: Every trial that ran, in order (also on failure), ready for `Calibration`.
        ok: A winner exists.
        message: Human readable outcome, or why there is no winner.
        cancelled: The search was cancelled before it finished.
        notes: The final `SearchSpace.reject_reason` of every trial, in order, computed
            against the full history (a later faster trial can turn an earlier one into a
            spill); "" for trials that did not load.
        baseline: Fresh measurement of the reviewed starting settings, when requested.
        baseline_profile: Concrete profile used for that baseline.
        why: For a winner with experts in RAM, why its ``n_cpu_moe`` won over the lower
            counts that were tried; "" otherwise.
        closest: When nothing met the goals, the loaded trial that came closest (the
            fastest at or above the minimum context, else the largest context below it).
        closest_measurement: Its measurement.
        relaxed: The goals `closest` meets: violated floors lowered to its measured values,
            and ``max_context`` set to its context when it is below the minimum.
        stretch: The stretch tier `best` met, when the winner came from one; None when it
            met the normal floors.
        fallback: For a stretch winner, the best trial that met the normal floors (the
            faster, smaller-context alternative), else None.
        fallback_measurement: Its measurement.
    """

    intent: str
    best: Candidate | None
    measurement: Measurement | None
    trials: list[Trial] = field(default_factory=list)
    ok: bool = False
    message: str = ""
    cancelled: bool = False
    notes: tuple[str, ...] = ()
    why: str = ""
    baseline: Measurement | None = None
    baseline_profile: Profile | None = None
    closest: Candidate | None = None
    closest_measurement: Measurement | None = None
    relaxed: TuningGoals | None = None
    stretch: StretchTier | None = None
    fallback: Candidate | None = None
    fallback_measurement: Measurement | None = None

    def accept_closest(self) -> TuneResult:
        """This result with the closest trial as its winner, to save it after explicit approval.

        Returns:
            A successful result whose `best` is `closest`.

        Raises:
            ValueError: When there is no closest trial.
        """
        if self.closest is None or self.closest_measurement is None:
            raise ValueError("no closest trial to accept")
        return replace(self, best=self.closest, measurement=self.closest_measurement,
                       ok=True, cancelled=False)


class Runner(Protocol):
    """The only part of tuning that touches processes and HTTP."""

    def measure(self, model: Path, profile: Profile,
                cancel: Callable[[], bool] | None = None) -> Measurement:
        """Launch the model with a profile, benchmark it and stop it again.

        Args:
            model: GGUF file.
            profile: Settings to launch with.
            cancel: Polled while waiting; when it returns True the launch is stopped and a
                measurement whose error starts with ``cancelled`` is returned.

        Returns:
            The measurement; a failed load is ``ok=False`` with an ``error``, not an exception.
        """
        ...


History = list[tuple[Candidate, Measurement]]


# --------------------------------------------------------------------------- candidates

def profile_key(profile: Profile) -> tuple:
    """Hashable identity of a profile, to avoid trying the same one twice."""
    return tuple(sorted(profile.to_dict().items()))


def trial_verdict(profile: Profile, host: Host) -> str:
    """Where a concrete profile puts the model, by its settings (not by the estimate).

    Args:
        profile: The profile.
        host: Host snapshot.

    Returns:
        "CPU" without a GPU or with ``gpu_layers`` 0; "GPU" when every layer is on the GPU
        and no MoE experts are kept in RAM; otherwise "GPU+CPU" (layers placed by ``--fit``,
        a layer count, or expert offload).
    """
    if not host.gpus or profile.gpu_layers == "0":
        return VERDICT_CPU
    if profile.gpu_layers == "all" and profile.n_cpu_moe == 0:
        return VERDICT_GPU
    return VERDICT_SPILL


@dataclass(frozen=True)
class SearchSpace:
    """Everything candidate generation needs, with the step functions as methods.

    `down` walks the failure ladder (on a MoE model first more experts to RAM, then smaller
    context, q8_0 KV, llama.cpp placement); `fits` is the headroom and spill guard a loaded
    trial must pass to count (`reject_reason` says why it failed). The speed variants tried
    on the winner once the context search ends (`variant`): `all_gpu` re-tries a split
    model whole on the GPU, `moe_fill` probes a lower ``n_cpu_moe`` from the winning expert
    split, and `threads` tries every logical core for a GPU+CPU winner.

    Attributes:
        intent: Intent being tuned.
        info: Model metadata.
        host: Host snapshot taken before the tune.
        fixed: Reviewed fields restored on every candidate, including fallback candidates.
        pct: Headroom percentage.
    """

    intent: Intent
    info: ModelInfo
    host: Host
    pct: float = 10
    fixed: dict[str, Any] = field(default_factory=dict)

    def candidate(self, profile: Profile, how: str) -> Candidate:
        """Wrap a profile with its context per slot and verdict."""
        if how != "baseline" and self.info.requires_full_batch:
            context = profile.ctx_size // max(1, profile.parallel)
            profile = profile.merged(**{key: context for key in ("batch_size", "ubatch_size")
                                       if key not in self.fixed})
        profile = profile.merged(**self.fixed)
        slots = max(1, profile.parallel)
        ctx = (profile.ctx_size or planner.ctx_bounds(self.intent, self.info)[1]) // slots
        return Candidate(profile, ctx, trial_verdict(profile, self.host), how)

    def from_plan(self, plan: Plan) -> Candidate:
        """The first candidate: the planner's own profile."""
        return self.candidate(plan.profile, HOW_PLAN)

    def with_ctx(self, base: Candidate, ctx: int, how: str) -> Candidate:
        """`base` with another context per slot."""
        slots = max(1, base.profile.parallel)
        return self.candidate(base.profile.merged(ctx_size=ctx * slots), how)

    def _moe(self) -> bool:
        """True when this search can place MoE experts: a MoE model with a known tensor
        table on a non-unified GPU host."""
        return (self.info.expert_count > 0 and bool(self.info.expert_bytes)
                and bool(self.host.gpus) and not self.host.unified)

    def down(self, c: Candidate, m: Measurement | None = None) -> Candidate | None:
        """The next, more modest candidate after `c` failed to load.

        On a MoE model a memory failure first moves more experts to RAM: `n_cpu_moe` rises
        by enough layers to cover the measured overflow (`m` loaded but rejected, +1 layer
        minimum) or the estimated one (OOM, timeout, unknown). The estimate usually still
        claims the failed trial fits, so after a failure without a usable measurement the
        step is at least ``max(1, n_layer // 8)`` layers; `moe_fill` bisects back down
        between the failure and the first fit. Only at ``n_cpu_moe == n_layer`` does the
        search fall through to the usual ladder: the next lower context tier (not below the
        intent's minimum); then q8_0 K/V if the intent allows quantised KV and `c` is still
        f16; then letting llama.cpp place the layers (``gpu_layers`` auto with ``fit`` on)
        when the model is still fully on the GPU and there is a second memory pool.

        Args:
            c: The candidate that failed.
            m: Its measurement when there is one (used for the MoE overflow).

        Returns:
            The next candidate, or None when nothing less demanding is left.
        """
        if self._moe() and c.profile.gpu_layers == "all" \
                and c.profile.n_cpu_moe < self.info.n_layer:
            if m is not None and m.ok:
                overflow = self._headroom() - (self.host.vram_free - m.vram_used)
                step = 1
            else:
                est = planner.estimate_budget(self.info, c.profile, self.host).total()
                overflow = (est - planner.expert_ram_bytes(self.info, c.profile)
                            - planner.gpu_limit(self.host, self.pct))
                step = max(1, self.info.n_layer // 8)
            target = planner.expert_ram_bytes(self.info, c.profile) + max(overflow, 1)
            split = planner.moe_split(self.info, target)
            n = max(c.profile.n_cpu_moe + step, split[0] if split else self.info.n_layer)
            n = min(n, self.info.n_layer)
            return self.candidate(c.profile.merged(n_cpu_moe=n, fit="off"), HOW_MORE_RAM)
        cands, _, floor = planner.ctx_bounds(self.intent, self.info)
        lower = [t for t in cands if floor <= t < c.ctx_per_slot]
        if lower:
            return self.with_ctx(c, lower[-1], HOW_CTX_DOWN)
        p = c.profile
        if self.intent.kv_quant != KV_NEVER and p.cache_type_k == F16:
            return self.candidate(p.merged(cache_type_k=Q8, cache_type_v=Q8, flash_attn="on"),
                                  HOW_KV_Q8)
        if self.host.gpus and not self.host.unified and p.gpu_layers == "all" \
                and p.n_cpu_moe == 0:
            mib = max(planner.headroom_bytes(g.total, self.pct) for g in self.host.gpus) // planner.MiB
            return self.candidate(p.merged(gpu_layers="auto", fit="on", fit_target=mib), HOW_SPILL)
        return None

    def _headroom(self) -> int:
        """Headroom the planner keeps free, summed over the host's GPUs."""
        return sum(planner.headroom_bytes(g.total, self.pct) for g in self.host.gpus)

    def all_gpu(self, c: Candidate) -> Candidate | None:
        """`c` forced fully onto the GPU, for a loaded candidate llama.cpp had to split.

        Applies only when the placement was llama.cpp's (``gpu_layers auto`` with ``fit``
        on), no experts sit in RAM, the host has a real GPU, and the model file plus the
        headroom fits the free VRAM.

        Args:
            c: A candidate that loaded.

        Returns:
            The same profile with ``gpu_layers="all", fit="off"`` at the same context,
            or None when the step does not apply.
        """
        p = c.profile
        if (p.gpu_layers != "auto" or p.fit != "on" or p.n_cpu_moe
                or not self.host.gpus or self.host.unified):
            return None
        if self.info.size + self._headroom() >= self.host.vram_free:
            return None
        return self.candidate(p.merged(gpu_layers="all", fit="off", fit_target=0),
                              HOW_ALL_GPU)

    def _guarded(self, c: Candidate) -> bool:
        """True when the headroom and spill guards apply to `c`: every layer meant for the
        GPU (``gpu_layers == "all"``, experts possibly in RAM) on a non-unified GPU host."""
        return (c.profile.gpu_layers == "all" and bool(self.host.gpus)
                and not self.host.unified)

    def reject_reason(self, c: Candidate, m: Measurement, history: History = ()) -> str:
        """Why a trial does not count as fitting, or "".

        A loaded all-GPU trial on a non-unified GPU host is rejected when it did not leave
        the headroom free — on Windows/WSL the NVIDIA driver can satisfy an oversized CUDA
        allocation with system memory instead of failing, so a load that ate into the
        headroom does not prove the model really is on the GPU — or when it generated far
        slower than the best loaded trial of the same profile family (context aside) that
        kept at least as many expert layers in RAM and at least as much context, which
        suggests the same silent spill (more experts on the GPU should never be that much
        slower; a smaller context is expected to be faster, so it is no evidence).

        Args:
            c: The tried candidate.
            m: Its measurement.
            history: Trials so far as (candidate, measurement); the family the spill check
                compares against comes from it.

        Returns:
            "" when the trial counts as fitting, else a short reason (60 chars at most,
            shown in a table cell); "not loaded" for a failed trial.
        """
        if not m.ok:
            return "not loaded"
        if not self._guarded(c):
            return ""
        free = self.host.vram_free - m.vram_used
        need = self._headroom()
        if free < need:
            return f"left less than the headroom free: {free / GB:.1f} of {need / GB:.1f} GB"
        if m.gen_tps > 0:
            key = profile_key(c.profile.merged(ctx_size=0, n_cpu_moe=0))
            family = [mm for cc, mm in history if mm.ok
                      and cc.profile.n_cpu_moe >= c.profile.n_cpu_moe
                      and cc.ctx_per_slot >= c.ctx_per_slot
                      and profile_key(cc.profile.merged(ctx_size=0, n_cpu_moe=0)) == key]
            best = max((mm.gen_tps for mm in family), default=0.0)
            if best > 0 and m.gen_tps < SPILL_RATIO * best:
                return f"spilled to system RAM? {m.gen_tps:.1f} vs {best:.1f} tok/s"
        return ""

    def fits(self, c: Candidate, m: Measurement, history: History = ()) -> bool:
        """True when a trial's measurement counts as "fits on this machine".

        Args:
            c: The tried candidate.
            m: Its measurement.
            history: Trials so far; the spill check compares against them when given.

        Returns:
            Whether it loaded without a reject reason (see `reject_reason`).
        """
        return m.ok and not self.reject_reason(c, m, history)

    def moe_fill(self, best: Candidate, history: History) -> Candidate | None:
        """The lowest expert count that should still fit, probed below the winner's split.

        From the lowest fitting expert count tried with the winner's settings (context
        included), the VRAM it left free beyond the headroom is slack that could hold
        more experts: lowering ``n_cpu_moe`` by k puts the expert bytes of the last k
        RAM-placed layers back on the GPU, and fewer layers in RAM is faster. `f` is the
        largest count below it that provably did not fit (failed to load, or loaded but
        rejected), so when both sides are known the probe goes halfway between them
        instead. Never a profile already tried.

        Args:
            best: The current winner; only a split with experts in RAM is probed.
            history: Trials so far as (candidate, measurement).

        Returns:
            The next candidate, or None.
        """
        if (not self._moe() or best.profile.gpu_layers != "all"
                or best.profile.n_cpu_moe <= 0):
            return None
        key = profile_key(best.profile.merged(n_cpu_moe=0))
        family = [(c, m) for c, m in history
                  if profile_key(c.profile.merged(n_cpu_moe=0)) == key]
        fit_family = [(c, m) for c, m in family if self.fits(c, m, history)]
        if not fit_family:
            return None
        c_b, m_b = min(fit_family, key=lambda cm: cm[0].profile.n_cpu_moe)
        n_b = c_b.profile.n_cpu_moe
        f = max((c.profile.n_cpu_moe for c, m in family
                 if c.profile.n_cpu_moe < n_b and not self.fits(c, m, history)), default=None)
        slack = self.host.vram_free - m_b.vram_used - self._headroom()
        k = n_b
        while k > 0 and self.info.expert_bytes[k - 1] <= slack:
            slack -= self.info.expert_bytes[k - 1]
            k -= 1
        if f is not None and k <= f:
            k = (f + n_b + 1) // 2 if n_b - f >= 2 else None
        if k is None or k == n_b:
            return None
        seen = {profile_key(c.profile) for c, _ in history}
        cand = self.candidate(c_b.profile.merged(n_cpu_moe=k, fit="off"), HOW_MOE_BACK)
        return cand if profile_key(cand.profile) not in seen else None

    def variant(self, best: Candidate, history: History) -> Candidate | None:
        """The next speed variant of the winner at its context, never one already tried.

        In order: its all-GPU form (`all_gpu`), the MoE back-to-GPU probe (`moe_fill`),
        then the threads trial for a GPU+CPU winner (`threads`). Fields the tune may not
        change are restored by `candidate`, so a forbidden variant collapses into a
        profile already tried and is skipped.

        Args:
            best: The current winner.
            history: Trials so far.

        Returns:
            The next variant to launch, or None when none is left.
        """
        seen = {profile_key(c.profile) for c, _ in history}
        for cand in (self.all_gpu(best), self.moe_fill(best, history), self.threads(best, history)):
            if cand is not None and profile_key(cand.profile) not in seen:
                return cand
        return None

    def threads(self, c: Candidate, history: Sequence[tuple[Candidate, Measurement]] = ()
                ) -> Candidate | None:
        """Try different decode and batch thread counts on opted-in Android hosts.

        Args:
            c: Current winner to vary at the same context and placement.
            history: Profiles already benchmarked.

        Returns:
            An unused variant, or None when thread variants are exhausted or pinned.
        """
        if "threads" in self.fixed and "threads_batch" in self.fixed:
            return None
        if self.host.android_optimized and (n := self.host.cpu_available):
            small = self.host.cpu_performance or max(1, n // 2)
            seen = {profile_key(candidate.profile) for candidate, _ in history}
            seen.add(profile_key(c.profile))
            for key in ("threads", "threads_batch"):
                for count in dict.fromkeys((small, max(1, n // 2), n)):
                    candidate = self.candidate(c.profile.merged(**{key: count}), HOW_THREADS)
                    if profile_key(candidate.profile) not in seen:
                        return candidate
            return None
        n = self.host.cpu_threads
        if c.verdict != VERDICT_SPILL or n <= 0 \
                or (c.profile.threads == n and c.profile.threads_batch == n):
            return None
        return self.candidate(c.profile.merged(threads=n, threads_batch=n), HOW_THREADS)

def _backend(host: Host) -> str:
    """Backend name of the host's first device, or "cpu"."""
    return host.gpus[0].backend if host.gpus else "cpu"


def trial_budget(info: ModelInfo, max_trials: int) -> int:
    """How many launches a tune may make: MoE models with a known expert split get extra
    trials for the ``n_cpu_moe`` search.

    Args:
        info: Model metadata.
        max_trials: The requested budget (``--trials``).
    """
    return (max_trials + MOE_EXTRA_TRIALS
            if info.expert_count > 0 and info.expert_bytes else max_trials)


def _mtime(path: Path) -> float:
    """Modification time of the model file, 0.0 when it cannot be read."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _why(space: SearchSpace, best: Candidate, m: Measurement,
         history: History) -> str:
    """Why the winner's ``n_cpu_moe`` is what it is, against the lower counts tried.

    Only for a winner with experts in RAM: the headroom it kept, then — for every other
    trial of its settings at its context that kept fewer experts in RAM, ascending — why it lost (out of
    memory, its error kind, too little headroom left, a suspected spill, or slower), and
    finally the winner's prompt speed, which is what the CPU experts cost.

    Args:
        space: Search space (for the family key and reject reasons).
        best: The winning candidate.
        m: Its measurement.
        history: All trials, in order.
    """
    n = best.profile.n_cpu_moe
    if n <= 0:
        return ""
    free = (space.host.vram_free - m.vram_used) / GB
    out = f"n_cpu_moe {n}: fastest that kept {free:.1f} GB free"
    key = profile_key(best.profile.merged(n_cpu_moe=0))
    losers = sorted(
        ((c, mm) for c, mm in history
         if c.profile.n_cpu_moe < n
         and profile_key(c.profile.merged(n_cpu_moe=0)) == key),
        key=lambda cm: cm[0].profile.n_cpu_moe)
    for c, mm in losers:
        if not mm.ok:
            reason = ("ran out of memory" if mm.resource_failure
                      else mm.error.split(":")[0])
        elif r := space.reject_reason(c, mm, history):
            reason = ("left too little headroom" if r.startswith("left")
                      else "spilled to system RAM?")
        else:
            reason = "was slower"
        out += f"; {c.profile.n_cpu_moe} {reason}"
    return out + f"; prompt {m.prompt_tps:.0f} tok/s"


def measured_trial(intent: str, info: ModelInfo, host: Host, candidate: Candidate,
                   measurement: Measurement) -> Trial:
    """Capture raw estimates and execution identity without compounding calibration.

    Args:
        intent: Purpose identifier.
        info: Model metadata/revision.
        host: Execution hardware snapshot, masked for CPU-only runs.
        candidate: Configuration that was measured.
        measurement: Observed allocations and performance.

    Returns:
        Backward-compatible history record with raw component estimates.
    """
    budget = planner.estimate_budget(info, candidate.profile, host)
    return Trial(str(info.path), info.file_mtime or _mtime(info.path), intent,
                 candidate.profile.to_dict(), budget.raw_total(), candidate.verdict,
                 _backend(host), measurement, info.architecture, budget.kv_attention,
                 host.calibration_key(), info.size, budget.compute)


def tune(intent: Intent, info: ModelInfo, host: Host, base: Profile, runner: Runner, *,
         headroom_pct: float = 10, calibration: Calibration | None = None, max_trials: int = DEFAULT_TRIALS,
         progress: Callable[[TrialEvent], None] | None = None,
         cancel: Callable[[], bool] | None = None,
         goals: TuningGoals | None = None,
         baseline: bool = False, policy: TuningPolicy | None = None,
         clock: Callable[[], float] = time.monotonic) -> TuneResult:
    """Find the best measured profile for an intent by launching real candidates.

    The search is `tune_goals`; without goals it uses the intent's default goals.

    Args:
        intent: What the model is for.
        info: Model metadata (``info.path`` is launched).
        host: Host snapshot; free memory should be current.
        base: Profile planning starts from (usually the default profile).
        runner: Does the launching and measuring.
        headroom_pct: Percentage of each device kept free.
        calibration: Measured data correcting the planner's estimates, or None.
        max_trials: Most launches to make.
        progress: Called with a `TrialEvent` before and after every trial.
        cancel: Polled between trials and by the runner during one; True stops the search.
        goals: Speed floors and context ceiling; None uses `TuningGoals.for_intent`.
        baseline: Measure the reviewed base first and keep it as a possible winner.
        policy: Groups the search may recalculate; other parameters stay fixed.
        clock: Monotonic clock for the remaining-time estimate.

    Returns:
        The result; ``trials`` holds every launch, ``best`` the winner (None if none).
    """
    return tune_goals(intent, info, host, base, runner,
                      goals or TuningGoals.for_intent(intent.key), headroom_pct=headroom_pct,
                      calibration=calibration, max_trials=max_trials, progress=progress,
                      cancel=cancel, baseline=baseline, policy=policy, clock=clock)


def goal_failure(goals: TuningGoals, measurement: Measurement) -> str:
    """Explain a failed throughput constraint without averaging distinct workloads.

    Args:
        goals: Preset throughput floors.
        measurement: Measured trial, possibly with individual workload results.

    Returns:
        First violated workload/floor, or an empty string when every floor passes.
    """
    if not measurement.ok:
        return measurement.error
    for workload in measurement.workloads or (measurement,):
        if failure := workload_failure(goals, workload):
            return failure
    return ""


def workload_failure(goals: TuningGoals,
                     workload: Measurement | WorkloadMeasurement) -> str:
    """The first enabled floor or latency limit one workload violates.

    Args:
        goals: Preset throughput floors and latency limit.
        workload: One measured workload (or a whole legacy measurement).

    Returns:
        The violation, or "" when the workload passes.
    """
    label = getattr(workload, "label", "benchmark")
    if goals.max_latency_ms:
        latency = workload.request_s * 1000
        if not math.isfinite(latency) or latency <= 0 or latency > goals.max_latency_ms:
            return f"{label}: latency {latency:.1f} ms exceeds {goals.max_latency_ms:g} ms maximum"
    for name, value, floor in (("effective", workload.effective_tps, goals.min_effective_tps),
                               ("input", workload.prompt_tps, goals.min_prompt_tps),
                               ("generation", workload.gen_tps, goals.min_gen_tps)):
        if floor and (not math.isfinite(value) or value < floor):
            return f"{label}: {name} {value:.1f} TPS below {floor:g} minimum"
    return ""


def relaxed_goals(goals: TuningGoals, measurement: Measurement, context: int,
                  floor: int) -> TuningGoals:
    """The goals a measured trial meets, changing only what it violates.

    Args:
        goals: The goals the trial missed.
        measurement: Its measurement.
        context: Its context per request.
        floor: The intent's minimum context.

    Returns:
        `goals` with each violated speed floor lowered to the slowest workload's value
        (rounded down to 0.1), a violated latency limit raised to the slowest workload's
        latency (rounded up to 0.1 ms), and ``max_context`` set to `context` when it is below
        `floor` (which lowers the minimum with it).
    """
    workloads = measurement.workloads or (measurement,)
    changes: dict[str, Any] = {}
    for key, values in (("min_effective_tps", [w.effective_tps for w in workloads]),
                        ("min_prompt_tps", [w.prompt_tps for w in workloads]),
                        ("min_gen_tps", [w.gen_tps for w in workloads])):
        low = min(values)
        if getattr(goals, key) and low < getattr(goals, key):
            changes[key] = math.floor(low * 10) / 10
    worst = max(w.request_s for w in workloads) * 1000
    if goals.max_latency_ms and worst > goals.max_latency_ms:
        changes["max_latency_ms"] = math.ceil(worst * 10) / 10
    if context < floor:
        changes["max_context"] = context
    return replace(goals, **changes)


def goal_changes_text(old: TuningGoals, new: TuningGoals) -> str:
    """Short text naming the goals that differ, e.g. ``min_effective_tps 20 → 14.2``.

    Args:
        old: Goals before.
        new: Goals after.

    Returns:
        Comma-separated changes, "" when none.
    """
    a, b = old.to_dict(), new.to_dict()
    return ", ".join(f"{k} {a[k]:g} → {b[k]:g}" for k in a
                     if a[k] != b[k] and isinstance(a[k], (int, float)))


def turn_budget(context: int) -> tuple[int, int]:
    """Output and input room of one measured turn at a context per request.

    Args:
        context: Context per request (slot).

    Returns:
        (output tokens generated per turn, largest input in tokens the turn may use).
    """
    output = min(128, max(1, context // 20))
    return output, max(1, int(context * 0.95) - output - 8)


def trial_speed(m: Measurement) -> float:
    """How fast a passing trial is, higher is better, comparable within one tune.

    Args:
        m: A loaded trial's measurement.

    Returns:
        Requests per second for decision models (the inverse of the latency), else
        effective output TPS, generation TPS without workloads, or prompt TPS for
        embedding models, which generate nothing.
    """
    if m.benchmark_kind == "decision":
        return 1000 / m.latency_ms if m.latency_ms > 0 else 0.0
    return m.effective_tps or m.gen_tps or m.prompt_tps


def pick_winner(intent: Intent, info: ModelInfo,
                passing: list[tuple[Candidate, Measurement]]
                ) -> tuple[Candidate, Measurement] | None:
    """The winner among trials that met every goal, chosen the way the intent wants.

    Trials are grouped by context capped at the intent's target and only the group with
    the largest capped context competes. ``speed`` takes that group's fastest trial. The
    other intents drop trials more than ``SPEED_TOLERANCE`` slower than the group's
    fastest, then take the largest context, then the fastest: context beyond the target
    is kept only when it costs at most ~5% speed. Ties go to the earlier trial.

    Args:
        intent: The (goal-resolved) intent.
        info: Model metadata, for the target context.
        passing: Trials that met every goal, in trial order.

    Returns:
        The winner, or None when nothing passed.
    """
    if not passing:
        return None
    target = planner.ctx_bounds(intent, info)[1]
    capped = max(min(c.ctx_per_slot, target) for c, _ in passing)
    group = [(i, c, m) for i, (c, m) in enumerate(passing) if min(c.ctx_per_slot, target) == capped]
    if intent.key == SPEED_INTENT:
        _, c, m = max(group, key=lambda icm: (trial_speed(icm[2]), -icm[0]))
        return c, m
    top = max(trial_speed(m) for _, _, m in group)
    group = [icm for icm in group if trial_speed(icm[2]) >= (1 - SPEED_TOLERANCE) * top]
    _, c, m = max(group, key=lambda icm: (icm[1].ctx_per_slot, trial_speed(icm[2]), -icm[0]))
    return c, m


def _bisect_next(lo: int, hi: int, *, minimum_interval: int = 1024) -> int | None:
    """Next context probe between a proven pass and a proven failure, or None.

    Args:
        lo: Largest context per slot that passed every floor (0 for none yet).
        hi: Smallest context that provably failed.
        minimum_interval: Smallest interval worth probing; 128 for decision workloads.

    Returns:
        The interval midpoint aligned down to a `CTX_STEP` multiple (the raw midpoint
        when the aligned one would not advance), or None when the open interval is
        within ~`CTX_BISECT_TOL` of `hi` or `hi` is at the 256-token minimum.
    """
    if hi <= 256 or hi - lo <= max(minimum_interval, int(hi * CTX_BISECT_TOL)):
        return None
    mid = (lo + hi) // 2
    aligned = mid // CTX_STEP * CTX_STEP
    return aligned if lo < aligned < hi else mid


def profile_plan(intent: Intent, info: ModelInfo, host: Host, profile: Profile,
                 calibration: Calibration | None = None) -> Plan:
    """Estimate a concrete reviewed profile without replanning its settings.

    Args:
        intent: Selected purpose.
        info: Model metadata.
        host: Fresh hardware snapshot.
        profile: Concrete launch settings.
        calibration: Optional measured memory correction.

    Returns:
        A plan describing exactly the supplied allocation for preflight.
    """
    if profile.cpu_only:
        host, profile = host.for_cpu(), effective_profile(profile)
    budget = planner.estimate_budget(info, profile, host, calibration)
    slots = max(1, profile.parallel)
    return Plan(intent.key, profile, {}, budget, trial_verdict(profile, host),
                profile.ctx_size // slots)


def tune_goals(intent: Intent, info: ModelInfo, host: Host, base: Profile, runner: Runner,
               goals: TuningGoals, *, headroom_pct: float = 10,
               calibration: Calibration | None = None, max_trials: int = DEFAULT_TRIALS,
               progress: Callable[[TrialEvent], None] | None = None,
               cancel: Callable[[], bool] | None = None,
               baseline: bool = False, policy: TuningPolicy | None = None,
               clock: Callable[[], float] = time.monotonic) -> TuneResult:
    """Search for the largest tested context whose measured turns satisfy every floor.

    Candidates grow toward the ceiling while they pass. A failure bounds the search:
    memory failures first try the placement ladder at the same context (more experts
    to RAM, q8_0 KV, llama.cpp placement), then the context is bisected against the
    largest proven pass until the open interval is within ~5%, never below the intent's
    minimum context (a pass below it is reported, not accepted). Placement at each
    probed context is corrected with measured VRAM: a measured slack that proves the
    model fits fully on the GPU overrides a plan that chose a spill, and measured
    bytes that prove an all-GPU plan cannot hold the context step straight to a MoE
    expert split or llama.cpp's own placement instead of spending a launch on an OOM.

    Args:
        intent: Purpose inherited by the preset.
        info: Parsed model metadata.
        host: Available hardware before tuning.
        base: Base launch settings.
        runner: Injectable measurement implementation.
        goals: Persistent speed floors, context ceiling and benchmark suite.
        headroom_pct: Device memory reserve.
        calibration: Existing memory calibration.
        max_trials: Maximum candidate launches before reporting incomplete search.
        progress: Optional trial event callback.
        cancel: Optional cancellation predicate.
        baseline: Measure the reviewed base first and keep it as a possible winner.
        policy: Groups the search may recalculate; other parameters stay fixed.
        clock: Monotonic clock for the remaining-time estimate in start events.

    Returns:
        Best passing candidate, or an unmet-goal outcome; no configuration is saved.
    """
    if base.cpu_only:
        host, base = host.for_cpu(), effective_profile(base)
    intent = goals.resolve_intent(intent)
    if info.is_embedding or info.is_decision:
        goals = replace(goals, min_effective_tps=0, min_gen_tps=0)
    policy = policy or TuningPolicy(batches=info.is_decision)
    if baseline:
        slots = base.parallel or intent.slots
        base = base.merged(parallel=slots, ctx_size=base.ctx_size or info.ctx_train
                           or planner.ctx_ceiling(intent, info) * slots)
        intent = replace(intent, slots=slots, extra={})
    free = policy.adjustable | ({"ubatch_size"} if info.scores_per_head
                                else set())          # the planner sizes it to the context
    fixed = ({key: value for key, value in base.to_dict().items()
              if key not in free} if baseline or policy != TuningPolicy() else {})
    space = SearchSpace(intent, info, host, headroom_pct, fixed)
    plan = planner.plan(intent, info, host, base, headroom_pct, calibration)
    if plan.verdict == VERDICT_NO and not baseline:
        return TuneResult(intent.key, None, None, message="goals unmet: model does not fit available memory")
    if isinstance(runner, ServerRunner):
        runner.goals = goals
        runner.decision_model = info.is_decision
    ceiling = planner.ctx_ceiling(intent, info)
    floor = planner.ctx_bounds(intent, info)[2]
    minimum_interval = 128 if info.is_decision else 1024
    history: History = []
    trials: list[Trial] = []
    notes: list[str] = []
    passing: list[tuple[Candidate, Measurement]] = []
    seen: set[tuple] = set()
    lo = 0                      # largest context per slot that passed every floor
    hi: int | None = None       # smallest context that provably failed
    speed_failure: tuple[Candidate, Measurement] | None = None   # the trial behind `hi`, if slow
    skipped: list[int] = []     # lower probes inferred to repeat that failure
    cancelled = complete = False
    last_failure = ""
    budget = trial_budget(info, max_trials)
    tiers = () if info.is_decision or info.is_embedding else goals.stretch
    search_budget = budget              # the normal search never spends the stretch reserve
    budget += STRETCH_TRIALS * len(tiers)

    def predicted_gpu_bytes(prof: Profile, context: int) -> int | None:
        """Measured-VRAM prediction for an all-GPU launch of `prof` at `context`.

        Anchored on the largest matching all-GPU trial (same KV cache types and slot
        count, no experts in RAM); the bytes-per-token slope is measured between the
        two largest such points, else the planner's KV estimate.

        Returns:
            Predicted device bytes used, or None without a measured anchor.
        """
        pts = sorted({c.ctx_per_slot: m.vram_used for c, m in history
                      if m.ok and c.profile.gpu_layers == "all" and c.profile.n_cpu_moe == 0
                      and c.profile.cache_type_k == prof.cache_type_k
                      and c.profile.cache_type_v == prof.cache_type_v
                      and c.profile.parallel == prof.parallel and m.vram_used > 0}.items())
        if not pts:
            return None
        slope = 0.0
        if len(pts) >= 2 and pts[-1][0] > pts[-2][0]:
            slope = (pts[-1][1] - pts[-2][1]) / (pts[-1][0] - pts[-2][0])
        if slope <= 0:
            slope = (planner.kv_per_token(info, prof.cache_type_k, prof.cache_type_v)
                     * max(1, prof.parallel))
        if slope <= 0:
            return None
        return pts[-1][1] + int(slope * (context - pts[-1][0]))

    def degrade(cand: Candidate, need: int, how: str) -> Candidate:
        """Placement for a context measured not to fit all-GPU: more experts to RAM on a
        MoE model, else llama.cpp's own placement (``fit`` on).

        Args:
            cand: The all-GPU candidate predicted not to fit.
            need: Its predicted device bytes.
            how: Reason for the probe.

        Returns:
            The replacement candidate, or `cand` unchanged when no alternative exists
            (it will then fail honestly) or it was already tried.
        """
        p = cand.profile
        out = cand
        if space._moe():
            overflow = need - (host.vram_free - space._headroom())
            target = planner.expert_ram_bytes(info, p) + max(overflow, 1)
            split = planner.moe_split(info, target)
            n = min(info.n_layer, max(p.n_cpu_moe + 1, split[0] if split else info.n_layer))
            out = space.candidate(p.merged(n_cpu_moe=n, fit="off"), how)
        elif host.gpus and not host.unified:
            mib = max(planner.headroom_bytes(g.total, headroom_pct)
                      for g in host.gpus) // planner.MiB
            out = space.candidate(p.merged(gpu_layers="auto", fit="on", fit_target=mib), how)
        return cand if profile_key(out.profile) in seen else out

    def next_down(lo: int, hi: int) -> int | None:
        """Next bisection probe, never below the intent's minimum context.

        While nothing at or above the minimum has passed, a probe that would fall below
        it probes the minimum itself instead, and a failure at the minimum ends the search.

        Args:
            lo: Largest context that passed (0 for none).
            hi: Smallest context that provably failed.

        Returns:
            The next context, or None when the search is finished.
        """
        nxt = _bisect_next(lo, hi, minimum_interval=minimum_interval)
        if lo >= floor:
            return nxt
        if hi <= floor:
            return None
        return floor if nxt is None or nxt < floor else nxt

    def repeats_failure(cand: Candidate, failed: tuple[Candidate, Measurement]) -> bool:
        """True when `cand` would measure exactly what failed a speed floor.

        Lowering context only changes speed when it changes placement or shrinks the
        workload, so a probe with the failing trial's placement whose failing workloads
        all fit unchanged at its context would repeat the failure.

        Args:
            cand: The proposed lower probe.
            failed: The trial that failed a speed floor or latency limit.

        Returns:
            Whether the probe can be skipped.
        """
        c0, m0 = failed
        if info.is_decision or not m0.workloads:
            return False
        if profile_key(cand.profile.merged(ctx_size=0)) != profile_key(c0.profile.merged(ctx_size=0)):
            return False
        output, available = turn_budget(cand.ctx_per_slot)
        bad = [w for w in m0.workloads if workload_failure(goals, w)]
        return bool(bad) and all(w.generated_tokens == output
                                 and w.prompt_tokens + w.cached_tokens <= available for w in bad)

    def probe_down(how: str) -> Candidate | None:
        """The next bisection probe, skipping probes that would repeat a speed failure.

        A skipped probe is not launched; its context becomes the new failing bound.

        Args:
            how: Reason shown for the probe.

        Returns:
            The candidate to launch, or None when the search is finished.
        """
        nonlocal hi
        while hi is not None and (nxt := next_down(lo, hi)) is not None:
            cand = at_context(nxt, how)
            if speed_failure is None or not repeats_failure(cand, speed_failure):
                return cand
            skipped.append(nxt)
            hi = nxt
        return None

    def measured_moe_split(prof: Profile, context: int) -> int | None:
        """Expert layers in RAM for `prof` at `context`, from measured MoE trials.

        Anchored on the fitting expert split (same KV types and slots) at the largest
        context not above `context`: its measured VRAM plus the KV of the extra tokens
        gives the overflow (or slack) that more (or fewer) expert layers in RAM must
        cover. Never a count at or below one that ran out of memory, or loaded but did
        not fit, at a context not above `context`.

        Args:
            prof: The planned profile at `context`.
            context: Context per slot of the probe.

        Returns:
            The expert layer count, or None without a measured MoE trial to go by.
        """
        same = [(c, m) for c, m in history
                if c.profile.gpu_layers == "all" and c.profile.n_cpu_moe > 0
                and c.ctx_per_slot <= context
                and (c.profile.cache_type_k, c.profile.cache_type_v, c.profile.parallel)
                == (prof.cache_type_k, prof.cache_type_v, prof.parallel)]
        fit = [(c, m) for c, m in same if space.fits(c, m, history)]
        failed = [c.profile.n_cpu_moe for c, m in same
                  if (m.ok or m.resource_failure) and not space.fits(c, m, history)]
        if not fit and not failed:
            return None
        n = prof.n_cpu_moe
        if fit:
            c_a, m_a = max(fit, key=lambda cm: (cm[0].ctx_per_slot, -cm[0].profile.n_cpu_moe))
            slope = (planner.kv_per_token(info, prof.cache_type_k, prof.cache_type_v)
                     * max(1, prof.parallel))
            need = m_a.vram_used + int(slope * (context - c_a.ctx_per_slot))
            moved = (planner.expert_ram_bytes(info, c_a.profile)
                     + need - (host.vram_free - space._headroom()))
            split = planner.moe_split(info, moved)
            n = split[0] if split else info.n_layer
        if failed:
            n = max(n, max(failed) + 1)
        return min(n, info.n_layer)

    def at_context(context: int, how: str) -> Candidate:
        """Replan placement for the candidate's actual context, keeping unrelated edits,
        then correct it with measured VRAM where the estimate disagrees.

        Args:
            context: Requested context per slot for this trial.
            how: Human-readable reason for the next trial.

        Returns:
            A candidate with placement chosen at this context, rather than at the ceiling.
        """
        fixed = replace(intent, ctx_min=context, ctx_target=context, ctx_max=context)
        proposed = planner.plan(fixed, info, host, base, headroom_pct, calibration)
        cand = space.with_ctx(space.from_plan(proposed), context, how)
        p = cand.profile
        if cand.verdict == VERDICT_SPILL:
            upgrade = p.merged(gpu_layers="all", fit="off", fit_target=0, n_cpu_moe=0)
            need = predicted_gpu_bytes(upgrade, context)
            if (need is not None and host.vram_free - need >= space._headroom()
                    and profile_key(upgrade) not in seen):
                cand = space.candidate(upgrade, how)
        elif p.gpu_layers == "all" and p.n_cpu_moe == 0:
            need = predicted_gpu_bytes(p, context)
            if need is not None and host.vram_free - need < space._headroom():
                cand = degrade(cand, need, how)
        if space._moe() and cand.profile.gpu_layers == "all":
            n = measured_moe_split(cand.profile, context)
            if n is not None and n != cand.profile.n_cpu_moe:
                moved = space.candidate(cand.profile.merged(n_cpu_moe=n, fit="off"), how)
                if profile_key(moved.profile) not in seen:
                    cand = moved
        return cand

    initial_context = min(plan.ctx_per_slot, 32768, ceiling)
    candidate = (space.candidate(base, "baseline") if baseline
                 else at_context(initial_context, HOW_PLAN))
    baseline_measurement: Measurement | None = None
    durations: list[float] = []     # seconds per finished launch, for the time estimate

    def run(cand: Candidate, judge: TuningGoals = goals) -> tuple[Measurement, str, str] | None:
        """Launch one trial, record it and report progress.

        Args:
            cand: The candidate to measure.
            judge: The floors it must meet (a stretch tier's, or the normal goals).

        Returns:
            (measurement, failure or "", headroom/spill reject reason or ""), or None when
            the tune was cancelled before or during the trial (not recorded).
        """
        nonlocal last_failure
        if cancel and cancel():
            return None
        index = len(trials) + 1
        eta = sum(durations) / len(durations) * (budget - len(trials)) if durations else 0.0
        if progress:
            progress(TrialEvent(index, budget, "start", cand.summary,
                                n_cpu_moe=cand.profile.n_cpu_moe, eta_s=eta))
        started = clock()
        if isinstance(runner, ServerRunner):
            runner.goals = judge        # near-floor re-measurement follows the floors in force
        try:
            m = runner.measure(info.path, cand.profile, cancel)
        except KeyboardInterrupt:
            return None
        durations.append(clock() - started)
        if m.cancelled:
            if progress:
                progress(TrialEvent(index, budget, "done", cand.summary, m,
                                    n_cpu_moe=cand.profile.n_cpu_moe))
            return None
        history.append((cand, m))
        seen.add(profile_key(cand.profile))
        reject = space.reject_reason(cand, m, history) if m.ok else ""
        failure = (reject if m.ok else m.error) or goal_failure(judge, m)
        last_failure = failure
        notes.append(failure)
        trials.append(measured_trial(intent.key, info, host, cand, m))
        if progress:
            progress(TrialEvent(index, budget, "done", cand.summary, m, failure,
                                cand.profile.n_cpu_moe))
        return m, failure, reject

    while len(trials) < search_budget:
        outcome = run(candidate)
        if outcome is None:
            cancelled = True
            break
        measurement, failure, reject = outcome
        if candidate.how == "baseline":
            baseline_measurement = measurement
            if not failure and candidate.ctx_per_slot <= ceiling:
                passing.append((candidate, measurement))
                lo = candidate.ctx_per_slot
                if lo >= ceiling:      # nothing larger to search: straight to the variants
                    complete = True
                    break
            proposed = at_context(max(initial_context, min(lo, ceiling)), HOW_PLAN)
            if profile_key(proposed.profile) not in seen:
                candidate = proposed
                continue
            # Identical starting settings were already measured; reuse the baseline
            # to drive the normal bounds instead of launching the same profile twice.
        if not failure and candidate.ctx_per_slot <= ceiling:
            if not passing or passing[-1][0] is not candidate:
                passing.append((candidate, measurement))
            lo = max(lo, candidate.ctx_per_slot)
            if lo >= ceiling:
                complete = True
                break
            if hi is None:
                candidate = at_context(min(ceiling, max(lo + 1, lo * 2)), HOW_CTX_UP)
                continue
            probe = probe_down(HOW_BISECT)
            if probe is None:
                complete = True
                break
            candidate = probe
            continue
        # Memory failures get the placement ladder first (same context); anything else
        # that cannot be retried at this context bounds the bisection.
        resource = (not measurement.ok and measurement.resource_failure) or bool(reject)
        if not measurement.ok and not resource:
            complete = True            # e.g. unknown argument: more trials will not help
            break
        if resource:
            smaller = space.down(candidate, measurement)
            if (smaller is not None and profile_key(smaller.profile) not in seen
                    and smaller.ctx_per_slot > lo):
                if smaller.ctx_per_slot < candidate.ctx_per_slot and \
                        (hi is None or candidate.ctx_per_slot < hi):
                    hi, speed_failure = candidate.ctx_per_slot, None
                candidate = smaller
                continue
        if hi is None or candidate.ctx_per_slot <= hi:
            hi = candidate.ctx_per_slot
            speed_failure = None if resource else (candidate, measurement)
        probe = probe_down(HOW_BISECT)
        if probe is None:
            complete = True
            break
        candidate = probe
    # Stretch tiers, largest first: a bigger context accepted at slower floors.
    def stretch_probe(context: int, judge: TuningGoals) -> tuple[Candidate, Measurement] | None:
        """Judge `context` by a tier's floors, stepping down placement (never context) on
        memory failures; a profile already measured is judged from its earlier trial.

        Args:
            context: Context per request to probe.
            judge: The tier's floors.

        Returns:
            The passing trial, or None (also when cancelled, which sets `cancelled`).
        """
        nonlocal cancelled
        pinned = replace(intent, ctx_min=context, ctx_target=context, ctx_max=context)
        ladder = SearchSpace(pinned, info, host, headroom_pct, space.fixed)
        probe: Candidate | None = at_context(context, HOW_STRETCH)
        while probe is not None:
            key = profile_key(probe.profile)
            prior = next(((c, m) for c, m in history if profile_key(c.profile) == key), None)
            if prior is not None:
                measured, reject = prior[1], (space.reject_reason(*prior, history)
                                              if prior[1].ok else "")
                failure = (reject if measured.ok else measured.error) or goal_failure(judge, measured)
                probe = prior[0]
            elif len(trials) >= budget:
                return None
            else:
                outcome = run(probe, judge)
                if outcome is None:
                    cancelled = True
                    return None
                measured, failure, reject = outcome
            if not failure:
                return probe, measured
            if not (reject or (not measured.ok and measured.resource_failure)):
                return None             # too slow at this context, or a hard error
            # Same context, more modest placement (experts to RAM, q8_0 K/V, spill).
            probe = ladder.down(probe, measured)
            if probe is not None and (profile_key(probe.profile) in seen
                                      or probe.ctx_per_slot < context):
                probe = None
        return None

    tier: StretchTier | None = None
    tier_passing: list[tuple[Candidate, Measurement]] = []
    tier_intent = intent
    reached = max((c.ctx_per_slot for c, _ in passing if c.ctx_per_slot >= floor), default=0)
    trained = planner.ctx_ceiling(replace(intent, ctx_max=0), info)
    lower = [option.min_context for option in tiers[1:]] + [0]
    for option, below in zip(tiers, lower):
        top = min(option.min_context, trained)
        if cancelled or top <= reached:
            break                       # the normal floors already hold at this context
        if top < option.min_context:
            notes.append(f"stretch {option.min_context}: capped at the trained context ({trained})")
        judge = option.floors(goals)
        found = stretch_probe(top, judge)
        # The tier's own context failed: bisect down toward the next tier (or the normal
        # result) with the same floors and keep the largest context that passes.
        lo, hi = max(below, reached), top
        while (found is None and not cancelled and len(trials) < budget
               and (probe_ctx := _bisect_next(lo, hi, minimum_interval=STRETCH_INTERVAL)) is not None):
            if (hit := stretch_probe(probe_ctx, judge)) is not None:
                tier_passing.append(hit)
                lo = probe_ctx
            else:
                hi = probe_ctx
        if found is not None:
            tier_passing = [found]
        if tier_passing:
            tier = option
            best_ctx = max(c.ctx_per_slot for c, _ in tier_passing)
            tier_passing = [cm for cm in tier_passing if cm[0].ctx_per_slot == best_ctx]
            tier_intent = replace(intent, ctx_min=best_ctx, ctx_target=best_ctx, ctx_max=best_ctx)
            break
    # Speed variants of the winner at its context, while the budget lasts.
    while not cancelled and len(trials) < budget:
        if tier is not None:
            winner = pick_winner(tier_intent, info, tier_passing)
        else:
            winner = pick_winner(intent, info, [cm for cm in passing if cm[0].ctx_per_slot >= floor])
        variant = space.variant(winner[0], history) if winner else None
        if variant is None:
            break
        outcome = run(variant, tier.floors(goals) if tier is not None else goals)
        if outcome is None:
            cancelled = True
            break
        if outcome[1]:
            continue
        if tier is not None:
            tier_passing.append((variant, outcome[0]))
        elif variant.ctx_per_slot <= ceiling:
            passing.append((variant, outcome[0]))
    status = "cancelled; " if cancelled else "" if complete else "trial budget reached; "
    inferred = (f" Skipped {len(skipped)} lower context(s) ({', '.join(map(str, skipped))}): "
                "same placement and workload would repeat the speed failure." if skipped else "")
    below = [cm for cm in passing if cm[0].ctx_per_slot < floor]
    passing = [cm for cm in passing if cm[0].ctx_per_slot >= floor]
    if below and not passing:
        largest = max(c.ctx_per_slot for c, _ in below)
        last_failure = (f"floors met only at {largest} tokens/request, below the {intent.key} "
                        f"minimum of {floor}; lower the context goal to accept it")
    if tier is not None:
        return _stretch_result(intent, info, goals, tier, tier_intent, tier_passing, passing,
                               trials, notes, status, cancelled, baseline_measurement,
                               base if baseline else None)
    if not passing:
        message = ("cancelled before any trial ran" if cancelled and not trials else
                   f"{status}goals unmet: {last_failure or 'no passing trial'}.{inferred}")
        loaded = [(c, m) for c, m in history if m.ok and c.ctx_per_slot <= ceiling
                  and not space.reject_reason(c, m, history)]
        above = [cm for cm in loaded if cm[0].ctx_per_slot >= floor]
        near = (max(above, key=lambda cm: (trial_speed(cm[1]), cm[0].ctx_per_slot)) if above else
                max(loaded, key=lambda cm: (cm[0].ctx_per_slot, trial_speed(cm[1])))
                if loaded else None)
        relaxed = None
        if near is not None:
            relaxed = relaxed_goals(goals, near[1], near[0].ctx_per_slot, floor)
            message += (f" Closest: {near[0].ctx_per_slot} tokens/request, "
                        f"{trial_speed(near[1]):.1f} {'requests/s' if info.is_decision else 'TPS'}; "
                        f"it meets {goal_changes_text(goals, relaxed) or 'the same goals'}.")
        return TuneResult(intent.key, None, None, trials=trials, ok=False, message=message,
                          cancelled=cancelled, notes=tuple(notes),
                          baseline=baseline_measurement, baseline_profile=base if baseline else None,
                          closest=near[0] if near else None,
                          closest_measurement=near[1] if near else None, relaxed=relaxed)
    winner = pick_winner(intent, info, passing)
    assert winner is not None
    best, measurement = winner
    rule = (f"Fastest tested configuration at the {intent.key} target context"
            if intent.key == SPEED_INTENT else
            "Largest tested context meeting every enabled speed floor (beyond the target "
            "only when it costs at most 5% speed)")
    why = (f"{rule}: {best.ctx_per_slot} tokens/request; {measurement.effective_tps:.1f} "
           f"effective output TPS per turn (cached prefix + new input). "
           f"{goals.benchmark.capitalize()} workload suite.")
    if info.is_decision:
        why = (f"Largest tested decision context meeting the enabled latency/input limits: "
               f"{best.ctx_per_slot} tokens/request; slowest workload median "
               f"{measurement.latency_ms:.1f} ms. Native System One, "
               f"{goals.benchmark} text-only suite; no generated tokens.")
    reduced = [w.label for w in measurement.workloads if "reduced" in w.label]
    if reduced:
        why += " Reduced workload coverage: " + "; ".join(reduced) + "."
    if moe := _why(space, best, measurement, history):
        why += f" {moe}."
    if measurement.workloads and not info.is_decision:
        reach = max(w.occupancy_tokens + w.generated_tokens for w in measurement.workloads)
        if best.ctx_per_slot > reach * 1.1:
            why += (f" Speed verified up to ~{reach:,} tokens of occupancy, not the whole "
                    f"{best.ctx_per_slot:,}-token window; the Full suite checks up to 95%.")
    why += inferred
    message = f"{status}{why}"
    return TuneResult(intent.key, best, measurement, trials, True, message, cancelled,
                      tuple(notes), why, baseline_measurement, base if baseline else None)


def _stretch_result(intent: Intent, info: ModelInfo, goals: TuningGoals, tier: StretchTier,
                    tier_intent: Intent, tier_passing: list[tuple[Candidate, Measurement]],
                    passing: list[tuple[Candidate, Measurement]], trials: list[Trial],
                    notes: list[str], status: str, cancelled: bool,
                    baseline: Measurement | None, baseline_profile: Profile | None) -> TuneResult:
    """The result of a tune whose winner met a stretch tier rather than the normal floors.

    Args:
        intent: The goal-resolved intent of the normal search.
        info: Model metadata.
        goals: The preset's goals.
        tier: The tier that passed.
        tier_intent: The intent pinned to the tier's context.
        tier_passing: Trials that met the tier's floors.
        passing: Trials that met the normal floors (the fallback comes from them).
        trials: Every trial.
        notes: Every trial's failure or reject reason.
        status: "cancelled; ", "trial budget reached; " or "".
        cancelled: The search was cancelled.
        baseline: The baseline measurement, if one was taken.
        baseline_profile: Its profile.

    Returns:
        A successful result with `fallback` set to the normal winner, if any.
    """
    winner = pick_winner(tier_intent, info, tier_passing)
    assert winner is not None
    best, measurement = winner
    fallback = pick_winner(intent, info, passing)
    below = (f" (the tier's {tier.min_context} did not pass; largest passing context below it)"
             if best.ctx_per_slot < tier.min_context else "")
    why = (f"Stretch tier {tier.text()}: {best.ctx_per_slot} tokens/request{below} at "
           f"{measurement.gen_tps:.1f} output TPS and {measurement.effective_tps:.1f} effective "
           f"TPS per turn. {goals.benchmark.capitalize()} workload suite.")
    why += (f" Normal floors held up to {fallback[0].ctx_per_slot} tokens/request at "
            f"{fallback[1].effective_tps:.1f} effective TPS." if fallback else
            " Nothing met the normal floors.")
    if measurement.workloads:
        reach = max(w.occupancy_tokens + w.generated_tokens for w in measurement.workloads)
        if best.ctx_per_slot > reach * 1.1:
            why += (f" Speed verified up to ~{reach:,} tokens of occupancy, not the whole "
                    f"{best.ctx_per_slot:,}-token window; the Full suite checks up to 95%.")
    return TuneResult(intent.key, best, measurement, trials, True, f"{status}{why}", cancelled,
                      tuple(notes), why, baseline, baseline_profile, stretch=tier,
                      fallback=fallback[0] if fallback else None,
                      fallback_measurement=fallback[1] if fallback else None)


def slow_prompt_note(info: ModelInfo, profile: Profile, benchmark: str) -> str:
    """Advise a lighter benchmark suite when prompt work will run from RAM.

    A MoE model whose experts (or layers, on a partial placement) live in system RAM
    streams those weights over the memory bus for every prompt token, so the normal
    and full suites — whose workloads prime tens of thousands of tokens — can take
    minutes per launch. The quick suite answers the same floors on a 2k turn.

    Args:
        info: Model metadata.
        profile: The candidate's launch settings.
        benchmark: The selected workload suite ("quick", "normal" or "full").

    Returns:
        A hint sentence, or "" when prompts are expected to run at GPU speed.
    """
    if (info.expert_count > 0 and (profile.n_cpu_moe > 0 or profile.gpu_layers != "all")
            and benchmark != "quick"):
        return ("MoE work will run from RAM, so long-prompt workloads are slow to "
                "process; the quick benchmark suite keeps trials short")
    return ""


def _preflight_pool(plan: Plan, host: Host) -> tuple[int, int, str]:
    """The memory pool a plan draws from: (free bytes, total bytes, name)."""
    if plan.verdict == VERDICT_CPU or not host.gpus or host.unified:
        return host.ram_free, host.ram_total, "RAM"
    if plan.verdict == VERDICT_GPU:
        return host.vram_free, host.vram_total, "VRAM"
    return host.vram_free + host.ram_free, host.vram_total + host.ram_total, "VRAM + RAM"


def preflight(plan: Plan, host: Host) -> str | None:
    """Refuse a tune when other processes hold the memory the plan needs.

    "Clearly short" means free memory below ``PREFLIGHT_MARGIN`` (90%) of the plan's
    budget, since the estimate is not exact. Fully-GPU plans are checked against VRAM,
    GPU+CPU plans against VRAM plus RAM, CPU plans (and unified memory) against RAM. A plan
    larger than the pool's total is not refused: unloading would not help, and the search
    steps down from it (see `oversize_note`).

    Args:
        plan: The plan about to be tuned.
        host: A fresh host snapshot (the caller refreshes free memory).

    Returns:
        A human readable refusal, or None when the tune may go ahead.
    """
    need = plan.budget.total()
    if plan.verdict == VERDICT_NO:
        return f"the plan needs {need / GB:.1f} GB, more than this machine has"
    free, total, where = _preflight_pool(plan, host)
    if free >= need * PREFLIGHT_MARGIN or total < need * PREFLIGHT_MARGIN:
        return None
    return (f"needs about {need / GB:.1f} GB but only {free / GB:.1f} GB free {where} is "
            f"available ({(total - free) / GB:.1f} GB held by other processes); stop or "
            "unload other models first")


def oversize_note(plan: Plan, host: Host) -> str:
    """Explain a reviewed baseline that is larger than the machine's memory.

    Args:
        plan: The plan of the reviewed baseline.
        host: Host snapshot.

    Returns:
        A note when the plan needs more than the pool's total, else "".
    """
    need = plan.budget.total()
    free, total, where = _preflight_pool(plan, host)
    if plan.verdict == VERDICT_NO or total >= need * PREFLIGHT_MARGIN:
        return ""
    return (f"the reviewed settings need about {need / GB:.1f} GB, more than the "
            f"{total / GB:.1f} GB {where} this machine has; the baseline will likely fail and "
            "the search steps down to a smaller context or placement")


def attention_buffer_warning(info: ModelInfo, profile: Profile, host: Host, pct: float) -> str:
    """Warn when the reviewed context and microbatch cannot fit on a model with a score buffer.

    Models with `ModelInfo.scores_per_head` (Inkling 2) allocate a CUDA compute buffer that
    grows with ``ubatch x context``, which the usual memory check does not see: a preset can
    look fine and still fail to start. The GPU-resident part is the dense weights (all of
    them unless experts are held in RAM) plus KV, that buffer and the runtime overhead.

    Args:
        info: Model metadata.
        profile: The reviewed launch settings (ubatch 0 means llama.cpp's default of 512).
        host: Host snapshot.
        pct: Headroom percentage.

    Returns:
        A warning naming the buffer and the microbatch that would fit, or "" when the model
        has no such buffer, the host has no GPU, or the settings fit.
    """
    if not info.scores_per_head or not host.gpus or profile.cpu_only or not profile.ctx_size:
        return ""
    budget = planner.estimate_budget(info, profile, host)
    experts_in_ram = profile.n_cpu_moe > 0 or bool(profile.override_tensor)
    weights = info.dense_bytes if experts_in_ram and info.dense_bytes else info.size
    resident = weights + budget.kv + budget.compute + budget.overhead
    limit = planner.gpu_limit(host, pct)
    if resident <= limit:
        return ""
    ubatch = profile.ubatch_size or 512
    fitting = planner.scores_ubatch(info, profile.ctx_size)
    return (f"{info.architecture} builds an attention-score buffer that grows with microbatch x "
            f"context: {profile.ctx_size} ctx at ubatch {ubatch} needs about "
            f"{budget.compute / GB:.1f} GB of compute buffer, so the GPU-resident part "
            f"({resident / GB:.1f} GB) exceeds the {limit / GB:.1f} GB usable VRAM and the "
            f"reviewed settings are likely to fail with an out-of-memory error. Set "
            f"ubatch_size to {fitting} (or lower the context); the tuner will try that "
            "because it sizes ubatch_size to the context for this model")


# --------------------------------------------------------------------------- the real runner

def _now() -> str:
    """Current UTC time as an ISO timestamp (seconds)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def health_timeout(size: int) -> float:
    """Seconds to wait for ``/health`` while a model of `size` bytes loads.

    ``HEALTH_BASE`` (60 s) plus ``HEALTH_PER_GB`` (20 s) per GB of model file, capped at
    ``HEALTH_MAX`` (30 min): loading a cold file from a slow disk at ~50 MB/s still fits.

    Args:
        size: Model file size in bytes.

    Returns:
        The timeout in seconds.
    """
    return min(HEALTH_MAX, HEALTH_BASE + HEALTH_PER_GB * size / GB)


def parse_build(text: str) -> str:
    """The version from ``llama-server --version`` output (``version: 0.5.0-dev (build 1, ...)``).

    Args:
        text: Combined stdout and stderr.

    Returns:
        The text after ``version:``, or "" when there is no such line.
    """
    for line in text.splitlines():
        if line.strip().lower().startswith("version:"):
            return line.split(":", 1)[1].strip()
    return ""


_PREFIX_RE = re.compile(r"^\d+(?:\.\d+)*\s+[A-Z]\s+")      # "0.00.175.656 E " log prefix
_ERROR_LEVEL_RE = re.compile(r"^\S+\s+E\s")
_ROOT_CAUSE_RE = re.compile(r"error loading model|unknown model architecture|^error:", re.I)


def classify_failure(log_tail: str) -> str:
    """Name why llama-server failed to come up, from the end of its log.

    Args:
        log_tail: The last part of the server's output.

    Returns:
        ``"out of memory: <line>"``, ``"unknown argument: <line>"`` or ``"load failed: <line>"``.
        The line is the first one matching the kind (the root cause comes before its
        follow-up errors); for "load failed" the first line naming a loading error, else the
        first error-level line, else the last line. The timestamp/level prefix is removed.
    """
    lines = [ln.strip() for ln in log_tail.splitlines() if ln.strip()]

    def show(line: str) -> str:
        return _PREFIX_RE.sub("", line)[:200]

    for kind, pattern in ((ERR_OOM, _OOM_RE), (ERR_ARGS, _ARGS_RE)):
        hits = [ln for ln in lines if pattern.search(ln)]
        if hits:
            return f"{kind}: {show(hits[0])}"
    errors = [ln for ln in lines if _ERROR_LEVEL_RE.match(ln) or re.search(r"\berror\b", ln, re.I)]
    cause = [ln for ln in errors if _ROOT_CAUSE_RE.search(_PREFIX_RE.sub("", ln))]
    pick = (cause or errors or lines[-1:] or ["no log output"])[0]
    return f"{ERR_LOAD}: {show(pick)}"


def logged_memory_buffers(log: Path, *, cpu_only: bool | None = None) -> tuple[int, int]:
    """Read allocation lines, excluding summaries and buffers outside the execution pool.

    Args:
        log: Isolated trial log produced by llama.cpp.
        cpu_only: CPU buffers only when true, device buffers only when false, all when None.

    Returns:
        Attention KV and compute buffer bytes; missing measurements remain zero.
    """
    try:
        with log.open("r", errors="replace") as handle:
            text = handle.read(2 * 1024 * 1024)
    except OSError:
        return 0, 0
    matches = re.findall(r"(\S+)\s+(KV|compute) buffer size\s*=\s*([\d.]+)\s*(KiB|MiB|GiB)", text)
    units = {"KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3}
    totals = {"KV": 0.0, "compute": 0.0}
    for device, kind, value, unit in matches:
        cpu_buffer = device.startswith("CPU")
        if cpu_only is not None and cpu_buffer != cpu_only:
            continue
        if cpu_only is False and "Host" in device:
            continue
        amount = float(value) * units[unit]
        if math.isfinite(amount) and amount > 0:
            totals[kind] += amount
    return round(totals["KV"]), round(totals["compute"])


def logged_kv_bytes(log: Path) -> int:
    """Read all per-buffer KV allocations for legacy reporting.

    Args:
        log: Isolated trial log.

    Returns:
        Summed KV bytes without duplicate summary totals.
    """
    return logged_memory_buffers(log)[0]


def live_devices(bin_dir: str) -> list[Device]:
    """Devices with current free memory: nvidia-smi when it works, else ``--list-devices``."""
    return hardware.nvidia_smi_devices() or hardware.list_devices(bin_dir)


class ServerRunner:
    """Measure a profile by launching a real llama-server (``Runner`` implementation).

    One `measure` call: pick a free loopback port, snapshot device and system memory, start
    the server in its own process group with the profile (host forced to 127.0.0.1, port
    chosen, no API key, no idle sleep), wait for ``/health``, snapshot memory again, send the
    fixed benchmark request, and always stop the process group and wait for it to be gone.

    Args:
        cfg: Config (for ``bin_dir``).
        popen: Process launcher with the signature of `subprocess.Popen`.
        http: Factory for an HTTP client, called with ``base_url`` and ``timeout`` keywords;
            the client needs ``request(method, path, **kw)`` and context-manager support.
        devices: Returns the devices with their *current* free memory.
        run: ``subprocess.run`` compatible callable, used for ``--version``.
        ram_free: Returns the available system RAM in bytes.
        clock: Monotonic clock in seconds.
        sleep: Sleep function.
        support: Records a failed load's ``unknown model architecture`` for this build
            (or None).
        goals: Optional workload suite and goals for measured requests.
        engine: Engine dialect `build_command` renders argv for (a llama.cpp-family
            engine name; the binary itself always comes from ``cfg.bin_dir``).
    """

    def __init__(self, cfg: Config, *, popen: Callable[..., Any] = subprocess.Popen,
                 http: Callable[..., Any] = httpx.Client,
                 devices: Callable[[], list[Device]] | None = None,
                 run: Callable[..., Any] = subprocess.run,
                 ram_free: Callable[[], int] | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 support: SupportChecker | None = None,
                 goals: TuningGoals | None = None,
                 engine: str = "llamacpp") -> None:
        self.cfg = cfg
        self.goals = goals
        self.decision_model: bool = False
        self.engine = engine
        self._popen = popen
        self._http = http
        self._devices = devices or (lambda: live_devices(cfg.bin_dir))
        self._run = run
        self._ram_free = ram_free or (lambda: hardware.read_memory()[1])
        self._clock = clock
        self._sleep = sleep
        self._support = support
        self._build: str | None = None

    # -- helpers ---------------------------------------------------------------------

    def build(self) -> str:
        """The llama-server version string, asked once and cached.

        Returns:
            E.g. ``0.5.0-dev (build 1, commit 5fc4f3c)``; "" when it cannot be determined.
        """
        if self._build is None:
            argv = [str(Path(self.cfg.bin_dir) / "llama-server"), "--version"]
            try:
                proc = self._run(argv, capture_output=True, text=True, timeout=VERSION_TIMEOUT)
            except (OSError, subprocess.SubprocessError):
                return ""
            text = "\n".join(str(getattr(proc, a, "") or "") for a in ("stdout", "stderr"))
            self._build = parse_build(text)
        return self._build

    def _snapshot(self, cpu_only: bool = False) -> tuple[int, int]:
        """Measure available execution memory without querying GPUs for CPU-only trials.

        Args:
            cpu_only: Exclude GPU measurements entirely.

        Returns:
            Free device memory and available system RAM in bytes.
        """
        return (0 if cpu_only else sum(d.free for d in self._devices())), self._ram_free()

    @staticmethod
    def _new_log(model: Path) -> Path:
        """A fresh log file in the llamactl log directory."""
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f"tune-{model.stem}-", suffix=".log", dir=LOG_DIR)
        os.close(fd)
        return Path(name)

    @staticmethod
    def _tail(log: Path) -> str:
        """The last part of a log file ("" when unreadable)."""
        try:
            with log.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - LOG_TAIL_BYTES))
                return fh.read().decode(errors="replace")
        except OSError:
            return ""

    def _stop(self, pid: int) -> None:
        """Stop the process group (SIGTERM, then SIGKILL after the grace period) and wait.

        Does nothing when the process is already gone, so a recycled pid is never signalled.
        """
        if not pid_alive(pid):
            return
        terminate_group(pid, timeout=STOP_GRACE, sleep=self._sleep)
        waited = 0.0
        while pid_alive(pid) and waited < GONE_WAIT:
            self._sleep(0.1)
            waited += 0.1

    def _settle(self, baseline: int) -> None:
        """Wait for the stopped server's device memory to come back.

        Drivers (WDDM in particular) release device memory lazily; the next trial's
        pre-launch snapshot would otherwise see less free memory than it really has,
        and a ``fit`` placement would under-offload. Polls until the free total is back
        at `baseline` (free bytes before the launch), stops changing, or `SETTLE_MAX`
        passes; never raises.
        """
        last, stable = -1, 0
        deadline = self._clock() + SETTLE_MAX
        while self._clock() < deadline and stable < 2:
            try:
                free = sum(d.free for d in self._devices())
            except Exception:
                return
            if free >= baseline:
                return
            stable = stable + 1 if 0 <= last and free <= last else 0
            last = free
            self._sleep(SETTLE_POLL)

    # -- measuring -------------------------------------------------------------------

    def measure(self, model: Path, profile: Profile,
                cancel: Callable[[], bool] | None = None) -> Measurement:
        """Launch, benchmark and stop; see the class description.

        Args:
            model: GGUF file.
            profile: Settings to launch with.
            cancel: Checked before the launch, on every health poll and before the benchmark
                request; when it returns True the server is stopped and a failed measurement
                whose error starts with ``cancelled`` is returned (the single benchmark
                request, once sent, is waited for).

        Returns:
            The measurement. Every failure to start, load or answer is ``ok=False`` with an
            ``error`` (``out of memory``, ``timeout``, ``unknown argument``, ``load failed``
            or ``benchmark failed``, then a detail and the log path). A bug in the code
            around the call raises, after the process has been stopped.
        """
        build = self.build()
        if cancel is not None and cancel():
            return Measurement(error=f"{ERR_CANCELLED}: before the launch", at=_now(), build=build)
        try:
            port = next_free_port(set(), LOOPBACK)
        except RuntimeError as e:
            return Measurement(error=f"{ERR_LOAD}: {e}", at=_now(), build=build)
        prof = profile.merged(host=LOOPBACK, port=port, api_key="", sleep_idle=0)
        argv = build_command(self.cfg, str(model), prof, port, engine=self.engine)
        log = self._new_log(model)
        vram_before, ram_before = self._snapshot(prof.cpu_only)
        start = self._clock()
        try:
            with log.open("ab") as fh:
                proc = self._popen(argv, stdout=fh, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError as e:
            return Measurement(error=f"{ERR_LOAD}: cannot start {argv[0]}: {e}", at=_now(),
                               build=build)
        try:
            m = self._measure_running(proc.pid, prof, port, model, log, start, vram_before,
                                      ram_before, build, cancel)
        finally:
            self._stop(proc.pid)
            if not prof.cpu_only:
                self._settle(vram_before)
        if m.ok or m.cancelled:
            log.unlink(missing_ok=True)
        return m

    def _measure_running(self, pid: int, prof: Profile, port: int, model: Path, log: Path,
                         start: float, vram_before: int, ram_before: int, build: str,
                         cancel: Callable[[], bool] | None = None) -> Measurement:
        """Everything after the process started: wait, snapshot, benchmark.

        `cancel` is checked on every health poll and once more before the benchmark request.
        """
        def failed(error: str, load_s: float = 0.0) -> Measurement:
            return Measurement(error=f"{error} (log: {log})", load_s=load_s, at=_now(), build=build)

        try:
            size = model.stat().st_size
        except OSError:
            size = 0
        with self._http(base_url=f"http://{LOOPBACK}:{port}", timeout=REQUEST_TIMEOUT) as client:
            while True:
                if cancel is not None and cancel():
                    return failed(f"{ERR_CANCELLED}: stopped while the model was loading",
                                  self._clock() - start)
                if not pid_alive(pid):
                    tail = self._tail(log)
                    if self._support is not None and (arch := unknown_arch(tail)):
                        self._support.record_failure(arch, build)
                    return failed(classify_failure(tail), self._clock() - start)
                try:
                    if client.request("GET", "/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if self._clock() - start >= health_timeout(size):
                    return failed(f"{ERR_TIMEOUT}: /health not ready after "
                                  f"{self._clock() - start:.0f} s", self._clock() - start)
                self._sleep(POLL_INTERVAL)
            load_s = self._clock() - start
            if cancel is not None and cancel():
                return failed(f"{ERR_CANCELLED}: stopped before the benchmark", load_s)
            vram_load, ram_load = self._snapshot(prof.cpu_only)
            try:
                workloads: tuple[WorkloadMeasurement, ...] = ()
                if self.goals is not None and (self.decision_model or not prof.embedding):
                    context = (prof.ctx_size or 4096) // max(1, prof.parallel)
                    workloads = (DecisionBenchmark(client, self._clock, cancel).run(context, self.goals)
                                 if self.decision_model else self._workloads(client, context, cancel))
                    prompt_tps = min(w.prompt_tps for w in workloads)
                    gen_tps = min(w.gen_tps for w in workloads)
                else:
                    prompt_tps, gen_tps = (self._embed(client) if prof.embedding else
                                           self._complete(client, (prof.ctx_size or 4096) //
                                                           max(1, prof.parallel)))
            except (httpx.HTTPError, ValueError, KeyError, TypeError, OverflowError) as e:
                error = str(e)
                try:
                    with log.open("a", encoding="utf-8") as fh:
                        fh.write(f"\nllamactl benchmark: {error}\n")
                except OSError:
                    pass  # Keep the benchmark failure even if its log cannot be appended.
                return failed(error if error.startswith(ERR_CANCELLED)
                              else f"{ERR_BENCH}: {error}", load_s)
            vram_end, ram_end = self._snapshot(prof.cpu_only)
        kv_bytes, compute_bytes = logged_memory_buffers(log, cpu_only=prof.cpu_only)
        return Measurement(
            ok=True, load_s=load_s, vram_used=max(0, vram_before - min(vram_load, vram_end)),
            ram_used=max(0, ram_before - min(ram_load, ram_end)), prompt_tps=prompt_tps,
            gen_tps=gen_tps, at=_now(), build=build,
            effective_tps=min((w.effective_tps for w in workloads), default=0.0),
            request_s=sum(w.request_s for w in workloads),
            prompt_tokens=sum(w.prompt_tokens for w in workloads),
            generated_tokens=sum(w.generated_tokens for w in workloads),
            cached_tokens=sum(w.cached_tokens for w in workloads), workloads=workloads,
            benchmark_level=(self.goals.benchmark if workloads and self.goals else
                             "embedding fixed input" if prof.embedding else "legacy"),
            active_requests=1, kv_bytes=kv_bytes, compute_bytes=compute_bytes,
            benchmark_kind="decision" if self.decision_model else "")

    def _completion(self, client: Any, prompt: list[int], n_predict: int,
                    cache_prompt: bool, timeout: float) -> tuple[dict, float]:
        """One ``POST /completion`` pinned to slot 0; returns (body, wall seconds).

        Args:
            client: Trial server HTTP client.
            prompt: Prompt as token IDs.
            n_predict: Tokens to generate.
            cache_prompt: Keep the prompt in the KV cache for reuse (the realistic
                setting); False only marks the cold turns.
            timeout: Request timeout in seconds.

        Returns:
            (response JSON, request wall time).

        Raises:
            ValueError: On a non-200 status.
        """
        started = self._clock()
        response = client.request("POST", "/completion", timeout=timeout, json={
            "id_slot": 0, "prompt": prompt, "n_predict": n_predict,
            "cache_prompt": cache_prompt, "seed": 42, "temperature": 0, "stream": False,
            "ignore_eos": True})
        elapsed = self._clock() - started
        if response.status_code != 200:
            raise ValueError(f"completion HTTP {response.status_code}")
        return response.json(), elapsed

    def _prime(self, client: Any, prompt: list[int], n_predict: int = PRIME_PREDICT) -> None:
        """Seed slot 0's KV cache with `prompt` without measuring it.

        Used for the discarded warmup (which also generates a few tokens to warm the
        decode path) and to place the cached prefix — or evict the previous sequence —
        before a turn request. Only the HTTP status is checked.

        Raises:
            ValueError: On a non-200 status.
        """
        self._completion(client, prompt, n_predict, True,
                         max(BENCH_TIMEOUT, len(prompt) / 20 + 30))

    def _turn(self, client: Any, label: str, prompt: list[int], output: int,
              cache_prefix: int) -> WorkloadMeasurement:
        """One measured turn at `cache_prefix` expected cached tokens.

        `cache_prefix` 0 is a cold turn (no cache coverage allowed); larger values
        require the server to report that prefix served from the cache (up to one
        turn's worth of boundary loss). Turn duration is the server's own prompt +
        predicted time when reported, else the request's wall time — serializing and
        transporting the prompt is client cost, not turn time.

        Args:
            client: Trial server HTTP client.
            label: Workload label for error messages and reports.
            prompt: Turn prompt as token IDs (prefix + delta).
            output: ``n_predict`` for the turn.
            cache_prefix: Tokens of `prompt`'s head expected already in the KV cache.

        Returns:
            The measured workload.

        Raises:
            ValueError: On truncation, unverified cache coverage, or invalid timings.
        """
        body, elapsed = self._completion(client, prompt, output, cache_prefix > 0,
                                         max(BENCH_TIMEOUT, len(prompt) / 20 + 30))
        if body.get("truncated"):
            raise ValueError(f"{label}: server truncated benchmark context")
        timings = body["timings"]
        generated = int(timings["predicted_n"])
        processed = int(timings["prompt_n"])
        cached = int(timings.get("cache_n", 0))
        prompt_rate = float(timings["prompt_per_second"])
        gen_rate = float(timings["predicted_per_second"])
        prompt_ms, predicted_ms = timings.get("prompt_ms"), timings.get("predicted_ms")
        server_s = ((float(prompt_ms) + float(predicted_ms)) / 1000
                    if isinstance(prompt_ms, (int, float))
                    and isinstance(predicted_ms, (int, float)) else elapsed)
        count = len(prompt)
        if (generated <= 0 or generated > output or not math.isfinite(server_s)
                or server_s <= 0):
            raise ValueError(f"{label}: invalid output count or request duration")
        # The measured turn must be the turn it claims: every prompt token accounted
        # for, nothing cached on a cold turn, and a cached-prefix turn must actually
        # have reused its prefix (a little boundary loss is tolerated).
        if (cached + processed != count or processed <= 0
                or (cache_prefix == 0 and cached != 0)
                or cached < max(0, cache_prefix - TURN_TOKENS)):
            raise ValueError(f"{label}: cached-prefix coverage not verified "
                             f"({cached} cached + {processed} processed of {count})")
        if any(not math.isfinite(rate) or rate <= 0 for rate in (prompt_rate, gen_rate)):
            raise ValueError(f"{label}: invalid prompt/generation speed")
        return WorkloadMeasurement(label, processed, generated, server_s,
                                   prompt_rate, gen_rate, cached)

    def _near_floor(self, w: WorkloadMeasurement) -> bool:
        """True when the sample is not comfortably above every enabled floor.

        A sample within `NEAR_FLOOR` of any floor is measured twice more and the
        median stands, so one noisy request cannot pass or fail a candidate alone.
        """
        goals = self.goals
        assert goals is not None
        return any(floor > 0 and value < floor * NEAR_FLOOR
                   for value, floor in ((w.effective_tps, goals.min_effective_tps),
                                        (w.prompt_tps, goals.min_prompt_tps),
                                        (w.gen_tps, goals.min_gen_tps)))

    def _workloads(self, client: Any, context: int,
                   cancel: Callable[[], bool] | None = None) -> tuple[WorkloadMeasurement, ...]:
        """Measure practical turns at increasing context occupancy.

        A workload is the interaction a real client produces: a prefix already in the
        KV cache plus a turn's new input and generation (`TURN_TOKENS` delta + the
        generated answer). Occupancies at or under `TURN_TOKENS` have no prefix to
        reuse and are measured cold. One warmup request runs first so kernel
        initialization and clock ramp are not charged to the first workload. A
        workload's prime is capped at ~`PRIME_BUDGET_S` seconds of prompt processing
        at the previously measured speed, so models with slow prompt paths (MoE
        experts or layers in RAM) still cover the same occupancies in bounded time;
        near-floor retesting is likewise skipped when one extra turn would exceed
        `RESAMPLE_TURN_S`.

        Args:
            client: Trial server HTTP client.
            context: Actual context per request.
            cancel: Cancellation check between workload requests.

        Returns:
            Individual workloads, each including actual tokens and turn duration.

        Raises:
            ValueError: If tokenization or completion fails or no tokens are generated.
        """
        assert self.goals is not None
        output, available = turn_budget(context)
        if self.goals.benchmark == "full":
            requested = [(f"{pct}% context", int(context * pct / 100))
                         for pct in (5, 25, 50, 75, 95)]
        else:
            requested = [("Quick 2k", 2048)]
            if self.goals.benchmark == "normal":
                requested.append(("Harness 25k", 25000))
        maximum = max(min(tokens, available) for _, tokens in requested)
        # Tokenize once for all workloads, then send token IDs to avoid character estimates
        # being mistaken for the model's actual input occupancy.
        paragraph = _BENCH_PARA.format(n=1)
        text = " ".join(paragraph for _ in range(maximum // 60 + 1))
        tokens: list[int] = []
        for _ in range(8):
            response = client.request("POST", "/tokenize", json={
                "content": text, "add_special": True})
            if response.status_code != 200:
                raise ValueError(f"tokenization HTTP {response.status_code}")
            tokens = response.json()["tokens"]
            if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
                raise ValueError("tokenizer did not return token IDs")
            if len(tokens) >= maximum:
                break
            text += " " + text
        if len(tokens) < maximum:
            raise ValueError("tokenizer returned too few tokens for requested workloads")
        evict = next(([t] for t in tokens if t != tokens[0]), tokens[:1])
        # Warmup: the first inference pays kernel/graph init, clock ramp and page-in;
        # its result is discarded so those costs land outside the measured turns.
        self._prime(client, tokens[:min(WARMUP_TOKENS, maximum)], WARMUP_PREDICT)
        results: list[WorkloadMeasurement] = []
        prompt_tps = 0.0            # the previous workload's prompt speed; bounds the next prime
        for label, wanted in requested:
            count = min(max(1, wanted), available)
            note = f" (reduced to {count} input tokens for this context)" if count < wanted else ""
            if prompt_tps:
                scaled = TURN_TOKENS + int(prompt_tps * PRIME_BUDGET_S)
                if count > scaled:
                    count = scaled
                    note = (f" (capped at {count} input tokens: ~{PRIME_BUDGET_S:.0f} s of "
                            f"prompt at {prompt_tps:.0f} tok/s)")
            label += note
            prefix = max(0, count - TURN_TOKENS)
            samples: list[WorkloadMeasurement] = []
            for attempt in range(3):
                if attempt and (not self._near_floor(samples[0])
                                or (count - prefix) / max(1.0, samples[0].prompt_tps)
                                > RESAMPLE_TURN_S):
                    break               # above every floor, or one more turn is too slow to repeat
                if cancel and cancel():
                    raise ValueError(f"{ERR_CANCELLED}: stopped between workloads")
                if prefix:
                    self._prime(client, tokens[:prefix])        # cached-prefix turn
                else:
                    self._prime(client, evict)                  # make the next turn cold
                samples.append(self._turn(client, label, tokens[:count], output, prefix))
            keep = sorted(samples, key=lambda w: w.effective_tps)[len(samples) // 2]
            results.append(replace(keep, samples=len(samples)))
            prompt_tps = keep.prompt_tps or prompt_tps
        return tuple(results)

    @staticmethod
    def _complete(client: Any, ctx_per_slot: int) -> tuple[float, float]:
        """Benchmark a generative model with ``POST /completion``.

        Args:
            client: HTTP client for the trial server.
            ctx_per_slot: Context each slot gets; the prompt takes about half of it (capped
                at ``BENCH_PROMPT_TOKENS``) so prompt processing exercises a realistic part
                of the window.

        Returns:
            (prompt tokens/s, generation tokens/s) from the response's ``timings``.

        Raises:
            ValueError: On an HTTP error status, a body without ``timings``, or no speed.
        """
        r = client.request("POST", "/completion", timeout=BENCH_TIMEOUT, json={
            "prompt": bench_prompt(ctx_per_slot), "n_predict": 128, "cache_prompt": False,
            "seed": 42, "temperature": 0, "stream": False})
        if r.status_code != 200:
            raise ValueError(f"HTTP {r.status_code}: {str(r.text).strip()[:120]}")
        timings = r.json()["timings"]
        gen = float(timings["predicted_per_second"])
        if gen <= 0:
            raise ValueError("the server generated no tokens")
        return float(timings.get("prompt_per_second", 0.0)), gen

    def _embed(self, client: Any) -> tuple[float, float]:
        """Benchmark an embedding model with ``POST /v1/embeddings``.

        Returns:
            (prompt tokens/s, 0.0). The speed is the response's ``usage.prompt_tokens`` over
            the request's wall time; 0.0 when the response carries no usage.

        Raises:
            ValueError: On an HTTP error status or a body without ``data``.
        """
        t0 = self._clock()
        r = client.request("POST", "/v1/embeddings", timeout=BENCH_TIMEOUT,
                           json={"input": EMBED_TEXT, "model": "tune"})
        elapsed = self._clock() - t0
        if r.status_code != 200:
            raise ValueError(f"HTTP {r.status_code}: {str(r.text).strip()[:120]}")
        body = r.json()
        if not body["data"]:
            raise ValueError("no embedding returned")
        usage = body.get("usage") if isinstance(body, dict) else None
        tokens = float(usage.get("prompt_tokens", 0)) if isinstance(usage, dict) else 0.0
        return (tokens / elapsed if tokens > 0 and elapsed > 0 else 0.0), 0.0
