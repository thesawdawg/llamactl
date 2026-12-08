"""Optimal settings: the largest context that still generates fast enough on this machine.

The planner knows what fits in memory but not how fast it runs, so this module adds a speed
estimate and walks the planner's context tiers from the largest down until the estimate
reaches the floor. Speed comes from your own tuning history when a measured launch matches
the placement (labelled "measured"), otherwise from how much of the per-token weight traffic
has to come from system RAM instead of VRAM (labelled "estimate").
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from . import planner
from .calibration import Calibration
from .config import Profile
from .gguf import ModelInfo
from .goals import TuningPolicy
from .hardware import Host
from .intents import Intent

SPEED_FLOOR = 11.5
"""Generation tokens/s a recommendation must keep (the default of the dialog)."""

CPU_SLOWDOWN = 7.0
"""How much slower a byte read from system RAM is than one read from VRAM (about 50 vs 400 GB/s)."""

ASSUMED_GPU_BW = 300e9
"""Bytes/s of weight traffic assumed for the GPU when no measured launch of the model exists."""

ASSUMED_CPU_BW = 40e9
"""Bytes/s assumed for a CPU-only host."""

TYPICAL_PROMPT = 20_000
"""Tokens of a typical long request (an agent's system prompt plus history) in the read-time estimate."""

PROMPT_RATIO = 12.0
"""Prompt tokens/s per generated token/s at ubatch 256 and no depth, for models with a score buffer.
Measured on Inkling 2 Mini IQ3_XXS (RTX 4060 Ti): 386 prompt vs 42 generation tok/s at 24k tokens."""

PROMPT_DEPTH = 75_000
"""Prompt speed halves-ish with depth: average speed is ``speed / (1 + tokens / PROMPT_DEPTH)``."""

GEN_DEPTH = 188_000
"""Generation speed at depth: ``speed / (1 + tokens / GEN_DEPTH)`` (47 -> 36 tok/s at 58k tokens)."""

UBATCH_FACTOR = {32: 0.70, 64: 0.82, 128: 0.91, 256: 1.0, 512: 1.04}
"""Relative prompt speed by microbatch size (measured 248 / 350 / 386 tok/s at 32 / 128 / 256)."""

SLOW_PROMPT_S = 60.0
"""Reading a typical long prompt slower than this earns a warning."""


@dataclass(frozen=True)
class Speed:
    """A generation speed with where it came from.

    Attributes:
        tps: Tokens per second.
        source: "measured" (an identical tuned launch) or "estimate".
        note: One line explaining the number.
    """

    tps: float
    source: str
    note: str


@dataclass(frozen=True)
class Step:
    """One page of the walkthrough.

    Attributes:
        title: Short heading.
        value: The recommended setting(s), as shown.
        why: What this setting does and why it was chosen.
    """

    title: str
    value: str
    why: str


@dataclass(frozen=True)
class Recommendation:
    """The recommended settings and the reasoning behind them.

    Attributes:
        profile: The full recommended profile.
        changes: Setting key -> value for the fields that differ from the reviewed profile.
        reasons: Setting key -> why, for the changed fields.
        steps: The walkthrough pages.
        speed: Speed behind the choice.
        floor: The generation floor that was applied.
        met: Whether the chosen context reaches the floor.
        ctx_per_slot: Context per slot of the recommendation.
        warnings: Things to know before applying it.
    """

    profile: Profile
    changes: dict[str, object]
    reasons: dict[str, str]
    steps: tuple[Step, ...]
    speed: Speed
    floor: float
    met: bool
    ctx_per_slot: int
    warnings: tuple[str, ...] = field(default_factory=tuple)


def active_bytes(info: ModelInfo) -> float:
    """Weight bytes read per generated token (a MoE reads only its routed experts).

    Args:
        info: Model metadata.

    Returns:
        The dense weights plus the routed share of the experts; the whole file for a dense model.
    """
    if info.expert_count > 0 and info.expert_used > 0 and info.expert_bytes and info.dense_bytes:
        return info.dense_bytes + sum(info.expert_bytes) * info.expert_used / info.expert_count
    if info.expert_count > 0 and info.expert_used > 0:
        return info.size * info.expert_used / info.expert_count
    return float(info.size)


def cpu_fraction(info: ModelInfo, prof: Profile) -> float:
    """Share of the per-token weight traffic served from system RAM.

    Args:
        info: Model metadata.
        prof: The launch settings (`n_cpu_moe`, `gpu_layers`, `cpu_only`).

    Returns:
        0 for everything in VRAM, 1 for CPU only.
    """
    if prof.cpu_only:
        return 1.0
    total = active_bytes(info)
    if total <= 0:
        return 0.0
    if info.expert_count > 0 and info.expert_bytes and prof.n_cpu_moe > 0:
        share = info.expert_used / info.expert_count if info.expert_used else 1.0
        return min(1.0, sum(info.expert_bytes[:prof.n_cpu_moe]) * share / total)
    if isinstance(prof.gpu_layers, int) and 0 <= prof.gpu_layers < info.n_layer > 0:
        return 1.0 - prof.gpu_layers / info.n_layer
    return 0.0


def speed_of(info: ModelInfo, prof: Profile, host: Host,
             calibration: Calibration | None = None) -> Speed:
    """Estimate generation speed for a profile.

    A measured launch of this model with the same cache types, slots and placement wins.
    Otherwise the speed of the model's fastest measured fully-on-GPU launch (or an assumed
    memory bandwidth) is scaled by the share of traffic that comes from RAM.

    Args:
        info: Model metadata.
        prof: The settings to estimate.
        host: Host snapshot.
        calibration: Measured tuning history, or None.

    Returns:
        The speed and its source.
    """
    trials = [t for t in (calibration.trials_for(info.path) if calibration else ())
              if t.measurement.ok and t.measurement.gen_tps > 0]
    same = [t for t in trials
            if all(t.profile.get(k) == getattr(prof, k)
                   for k in ("cache_type_k", "cache_type_v", "parallel", "n_cpu_moe",
                             "gpu_layers", "override_tensor"))]
    if same:
        t = same[-1]
        return Speed(t.measurement.gen_tps, "measured",
                     f"your tune on {t.measurement.at[:10] or 'an earlier day'} with this placement")
    f = cpu_fraction(info, prof)
    gpu_runs = [t.measurement.gen_tps for t in trials
                if cpu_fraction(info, Profile.from_dict(t.profile)) == 0.0]
    if gpu_runs and f < 1.0:
        full, how = max(gpu_runs), "your fastest all-GPU tune of this model"
    elif host.gpus and not prof.cpu_only:
        full, how = ASSUMED_GPU_BW / max(active_bytes(info), 1.0), "an assumed 300 GB/s GPU"
    else:
        return Speed(ASSUMED_CPU_BW / max(active_bytes(info), 1.0), "estimate",
                     "CPU only at an assumed 40 GB/s of memory bandwidth")
    tps = full / (1.0 + (CPU_SLOWDOWN - 1.0) * f)
    where = f"{f * 100:.0f}% of the weight traffic from RAM" if f else "everything in VRAM"
    return Speed(tps, "estimate", f"{how}, {where}")


def prompt_seconds(info: ModelInfo, prof: Profile, gen_tps: float,
                   tokens: int = TYPICAL_PROMPT) -> float:
    """Estimated seconds to read a long prompt, or 0 when the model is not one we measured.

    Only models with an attention-score buffer (`ModelInfo.scores_per_head`) are covered: for
    them the microbatch that fits the context decides prompt speed, which generation speed
    alone hides.

    Args:
        info: Model metadata.
        prof: The launch settings (`ubatch_size`).
        gen_tps: Estimated generation speed of the profile.
        tokens: Prompt length.

    Returns:
        Seconds, or 0.0 when there is no estimate.
    """
    if not info.scores_per_head or gen_tps <= 0:
        return 0.0
    ub = prof.ubatch_size or 512
    factor = UBATCH_FACTOR[min(UBATCH_FACTOR, key=lambda k: abs(k - ub))]
    speed = PROMPT_RATIO * gen_tps * factor / (1.0 + tokens / PROMPT_DEPTH)
    return tokens / speed


def recommend(info: ModelInfo, host: Host, intent: Intent, base: Profile, headroom_pct: float,
              calibration: Calibration | None = None, floor: float = SPEED_FLOOR) -> Recommendation:
    """The largest context whose estimated generation speed reaches `floor`.

    Each context tier of the intent, from the largest down, is planned with the normal planner
    (placement, cache type, microbatch). The first plan that fits memory and reaches the floor
    wins; when none does, the fastest one is returned with `met` false.

    Args:
        info: Model metadata.
        host: Host snapshot.
        intent: What the model is for.
        base: The reviewed profile; sampling, server and unrelated settings are kept.
        headroom_pct: Percentage of each device kept free.
        calibration: Tuning history for the speed and memory corrections.
        floor: Minimum generation tokens/s.

    Returns:
        The recommendation with its walkthrough.
    """
    ceiling = planner.ctx_ceiling(intent, info)
    tiers = tuple(sorted({t for t in planner.CTX_TIERS if t <= ceiling} | {ceiling}))
    pinned = TuningPolicy.pins_cache(base)
    tried: list[tuple[planner.Plan, Speed]] = []
    for ctx in reversed(tiers):
        fixed = replace(intent, ctx_min=ctx, ctx_target=ctx, ctx_max=ctx)
        plan = planner.plan(fixed, info, host, base, headroom_pct, calibration)
        if pinned:                       # a deliberately small cache type is the user's choice
            plan = replace(plan, profile=plan.profile.merged(
                cache_type_k=base.cache_type_k, cache_type_v=base.cache_type_v))
        if plan.verdict in (planner.VERDICT_NO, planner.VERDICT_UNSUPPORTED):
            continue
        tried.append((plan, speed_of(info, plan.profile, host, calibration)))
        if tried[-1][1].tps >= floor:
            break
    if not tried:
        plan = planner.plan(intent, info, host, base, headroom_pct, calibration)
        tried.append((plan, speed_of(info, plan.profile, host, calibration)))
    met = tried[-1][1].tps >= floor
    plan, speed = tried[-1] if met else max(tried, key=lambda pair: pair[1].tps)
    return _describe(info, host, intent, base, plan, speed, floor, met, pinned)


def _describe(info: ModelInfo, host: Host, intent: Intent, base: Profile, plan: planner.Plan,
              speed: Speed, floor: float, met: bool, pinned: bool) -> Recommendation:
    """Turn a chosen plan into the changed fields and the walkthrough pages."""
    p = plan.profile
    changes = {k: getattr(p, k) for k in plan.reasons if getattr(p, k) != getattr(base, k)}
    if pinned:
        changes.pop("cache_type_k", None)
        changes.pop("cache_type_v", None)
    reasons = {k: plan.reasons[k] for k in changes}
    moe = p.n_cpu_moe
    placement = (f"{moe} of {info.n_layer} layers' experts in RAM" if moe
                 else "the whole model in VRAM" if p.gpu_layers == "all" and plan.verdict == "GPU"
                 else f"{plan.verdict}")
    kv = (f"{p.cache_type_k} (kept: your preset chose it)" if pinned
          else f"{p.cache_type_k} K / {p.cache_type_v} V")
    steps = [
        Step("Goal", f"largest context at {floor:g}+ tok/s",
             f"Generation speed must stay at or above {floor:g} tokens/s so replies stay "
             f"comfortable to read. Context is the only thing traded for it: the {intent.label} "
             f"intent could use up to {planner.ctx_ceiling(intent, info):,} tokens per slot."),
        Step("Context", f"{plan.ctx_per_slot:,} tokens per slot (-c {p.ctx_size:,})",
             reasons.get("ctx_size", "unchanged from your settings")
             + ("" if met else f". The floor is NOT met even at the smallest context tried; "
                               f"this is the fastest setup found.")),
        Step("KV cache", kv, reasons.get("cache_type_k", "unchanged from your settings")
             + ". A smaller cache type leaves more VRAM for context but can cost some quality."),
        Step("Where the model runs", placement,
             reasons.get("n_cpu_moe") or reasons.get("gpu_layers")
             or "Everything fits, so nothing is moved to RAM; RAM is several times slower "
                "than VRAM, which is the main thing that lowers generation speed."),
    ]
    if "ubatch_size" in plan.reasons or info.scores_per_head:
        steps.append(Step("Microbatch", f"ubatch_size {p.ubatch_size or 512}",
                          reasons.get("ubatch_size", "unchanged from your settings")))
    wait = prompt_seconds(info, p, speed.tps)
    deep = speed.tps / (1.0 + TYPICAL_PROMPT / GEN_DEPTH) if wait else 0.0
    depth = (f" With a {TYPICAL_PROMPT:,}-token prompt in context, expect about {deep:.0f} tok/s "
             f"generating and about {wait:.0f} s to read the prompt the first time (estimate; "
             "later turns reuse the cached prefix)." if wait else "")
    steps.append(Step(
        "Expected speed", f"about {speed.tps:.1f} tok/s ({speed.source})",
        f"{speed.note}. {'Measured numbers come from your own tunes; ' if speed.source == 'measured' else 'This is an estimate, so tune to confirm it; '}"
        "Tune benchmarks the real speed. Input processing is slower than generation and is not "
        "part of this number." + depth))
    warnings = tuple(plan.warnings)
    if wait > SLOW_PROMPT_S:
        warnings += (f"a {TYPICAL_PROMPT:,}-token prompt would take about {wait:.0f} s to read "
                     f"at ubatch {p.ubatch_size or 512}; a smaller context allows a larger "
                     "ubatch and reads faster",)
    if not met:
        warnings += (f"no context reaches {floor:g} tok/s on this machine; try a smaller model "
                     "or a lower floor",)
    return Recommendation(p, changes, reasons, tuple(steps), speed, floor, met,
                          plan.ctx_per_slot, warnings)
