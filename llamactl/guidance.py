"""Shared explanations for model goals, measurements and launch settings."""
from __future__ import annotations

from .config import Config, Preset, Profile
from .gguf import ModelInfo
from .goals import TuningGoals
from .intents import Intent
from .measure import Measurement
from .planner import ctx_ceiling

SPEED_HELP = (
    "Output generation is the speed while tokens are generated. Effective turn output "
    "includes processing new input: output tokens / (input time + generation time). "
    "Server timings exclude model loading, prefix priming and client overhead. "
    "For an 18 TPS streaming goal, use the output-generation floor; "
    "set the effective floor to 0 if you only want to constrain streaming speed."
)
SEARCH_HELP = (
    "Searches for the largest tested context meeting every enabled speed floor. "
    "After a failure, narrows the interval between passing and failing contexts "
    "to about 5% (or 1,024 tokens). Placement is replanned; this is not an exhaustive "
    "search of every speed setting. No settings are saved until you accept."
)
BENCHMARK_HELP = (
    "Quick: a cold ~2k turn. Normal: Quick plus a cached-prefix turn at ~25k occupancy. "
    "Full: turns at 5/25/50/75/95% occupancy. Usually 128 output tokens, "
    "one active request; near-floor results use a median of 3. "
    "Use Full to check high-occupancy speed. Tests do not measure long-context accuracy "
    "or concurrent clients."
)


def context_guidance(info: ModelInfo, intent: Intent, goals: TuningGoals) -> str:
    """Explain the resolved context ceiling and its provenance.

    Args:
        info: GGUF model metadata.
        intent: Selected purpose.
        goals: Draft or saved tuning goals.

    Returns:
        Plain text including inherited bounds and any capped request.
    """
    ceiling = ctx_ceiling(goals.resolve_intent(intent), info)
    limit = (f"GGUF-reported limit: {info.ctx_train:,} tokens/request."
             if info.ctx_train else
             "GGUF context limit unknown; 262,144 is a search fallback, not a verified limit.")
    source = f"requested {goals.max_context:,}" if goals.max_context else f"inherited from {intent.label}"
    capped = " (capped by GGUF metadata)" if goals.max_context > ceiling else ""
    card = f" Publisher/source: {info.source_url}." if info.source_url else ""
    return (f"{limit} Resolved goal: {ceiling:,} ({source}){capped}. "
            "Includes input, history, tools and output. Publisher extended-context limits "
            "can require additional RoPE settings; GGUF metadata alone does not verify them."
            + card)


def measurement_guidance(measurement: Measurement | None, *, detailed: bool = True) -> str:
    """Describe measured speed and coverage without treating legacy data as a full test.

    Args:
        measurement: A saved or candidate measurement.
        detailed: Include limiting-turn token counts and individual repetitions.

    Returns:
        Explicit speed metrics, occupancy coverage and active request count.
    """
    if measurement is None or not measurement.ok:
        return "Throughput not measured; memory fit alone does not prove a speed target."
    m = measurement
    if m.benchmark_kind == "decision":
        counts = ", ".join(f"{w.label}: {w.prompt_tokens:,} input, {w.request_s * 1000:.1f} ms, "
                           f"{w.samples} samples" for w in m.workloads)
        return (f"Decision latency: slowest workload median {m.latency_ms:.1f} ms; "
                + (f"{1000 / m.latency_ms:.2f} requests/s at that latency. " if m.latency_ms > 0 else "") +
                f"Input throughput {m.prompt_tps:.0f} tokens/s including request overhead; "
                f"{m.benchmark_level} text-only System One suite, one four-option choice/request, "
                f"{m.active_requests} active request(s); no generated tokens. "
                + (counts if detailed else "Accuracy/calibration not measured."))
    effective = f"{m.effective_tps:.1f} TPS" if m.effective_tps else "unavailable (legacy)"
    speeds = (f"Effective turn output {effective}; "
              f"output generation {m.gen_tps:.1f} TPS; input processing {m.prompt_tps:.0f} TPS."
              if m.gen_tps else f"Input processing {m.prompt_tps:.0f} TPS; no output generation.")
    if not m.workloads:
        return speeds + " Occupancy coverage unavailable (legacy or fixed-input embedding test)."
    limiting = min(m.workloads, key=lambda w: w.effective_tps)
    highest = max(w.occupancy_tokens for w in m.workloads)
    if not detailed:
        repeats = max(w.samples for w in m.workloads)
        return (f"{speeds} {m.benchmark_level or 'Recorded'} suite: up to {highest:,} "
                f"input tokens, {m.active_requests} active request(s), up to {repeats} "
                f"samples/workload. Limiting turn: {limiting.label}.")
    samples = ", ".join(f"{w.label}: {w.samples} sample(s)" for w in m.workloads)
    return (f"{speeds} {m.benchmark_level or 'Recorded'} suite; highest tested input occupancy "
            f"{highest:,} tokens; {m.active_requests} active request(s). "
            f"Limiting turn: {limiting.label}, {limiting.prompt_tokens:,} new + "
            f"{limiting.cached_tokens:,} cached + {limiting.generated_tokens} output tokens, "
            f"{limiting.request_s:.2f}s. {samples}.")


def launch_guidance(profile: Profile, info: ModelInfo | None = None) -> str:
    """Summarize concrete allocation independently of a tuning goal.

    Args:
        profile: Saved, draft or running launch settings.
        info: Optional metadata resolving context zero.

    Returns:
        Plain text per-request allocation and lifecycle explanation.
    """
    total = profile.ctx_size or (info.ctx_train if info else 0)
    slots = max(1, profile.parallel)
    allocation = (f"{total // slots:,} tokens/request × {slots} slot(s); {total:,} total"
                  if total else "context resolved by llama.cpp at load")
    if profile.parallel == 0:
        allocation = (f"{total:,} total tokens; automatic slots resolved by llama.cpp at load"
                      if total else "context and automatic slots resolved by llama.cpp at load")
    execution = "CPU-only execution. " if profile.cpu_only else ""
    return (execution + f"Launch allocation: {allocation}. "
            "Saving applies on next load; running models keep their launch settings.")


def named_preset(cfg: Config, name: str) -> tuple[str, Preset] | None:
    """Find the saved preset corresponding to a gateway client name.

    Args:
        cfg: Application configuration.
        name: Plain model alias or alias with a preset suffix.

    Returns:
        Model path and saved preset, or None for an unknown name.
    """
    for path, entry in cfg.models.items():
        for key, preset in entry.presets.items():
            served = entry.alias if key == entry.active else f"{entry.alias}@{key}"
            if served == name:
                return path, preset
    return None


def runtime_allocation(section: str) -> str:
    """Summarize the installed gateway definition without exposing unrelated values.

    Args:
        section: Installed INI section captured by the gateway.

    Returns:
        Running allocation summary, with unknown values explicitly labelled.
    """
    values = dict(line.partition("=")[::2] for line in section.splitlines() if "=" in line)
    values = {key.strip(): value.strip() for key, value in values.items()}
    context, slots = values.get("ctx-size", ""), values.get("parallel", "")
    if not context.isdigit() or not slots.isdigit() or int(slots) == 0:
        return "Running allocation not captured; server resolves unset context/slots at load."
    return (f"Running definition: {int(context) // int(slots):,} tokens/request × "
            f"{int(slots)} slot(s).")
