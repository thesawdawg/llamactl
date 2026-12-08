"""Intents: what a model is being served for, as declarative data.

An intent never contains planning logic; ``planner.plan`` reads these fields. Context sizes
are per slot, in tokens. A value of 0 for ``ctx_min`` / ``ctx_target`` / ``ctx_max`` means
"the model's trained context" and is resolved by the planner against ``ModelInfo.ctx_train``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from .gguf import ModelInfo

TRAINED = 0   # ctx value meaning "the model's trained context"

KV_NEVER = "never"
KV_IF_NEEDED = "if_needed"
KV_PREFER = "prefer"
SPILL_AVOID = "avoid"
SPILL_ALLOW = "allow"
KV_POLICIES = (KV_NEVER, KV_IF_NEEDED, KV_PREFER)
SPILL_POLICIES = (SPILL_AVOID, SPILL_ALLOW)

CTX_FIELDS = ("ctx_min", "ctx_target", "ctx_max")
# The fields of an intent a host may override (``Config.intent_levels``).
LEVEL_FIELDS = (*CTX_FIELDS, "slots", "kv_quant", "spill")
MIN_CTX = 256      # smallest context per slot accepted for an override


def _generative(info: ModelInfo) -> bool:
    """True for models that generate text (no pooling type declared)."""
    return not info.is_embedding and not info.is_decision


def _decision(info: ModelInfo) -> bool:
    """Return whether the model declares native System One decisions.

    Args:
        info: Parsed GGUF metadata.

    Returns:
        Whether decision profiles apply.
    """
    return info.is_decision


def _embedding(info: ModelInfo) -> bool:
    """True for embedding/reranker models (the GGUF declares a pooling type)."""
    return info.is_embedding


@dataclass(frozen=True)
class Intent:
    """A goal the planner turns into settings.

    Attributes:
        key: Short identifier, also the preset name ("chat", "agent", ...).
        label: Human readable name.
        description: One line on what the intent is for.
        ctx_min: Smallest acceptable context per slot (0 = trained).
        ctx_target: Context per slot the planner aims for (0 = trained).
        ctx_max: Largest useful context per slot (0 = trained).
        slots: Parallel slots; the total ``-c`` is ``ctx_per_slot * slots``.
        kv_quant: "never", "if_needed" or "prefer" q8_0 K/V cache.
        spill: "avoid" or "allow" moving weights off the GPU to reach ``ctx_target``.
        extra: Fixed Profile settings the intent applies (keys are schema keys).
        applies: Predicate telling whether the intent suits a model.
        kind: The `HubModel` kind the intent serves: "text" for all the planner
            intents; media kinds ("image", "speech", "transcribe") name the
            intent served names resolve to for non-GGUF models.
    """

    key: str
    label: str
    description: str
    ctx_min: int
    ctx_target: int
    ctx_max: int
    slots: int
    kv_quant: str
    spill: str
    extra: dict[str, Any] = field(default_factory=dict, hash=False)
    applies: Callable[[ModelInfo], bool] = _generative
    kind: str = "text"


DEFAULTS: tuple[Intent, ...] = (
    Intent("chat", "Chat", "interactive chat frontends",
           8192, 16384, 32768, 1, KV_IF_NEEDED, SPILL_AVOID),
    Intent("agent", "Agent", "coding agents and tool harnesses",
           32768, 65536, 131072, 1, KV_PREFER, SPILL_ALLOW, {"cache_reuse": 256}),
    Intent("context", "Long context", "largest usable window",
           32768, TRAINED, TRAINED, 1, KV_PREFER, SPILL_ALLOW),
    Intent("speed", "Speed", "highest tokens per second",
           4096, 8192, 16384, 1, KV_NEVER, SPILL_AVOID),
    Intent("api", "API", "several concurrent clients",
           4096, 8192, 16384, 4, KV_IF_NEEDED, SPILL_AVOID, {"metrics": True}),
    Intent("embed", "Embeddings", "embedding models",
           TRAINED, TRAINED, TRAINED, 4, KV_NEVER, SPILL_AVOID, {"embedding": True}, _embedding),
    Intent("decision", "Decision / System One", "short-state routing and classification within a latency budget",
           512, 2048, 4096, 1, KV_NEVER, SPILL_AVOID, {}, _decision),
    Intent("decision-context", "Decision context", "larger state and schemas within a latency limit",
           1024, 8192, 16384, 1, KV_NEVER, SPILL_AVOID, {}, _decision),
    # Media intents mark the kind they serve; they never auto-apply to GGUF
    # text models (those are planned through the llama.cpp-family planner) —
    # they exist so --for and kind lookups resolve for media models.
    Intent("image", "Image", "image generation and edits",
           TRAINED, TRAINED, TRAINED, 1, KV_NEVER, SPILL_AVOID, {},
           lambda info: False, "image"),
    Intent("speech", "Speech", "text to speech",
           TRAINED, TRAINED, TRAINED, 1, KV_NEVER, SPILL_AVOID, {},
           lambda info: False, "speech"),
    Intent("transcribe", "Transcription", "speech to text",
           TRAINED, TRAINED, TRAINED, 1, KV_NEVER, SPILL_AVOID, {},
           lambda info: False, "transcribe"),
)

# The live table: `DEFAULTS` with the host's overrides applied by `apply_levels`. Both are
# updated in place, so modules that imported them see the change.
INTENTS: list[Intent] = list(DEFAULTS)
by_key: dict[str, Intent] = {i.key: i for i in INTENTS}
default_by_key: dict[str, Intent] = {i.key: i for i in DEFAULTS}


def editable() -> tuple[Intent, ...]:
    """The intents whose levels a host may override: the planner's text intents.

    Returns:
        The default intents of kind "text", in table order.
    """
    return tuple(i for i in DEFAULTS if i.kind == "text")


def parse_ctx(text: str) -> int:
    """Parse a context size: tokens, ``32k`` (x1024), or ``trained`` / 0 for the trained context.

    Args:
        text: As typed.

    Returns:
        Tokens per slot; 0 means the model's trained context.

    Raises:
        ValueError: When the text is none of those, or is below `MIN_CTX`.
    """
    t = text.strip().lower().replace("_", "")
    if t in ("trained", "0"):
        return TRAINED
    scale = 1024 if t.endswith("k") else 1
    try:
        n = int(t[:-1] if scale > 1 else t) * scale
    except ValueError:
        raise ValueError("expected tokens (e.g. 32768 or 32k) or 'trained'") from None
    if n < MIN_CTX:
        raise ValueError(f"expected at least {MIN_CTX} tokens, or 'trained'")
    return n


def format_ctx(n: int) -> str:
    """Show a context size the way `parse_ctx` reads it back.

    Args:
        n: Tokens per slot; 0 is the trained context.

    Returns:
        ``trained``, ``32k`` for whole multiples of 1024, else the number.
    """
    if n == TRAINED:
        return "trained"
    return f"{n // 1024}k" if n % 1024 == 0 else str(n)


def check(intent: Intent) -> None:
    """Validate an intent's levels.

    Args:
        intent: The intent, possibly with overrides.

    Raises:
        ValueError: When a level is out of range or the context sizes are out of order
            (``ctx_min <= ctx_target <= ctx_max``, where 0 / trained counts as the largest).
    """
    for name in CTX_FIELDS:
        n = getattr(intent, name)
        if not isinstance(n, int) or isinstance(n, bool) or (n != TRAINED and n < MIN_CTX):
            raise ValueError(f"{name} must be 'trained' or at least {MIN_CTX} tokens")
    if not isinstance(intent.slots, int) or isinstance(intent.slots, bool) or \
            not 1 <= intent.slots <= 64:
        raise ValueError("slots must be a whole number from 1 to 64")
    if intent.kv_quant not in KV_POLICIES:
        raise ValueError(f"kv_quant must be one of {', '.join(KV_POLICIES)}")
    if intent.spill not in SPILL_POLICIES:
        raise ValueError(f"spill must be one of {', '.join(SPILL_POLICIES)}")
    lo, mid, hi = (getattr(intent, f) or float("inf") for f in CTX_FIELDS)
    if not lo <= mid <= hi:
        raise ValueError("context sizes must satisfy ctx_min <= ctx_target <= ctx_max "
                         "(trained counts as the largest)")


def with_levels(key: str, levels: Mapping[str, Any]) -> Intent:
    """A default intent with overrides applied and checked.

    Args:
        key: Intent key; must be one of `editable`.
        levels: Field name to value; unknown fields are an error.

    Returns:
        The overridden intent.

    Raises:
        ValueError: For an intent that is not editable, an unknown field or a bad level.
    """
    base = default_by_key.get(key)
    if base is None or base.kind != "text":
        raise ValueError(f"'{key}' has no editable levels "
                         f"(intents: {', '.join(i.key for i in editable())})")
    unknown = set(levels) - set(LEVEL_FIELDS)
    if unknown:
        raise ValueError(f"{key}: unknown level {', '.join(sorted(unknown))} "
                         f"(levels: {', '.join(LEVEL_FIELDS)})")
    intent = replace(base, **levels)
    try:
        check(intent)
    except ValueError as e:
        raise ValueError(f"{key}: {e}") from None
    return intent


def apply_levels(levels: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Make the live table the defaults with a host's overrides applied.

    An intent whose overrides are invalid (a hand-edited config) keeps its defaults.

    Args:
        levels: Intent key to {field: value}, as in ``Config.intent_levels``.

    Returns:
        One message per intent whose overrides were ignored.
    """
    problems: list[str] = []
    table: list[Intent] = []
    for base in DEFAULTS:
        intent = base
        if levels.get(base.key):
            try:
                intent = with_levels(base.key, levels[base.key])
            except (TypeError, ValueError) as e:
                problems.append(str(e))
        table.append(intent)
    INTENTS[:] = table
    by_key.clear()
    by_key.update((i.key, i) for i in table)
    return problems


def applicable(info: ModelInfo) -> tuple[Intent, ...]:
    """Intents that suit a model: ``embed`` for embedding models, the rest otherwise.

    Args:
        info: Model metadata.

    Returns:
        The applicable intents in table order (never empty).
    """
    return tuple(i for i in INTENTS if i.applies(info))


def resolve(key: str, info: ModelInfo) -> Intent:
    """The intent named `key` when it applies to the model, else the first applicable one.

    Args:
        key: Preferred intent key (e.g. the configured default intent).
        info: Model metadata.

    Returns:
        An intent that applies to the model.
    """
    options = applicable(info)
    return next((i for i in options if i.key == key), options[0])
