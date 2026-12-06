"""Persistent per-preset goals, independent of concrete server launch settings."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .intents import Intent


# Planner verdicts whose prompt path runs partly or wholly from RAM (`planner.VERDICT_*`).
OFFLOADED_PLACEMENTS = frozenset({"GPU+CPU", "CPU"})
OFFLOADED_GEN_TPS = 10.0    # default generation floor when the effective floor is off
MAX_STRETCH_TIERS = 3
_TIER_KEYS = {"gen": "min_gen_tps", "eff": "min_effective_tps", "prompt": "min_prompt_tps"}


@dataclass(frozen=True)
class StretchTier:
    """Relaxed speed floors accepted in exchange for a larger context per request.

    A tier says "for ``min_context`` tokens per request, these floors are enough". After the
    normal search the tuner probes tiers largest first; when a tier's context fails, it
    bisects down toward the next tier (or the normal result) with the same floors. The first
    tier with a passing context wins, at the largest context that passed. A floor left as
    None keeps the preset's normal floor; zero turns that floor off for the tier.

    Attributes:
        min_context: Context per request (slot) the tier aims for.
        min_gen_tps: Output-generation floor at this context, or None to inherit.
        min_effective_tps: Effective output TPS floor at this context, or None to inherit.
        min_prompt_tps: Input-processing floor at this context, or None to inherit.
    """

    min_context: int
    min_gen_tps: float | None = None
    min_effective_tps: float | None = None
    min_prompt_tps: float | None = None

    def __post_init__(self) -> None:
        """Reject tiers that cannot be searched.

        Raises:
            ValueError: For a non-positive context or a negative/nonfinite floor.
        """
        if isinstance(self.min_context, bool) or int(self.min_context) != self.min_context \
                or self.min_context <= 0:
            raise ValueError("a stretch tier needs a positive whole context")
        for value in (self.min_gen_tps, self.min_effective_tps, self.min_prompt_tps):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("stretch floors must be finite nonnegative numbers")

    def floors(self, goals: TuningGoals) -> TuningGoals:
        """The goals a trial at this tier's context is judged against.

        Args:
            goals: The preset's normal goals.

        Returns:
            `goals` with this tier's floors applied and no stretch tiers of its own.
        """
        changes = {key: value for key, value in (("min_gen_tps", self.min_gen_tps),
                                                 ("min_effective_tps", self.min_effective_tps),
                                                 ("min_prompt_tps", self.min_prompt_tps))
                   if value is not None}
        return replace(goals, stretch=(), **changes)

    def text(self) -> str:
        """Compact form, e.g. ``262144: gen=8, eff=0`` (``*`` when nothing is relaxed)."""
        parts = [f"{short}={getattr(self, key):g}" for short, key in _TIER_KEYS.items()
                 if getattr(self, key) is not None]
        return f"{self.min_context}: {', '.join(parts) or '*'}"

    @classmethod
    def from_dict(cls, data: Any) -> StretchTier:
        """Read a tier from configuration or a browser request.

        Args:
            data: JSON object with ``min_context`` and optional floors.

        Returns:
            The tier.

        Raises:
            ValueError: When the object is malformed.
        """
        if not isinstance(data, dict) or isinstance(data.get("min_context"), bool):
            raise ValueError("a stretch tier must be an object with min_context")

        def floor(key: str) -> float | None:
            value = data.get(key)
            if value is None or value == "":
                return None
            if isinstance(value, bool):
                raise ValueError(f"{key} must be a number")
            return float(value)

        raw = data.get("min_context")
        context = int(raw)
        if float(raw) != context:
            raise ValueError("min_context must be a whole number")
        return cls(context, floor("min_gen_tps"), floor("min_effective_tps"), floor("min_prompt_tps"))


def normalize_tiers(tiers: Any) -> tuple[StretchTier, ...]:
    """Validate and order stretch tiers, largest context first.

    Args:
        tiers: Iterable of `StretchTier`.

    Returns:
        The tiers sorted by descending context.

    Raises:
        ValueError: Too many tiers or two tiers at the same context.
    """
    ordered = tuple(sorted(tiers, key=lambda tier: -tier.min_context))
    if len(ordered) > MAX_STRETCH_TIERS:
        raise ValueError(f"at most {MAX_STRETCH_TIERS} stretch tiers")
    if len({tier.min_context for tier in ordered}) != len(ordered):
        raise ValueError("stretch tiers need different contexts")
    return ordered


def parse_tiers(text: str) -> tuple[StretchTier, ...]:
    """Read tiers typed as ``256k: gen=8, eff=0; 196608: gen=10``.

    Contexts accept a ``k`` suffix (×1024). Floors are ``gen``, ``eff`` and ``prompt``;
    omitted ones inherit the preset's floors. An empty text means no tiers.

    Args:
        text: The typed tiers.

    Returns:
        Validated tiers, largest context first.

    Raises:
        ValueError: With a readable message for malformed text.
    """
    tiers = []
    for chunk in filter(None, (part.strip() for part in text.split(";"))):
        context_text, sep, rest = chunk.partition(":")
        if not sep:
            raise ValueError(f"stretch tier '{chunk}' needs 'CONTEXT: gen=N'")
        context_text = context_text.strip().lower()
        try:
            context = (int(float(context_text[:-1]) * 1024) if context_text.endswith("k")
                       else int(context_text))
        except ValueError:
            raise ValueError(f"stretch tier context '{context_text}' is not a number") from None
        floors: dict[str, float] = {}
        for item in filter(None, (part.strip() for part in rest.split(","))):
            if item == "*":
                continue
            name, eq, value = (piece.strip() for piece in item.partition("="))
            if not eq or name not in _TIER_KEYS:
                raise ValueError(f"stretch floor '{item}' must be gen=, eff= or prompt=")
            try:
                floors[_TIER_KEYS[name]] = float(value)
            except ValueError:
                raise ValueError(f"stretch floor '{item}' is not a number") from None
        tiers.append(StretchTier(context, **floors))
    return normalize_tiers(tiers)


def format_tiers(tiers: tuple[StretchTier, ...]) -> str:
    """The `parse_tiers` text of some tiers ("" for none)."""
    return "; ".join(tier.text() for tier in tiers)


@dataclass(frozen=True)
class TuningGoals:
    """Speed constraints and context ceiling for a preset.

    Attributes:
        min_effective_tps: Output tokens divided by whole request time; default 20 (0 for
            offloaded placements, see `for_intent`).
        min_prompt_tps: Optional input-processing floor; zero disables it.
        min_gen_tps: Optional output-generation floor; zero disables it.
        max_context: Maximum tokens per slot; zero inherits the purpose ceiling.
        benchmark: Quick, normal or full workload suite.
        max_latency_ms: Maximum measured request latency; zero disables it.
        stretch: Larger contexts worth slower floors (`StretchTier`, at most three), largest
            first; the tuner tries them after the normal search.
    """

    min_effective_tps: float = 20.0
    min_prompt_tps: float = 0.0
    min_gen_tps: float = 0.0
    max_context: int = 0
    benchmark: str = "normal"
    max_latency_ms: float = 0.0
    stretch: tuple[StretchTier, ...] = ()

    def __post_init__(self) -> None:
        """Reject invalid goals before a search or configuration save.

        Raises:
            ValueError: If a speed is negative/nonfinite or the context/mode is invalid.
        """
        for value in (self.min_effective_tps, self.min_prompt_tps, self.min_gen_tps,
                      self.max_latency_ms):
            if not math.isfinite(value) or value < 0:
                raise ValueError("speed floors and latency limit must be finite nonnegative numbers")
        if self.max_context < 0 or int(self.max_context) != self.max_context:
            raise ValueError("maximum context must be a nonnegative integer")
        if self.benchmark not in ("quick", "normal", "full"):
            raise ValueError("benchmark must be quick, normal or full")
        if not all(isinstance(tier, StretchTier) for tier in self.stretch):
            raise ValueError("stretch tiers must be StretchTier values")
        object.__setattr__(self, "stretch", normalize_tiers(self.stretch))

    @classmethod
    def from_dict(cls, data: Any) -> TuningGoals:
        """Read goals, falling back to defaults for malformed legacy configuration.

        Args:
            data: Optional JSON object.

        Returns:
            Valid goals with unknown keys ignored.
        """
        try:
            return cls.parse(data)
        except (TypeError, ValueError, OverflowError):
            return cls()

    @classmethod
    def parse(cls, data: Any) -> TuningGoals:
        """Read goals strictly, for values a person typed (a browser request).

        Args:
            data: JSON object; missing keys take the defaults, unknown keys are ignored.

        Returns:
            Valid goals.

        Raises:
            ValueError: With a readable message for any malformed value.
        """
        if not isinstance(data, dict):
            raise ValueError("goals must be an object")

        def number(key: str, default: float) -> float:
            value = data.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise ValueError(f"{key} must be a number")
            return float(value)

        context = number("max_context", 0)
        if not math.isfinite(context) or context != int(context):
            raise ValueError("maximum context must be a whole number")
        raw_tiers = data.get("stretch") or ()
        if not isinstance(raw_tiers, (list, tuple)):
            raise ValueError("stretch must be a list")
        return cls(number("min_effective_tps", 20), number("min_prompt_tps", 0),
                   number("min_gen_tps", 0), int(context), str(data.get("benchmark", "normal")),
                   number("max_latency_ms", 0),
                   tuple(StretchTier.from_dict(tier) for tier in raw_tiers))

    def resolve_intent(self, intent: Intent) -> Intent:
        """Apply the preset context ceiling consistently to planning and tuning.

        Args:
            intent: Inherited purpose definition.

        Returns:
            A purpose with this preset's context goal, or the inherited purpose.
        """
        if not self.max_context:
            return intent
        return replace(intent, ctx_target=self.max_context, ctx_max=self.max_context,
                       ctx_min=min(intent.ctx_min or self.max_context, self.max_context))

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible goals.

        Returns:
            All goal values; ``stretch`` is a list of tier objects.
        """
        data = asdict(self)
        data["stretch"] = [asdict(tier) for tier in self.stretch]
        return data

    @classmethod
    def for_intent(cls, key: str, placement: str = "GPU") -> TuningGoals:
        """Provide initial goals for a purpose without replacing stored goals.

        A 2k-token turn whose prompt runs from RAM (layers or MoE experts on the CPU, or a
        CPU-only run) rarely reaches 20 effective TPS, so offloaded placements start with
        the effective floor off and a generation floor instead.

        Args:
            key: Intent identifier.
            placement: Planner verdict of the profile the goals are for ("GPU",
                "GPU+CPU", "CPU").

        Returns:
            Decision latency goals, the offloaded defaults, or the 20 effective TPS default.
        """
        if key in ("decision", "decision-context"):
            return cls(min_effective_tps=0, benchmark="full",
                       max_latency_ms=500 if key == "decision" else 2000)
        if placement in OFFLOADED_PLACEMENTS:
            return cls(min_effective_tps=0, min_gen_tps=OFFLOADED_GEN_TPS)
        return cls()


@dataclass(frozen=True)
class TuningPolicy:
    """Settings the user permits the context search to recalculate.

    Attributes:
        cache: Allow cache precision and flash-attention changes.
        placement: Allow GPU layers, expert placement, fit and tensor split changes.
        threads: Allow generation and batch thread changes (planner or threads trial).
        batches: Allow decision batch/microbatch sizes to follow the tested context.
    """

    cache: bool = True
    placement: bool = True
    threads: bool = True
    batches: bool = False

    @staticmethod
    def pins_cache(profile: Any) -> bool:
        """Whether the profile chose a cache type below q8_0 on purpose (q4_0, q5_1, iq4_nl...).

        The tuner only knows f16 and q8_0, so it would otherwise replace such a choice; the
        user picked it for the model (MoE models often need it), so it stays fixed by default.

        Args:
            profile: The reviewed profile (any object with cache_type_k / cache_type_v).

        Returns:
            True when either cache type is neither f32, f16, bf16 nor q8_0.
        """
        return any(t not in ("f32", "f16", "bf16", "q8_0")
                   for t in (profile.cache_type_k, profile.cache_type_v))

    @property
    def adjustable(self) -> frozenset[str]:
        """Return launch fields the search may change, including context.

        Returns:
            Schema field names; slots and unrelated settings always stay fixed.
        """
        keys = {"ctx_size"}
        if self.cache:
            keys.update(("cache_type_k", "cache_type_v", "flash_attn"))
        if self.placement:
            keys.update(("gpu_layers", "n_cpu_moe", "fit", "fit_target", "tensor_split"))
        if self.threads:
            keys.update(("threads", "threads_batch"))
        if self.batches:
            keys.update(("batch_size", "ubatch_size"))
        return frozenset(keys)
