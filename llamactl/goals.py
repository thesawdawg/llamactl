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
    """

    min_effective_tps: float = 20.0
    min_prompt_tps: float = 0.0
    min_gen_tps: float = 0.0
    max_context: int = 0
    benchmark: str = "normal"
    max_latency_ms: float = 0.0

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

    @classmethod
    def from_dict(cls, data: Any) -> TuningGoals:
        """Read goals, falling back to defaults for malformed legacy configuration.

        Args:
            data: Optional JSON object.

        Returns:
            Valid goals with unknown keys ignored.
        """
        if not isinstance(data, dict):
            return cls()
        try:
            raw_context = data.get("max_context", 0)
            context = int(raw_context)
            if isinstance(raw_context, bool) or float(raw_context) != context:
                raise ValueError("maximum context must be a whole number")
            return cls(float(data.get("min_effective_tps", 20)),
                       float(data.get("min_prompt_tps", 0)),
                       float(data.get("min_gen_tps", 0)),
                       context, str(data.get("benchmark", "normal")),
                       float(data.get("max_latency_ms", 0)))
        except (TypeError, ValueError, OverflowError):
            return cls()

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
            All goal values.
        """
        return asdict(self)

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
