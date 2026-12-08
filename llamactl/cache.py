"""GGUF-aware attention cache and recurrent-state estimates, without model I/O."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .command import extra_args_items
from .config import Profile
from .gguf import ModelInfo

BYTES_PER_ELEM = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32,
                  "q5_1": 24 / 32, "q5_0": 22 / 32, "q4_1": 20 / 32,
                  "q4_0": 18 / 32, "iq4_nl": 18 / 32}
QWEN_HYBRIDS = frozenset({"qwen35", "qwen35moe", "qwen3next"})
SWA_PERIODS = {"gemma2": 2, "gemma3": 6, "gemma3n": 5}


@dataclass(frozen=True)
class CacheEstimate:
    """Estimated bytes and the explanation displayed beside memory budgets.

    Attributes:
        attention: Allocated attention cache bytes.
        recurrent: Fixed recurrent-state bytes, before optional runtime snapshots.
        description: Layout assumptions and fallback disclosure.
    """

    attention: int
    recurrent: int
    description: str

    @property
    def total(self) -> int:
        """Return attention plus recurrent bytes.

        Returns:
            Total estimated cache storage.
        """
        return self.attention + self.recurrent


class CacheLayout:
    """Estimate cache storage from retained architecture metadata.

    Args:
        info: Parsed GGUF metadata; unknown layouts retain the generic formula.
    """

    def __init__(self, info: ModelInfo) -> None:
        """Keep the immutable model metadata.

        Args:
            info: Model being planned.

        Returns:
            None.
        """
        self.info: ModelInfo = info
        self.meta: dict[str, Any] = info.memory_metadata

    def _array(self, key: str, default: int) -> list[int]:
        """Resolve scalar or per-layer metadata with a safe scalar fallback.

        Args:
            key: Architecture-relative metadata key.
            default: Value used when no complete array is available.

        Returns:
            One nonnegative value per layer.
        """
        raw = self.meta.get(key, default)
        if isinstance(raw, list):
            if len(raw) < self.info.n_layer:
                return [default] * self.info.n_layer
            return [max(0, int(v)) for v in raw[:self.info.n_layer]]
        return [max(0, int(raw))] * self.info.n_layer

    def _recurrent(self) -> list[bool]:
        """Resolve recurrent flags from explicit metadata or known patterns.

        Returns:
            Recurrent flag for each layer.
        """
        n = self.info.n_layer
        if "attention.recurrent_layers" in self.meta:
            return [bool(v) for v in self._array("attention.recurrent_layers", 0)]
        interval = int(self.meta.get("full_attention_interval", 0))
        if not interval and self.info.architecture in QWEN_HYBRIDS:
            interval = 4
        if interval > 0:
            return [(i + 1) % interval != 0 for i in range(n)]
        if self.info.architecture in ("mamba", "mamba2"):
            return [True] * n
        heads = self.meta.get("attention.head_count_kv")
        return ([v == 0 for v in self._array("attention.head_count_kv", self.info.n_head_kv)]
                if isinstance(heads, list) and any(heads) else [False] * n)

    def _state_elements(self) -> int:
        """Calculate f32 convolution and SSM elements for one recurrent layer.

        Returns:
            State element count; zero if required metadata is unavailable.
        """
        inner = int(self.meta.get("ssm.inner_size", 0))
        state = int(self.meta.get("ssm.state_size", 0))
        conv = int(self.meta.get("ssm.conv_kernel", 0))
        groups = int(self.meta.get("ssm.group_count", 0))
        if not inner or not state or not conv:
            return 0
        return max(0, conv - 1) * (inner + 2 * groups * state) + state * inner

    def estimate(self, profile: Profile) -> CacheEstimate:
        """Estimate allocation, preserving a labelled fallback for unknown layouts.

        Args:
            profile: Concrete total context, cache types, slot and microbatch settings.

        Returns:
            Estimated attention/state bytes and a human-readable explanation.
        """
        info = self.info
        ctx = profile.ctx_size or info.ctx_train
        slots = max(1, profile.parallel)
        recurrent = self._recurrent()
        elements = self._state_elements()
        incomplete = any(recurrent) and not elements
        if incomplete:
            recurrent = [False] * info.n_layer
        heads = self._array("attention.head_count_kv", info.n_head_kv)
        if incomplete:
            heads = [max(info.n_head_kv, h) for h in heads]
        keys = self._array("attention.key_length", info.head_dim_k)
        values = self._array("attention.value_length", info.head_dim_v)
        # MLA stores a K-only latent row. key_length is the stored dimension;
        # key_length_mla/value_length_mla describe the expanded attention heads.
        mla = (int(self.meta.get("attention.key_length_mla", 0)) > 0 and
               int(self.meta.get("attention.value_length_mla", 0)) > 0)
        shared_raw = self.meta.get("attention.shared_kv_layers", 0)
        shared = (max(0, min(info.n_layer, int(shared_raw)))
                  if isinstance(shared_raw, (int, float)) else 0)
        own = min(info.n_layer, 20) if info.architecture == "gemma3n" else \
            max(0, info.n_layer - shared)
        window = int(self.meta.get("attention.sliding_window", 0))
        if not window and info.architecture == "gemma2":
            window = 4096
        pattern = self.meta.get("attention.sliding_window_pattern",
                                SWA_PERIODS.get(info.architecture, 0))
        has_pattern = ("attention.sliding_window_pattern" in self.meta or
                       info.architecture in SWA_PERIODS)
        if isinstance(pattern, list):
            swa = [bool(v) for v in self._array("attention.sliding_window_pattern", 0)]
        else:
            period = int(pattern)
            swa = [(i + 1) % period != 0 if period > 0 else has_pattern
                   for i in range(info.n_layer)]
        unknown_window = bool(window and not has_pattern)
        if not any(swa):
            window = 0  # Without a verified pattern, keep full caches rather than guessing.
        try:
            extra = dict(extra_args_items(profile.extra_args))
        except ValueError:
            extra = {}
        full = extra.get("swa-full", "false").lower() not in ("false", "0", "off")
        # Use a per-slot upper bound for window buffers; llama.cpp pads to 256 cells.
        window_tokens = min(ctx, math.ceil((window + (profile.ubatch_size or 512)) / 256)
                            * 256 * slots) if window else ctx
        attention = 0.0
        for i in range(own):
            if recurrent[i]:
                continue
            k = int(self.meta.get("attention.key_length_swa", keys[i])) if swa[i] else keys[i]
            v = int(self.meta.get("attention.value_length_swa", values[i])) if swa[i] else values[i]
            size = k * BYTES_PER_ELEM[profile.cache_type_k]
            if not mla:
                size += v * BYTES_PER_ELEM[profile.cache_type_v]
            tokens = window_tokens if window and swa[i] and not full else ctx
            attention += size * heads[i] * tokens
        attention *= info.kv_passes
        state_bytes = sum(recurrent) * elements * 4 * slots
        count = sum(not recurrent[i] for i in range(own))
        details = [f"KV on {count} of {info.n_layer} layers"]
        if info.kv_passes > 1:
            details.append(f"loop model: layers run {info.kv_passes}x, each pass keeps its KV")
        if any(recurrent):
            details.append(f"hybrid/recurrent + {state_bytes / 1e6:.1f} MB f32 state")
        if window and not full:
            details.append(f"window layers capped at ~{window_tokens // slots:,} tokens/slot")
        if mla:
            details.append("MLA K-only latent cache")
        if own < info.n_layer:
            details.append(f"{info.n_layer - own} layers reuse KV")
        if not (any(recurrent) or window or mla or shared or info.architecture == "gemma3n"):
            details.append("generic estimate" + ("; recurrent state metadata incomplete" if incomplete else ""))
        if unknown_window:
            details.append("window pattern unknown; full cache estimate retained")
        details.append("allocation padding/checkpoints may vary by build; Tune verifies")
        return CacheEstimate(math.ceil(attention), state_bytes, "; ".join(details))
