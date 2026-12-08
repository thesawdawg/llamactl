"""Engine guide cards for the TUI Engines screen (SPEC 22.8 landscape).

Each card is a static, honest summary — what the engine is, what it is good
at, where it falls short, general use-cases and example models it serves
well — plus `verdict(host)`, a recommended / not-recommended tag decided by
the host's hardware (VRAM, RAM, GPU backends), not by whether llamactl
supports the engine yet.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..hardware import GB, Host

Verdict = Callable[[Host], "tuple[bool, str]"]
"""``host -> (recommended, reason)`` for the card's hardware-fit tag."""


@dataclass(frozen=True)
class Card:
    """One engine's guide card.

    Attributes:
        name: Engine key (``engines.KNOWN``).
        blurb: What it is, one line.
        strengths: What it does best, short phrases.
        weaknesses: Honest costs and limits, short phrases.
        use: The use-cases it fits.
        models: Example models it serves well.
        verdict: ``host -> (recommended, reason)`` — the hardware-fit tag.
    """

    name: str
    blurb: str
    strengths: tuple[str, ...]
    weaknesses: tuple[str, ...]
    use: str
    models: str
    verdict: Verdict = lambda host: (True, "")


def _yes(why: str) -> Verdict:
    """A verdict that always recommends, with a fixed reason."""
    return lambda host: (True, why)


def _ik_verdict(host: Host) -> tuple[bool, str]:
    """ik's edge is hybrid CPU+GPU offload: it wins when RAM outguns VRAM."""
    if host.unified:
        return False, "unified memory — mainline's Metal path already spills"
    if not host.gpus:
        return True, "no GPU — its CPU path is the strongest option here"
    if host.ram_total > host.vram_total:
        return True, "RAM can spill what VRAM can't hold — ik's specialty"
    return False, "your VRAM covers most models outright; mainline is simpler"


def _lmstudio_verdict(host: Host) -> tuple[bool, str]:
    if host.unified:
        return True, "unified memory — its MLX engine is the draw on Apple"
    return False, "its edge is Apple MLX; llamactl serves GGUF directly"


def _lemonade_verdict(host: Host) -> tuple[bool, str]:
    if any(g.backend == "rocm" for g in host.gpus):
        return True, "AMD GPU detected — its Ryzen AI paths can apply"
    return False, "built for AMD Ryzen AI NPU/iGPU silicon"


def _strata_verdict(host: Host) -> tuple[bool, str]:
    have = f"{host.vram_total / GB:.0f}G VRAM / {host.ram_total / GB:.0f}G RAM"
    if host.vram_total >= 12 * GB and host.ram_total >= 32 * GB:
        return True, f"{have} meets the offload floor (12G + 32G)"
    return False, f"wants ~12G+ VRAM and ~32G+ RAM for expert offload; you have {have}"


def _tabby_verdict(host: Host) -> tuple[bool, str]:
    if any(g.backend == "cuda" for g in host.gpus):
        return True, "CUDA GPU — EXL3 packs a bigger model at better quality"
    return False, "ExLlama is NVIDIA + PyTorch only"


def _sdcpp_verdict(host: Host) -> tuple[bool, str]:
    if host.vram_total >= 8 * GB:
        return True, "enough VRAM for image models; --offload-to-cpu covers the rest"
    return False, "image generation wants ~8G+ VRAM; CPU-only crawls"


CARDS: dict[str, Card] = {
    "llamacpp": Card(
        "llamacpp",
        "The reference GGUF engine llamactl is built around.",
        ("every quant + architecture", "router mode and -fit auto-memory",
         "deepest llamactl integration"),
        ("moves fast — occasional breakage", "CUDA builds are heavy",
         "CPU offload less refined than ik's"),
        "the default for chat, completions and embeddings — every model type",
        "any GGUF: Llama 3.x, Qwen3, Gemma 3, Mistral",
        _yes("the default — every llamactl feature targets it first")),
    "ik_llamacpp": Card(
        "ik_llamacpp",
        "A llama.cpp fork tuned for hybrid CPU+GPU rigs.",
        ("finer MoE/offload knobs (-rtr, -amb)", "extra iqk quant types",
         "faster CPU path than mainline"),
        ("source-only builds are slow", "divergent flag set",
         "smaller community"),
        "models bigger than your VRAM, MoE models, CPU-heavy rigs",
        "MoE GGUFs (Qwen3-A3B, DeepSeek-style) and ik quants like iq4_xs",
        _ik_verdict),
    "ollama": Card(
        "ollama",
        "Zero-config model daemon with the biggest user base.",
        ("one-command model pulls", "huge model registry",
         "stable, widely-supported REST API"),
        ("fixed presets — little tuning surface", "heavier RAM per model",
         "managed by you, not llamactl"),
        "quick OpenAI-compatible serving to share with other tools",
        "named pulls: llama3.x, qwen3, mistral, gpt-oss",
        _yes("runs anywhere; convenience over control")),
    "lmstudio": Card(
        "lmstudio",
        "Desktop app plus headless `llmster` daemon (lms CLI).",
        ("polished GUI", "MLX engine on Apple Silicon",
         "curated model hub"),
        ("closed source", "plans its own offload — llamactl adds little",
         "headless daemon is Linux/Mac only"),
        "Mac MLX models and GUI-first workflows",
        "curated hub GGUF/MLX builds",
        _lmstudio_verdict),
    "lemonade": Card(
        "lemonade",
        "AMD's engine for Ryzen AI NPU and Strix Halo silicon.",
        ("NPU/iGPU offload on Ryzen AI", "OpenAI, Anthropic and Ollama APIs",
         "also covers whisper, sd and Kokoro"),
        ("AMD silicon only", "narrow, curated model set"),
        "AMD laptops and mini-PCs with Ryzen AI",
        "ONNX/FastFlowLM builds of Qwen/Llama, Kokoro TTS",
        _lemonade_verdict),
    "strata": Card(
        "strata",
        "MoE-offload engine: hot experts on GPU, the rest in RAM.",
        ("runs 100B+ MoE on a consumer card", "MTP drafting + n-gram SSD cache",
         "Prometheus metrics"),
        ("very young, single maintainer", "needs ~12G VRAM + ~32G RAM minimum",
         "no CPU-only or Vulkan path"),
        "Qwen3 MoE models too big for VRAM alone",
        "Qwen3.6-35B-A3B; Qwen3.8-Flash-Next on 48G+ RAM",
        _strata_verdict),
    "tabby": Card(
        "tabby",
        "TabbyAPI — an ExLlamaV3 server for EXL2/EXL3 quants.",
        ("best quality-per-bit format (EXL3)", "2-8 bit KV cache",
         "splits across two consumer GPUs"),
        ("NVIDIA + PyTorch only", "EXL-format models only",
         "a Python env to maintain"),
        "maximum model quality on one NVIDIA card",
        "EXL3/EXL2 quants of Qwen3, Llama",
        _tabby_verdict),
    "koboldcpp": Card(
        "koboldcpp",
        "One-binary everything box: LLM + image + TTS + ASR.",
        ("single exe, no install", "story/roleplay features built in",
         "MoE cache and lazy modes"),
        ("one model at a time", "aimed at creative writing"),
        "roleplay and story writing; a casual all-in-one",
        "any GGUF; merges like MythoMax/Tiefighter",
        _yes("runs anywhere — the fun all-in-one")),
    "sdcpp": Card(
        "sdcpp",
        "stable-diffusion.cpp — GGUF image generation.",
        ("GGUF image models", "OpenAI images API",
         "--offload-to-cpu for smaller cards"),
        ("slow without a GPU", "new formats lag upstream diffusers"),
        "image generation through the same gateway",
        "SDXL, SD3.5, Flux.1 GGUF quants",
        _sdcpp_verdict),
    "whisper": Card(
        "whisper",
        "whisper.cpp — speech-to-text on GGUF models.",
        ("runs great on plain CPU", "tiny footprint",
         "OpenAI audio API"),
        ("one request at a time", "needs ffmpeg for non-wav input"),
        "voice notes, Home Assistant voice, transcription",
        "ggml-base.en / small; large-v3-turbo for accuracy",
        _yes("CPU-only is fine — base.en runs ~6x real time")),
    "audiocpp": Card(
        "audiocpp",
        "audio.cpp — TTS, ASR and music on GGUF models.",
        ("Kokoro TTS runs on CPU", "voice cloning (VoxCPM2)",
         "multi-model lazy loading"),
        ("model coverage still thin", "per-model JSON config"),
        "voice out and voice in through one endpoint",
        "Kokoro (CPU), Qwen3-TTS, Parakeet ASR",
        _yes("light on CPU; a GPU speeds up cloning and music")),
}
"""Guide cards keyed like `engines.KNOWN` (later-phase engines included)."""
