"""KoboldCpp managed adapter (SPEC 22.8).

KoboldCpp is a single self-contained binary: a llama.cpp fork with image
generation, Whisper transcription and TTS built in. It serves the same GGUFs
the shared ``model_dirs`` hold (path-keyed like llama.cpp), launched one
process per model on loopback:

    koboldcpp --model M --host 127.0.0.1 --port P [--gpulayers N] ...

Media support is preset-scoped: ``sdmodel``/``whispermodel``/``ttsmodel``
settings attach the component models, and the hub model's caps advertise the
endpoints the served preset can actually answer. Readiness probes ``/ping``
(``{"status": "healthy"}``); there is no ``/health``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .. import library
from ..config import Config, Preset
from ..gguf import GGUFError, ModelInfo, read_model_info
from ..schema import Group, Kind, Setting
from .base import EngineModel
from .llamacpp import KIND_CAPS
from .managed import ManagedServer

NAME = "koboldcpp"

_MEDIA_CAPS = {
    "sdmodel": frozenset({"images", "image_edits"}),
    "whispermodel": frozenset({"transcribe"}),
    "ttsmodel": frozenset({"speech"}),
}
"""Setting key -> capabilities the attached component model enables."""


SETTINGS: tuple[Setting, ...] = (
    Setting("gpu_layers", "--gpulayers", Kind.INT, "GPU layers",
            "Layers offloaded to GPU",
            "Passed with --gpulayers; -1 lets KoboldCpp autofit.",
            Group.MEMORY, -1, minimum=-1, maximum=999),
    Setting("contextsize", "--contextsize", Kind.INT, "context",
            "Max context in tokens",
            "Passed with --contextsize.", Group.MEMORY, 0,
            minimum=256, maximum=524288),
    Setting("threads", "--threads", Kind.INT, "threads",
            "CPU threads (0 = auto)",
            "Passed with --threads.", Group.MEMORY, 0,
            minimum=0, maximum=512),
    Setting("moecpu", "--moecpu", Kind.INT, "MoE on CPU",
            "MoE layers kept on CPU (999 = all)",
            "Passed with --moecpu.", Group.MEMORY, 0, minimum=0, maximum=999),
    Setting("moe_cache_mib", "--moe-cache-mib", Kind.INT, "MoE cache MiB",
            "VRAM cache for CPU-resident MoE experts",
            "Passed with --moe-cache-mib.", Group.MEMORY, 0,
            minimum=0, maximum=1048576),
    Setting("lazy_mode", "--lazy-mode", Kind.CHOICE, "lazy tensors",
            "On-demand reading of architecture-marked tensors",
            "Passed with --lazy-mode (auto/on/off).", Group.MEMORY, "auto",
            choices=("auto", "on", "off")),
    Setting("usemmap", "", Kind.CHOICE, "mmap",
            "Use mmap to load the model",
            "yes adds --usemmap.", Group.MEMORY, "auto",
            choices=("auto", "yes", "no")),
    Setting("quiet", "", Kind.CHOICE, "quiet log",
            "Hide generation inputs/outputs in the log",
            "yes adds --quiet.", Group.SERVER, "yes", choices=("yes", "no")),
    Setting("sdmodel", "--sdmodel", Kind.PATH, "SD model",
            "Image model enabling image generation",
            "Component path passed with --sdmodel.", Group.MEMORY, ""),
    Setting("whispermodel", "--whispermodel", Kind.PATH, "Whisper model",
            "Whisper .bin enabling transcription",
            "Component path passed with --whispermodel.", Group.MEMORY, ""),
    Setting("ttsmodel", "--ttsmodel", Kind.PATH, "TTS model",
            "TTS GGUF enabling speech synthesis",
            "Component path passed with --ttsmodel.", Group.MEMORY, ""),
    Setting("extra_args", "", Kind.STR, "extra args",
            "Additional koboldcpp flags, space separated",
            "Appended verbatim to the launch command line.", Group.SERVER, ""),
)


class KoboldCpp(ManagedServer):
    """The `Engine` protocol for KoboldCpp.

    Args:
        read_info: GGUF header reader used by `scan` (defaults to the shared
            read-only cache reader, like llama.cpp).
        **kwargs: Forwarded to `ManagedServer`.
    """

    name = NAME
    binary = "koboldcpp-*"
    install = NAME
    caps = frozenset({"chat", "completions", "images", "image_edits",
                      "transcribe", "speech"})

    def __init__(self, *, read_info: Callable[[Path], ModelInfo] | None = None,
                 **kwargs: Any) -> None:
        super().__init__(health=kcpp_health, **kwargs)
        self._read_info = read_info or _reader()

    def scan(self, cfg: Config) -> list[EngineModel]:
        """The GGUFs in the shared model folders (and the engine's own), caps
        extended by the media components the served preset attaches."""
        dirs = list(cfg.model_dirs)
        block = cfg.engines.get(self.name)
        if block is not None and block.models_dir:
            dirs.append(block.models_dir)
        out: list[EngineModel] = []
        seen: set[str] = set()
        for path in library.discover_models(dirs):
            ref = str(path)
            if ref in seen:
                continue
            seen.add(ref)
            try:
                info = self._read_info(path)
            except (GGUFError, OSError):
                continue
            kind = ("decision" if info.is_decision
                    else "embed" if info.is_embedding else "text")
            caps = set(KIND_CAPS.get(kind, ())) - {"responses", "messages"}
            preset = cfg.preset(ref)
            s = preset.settings if preset is not None else {}
            for key, extra in _MEDIA_CAPS.items():
                if s.get(key):
                    caps |= extra
            out.append(EngineModel(self.name, ref, kind, info.size, (path,),
                                   frozenset(caps)))
        return out

    def settings(self) -> list[Setting]:
        """KoboldCpp-specific launch settings (verified against its argparse)."""
        return list(SETTINGS)

    def argv(self, cfg: Config, model: EngineModel, preset: Preset,
             alias: str, port: int) -> list[str]:
        """``koboldcpp --model M --host 127.0.0.1 --port P`` plus settings."""
        exe = self.exe(cfg)
        argv = [str(exe) if exe is not None else self.binary,
                "--model", model.ref,
                "--host", "127.0.0.1", "--port", str(port)]
        s = self._setting_flags(preset, (("gpu_layers", "--gpulayers"),
                                         ("contextsize", "--contextsize"),
                                         ("threads", "--threads"),
                                         ("moecpu", "--moecpu"),
                                         ("moe_cache_mib", "--moe-cache-mib"),
                                         ("sdmodel", "--sdmodel"),
                                         ("whispermodel", "--whispermodel"),
                                         ("ttsmodel", "--ttsmodel")))
        argv += s
        st = preset.settings
        if st.get("lazy_mode") in ("on", "off"):
            argv += ["--lazy-mode", str(st["lazy_mode"])]
        if st.get("usemmap") == "yes":
            argv.append("--usemmap")
        if st.get("quiet", "yes") == "yes":
            argv.append("--quiet")
        extra = str(st.get("extra_args") or "").strip()
        if extra:
            argv += extra.split()
        return argv


def _reader() -> Callable[[Path], ModelInfo]:
    """The shared read-only GGUF cache reader (llamacpp's)."""
    from .llamacpp import _cached_reader
    return _cached_reader()


def kcpp_health(url: str) -> str:
    """``/ping`` readiness probe (KoboldCpp has no ``/health``)."""
    import httpx

    from ..serving import STATE_DOWN, STATE_READY

    try:
        r = httpx.get(url.rstrip("/") + "/ping", timeout=3)
    except httpx.HTTPError:
        return STATE_DOWN
    return STATE_READY if r.status_code == 200 else STATE_DOWN
