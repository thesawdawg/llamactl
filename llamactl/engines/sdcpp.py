"""stable-diffusion.cpp ``sd-server`` as a managed engine (SPEC 22.8).

One process per image model: ``-m`` the diffusion file plus component flags
(``--vae``, ``--llm``, ``--clip_l``, ``--t5xxl`` ... verified against
``examples/common/common.cpp``), ``--offload-to-cpu`` and preset
``extra_args``. Models come from the engine's own ``engines.sdcpp.models_dir``
— shared text folders hold GGUFs sd-server cannot read.

A directory holding one main weight plus component files (Flux's ``ae`` VAE +
``clip_l`` + ``t5xxl``, SD3's encoders, Wan's ``umt5``) scans as a single hub
*bundle*: the engine model's ``files`` lists every component and `argv` maps
each to its flag unless the preset overrides it. Directories with several
main weights stay one-model-per-file.

sd-server has no ``/health``; readiness probes ``/sdcpp/v1/models/status``
(200 = ready). Its listen flags are ``--listen-ip``/``--listen-port``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import httpx

from ..config import Config, Preset
from ..hardware import Host, detect as detect_host
from ..schema import Group, Kind, Setting
from ..serving import STATE_DOWN, STATE_READY
from .base import EngineModel, validate_settings
from .managed import ManagedServer

NAME = "sdcpp"
"""Config and engine key of stable-diffusion.cpp."""

IMAGE_EXTS = (".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin")
"""Suffixes `scan` accepts inside the engine's own models_dir."""

IMAGE_CAPS = frozenset({"images", "image_edits"})

# Filename fragment -> sd-server component flag, most specific first. Verified
# against sd.cpp's option table (examples/common/common.cpp); "ae." is Flux's
# VAE naming (ae.safetensors/ae.gguf).
_ROLE_HINTS: tuple[tuple[str, ...], ...] = (
    ("clip_vision", "clip-vision"),
    ("llm_vision", "llm-vision"),
    ("qwen2vl_vision", "qwen2vl-vision"),
    ("clip_l", "clip-l"),
    ("clip_g", "clip-g"),
    ("controlnet", "control-net", "control_net"),
    ("taesd", "tae.safetensors", "tae.gguf"),
    ("ae.safetensors", "ae.gguf", "vae"),
    ("t5xxl", "t5_xl"),
    ("umt5",),
    ("qwen2vl", "qwen-vl", "qwen2_vl"),
    ("text_encoder", "text-encoder"),
    ("llm",),
)

_ROLE_FLAGS = {
    "clip_vision": "--clip_vision", "llm_vision": "--llm_vision",
    "qwen2vl_vision": "--qwen2vl_vision", "clip_l": "--clip_l",
    "clip_g": "--clip_g", "control-net": "--control-net",
    "taesd": "--taesd", "vae": "--vae", "t5xxl": "--t5xxl",
    "umt5": "--llm", "qwen2vl": "--qwen2vl",
    "text_encoder": "--llm", "llm": "--llm",
}
"""Role key -> the flag `argv` emits; several roles share ``--llm`` (first
match wins, the common one-encoder case)."""

_ROLE_NAMES = {
    "clip_vision": "clip_vision", "llm_vision": "llm_vision",
    "qwen2vl_vision": "qwen2vl_vision", "clip_l": "clip_l", "clip_g": "clip_g",
    "controlnet": "control-net", "taesd": "taesd", "ae.safetensors": "vae",
    "ae.gguf": "vae", "vae": "vae", "t5xxl": "t5xxl", "t5_xl": "t5xxl",
    "umt5": "umt5", "qwen2vl": "qwen2vl", "qwen-vl": "qwen2vl",
    "qwen2_vl": "qwen2vl", "text_encoder": "text_encoder",
    "text-encoder": "text_encoder", "llm": "llm",
}


def _role(path: Path) -> str | None:
    """The component role a filename plays, or None for a main weight."""
    name = path.name.lower()
    for group in _ROLE_HINTS:
        if any(h in name for h in group):
            return _ROLE_NAMES[group[0]]
    return None


def sd_health(url: str, timeout: float = 2.0) -> str:
    """``/sdcpp/v1/models/status`` as the readiness probe (no ``/health``)."""
    try:
        code = httpx.get(f"{url.rstrip('/')}/sdcpp/v1/models/status",
                         timeout=timeout).status_code
    except httpx.HTTPError:
        return STATE_DOWN
    return STATE_READY if code == 200 else STATE_DOWN


SETTINGS: tuple[Setting, ...] = (
    Setting("vae", "--vae", Kind.PATH, "VAE", "VAE weights for this model",
            "Component path passed with --vae; empty auto-detects a bundled "
            "vae/ae file.", Group.MEMORY, ""),
    Setting("llm", "--llm", Kind.PATH, "text encoder",
            "Text-encoder weights (SD3/Flux-style models)",
            "Component path passed with --llm; empty auto-detects a bundled "
            "llm/umt5/encoder file.", Group.MEMORY, ""),
    Setting("clip_l", "--clip_l", Kind.PATH, "CLIP-L",
            "CLIP-L text encoder (Flux/SD3)",
            "Component path passed with --clip_l.", Group.MEMORY, ""),
    Setting("clip_g", "--clip_g", Kind.PATH, "CLIP-G",
            "CLIP-G text encoder (SDXL/SD3)",
            "Component path passed with --clip_g.", Group.MEMORY, ""),
    Setting("t5xxl", "--t5xxl", Kind.PATH, "T5-XXL",
            "T5-XXL text encoder (Flux/SD3)",
            "Component path passed with --t5xxl.", Group.MEMORY, ""),
    Setting("llm_vision", "--llm_vision", Kind.PATH, "vision encoder",
            "Vision tower for Qwen-style models",
            "Component path passed with --llm_vision.", Group.MEMORY, ""),
    Setting("control_net", "--control-net", Kind.PATH, "ControlNet",
            "ControlNet weights",
            "Component path passed with --control-net.", Group.MEMORY, ""),
    Setting("lora_dir", "--lora-model-dir", Kind.PATH, "LoRA dir",
            "Folder of LoRA weights",
            "Directory passed with --lora-model-dir.", Group.MEMORY, ""),
    Setting("offload_to_cpu", "", Kind.CHOICE, "offload to CPU",
            "Keep weights in RAM when VRAM is short",
            "auto adds --offload-to-cpu when the model exceeds free VRAM.",
            Group.MEMORY, "auto", choices=("auto", "yes", "no")),
    Setting("cfg_scale", "--cfg-scale", Kind.FLOAT, "CFG scale",
            "Classifier-free guidance strength",
            "Passed with --cfg-scale.", Group.SAMPLING, 0.0, minimum=0.0,
            maximum=30.0, step=0.5),
    Setting("steps", "--steps", Kind.INT, "steps", "Diffusion steps per image",
            "Passed with --steps.", Group.SAMPLING, 0, minimum=1, maximum=500,
            step=1),
    Setting("extra_args", "", Kind.STR, "extra args",
            "Additional sd-server flags, space separated",
            "Appended verbatim to the launch command line.", Group.SERVER, ""),
)


class SdCpp(ManagedServer):
    """sd-server: one managed process per image model.

    Args:
        host: Host snapshot provider for the ``offload_to_cpu`` auto rule;
            None/empty means no auto offload.
        (rest as `ManagedServer`)
    """

    name = NAME
    binary = "sd-server"
    install = NAME
    caps = IMAGE_CAPS
    max_concurrent = 1

    def __init__(self, *, host: Callable[[], Host | None] = detect_host,
                 **kw: Any) -> None:
        kw.setdefault("health", sd_health)
        super().__init__(**kw)
        self._host = host

    def scan(self, cfg: Config) -> list[EngineModel]:
        """Image weights inside the engine's own ``models_dir``.

        A directory with exactly one main weight plus component files becomes a
        bundle (the main weight is the ref, ``files`` lists every part);
        directories with several main weights scan file-by-file.
        """
        block = cfg.engines.get(NAME)
        if block is None or not block.models_dir:
            return []
        root = Path(block.models_dir).expanduser()
        if not root.is_dir():
            return []
        by_dir: dict[Path, list[Path]] = {}
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                by_dir.setdefault(path.parent, []).append(path)
        out: list[EngineModel] = []
        for files in by_dir.values():
            mains = [f for f in files if _role(f) is None]
            if len(mains) == 1 and len(files) > 1:
                groups = [(mains[0], tuple(files))]
            else:
                # Several mains (or none): each main is its own model; lone
                # components are not servable by themselves.
                groups = [(f, (f,)) for f in mains]
            for ref, parts in groups:
                size = 0
                for f in parts:
                    try:
                        size += f.stat().st_size
                    except OSError:
                        pass
                out.append(EngineModel(NAME, str(ref), "image", size, parts,
                                       IMAGE_CAPS))
        return out

    def settings(self) -> list[Setting]:
        """The sd-server flags a preset may hold."""
        return list(SETTINGS)

    def argv(self, cfg: Config, model: EngineModel, preset: Preset,
             alias: str, port: int) -> list[str]:
        """``sd-server --model M --listen-ip IP --listen-port P`` + components.

        Preset component settings win; otherwise each bundled file is mapped
        to its flag by filename role.
        """
        d = self.bin_dir(cfg)
        argv = [str(d / self.binary), "--model", model.ref,
                "--listen-ip", "127.0.0.1", "--listen-port", str(port)]
        s = validate_settings(self, preset.settings)
        used: set[str] = set()
        for setting in SETTINGS:
            if not setting.flag:
                continue
            v = s.get(setting.key)
            if v in (None, "", 0, -1):
                continue
            argv += [setting.flag, str(v)]
            used.add(setting.flag)
        for f in model.files[1:]:
            role = _role(Path(f))
            if role is None:
                continue
            flag = _ROLE_FLAGS.get(role)
            if flag is None or flag in used:
                continue
            argv += [flag, str(f)]
            used.add(flag)
        offload = s.get("offload_to_cpu", "auto")
        if offload == "yes" or (offload == "auto" and self._short_vram(model)):
            argv.append("--offload-to-cpu")
        argv += str(s.get("extra_args") or "").split()
        return argv

    def _short_vram(self, model: EngineModel) -> bool:
        """True when the model exceeds free VRAM (host probe failures say no)."""
        try:
            host = self._host()
        except Exception:
            return False
        return bool(host and model.size and model.size > host.vram_free)
