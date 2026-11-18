"""stable-diffusion.cpp ``sd-server`` as a managed engine (SPEC 22.8).

One process per image model: ``-m`` the diffusion file plus component flags
(``--vae``, ``--llm``), ``--offload-to-cpu`` and preset ``extra_args``.
Model discovery scans only the engine's own ``engines.sdcpp.models_dir`` —
shared text folders hold GGUFs sd-server cannot read. Requests that fit
under ``/v1/images/generations`` and ``/v1/images/edits`` are routed by
capability; flag names are verified against the recipe's build.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..config import Config, Preset
from ..hardware import Host, detect as detect_host
from ..schema import Group, Kind, Setting
from .base import EngineModel, validate_settings
from .managed import ManagedServer

NAME = "sdcpp"
"""Config and engine key of stable-diffusion.cpp."""

IMAGE_EXTS = (".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin")
"""Suffixes `scan` accepts inside the engine's own models_dir."""

IMAGE_CAPS = frozenset({"images", "image_edits"})

SETTINGS: tuple[Setting, ...] = (
    Setting("vae", "--vae", Kind.PATH, "VAE", "VAE weights for this model",
            "Component path passed with --vae.", Group.MEMORY, ""),
    Setting("llm", "--llm", Kind.PATH, "text encoder",
            "Text-encoder weights (SD3/Flux-style models)",
            "Component path passed with --llm.", Group.MEMORY, ""),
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
        super().__init__(**kw)
        self._host = host

    def scan(self, cfg: Config) -> list[EngineModel]:
        """Image model files inside the engine's own ``models_dir`` only."""
        block = cfg.engines.get(NAME)
        if block is None or not block.models_dir:
            return []
        root = Path(block.models_dir).expanduser()
        if not root.is_dir():
            return []
        out: list[EngineModel] = []
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                try:
                    size = path.stat().st_size
                except OSError:
                    size = 0
                out.append(EngineModel(NAME, str(path), "image", size, (path,),
                                       IMAGE_CAPS))
        return out

    def settings(self) -> list[Setting]:
        """The sd-server flags a preset may hold."""
        return list(SETTINGS)

    def argv(self, cfg: Config, model: EngineModel, preset: Preset,
             alias: str, port: int) -> list[str]:
        """``sd-server -m model --host 127.0.0.1 --port P`` plus components."""
        d = self.bin_dir(cfg)
        argv = [str(d / self.binary), "-m", model.ref,
                "--host", "127.0.0.1", "--port", str(port)]
        argv += self._setting_flags(
            preset, ((s.key, s.flag) for s in SETTINGS if s.flag))
        s = validate_settings(self, preset.settings)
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
