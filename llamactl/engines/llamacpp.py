"""llama.cpp wrapped as an `Engine`: the existing router gateway, no behaviour change.

Detection reuses the onboarding locate logic (configured folder, then ``PATH``) and the
tuner's ``llama-server --version`` read; loads and residency go through the same `Gateway`
``llamactl load``/``ps`` use.
"""
from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from .. import library, onboarding, schema
from ..config import PRESET_SEP, Config, Preset
from ..gateway import LOADED, Gateway, GatewayError
from ..gguf import GGUFError, ModelInfo, ModelInfoCache, read_model_info
from ..metrics import UsageSniffer
from ..schema import Setting
from ..tuner import ServerRunner
from .base import EngineInfo, EngineModel, Residency, Upstream

NAME = "llamacpp"

# Endpoints router mode forwards to the model process (verified against tools/server
# server.cpp: every POST route becomes models_routes->proxy_post in router mode).
SERVER_CAPS = frozenset({"chat", "completions", "embed", "systemone",
                         "responses", "messages"})

# What one model can serve, by kind.
KIND_CAPS = {
    "text": frozenset({"chat", "completions", "responses", "messages"}),
    "embed": frozenset({"embed"}),
    "decision": frozenset({"systemone"}),
}


def _cached_reader() -> Callable[[Path], ModelInfo]:
    """A `read_info` backed by the shared GGUF cache; never writes the cache file."""
    cache = ModelInfoCache(writable=False)

    def read(path: Path) -> ModelInfo:
        """Cached GGUF metadata of `path`, reading the header on a miss."""
        info = cache.get(path)
        if info is None:
            info = read_model_info(path)
            cache.put(info)            # in-memory only: the cache is not writable
        return info

    return read


class LlamaCpp:
    """The llama.cpp router-mode gateway as a managed engine.

    Args:
        locate: Finds llama-server the way onboarding does (config folder, then ``PATH``).
        run: ``subprocess.run`` compatible callable, used for ``--version``.
        read_info: GGUF header reader used by `models` (defaults to the read-only cache).
        gateway: The gateway to delegate to; None builds a read-only one per call.
        read_only: Never write gateway state files (`resident`, `upstream` only look).
    """

    name = NAME
    tier = "managed"

    def __init__(self, *, locate: Callable[[str], onboarding.LlamaLocation] = onboarding.locate_llama,
                 run: Callable[..., Any] = subprocess.run,
                 read_info: Callable[[Path], ModelInfo] | None = None,
                 gateway: Gateway | None = None,
                 read_only: bool = True) -> None:
        self._locate = locate
        self._run = run
        self._read_info = read_info or _cached_reader()
        self._gateway = gateway
        self._read_only = read_only

    def _gw(self, cfg: Config) -> Gateway:
        """The injected gateway, or a fresh one over the current config."""
        return self._gateway if self._gateway is not None else \
            Gateway(cfg, read_only=self._read_only)

    def detect(self, cfg: Config) -> EngineInfo | None:
        """The llama-server the config folder or ``PATH`` has, with its build version.

        Returns:
            The info, or None when llama-server is nowhere to be found.
        """
        loc = self._locate(cfg.bin_dir)
        if not loc.found:
            return None
        found = replace(cfg, bin_dir=loc.bin_dir) if loc.bin_dir != cfg.bin_dir else cfg
        return EngineInfo(self.name, ServerRunner(found, run=self._run).build(),
                          loc.binary, self.tier, SERVER_CAPS, ())

    def models(self, cfg: Config) -> list[EngineModel]:
        """The GGUF models in the configured folders, classified like the library does."""
        out: list[EngineModel] = []
        for path in library.discover_models(cfg.model_dirs):
            try:
                info = self._read_info(path)
            except (GGUFError, OSError):
                continue
            kind = "decision" if info.is_decision else "embed" if info.is_embedding else "text"
            out.append(EngineModel(self.name, str(path), kind, info.size, (path,),
                                   KIND_CAPS[kind]))
        return out

    def settings(self) -> list[Setting]:
        """Every launch setting of the schema registry."""
        return list(schema.SETTINGS)

    def upstream(self, cfg: Config, model: EngineModel, preset: Preset) -> Upstream:
        """The running gateway's private router URL; start/stop are no-ops.

        Raises:
            GatewayError: When the gateway is not running.
        """
        st = self._gw(cfg).state
        if st is None:
            raise GatewayError("the gateway is not running")
        key = st.runtime_api_key if st.backend_url else cfg.gateway.api_key
        return Upstream(st.backend_url or st.url, f"Bearer {key}" if key else "",
                        start=lambda: None, stop=lambda: None)

    def load(self, cfg: Config, served: str) -> None:
        """Ask the router to load a model (``alias`` or ``alias@preset``)."""
        self._gw(cfg).load(served)

    def unload(self, cfg: Config, served: str) -> None:
        """Ask the router to unload a model."""
        self._gw(cfg).unload(served)

    def resident(self, cfg: Config) -> list[Residency]:
        """The router's loaded models with their tuned or estimated footprint."""
        out: list[Residency] = []
        for model in self._gw(cfg).models():
            if model.state != LOADED:
                continue
            vram, ram, source = self._footprint(cfg, model.name)
            out.append(Residency(self.name, model.name, vram, ram, source, 0.0, True))
        return out

    @staticmethod
    def _footprint(cfg: Config, served: str) -> tuple[int, int, str]:
        """VRAM, RAM and their source for a served name (``alias`` or ``alias@preset``)."""
        alias, _, preset_name = served.partition(PRESET_SEP)
        path = next((p for p, ent in cfg.models.items() if ent.alias == alias), None)
        preset = cfg.preset(path, preset_name or None) if path is not None else None
        if preset is not None and preset.measured is not None:
            return preset.measured.vram_used, preset.measured.ram_used, "measured"
        return 0, 0, "estimated"

    def usage(self, content_type: str) -> UsageSniffer:
        """A sniffer for llama.cpp's ``usage``/``timings`` response fields."""
        return UsageSniffer(content_type)
