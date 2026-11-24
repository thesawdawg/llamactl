"""Engine registry: the known engines, the implemented ones, and detection (SPEC 22.2).

`detect_all` covers llama.cpp always plus every engine that has a config block, and is meant
to be called once per `Services` (the caller caches it). Engine factories take no arguments;
everything an engine needs beyond the config is injected through its constructor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from .. import onboarding
from ..config import Config
from ..credentials import get_key as _get_key
from . import audiocpp, generic, ik_llamacpp, koboldcpp, llamacpp, ollama, sdcpp, \
    strata, whisper
from .base import (CAPS, TIERS, Engine, EngineInfo, EngineModel, Residency, Upstream,
                   validate_settings)

__all__ = ["CAPS", "TIERS", "Engine", "EngineInfo", "EngineModel", "Residency", "Upstream",
           "EngineStatus", "KNOWN", "IMPLEMENTED", "LATER_PHASE", "detect_all",
           "validate_settings"]

KNOWN: dict[str, str] = {
    "llamacpp": "llama.cpp",
    "ik_llamacpp": "ik_llama.cpp",
    "ollama": "Ollama",
    "lmstudio": "LM Studio",
    "lemonade": "Lemonade",
    "strata": "Strata",
    "tabby": "TabbyAPI",
    "koboldcpp": "KoboldCpp",
    "sdcpp": "stable-diffusion.cpp",
    "whisper": "whisper.cpp",
    "audiocpp": "audio.cpp",
}
"""Every engine planned in SPEC 22.8, by config key (the generic adapter is not one)."""

ATTACHED: frozenset[str] = frozenset({"ollama"})
"""Daemons the user installs and runs themselves: probed at their default URL with no config
block, and never installed by llamactl."""

IMPLEMENTED: dict[str, Callable[[], Engine]] = {
    "llamacpp": llamacpp.LlamaCpp,
    "ik_llamacpp": ik_llamacpp.IkLlamaCpp,
    "ollama": ollama.Ollama,
    "koboldcpp": koboldcpp.KoboldCpp,
    "strata": strata.Strata,
    "sdcpp": sdcpp.SdCpp,
    "whisper": whisper.WhisperCpp,
    "audiocpp": audiocpp.AudioCpp,
}
"""Engines with a real adapter so far (phases 36-44 add the rest)."""

LATER_PHASE = "support lands in a later phase"

# Engines that take the llama.cpp Profile dialect (`build_command` renders their argv and the
# tuner can benchmark them). Other engines serve through routing but get no Profile editor or
# tune flow — their knobs live in `Preset.settings` and the engine's own config block.
LLAMA_FAMILY: frozenset[str] = frozenset({"llamacpp", "ik_llamacpp"})


@dataclass(frozen=True)
class EngineStatus:
    """One row of ``llamactl engines``.

    Attributes:
        name: Engine key.
        label: Display name.
        enabled: The config block's flag (a disabled engine is never probed).
        implemented: An adapter exists (else the status is "not supported yet").
        info: What detection found; None for missing, disabled or unimplemented engines.
        key_set: An API key is stored in ``secrets.json``.
        problems: What needs fixing, one line each.
        engine: The adapter instance detection ran on; set only when the engine was
            detected (the hub calls its `models()`), None otherwise.
    """

    name: str
    label: str
    enabled: bool
    implemented: bool
    info: EngineInfo | None
    key_set: bool
    problems: tuple[str, ...] = ()
    engine: Engine | None = None


def _missing_problems(name: str, cfg: Config) -> tuple[str, ...]:
    """Why a missing engine is missing, and the fix (llama.cpp reuses the onboarding text)."""
    if name == "llamacpp":
        return tuple(onboarding.llama_text(onboarding.LlamaLocation(), "").splitlines())
    if name == ollama.NAME:
        url = cfg.engines.get(name)
        return (f"Ollama is not answering at "
                f"{url.url if url is not None and url.url else ollama.DEFAULT_URL}; "
                "start it with `ollama serve`",)
    if name == ik_llamacpp.NAME:
        return ("ik_llama.cpp is not installed; install it with "
                "`llamactl engines install ik_llamacpp`",)
    if name in (sdcpp.NAME, whisper.NAME, audiocpp.NAME):
        return (f"{KNOWN[name]} is not installed; install it with "
                f"`llamactl engines install {name}` or set engines.{name}.bin_dir "
                "and engines.{name}.models_dir",)
    block = cfg.engines.get(name)
    if block is not None and block.command:
        bad = generic.problems(block)
        return tuple(bad) if bad else (f"{name} was not found",)
    return (f"{KNOWN.get(name, name)} was not found",)


def detect_all(cfg: Config, *,
               implemented: Mapping[str, Callable[[], Engine]] | None = None,
               get_key: Callable[[str], str] = _get_key) -> list[EngineStatus]:
    """Probe llama.cpp and every configured engine.

    An engine block with ``enabled: false`` is listed but never probed; an engine with a
    config block but no adapter gets the `LATER_PHASE` problem. llama.cpp and the attached daemons
    (`ATTACHED`) are always listed: they need no block, so a running Ollama is found as is.

    Args:
        cfg: The config (``engines`` blocks pick what else is probed).
        implemented: Engine factories by name (tests inject fakes); default `IMPLEMENTED`.
        get_key: Reads an engine's stored API key ("" for none).

    Returns:
        One status per name, llama.cpp first, then the configured ones in `KNOWN` order.
    """
    impl = dict(IMPLEMENTED if implemented is None else implemented)
    names = [n for n in KNOWN if n == "llamacpp" or n in ATTACHED or n in cfg.engines]
    names += [n for n, block in cfg.engines.items()
              if n not in KNOWN and block.command]      # generic argv engines
    out: list[EngineStatus] = []
    for name in names:
        block = cfg.engines.get(name)
        enabled = block.enabled if block is not None else True
        key_set = bool(get_key(name))
        label = KNOWN.get(name, name)
        if not enabled:
            out.append(EngineStatus(name, label, False,
                                    name in impl or name not in KNOWN, None,
                                    key_set))
            continue
        factory = impl.get(name)
        if factory is None and name not in KNOWN:
            factory = lambda n=name: generic.Generic(n)
        if factory is None:
            out.append(EngineStatus(name, label, True, False, None, key_set,
                                    (LATER_PHASE,)))
            continue
        engine = factory()
        info = engine.detect(cfg)
        out.append(EngineStatus(name, label, True, True, info, key_set,
                                info.problems if info is not None else
                                _missing_problems(name, cfg),
                                engine if info is not None else None))
    return out
