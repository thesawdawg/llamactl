"""The engine protocol and its shared value types (SPEC 22.2).

An engine is an inference server llamactl routes to through the gateway: a *managed* one is a
process llamactl starts and stops, an *attached* one is a daemon the user runs. Everything an
engine touches beyond the config is injectable, so tests never start an engine or call out.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Protocol

from .. import schema

if TYPE_CHECKING:
    from ..config import Config, Preset
    from ..gguf import ModelInfo  # noqa: F401   (referenced in docstrings only)
    from ..metrics import UsageSniffer
    from ..schema import Setting

CAPS: frozenset[str] = frozenset({
    "chat", "completions", "responses", "messages", "embed", "systemone",
    "images", "image_edits", "speech", "transcribe"})
"""Endpoint capabilities an engine may declare."""

TIERS: tuple[str, str] = ("managed", "attached")
"""Who owns the engine process: llamactl starts managed engines; attached ones are daemons."""


@dataclass(frozen=True)
class EngineInfo:
    """What `Engine.detect` learned about one engine.

    Attributes:
        name: Engine key (a key of `engines.KNOWN`).
        version: Version string; "" when it cannot be determined.
        location: Binary path or daemon URL.
        tier: "managed" or "attached" (a `TIERS` value).
        caps: Endpoint capabilities the engine can serve.
        problems: What is wrong with the install, one line each.
    """

    name: str
    version: str
    location: str
    tier: str
    caps: frozenset[str]
    problems: tuple[str, ...] = ()


@dataclass(frozen=True)
class EngineModel:
    """A model an engine can serve.

    Attributes:
        engine: Engine key.
        ref: Engine-native model id or an absolute path.
        kind: One of text | embed | decision | image | speech | transcribe.
        size: Bytes on disk; 0 for attached stores that do not report one.
        files: Local files of the model; empty for attached stores.
        caps: Capabilities this model can serve.
    """

    engine: str
    ref: str
    kind: str
    size: int
    files: tuple[Path, ...]
    caps: frozenset[str]


@dataclass(frozen=True)
class Residency:
    """One model an engine currently holds in memory.

    Attributes:
        engine: Engine key.
        served: Served name clients call.
        vram: Device memory held, in bytes.
        ram: System memory held, in bytes.
        source: Where the numbers came from: "measured", "reported" or "estimated".
        idle_s: Seconds since the model last served a request; 0 when unknown.
        owned: True when llamactl loaded the model.
    """

    engine: str
    served: str
    vram: int
    ram: int
    source: str
    idle_s: float
    owned: bool


@dataclass(frozen=True)
class Upstream:
    """A base URL the supervisor forwards a model's requests to.

    Attributes:
        url: Base URL (loopback for managed engines).
        auth_header: ``Authorization`` header the upstream wants; "" for none.
        start: Launches the process for managed engines; a no-op for attached ones.
        stop: Stops it; a no-op for attached ones.
        max_concurrent: Requests the upstream serves at once; 0 = unlimited
            (single-request engines like whisper-server use 1).
    """

    url: str
    auth_header: str
    start: Callable[[], None]
    stop: Callable[[], None]
    max_concurrent: int = 0


class Engine(Protocol):
    """One inference engine behind the supervisor.

    Attributes:
        name: Engine key (a key of `engines.KNOWN`).
        tier: "managed" or "attached" (a `TIERS` value).
    """

    name: str
    tier: str

    def detect(self, cfg: Config) -> EngineInfo | None:
        """Probe the install; None when the engine is not on this machine."""
        ...

    def models(self, cfg: Config) -> list[EngineModel]:
        """The models this engine can serve."""
        ...

    def settings(self) -> list[Setting]:
        """The engine-scoped settings a preset profile may hold."""
        ...

    def upstream(self, cfg: Config, model: EngineModel, preset: Preset) -> Upstream:
        """The URL and lifecycle of the process serving `model` under `preset`."""
        ...

    def load(self, cfg: Config, served: str) -> None:
        """Bring `served` into memory."""
        ...

    def unload(self, cfg: Config, served: str) -> None:
        """Drop `served` from memory."""
        ...

    def resident(self, cfg: Config) -> list[Residency]:
        """What the engine currently holds in memory."""
        ...

    def usage(self, content_type: str) -> UsageSniffer:
        """A fresh usage sniffer for one forwarded response."""
        ...

    # Optional members an engine may add (accessed with `getattr`, never required):
    #   fit(cfg, model, host) -> tuple[str, str] | None
    #       a hub fit verdict and its one-line reason for `model`, or None to fall back
    #       to the hub's size rule (SPEC 22.6).
    #   delete(cfg, ref) -> None
    #       remove `ref` from the engine's store, through `deletion.StoreDeletion`'s
    #       confirmation flow (attached stores only; SPEC 22.6).


def validate_settings(engine: Engine, settings: dict) -> dict:
    """Keep only preset settings the engine knows, coerced to each setting's kind.

    Used for non-llama.cpp `Preset.settings`; a value that cannot be coerced takes the
    setting's default, the same way `config._coerce` treats profile fields.

    Args:
        engine: The engine the preset belongs to.
        settings: Raw settings dict (keys not in `engine.settings()` are dropped).

    Returns:
        A new dict of validated settings ("" or non-dict input yields {}).
    """
    if not isinstance(settings, dict):
        return {}
    known = {s.key: s for s in engine.settings()}
    return {k: schema.coerce_value(known[k].kind, v, known[k].default)
            for k, v in settings.items() if k in known}
