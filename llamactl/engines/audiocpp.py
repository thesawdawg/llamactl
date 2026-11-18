"""audio.cpp ``audiocpp_server`` as a managed engine (SPEC 22.8).

Unlike the per-model media servers, audiocpp_server is multi-model: llamactl
renders its JSON config (``host``, ``port``, ``backend``, ``lazy_load``,
``max_loaded_models`` and ``models[]`` with ``id``, ``family``, ``path``,
``task``, ``mode`` — keys verified against the built server) from every audio
model in ``engines.audiocpp.models_dir`` and runs one shared process on a
loopback port. Every ``audiocpp/<alias>`` route forwards to it; the ``model``
field picks the model inside.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import CONFIG_DIR, Config, Preset
from ..schema import Group, Kind, Setting
from .base import EngineModel, validate_settings
from .managed import ManagedServer
from .procs import Proc

NAME = "audiocpp"
"""Config and engine key of audio.cpp."""

AUDIO_CAPS = frozenset({"speech", "transcribe"})

_SPEECH_HINTS = ("kokoro", "tts", "vox", "outetts", "yue")
_TRANSCRIBE_HINTS = ("asr", "parakeet", "whisper", "transcribe")
"""Filename hints mapping an audio weight to its kind; unknown is treated as
speech (the common case: TTS and music models dominate audio.cpp's families)."""

_FAMILIES = (
    ("kokoro", "kokoro_tts"), ("pocket", "pocket_tts"),
    ("qwen3-tts", "qwen3_tts"), ("voxcpm", "voxcpm2"), ("yue", "yue2"),
    ("breeze", "breeze_tts"), ("minimax", "minimax_music3"),
    ("parakeet", "parakeet_asr"), ("qwen3-asr", "qwen3_asr"),
    ("moonshine", "moonshine_asr"), ("canary", "canary_asr"),
)
"""Filename fragment -> audio.cpp model family, from the documented config
examples. The server needs the family to pick a runtime; unknown stems fall
back to the sanitized filename with a task suffix."""

_TASK = {"speech": "tts", "transcribe": "asr"}
"""Hub kind -> the ``task`` value the server config expects."""

SETTINGS: tuple[Setting, ...] = (
    Setting("max_loaded_models", "", Kind.INT, "max loaded",
            "Models the server holds in memory at once",
            "Passed as max_loaded_models in the rendered config; 0 leaves the "
            "server's default.", Group.MEMORY, 0, minimum=0, maximum=16, step=1),
    Setting("backend", "", Kind.STR, "backend",
            "audio.cpp backend selection for the rendered config",
            "Written as backend in the server config; empty uses the server's "
            "own choice.", Group.SERVER, ""),
    Setting("extra_args", "", Kind.STR, "extra args",
            "Additional audiocpp_server flags, space separated",
            "Appended verbatim to the launch command line.", Group.SERVER, ""),
)


def _kind(path: Path) -> str:
    """"speech" or "transcribe" from a model file's name hints."""
    name = path.name.lower()
    if any(h in name for h in _TRANSCRIBE_HINTS):
        return "transcribe"
    return "speech"


def _family(path: Path, kind: str) -> str:
    """The audio.cpp family name for a model file.

    Args:
        path: The model weight.
        kind: Its classified hub kind ("speech" or "transcribe").

    Returns:
        A known family ("kokoro_tts", "qwen3_asr", ...) or the sanitized stem
        with a task suffix — a guess the server may reject if the model needs
        an exact family string.
    """
    name = path.name.lower()
    for hint, family in _FAMILIES:
        if hint in name:
            return family
    return f"{path.stem.lower().replace('-', '_')}_{_TASK[kind]}"


class AudioCpp(ManagedServer):
    """audiocpp_server: one shared process for every audio model.

    The ProcBook holds at most one entry (``ref`` "audiocpp"): `upstream`
    adopts it for any model, and `stop`/`unload` ends it.
    """

    name = NAME
    binary = "audiocpp_server"
    install = NAME
    caps = AUDIO_CAPS
    max_concurrent = 0                    # lazy_load queues inside the server

    def scan(self, cfg: Config) -> list[EngineModel]:
        """Audio weights inside the engine's own ``models_dir`` only."""
        block = cfg.engines.get(NAME)
        if block is None or not block.models_dir:
            return []
        root = Path(block.models_dir).expanduser()
        if not root.is_dir():
            return []
        out: list[EngineModel] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in (".gguf", ".bin"):
                continue
            kind = _kind(path)
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            out.append(EngineModel(NAME, path.stem, kind, size, (path,),
                                   frozenset({kind})))
        return out

    def settings(self) -> list[Setting]:
        """The rendered-config keys a preset may hold."""
        return list(SETTINGS)

    def proc_ref(self, model: EngineModel) -> str:
        """One shared server: every model's route tracks the same entry."""
        return NAME

    def reuse(self, ref: str) -> Proc | None:
        """The shared server is reused no matter which model triggered the route."""
        return self._book.live_any()

    def estimate(self, entry: Proc) -> tuple[int, int]:
        """A shared server's footprint isn't a file size — report unknown."""
        return 0, 0

    def argv(self, cfg: Config, model: EngineModel, preset: Preset,
             alias: str, port: int) -> list[str]:
        """Render the JSON config for every scanned model, then the argv."""
        d = self.bin_dir(cfg)
        s = validate_settings(self, preset.settings)
        conf = {
            "host": "127.0.0.1", "port": port,
            "lazy_load": True,
            "models": [{"id": m.ref, "family": _family(m.files[0], m.kind),
                        "path": str(m.files[0]), "task": _TASK[m.kind],
                        "mode": "offline"} for m in self.scan(cfg)],
        }
        if s.get("backend"):
            conf["backend"] = s["backend"]
        if s.get("max_loaded_models"):
            conf["max_loaded_models"] = s["max_loaded_models"]
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        conf_path = CONFIG_DIR / f"audiocpp-{port}.json"
        conf_path.write_text(json.dumps(conf, indent=1) + "\n")
        argv = [str(d / self.binary), "--config", str(conf_path)]
        argv += str(s.get("extra_args") or "").split()
        return argv
