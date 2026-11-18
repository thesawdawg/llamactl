"""whisper.cpp ``whisper-server`` as a managed engine (SPEC 22.8).

One process per transcription model: ``-m MODEL --host 127.0.0.1 --port P
--inference-path /v1/audio/transcriptions`` plus ``--convert`` when ffmpeg is
on PATH (it lets the server accept WebM/MP3/OGG instead of wav only). The
server answers one request at a time, so `Upstream.max_concurrent` is 1 and
the supervisor queues per upstream rather than starting a second process.
There is no auth on whisper-server — it binds loopback only behind the
gateway.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

from ..config import Config, Preset
from ..schema import Group, Kind, Setting
from .base import EngineModel, validate_settings
from .managed import ManagedServer

NAME = "whisper"
"""Config and engine key of whisper.cpp."""

TRANSCRIBE_CAPS = frozenset({"transcribe"})

SETTINGS: tuple[Setting, ...] = (
    Setting("convert", "", Kind.CHOICE, "convert audio",
            "Transcode non-wav input through ffmpeg",
            "auto passes --convert when ffmpeg is on PATH.", Group.SERVER,
            "auto", choices=("auto", "yes", "no")),
    Setting("extra_args", "", Kind.STR, "extra args",
            "Additional whisper-server flags, space separated",
            "Appended verbatim to the launch command line.", Group.SERVER, ""),
)


class WhisperCpp(ManagedServer):
    """whisper-server: one managed process per transcription model.

    Args:
        which: ``shutil.which`` compatible (ffmpeg presence for ``--convert``).
        (rest as `ManagedServer`)
    """

    name = NAME
    binary = "whisper-server"
    install = NAME
    caps = TRANSCRIBE_CAPS
    max_concurrent = 1

    def __init__(self, *, which: Callable[[str], Any] = shutil.which,
                 **kw: Any) -> None:
        super().__init__(**kw)
        self._which = which

    def scan(self, cfg: Config) -> list[EngineModel]:
        """``ggml-*.bin`` whisper weights in the shared dirs plus the engine's own."""
        dirs = list(cfg.model_dirs)
        block = cfg.engines.get(NAME)
        if block is not None and block.models_dir:
            dirs.append(block.models_dir)
        out: dict[str, EngineModel] = {}
        for d in dirs:
            root = Path(d).expanduser()
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("ggml-*.bin")):
                if not path.is_file():
                    continue
                try:
                    size = path.stat().st_size
                except OSError:
                    size = 0
                out.setdefault(str(path), EngineModel(
                    NAME, str(path), "transcribe", size, (path,),
                    TRANSCRIBE_CAPS))
        return list(out.values())

    def settings(self) -> list[Setting]:
        """The whisper-server flags a preset may hold."""
        return list(SETTINGS)

    def argv(self, cfg: Config, model: EngineModel, preset: Preset,
             alias: str, port: int) -> list[str]:
        """The launch argv; ``--convert`` joins when ffmpeg is available."""
        d = self.bin_dir(cfg)
        s = validate_settings(self, preset.settings)
        convert = s.get("convert", "auto")
        argv = [str(d / self.binary), "-m", model.ref,
                "--host", "127.0.0.1", "--port", str(port),
                "--inference-path", "/v1/audio/transcriptions"]
        if convert == "yes" or (convert == "auto" and self._which("ffmpeg")):
            argv.append("--convert")
        argv += str(s.get("extra_args") or "").split()
        return argv
