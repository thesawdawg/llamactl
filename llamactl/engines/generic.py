"""Generic argv-template engines (SPEC 22.8).

A `engines.<name>` config block carrying a ``command`` argv list is a generic
engine — hipfire, TensorFold, Basalt, or any single-process OpenAI-style server
without a dedicated adapter. The template substitutes ``{model}`` (the model
path), ``{port}`` and ``{host}`` (always 127.0.0.1); both ``{model}`` and
``{port}`` are required and the command is an argv list, never a shell string.
``health`` names the readiness path probed on the port, ``caps`` the endpoints
it serves, ``models_dir`` the folder scanned for model files, and ``env`` extra
environment for the launch.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from ..config import Config, EngineSettings, Preset
from ..serving import path_health
from .base import EngineInfo, EngineModel
from .managed import ManagedServer

def _kind_of(caps: frozenset[str]) -> str:
    """A generic model's kind from its declared caps (text unless media-only)."""
    if caps and caps <= frozenset({"images", "image_edits"}):
        return "image"
    for cap, kind in (("transcribe", "transcribe"), ("speech", "speech"),
                      ("embed", "embed")):
        if caps == frozenset({cap}):
            return kind
    return "text"


def problems(block: EngineSettings) -> list[str]:
    """What is wrong with a generic block's `command`, one line each."""
    out: list[str] = []
    command = list(block.command)
    if not command:
        return ["engines.<name>.command must be an argv list"]
    joined = " ".join(command)
    for ph in ("{model}", "{port}"):
        if ph not in joined:
            out.append(f"command must contain {ph}")
    if not out and not (shutil.which(command[0]) or Path(command[0]).is_file()):
        out.append(f"command[0] not found: {command[0]}")
    return out


class Generic(ManagedServer):
    """A config-defined argv-template engine.

    Args:
        engine_name: The ``engines.<name>`` config key (also the served prefix).
        **kwargs: Forwarded to `ManagedServer`; ``health`` defaults to the
            block's configured readiness path.
    """

    def __init__(self, engine_name: str, **kwargs: Any) -> None:
        self.name = engine_name                    # before ProcBook's state file
        self._health_path = "/health"
        kwargs.setdefault("health", lambda url: self._probe(url))
        super().__init__(**kwargs)

    def _block(self, cfg: Config) -> EngineSettings:
        """The engine's own config block (an empty one when absent)."""
        return cfg.engines.get(self.name, EngineSettings())

    def _probe(self, url: str) -> str:
        """Readiness on the block's health path (set per call site)."""
        return path_health(self._health_path)(url)

    def _exe(self, cfg: Config) -> str | None:
        """``command[0]`` resolved through PATH or as a file, or None."""
        cmd = list(self._block(cfg).command)
        if not cmd:
            return None
        return shutil.which(cmd[0]) or \
            (str(Path(cmd[0]).expanduser()) if Path(cmd[0]).expanduser().is_file()
             else None)

    def bin_dir(self, cfg: Config) -> Path | None:
        """The folder of `command[0]` (the install check `upstream` makes)."""
        exe = self._exe(cfg)
        return Path(exe).parent if exe is not None else None

    def detect(self, cfg: Config) -> EngineInfo | None:
        """The resolved `command[0]`; None when the binary is missing or the
        template is invalid (`problems` says why on the status row)."""
        block = self._block(cfg)
        self._health_path = block.health or "/health"
        exe = self._exe(cfg)
        bad = problems(block)
        if exe is None:
            return None
        return EngineInfo(self.name, "", exe, self.tier,
                          frozenset(block.caps), tuple(bad))

    def scan(self, cfg: Config) -> list[EngineModel]:
        """Every file in the block's `models_dir`, kind from its caps."""
        block = self._block(cfg)
        caps = frozenset(block.caps)
        if not block.models_dir:
            return []
        kind = _kind_of(caps)
        root = Path(block.models_dir).expanduser()
        out: list[EngineModel] = []
        if not root.is_dir():
            return out
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            out.append(EngineModel(self.name, str(p), kind, size, (p,), caps))
        return out

    def argv(self, cfg: Config, model: EngineModel, preset: Preset,
             alias: str, port: int) -> list[str]:
        """The `command` template with placeholders substituted."""
        out: list[str] = []
        for part in self._block(cfg).command:
            out.append(part.replace("{model}", model.ref)
                       .replace("{port}", str(port))
                       .replace("{host}", "127.0.0.1"))
        return out

    def launch_env(self, cfg: Config) -> dict[str, str] | None:
        """The block's `env` over the inherited environment."""
        env = self._block(cfg).env
        return {**os.environ, **env} if env else None

    def missing_hint(self) -> str:
        """Generic engines are configured, not installed: fix the `command`."""
        return f"set engines.{self.name}.command"

    def _alias_of(self, cfg: Config, ref: str) -> str:
        """The configured alias (keyed ``<name>:<ref>``) or the file stem."""
        ent = cfg.models.get(f"{self.name}:{ref}") or cfg.models.get(ref)
        return ent.alias if ent is not None and ent.alias else Path(ref).stem
