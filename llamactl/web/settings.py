"""Basic local setup over the shared config without credential or bind editing."""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
import hmac
import json
from pathlib import Path
from secrets import token_bytes
from threading import Lock
from typing import ContextManager, TypedDict

from .. import cfgedit, intents, onboarding
from ..config import Config
from .models import IntentChoice


class SettingsView(TypedDict):
    onboarded: bool
    bin_dir: str
    model_dirs: list[str]
    default_intent: str
    gateway_port: int
    gateway_metrics: bool
    intents: list[IntentChoice]
    revision: str


class SettingsError(Exception):
    """A rejected settings form with safe public error text."""


class Settings:
    """Validate a complete form before writing any of its values."""

    def __init__(self, load: Callable[[], Config] = Config.load,
                 write_lock: ContextManager[bool] | None = None) -> None:
        self._load = load
        self._lock = write_lock if write_lock is not None else Lock()
        self._key = token_bytes(32)

    def _view(self, cfg: Config) -> SettingsView:
        """Show editable fields only; never include gateway keys or engine credentials."""
        revision = hmac.digest(self._key, json.dumps(cfg.to_dict(), sort_keys=True).encode(), "sha256")
        return {"onboarded": cfg.onboarded, "bin_dir": cfg.bin_dir, "model_dirs": list(cfg.model_dirs),
                "default_intent": cfg.default_intent, "gateway_port": cfg.gateway.port,
                "gateway_metrics": cfg.gateway.metrics, "revision": revision.hex(),
                "intents": [{"key": item.key, "label": item.label} for item in intents.INTENTS]}

    def snapshot(self) -> SettingsView:
        """Read saved settings; this does not probe or start any engine."""
        return self._view(self._load())

    def update(self, body: dict[str, object]) -> SettingsView:
        """Save the validated draft atomically without starting or reconfiguring services."""
        revision, fields = body.get("revision"), body.get("fields")
        keys = {"bin_dir", "model_dirs", "default_intent", "gateway_port", "gateway_metrics"}
        if (body.keys() != {"revision", "fields"} or not isinstance(revision, str)
                or len(revision) != 64 or not revision.isascii()
                or not isinstance(fields, dict) or fields.keys() != keys):
            raise SettingsError("Invalid settings form.")
        binary, folders = fields["bin_dir"], fields["model_dirs"]
        purpose, port, enabled = fields["default_intent"], fields["gateway_port"], fields["gateway_metrics"]
        if (not isinstance(binary, str) or not isinstance(folders, list) or len(folders) > 32
                or not all(isinstance(folder, str) for folder in folders)
                or not isinstance(purpose, str) or not isinstance(port, str) or not isinstance(enabled, bool)):
            raise SettingsError("Invalid settings values.")
        with self._lock:
            current = self._load()
            if not hmac.compare_digest(revision, self._view(current)["revision"]):
                raise SettingsError("Settings changed. Reload the page before saving.")
            cfg = deepcopy(current)
            if binary != cfg.bin_dir or not cfg.onboarded:
                folder = _local_path(binary)
                if onboarding.check_bin_dir(str(folder)):
                    raise SettingsError("Choose the folder that contains llama-server.")
                cfg.bin_dir = str(folder)
            if folders != cfg.model_dirs or not cfg.onboarded:
                paths = [_local_path(folder) for folder in folders]
                if not all(path.is_dir() for path in paths):
                    raise SettingsError("Use existing model folders, one per line.")
                cfg.model_dirs = list(dict.fromkeys(map(str, paths)))
            try:
                cfgedit.apply(cfg, [("default_intent", purpose), ("gateway.port", port),
                                    ("gateway.metrics", "true" if enabled else "false")])
            except cfgedit.ConfigError as error:
                raise SettingsError(str(error)) from None
            cfg.onboarded = True
            if cfg.to_dict() != current.to_dict():
                cfg.save()
            return self._view(cfg)


def _local_path(value: str) -> Path:
    """Accept explicit absolute paths (or ~/ paths), not shell syntax or relative paths."""
    try:
        if not value.strip() or "\x00" in value or "\n" in value or "\r" in value:
            raise ValueError
        path = Path(value.strip()).expanduser()
        if path.is_absolute():
            return path
    except (RuntimeError, ValueError):
        pass
    raise SettingsError("Use an absolute folder path or a path beginning with ~/.")
