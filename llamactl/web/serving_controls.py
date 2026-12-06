"""Explicit browser operations over the shared gateway and session services."""
from _thread import LockType
from collections.abc import Callable, Mapping
import hmac
from ipaddress import ip_address
from pathlib import Path
from secrets import token_bytes
from threading import Lock
from typing import TypedDict

from .. import actions, library, network
from ..config import Config
from ..gateway import FAILED, LOADED, LOADING, SLEEPING, UNLOADED, Gateway, GatewayError
from ..serving import gather
from ..sessions import Session, SessionStore
from .dashboard import ServiceRow, _origin, serving_data
from .stacks import StackWorkspace


class GatewayRow(ServiceRow):
    pending: bool


class SessionRow(ServiceRow):
    target: str | None
    endpoint: str | None


class StandaloneChoice(TypedDict):
    model: str
    preset: str


class ServingView(TypedDict):
    gateway: str
    running: bool
    urls: list[str]
    models: list[GatewayRow] | None
    sessions: list[SessionRow]
    standalone: list[StandaloneChoice]


class ServingError(Exception):
    """An action was refused or failed, with text safe to show in the browser."""


def _loopback(host: str) -> bool:
    """Treat unknown bind names as non-loopback rather than assuming they are safe."""
    address = network.normalise(host)
    try:
        return ip_address(address).is_loopback
    except ValueError:
        return address == "localhost"


class ServingControls:
    """Read gateway state and serialize lifecycle actions from browser requests."""

    def __init__(self, load: Callable[[], Config] = Config.load, *,
                 stacks: StackWorkspace | None = None, write_lock: LockType | None = None) -> None:
        """Share the browser config-write lock for stack changes, separate from serving actions."""
        self._load = load
        self._stacks = stacks
        self._write_lock = write_lock if write_lock is not None else Lock()
        self._actions = Lock()
        self._session_key = token_bytes(32)

    def snapshot(self) -> ServingView:
        """Build fresh status without synchronizing presets or pruning saved state."""
        cfg = self._load()
        gateway = Gateway(cfg, read_only=True)
        snap = gather(gateway, SessionStore(persist=False))
        public = serving_data(snap)
        models: list[GatewayRow] | None = None if public["models"] is None else [
            {**row, "pending": row["name"] in gateway.pending_names} for row in public["models"]]
        sessions: list[SessionRow] = [
            {"name": session.name, "state": snap.health.get(session.id, "unknown"),
             "target": None if session.external else self._target(session), "endpoint": _origin(session.url)}
            for session in snap.sessions]
        return {"gateway": public["gateway"], "running": snap.status.running,
                "urls": public["urls"], "models": models, "sessions": sessions,
                "standalone": self._choices(cfg)}

    @staticmethod
    def _choices(cfg: Config) -> list[StandaloneChoice]:
        """List saved llama.cpp presets without scanning the filesystem on every poll."""
        paths = {Path(key): entry for key, entry in cfg.models.items()
                 if entry.presets and entry.engine in ("", "llamacpp") and Path(key).suffix.lower() == ".gguf"}
        aliases = library.aliases_for(list(paths), cfg)
        return [{"model": aliases[path], "preset": name} for path, entry in paths.items()
                for name, preset in entry.presets.items()
                if ServingControls._preset_name(name) and not preset.profile.extra_args.strip()]

    @staticmethod
    def _preset_name(name: str) -> bool:
        """Reject names unsafe for core session log filenames."""
        return bool(name) and all(char not in name for char in ("/", "\\", "\x00"))

    def _target(self, session: Session) -> str:
        """Identify a specific process instance without exposing its PID or raw ID."""
        value = f"{session.id}\0{session.pid}\0{session.started}".encode()
        return hmac.digest(self._session_key, value, "sha256").hex()

    def _start_standalone(self, cfg: Config, model: str, name: str) -> str:
        """Launch a configured, discovered preset without permitting custom binds or raw flags."""
        matches = [path for path, alias in library.aliases_for(
            library.discover_models(cfg.model_dirs), cfg).items() if alias == model]
        if len(matches) != 1:
            raise ServingError("Choose a known model from your configured model folders.")
        path = str(matches[0])
        entry = cfg.models.get(path)
        preset = entry.presets.get(name) if entry else None
        if not self._preset_name(name) or entry is None or entry.engine not in ("", "llamacpp") or preset is None:
            raise ServingError("Choose an existing llama.cpp preset.")
        if preset.profile.extra_args.strip():
            raise ServingError("Use the CLI or TUI for standalone presets with extra launch arguments.")
        if not (Path(cfg.bin_dir) / "llama-server").is_file():
            raise ServingError("Configure a local llama.cpp binary before starting standalone serving.")
        SessionStore(persist=False).launch_server(cfg, path, name, host="127.0.0.1")
        return "Standalone start requested. Check session status below."

    def _stop_standalone(self, target: str) -> str:
        """Stop only the exact managed instance the browser last observed."""
        store = SessionStore(persist=False)
        session = next((row for row in store.sessions if not row.external and self._target(row) == target), None)
        if session is None:
            raise ServingError("The managed session is no longer available. Refresh and try again.")
        store.stop(session)
        return "Standalone stop requested."

    def _stack_action(self, body: Mapping[str, object], *, activate: bool) -> str:
        """Apply the reviewed stack selection, then refresh a running gateway without restarting it."""
        stacks = self._stacks
        name, confirm, revision = (body.get(key) for key in ("stack", "confirm", "revision"))
        if (stacks is None or not isinstance(name, str) or not name or confirm != name
                or not isinstance(revision, str) or not revision.isascii()):
            raise ServingError("Confirm the exact saved stack before changing gateway scope.")
        with self._write_lock:
            cfg = self._load()
            if name not in cfg.stacks or not hmac.compare_digest(revision, stacks.saved_revision(cfg, name)):
                raise ServingError("The saved stack or active selection changed. Refresh and review it again.")
            if activate:
                if cfg.active_stack == name:
                    raise ServingError("This stack is already selected in gateway configuration.")
                if not stacks.members_available(cfg, name):
                    raise ServingError("A saved member file or preset is no longer available.")
                actions.run_stack(cfg, name)
                message = f"Stack '{name}' selected in saved gateway configuration."
            else:
                if cfg.active_stack != name:
                    raise ServingError("Only the currently selected stack can be cleared.")
                actions.stop_stack(cfg)
                message = f"Stack restriction for '{name}' cleared in saved gateway configuration."
        try:
            gateway = Gateway(cfg)
            if gateway.state is None:
                return f"{message} It applies on the next gateway start."
            gateway.reload()
        except (OSError, RuntimeError, ValueError):
            return f"{message} Gateway reload failed; retry Apply saved model definitions from Serving."
        return f"{message} Saved definitions refreshed. Models already running may remain available until unloaded."

    def act(self, body: Mapping[str, object]) -> str:
        """Apply one allowlisted action, rechecking target states immediately beforehand."""
        action = body.get("action")
        name, confirmation = body.get("model"), body.get("confirm")
        expected = {"start": {"action"}, "stop": {"action", "confirm"}, "refresh-models": {"action"},
                    "load": {"action", "model"}, "unload": {"action", "model", "confirm"},
                    "start-standalone": {"action", "model", "preset"},
                    "stop-standalone": {"action", "target", "confirm"},
                    "activate-stack": {"action", "stack", "confirm", "revision"},
                    "deactivate-stack": {"action", "stack", "confirm", "revision"}}
        if not isinstance(action, str) or action not in expected or body.keys() != expected[action]:
            raise ServingError("Invalid serving action, target, or confirmation.")
        if action in ("load", "unload") and (not isinstance(name, str) or not name):
            raise ServingError("Choose a gateway model first.")
        if (action == "stop" and confirmation != "gateway") or (action == "unload" and confirmation != name):
            raise ServingError("Confirm the exact target before interrupting service.")
        if not self._actions.acquire(blocking=False):
            raise ServingError("A serving action is already in progress. Refresh and try again.")
        try:
            if action in ("activate-stack", "deactivate-stack"):
                return self._stack_action(body, activate=action == "activate-stack")
            cfg = self._load()
            if action == "start-standalone":
                preset = body.get("preset")
                if not isinstance(name, str) or not name or not isinstance(preset, str) or not preset:
                    raise ServingError("Choose a model and saved preset first.")
                return self._start_standalone(cfg, name, preset)
            if action == "stop-standalone":
                target_id = body.get("target")
                if not isinstance(target_id, str) or not target_id or confirmation != target_id:
                    raise ServingError("Confirm the exact session before stopping it.")
                return self._stop_standalone(target_id)
            if action == "refresh-models":
                gateway = Gateway(cfg)
                if gateway.state is None:
                    raise ServingError("Start the gateway before applying saved model definitions.")
                gateway.reload()
                return "Saved model definitions refreshed. Running models keep their settings."
            if action == "start" and not _loopback(cfg.gateway.host) and not cfg.gateway.api_key.strip():
                raise ServingError("Set an inference API key in the CLI or TUI before starting a non-local gateway.")
            if isinstance(name, str):
                reader = Gateway(cfg, read_only=True)
                if not reader.status().running:
                    raise ServingError("Start the gateway before changing model state.")
                target = next((row for row in reader.models() if row.name == name), None)
                if target is None:
                    raise ServingError("Model is not listed by the gateway. Refresh and try again.")
                allowed = (UNLOADED, FAILED) if action == "load" else (LOADED, LOADING, SLEEPING)
                if target.state not in allowed:
                    raise ServingError("Model state changed. Refresh and try again.")
            gateway = Gateway(cfg)
            if action == "start":
                gateway.start()
                return "Gateway start requested. Check its status below."
            if action == "stop":
                return "Gateway stopped." if gateway.stop() else "Gateway was already stopped."
            if isinstance(name, str):
                (gateway.load if action == "load" else gateway.unload)(name)
                return "Load requested." if action == "load" else "Unload requested."
            raise ServingError("Invalid gateway target.")
        except (GatewayError, OSError, RuntimeError, LookupError, ValueError):
            raise ServingError("Serving action failed. Check the CLI or TUI for details.") from None
        finally:
            self._actions.release()
