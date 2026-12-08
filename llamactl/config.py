"""Config v3: settings profiles, per-model presets, gateway settings and v2 migration."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Mapping

from . import schema
from .hardware import Host, is_android
from .measure import Measurement
from .goals import TuningGoals

STATE_ENV = "LLAMACTL_HOME"


def state_dir(env: Mapping[str, str] | None = None, home: Path | None = None) -> Path:
    """The one place that decides where llamactl keeps its state.

    ``LLAMACTL_HOME`` wins, then ``$XDG_CONFIG_HOME/llamactl``, then ``~/.config/llamactl``.
    Empty variables count as unset; a leading ``~`` is expanded.

    Args:
        env: Environment to read (default: ``os.environ``).
        home: Home directory for the last fallback (default: the user's).

    Returns:
        The directory (it may not exist yet).
    """
    env = os.environ if env is None else env
    if explicit := env.get(STATE_ENV, "").strip():
        return Path(explicit).expanduser()
    if xdg := env.get("XDG_CONFIG_HOME", "").strip():
        return Path(xdg).expanduser() / "llamactl"
    return (home or Path.home()) / ".config" / "llamactl"


def data_dir(env: Mapping[str, str] | None = None, home: Path | None = None) -> Path:
    """Where llamactl keeps data it installs: engines it builds or downloads (22.12).

    ``LLAMACTL_HOME`` wins (as ``$LLAMACTL_HOME/data``, so tests and scratch runs stay
    self-contained), then ``$XDG_DATA_HOME/llamactl``, then ``~/.local/share/llamactl``.
    Empty variables count as unset; a leading ``~`` is expanded.

    Args:
        env: Environment to read (default: ``os.environ``).
        home: Home directory for the last fallback (default: the user's).

    Returns:
        The directory (it may not exist yet).
    """
    env = os.environ if env is None else env
    if explicit := env.get(STATE_ENV, "").strip():
        return Path(explicit).expanduser() / "data"
    if xdg := env.get("XDG_DATA_HOME", "").strip():
        return Path(xdg).expanduser() / "llamactl"
    return (home or Path.home()) / ".local" / "share" / "llamactl"


def _default_bin_dir() -> Path:
    """Return the llama.cpp build folder or the packaged Android binary's folder."""
    if is_android() and (server := shutil.which("llama-server")):
        return Path(server).absolute().parent
    return Path.home() / "llama.cpp" / "build" / "bin"


CONFIG_DIR = state_dir()
DATA_DIR = data_dir()
CONFIG_FILE = CONFIG_DIR / "config.json"
LOG_DIR = CONFIG_DIR / "logs"
DEFAULT_BIN_DIR = _default_bin_dir()
DEFAULT_MODEL_DIRS = [str(Path.home() / "models")]
CONFIG_VERSION = 3
BACKUP_NAME = "config.v2.bak.json"
CUSTOM = "custom"        # preset name/intent used for hand-edited settings
ESTIMATED = "estimated"  # Preset.source of a preset that came from the planner, unmeasured
PRESET_SEP = "@"         # joins alias and preset name: "qwen3-8b@agent" (":" is rewritten by llama.cpp)
SHARD_SUFFIX_RE = re.compile(r"-\d{5}-of-\d{5}$")


def write_private_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically save runtime credentials or secrets with owner-only permissions.

    Args:
        path: JSON destination.
        data: JSON-serializable content.

    Raises:
        OSError: If the file cannot be saved.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(descriptor, "w") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(json.dumps(data, indent=2))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _coerce(key: str, value: Any) -> Any:
    """Coerce a config value to the type its schema setting expects.

    Args:
        key: Setting key.
        value: Raw value from JSON.

    Returns:
        The coerced value; legacy int gpu_layers (99 = all) is mapped to str.
    """
    s = schema.by_key[key]
    if key == "gpu_layers" and isinstance(value, int):
        return "all" if value == 99 else str(value)
    return schema.coerce_value(s.kind, value, s.default)


@dataclass
class Profile:
    """Launch settings for one model. Field for every key in schema.SETTINGS.

    Unset values (0, -1, "", "auto"/"f16" defaults) mean "let llama.cpp decide".
    """

    cpu_only: bool = False
    ctx_size: int = 0
    gpu_layers: str = "all"
    override_tensor: str = ""
    n_cpu_moe: int = 0
    fit: str = "on"
    fit_target: int = 0
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    flash_attn: str = "auto"
    batch_size: int = 0
    ubatch_size: int = 0
    load_mode: str = "auto"
    tensor_split: str = ""
    device: str = ""
    threads: int = 0
    threads_batch: int = 0
    run_time_repack: bool = False
    attn_max_batch: int = 0
    offload_active_experts: bool = True
    fused_moe: bool = True
    cuda_params: str = ""
    temp: float = -1.0
    top_k: int = -1
    top_p: float = -1.0
    min_p: float = -1.0
    repeat_penalty: float = -1.0
    seed: int = -1
    host: str = "127.0.0.1"
    port: int = 0
    api_key: str = ""
    parallel: int = 0
    cache_reuse: int = 0
    cont_batching: bool = True
    metrics: bool = False
    embedding: bool = False
    pooling: str = ""
    sleep_idle: int = 0
    alias: str = ""
    draft_model: str = ""
    lora_scaled: str = ""
    mmproj: str = ""
    extra_args: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "Profile":
        """Build a profile, ignoring unknown keys and coercing types.

        Args:
            data: Raw dict from the config file.

        Returns:
            A Profile; legacy int gpu_layers (99) becomes "all".
        """
        return cls(**{k: _coerce(k, v) for k, v in data.items() if k in schema.by_key})

    def to_dict(self) -> dict:
        """Serialise to a JSON-able dict."""
        return asdict(self)

    def is_set(self, key: str) -> bool:
        """True when the field would emit a flag (value != the schema unset value).

        Args:
            key: Setting key.
        """
        return getattr(self, key) != schema.by_key[key].unset

    def non_default(self) -> dict:
        """Fields differing from the schema default, for display summaries."""
        return {k: getattr(self, k) for k in schema.by_key
                if getattr(self, k) != schema.by_key[k].default}

    def merged(self, **overrides: Any) -> "Profile":
        """Copy with the given fields replaced."""
        return replace(self, **overrides)


def _parse_bool(value: Any, default: bool) -> bool:
    """Parse a JSON bool that may have been written as text.

    Args:
        value: Raw JSON value.
        default: Returned when `value` is not recognisable.

    Returns:
        The boolean.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("1", "true", "on", "yes", "0", "false", "off", "no"):
        return value.lower() in ("1", "true", "on", "yes")
    return default


def derive_alias(model: str | Path, taken: set[str]) -> str:
    """Derive a unique, URL-safe alias from a model file name.

    The alias is the lower-cased file stem (a split-model "-00001-of-00003" suffix removed)
    with every character outside ``[a-z0-9._-]`` replaced by "-". When it is already in
    `taken`, a numeric suffix is appended: "name-2", "name-3", ...

    Args:
        model: Path of the GGUF file.
        taken: Aliases already in use.

    Returns:
        An alias not in `taken`.
    """
    stem = SHARD_SUFFIX_RE.sub("", Path(model).stem.lower())
    base = re.sub(r"[^a-z0-9._-]", "-", stem) or "model"
    alias, n = base, 1
    while alias in taken:
        n += 1
        alias = f"{base}-{n}"
    return alias


@dataclass
class Preset:
    """One named set of launch settings for a model.

    Attributes:
        intent: An intent key, or "custom".
        profile: The concrete settings.
        source: "estimated", "tuned" or "edited".
        measured: Measurement of the tuned run, or None.
        goals: Preset-specific throughput floors, context ceiling and benchmark suite.
        settings: Engine-scoped settings for non-llama.cpp presets (validated by
            `engines.validate_settings`); written only when non-empty.
    """

    intent: str = CUSTOM
    profile: Profile = field(default_factory=Profile)
    source: str = "edited"
    measured: Measurement | None = None
    goals: TuningGoals = field(default_factory=TuningGoals)
    settings: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict, name: str = CUSTOM) -> "Preset":
        """Build a preset from its JSON form, ignoring unknown keys.

        Args:
            data: Raw dict from the config file.
            name: Preset name, used as the intent when the dict has none.

        Returns:
            The preset.
        """
        raw = data.get("measured")
        measured = Measurement.from_dict(raw) if isinstance(raw, dict) else None
        return cls(intent=str(data.get("intent") or name),
                   profile=Profile.from_dict(data.get("profile") or {}),
                   source=str(data.get("source") or "edited"), measured=measured,
                   goals=(TuningGoals.from_dict(data["goals"]) if "goals" in data else
                          TuningGoals.for_intent(str(data.get("intent") or name))),
                   settings=(dict(data["settings"])
                             if isinstance(data.get("settings"), dict) else {}))

    def to_dict(self) -> dict:
        """Serialise to a JSON-able dict."""
        return {"intent": self.intent, "profile": self.profile.to_dict(), "source": self.source,
                "measured": self.measured.to_dict() if self.measured else None,
                "goals": self.goals.to_dict()} | \
            ({"settings": dict(self.settings)} if self.settings else {})


@dataclass
class ModelEntry:
    """Everything the config knows about one model file.

    Attributes:
        alias: Name clients use for the model; unique across models, editable.
        active: Name of the preset served by default ("" when there is none).
        presets: Presets by name.
        engine: Chosen engine for models several engines can serve ("" = the hub's default);
            written only when non-empty.
    """

    alias: str = ""
    active: str = ""
    presets: dict[str, Preset] = field(default_factory=dict)
    engine: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "ModelEntry":
        """Build an entry from its JSON form, ignoring unknown keys.

        Args:
            data: Raw dict from the config file.

        Returns:
            The entry.
        """
        raw = data.get("presets")
        presets = {str(k): Preset.from_dict(v, str(k)) for k, v in raw.items()
                   if isinstance(v, dict)} if isinstance(raw, dict) else {}
        return cls(alias=str(data.get("alias") or ""), active=str(data.get("active") or ""),
                   presets=presets, engine=str(data.get("engine") or ""))

    def to_dict(self) -> dict:
        """Serialise to a JSON-able dict."""
        return {"alias": self.alias, "active": self.active,
                "presets": {k: v.to_dict() for k, v in self.presets.items()}} | \
            ({"engine": self.engine} if self.engine else {})


EVICT_MODES = ("owned", "any", "never")


@dataclass
class GatewaySettings:
    """Settings of the router-mode gateway server.

    Attributes:
        host: Listen address.
        port: Listen port.
        api_key: Bearer key clients must send; "" for none.
        models_max: Models kept loaded at once.
        sleep_idle: Idle seconds before an unused model unloads; 0 = never.
        autostart: Start the gateway when the TUI opens.
        metrics: Record forwarded requests to ``requests.jsonl``.
        metrics_users: Attribute requests to a user (upstream headers, the OpenAI
            ``user`` field or the peer); off counts requests unattributed.
        metrics_exclude: Comma-separated endpoint names (``health``, ``models``,
            ``chat``, ``completion``, ``embeddings``, ``rerank``, ``other``) or
            ``/path-prefixes`` never recorded.
        evict: Which loaded models a load may push out when memory is short:
            ``owned`` (only ones llamactl loaded), ``any`` or ``never``.
    """

    host: str = "127.0.0.1"
    port: int = 8080
    api_key: str = ""
    models_max: int = 1
    sleep_idle: int = 600
    autostart: bool = False
    metrics: bool = True
    metrics_users: bool = True
    metrics_exclude: str = "health"
    evict: str = "owned"

    @classmethod
    def from_dict(cls, data: dict) -> "GatewaySettings":
        """Build settings from JSON, ignoring unknown keys and falling back on bad values.

        Args:
            data: Raw dict from the config file.

        Returns:
            The settings.
        """
        base = cls()
        out: dict[str, Any] = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            want, v = type(getattr(base, f.name)), data[f.name]
            try:
                out[f.name] = (_parse_bool(v, getattr(base, f.name)) if want is bool
                               else want(v))
            except (TypeError, ValueError):
                pass
        if out.get("evict") not in EVICT_MODES:
            out.pop("evict", None)
        return cls(**out)

    def to_dict(self) -> dict:
        """Serialise to a JSON-able dict."""
        return asdict(self)


@dataclass
class EngineSettings:
    """One engine's block under ``engines`` in the config (SPEC 22.3).

    Attributes:
        enabled: The engine is probed and routed (a disabled block is never probed).
        url: Base URL of an attached engine's daemon.
        bin: Binary path of a managed engine.
        bin_dir: Folder holding a managed engine's binaries.
        models_dir: Folder the engine stores or loads models in.
        command: Generic-engine argv template (``{model}``/``{port}``/``{host}``
            placeholders); non-empty marks the block as a generic engine (22.8).
        health: Generic-engine readiness path (``/v1/models``), probed on the port.
        caps: Endpoint capabilities the generic engine serves.
        env: Extra environment variables for the generic launch.
    """

    enabled: bool = True
    url: str = ""
    bin: str = ""
    bin_dir: str = ""
    models_dir: str = ""
    command: tuple[str, ...] = ()
    health: str = ""
    caps: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> "EngineSettings":
        """Build settings from JSON, ignoring unknown keys and falling back on bad values.

        Args:
            data: Raw dict from the config file.

        Returns:
            The settings; anything not a dict yields the defaults.
        """
        if not isinstance(data, dict):
            return cls()
        base = cls()
        out: dict[str, Any] = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            v = data[f.name]
            if f.name in ("command", "caps"):
                if isinstance(v, (list, tuple)):
                    out[f.name] = tuple(str(x) for x in v)
                continue
            if f.name == "env":
                if isinstance(v, dict):
                    out[f.name] = {str(k): str(x) for k, x in v.items()}
                continue
            want = type(getattr(base, f.name))
            try:
                out[f.name] = (_parse_bool(v, getattr(base, f.name)) if want is bool
                               else want(v))
            except (TypeError, ValueError):
                pass
        return cls(**out)

    def to_dict(self) -> dict:
        """Serialise to a JSON-able dict."""
        return asdict(self)


@dataclass
class GuideSettings:
    """The tuning guide: a gateway-served model asked to propose tune settings.

    Attributes:
        model: Served name clients call (``alias`` or ``alias@preset``); the guide is
            off while empty.
    """

    model: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "GuideSettings":
        """Build settings from JSON, ignoring unknown keys and falling back on bad values.

        Args:
            data: Raw dict from the config file.

        Returns:
            The settings.
        """
        return cls(model=str(data.get("model", "")) if isinstance(data, dict) else "")

    def to_dict(self) -> dict:
        """Serialise to a JSON-able dict."""
        return asdict(self)


@dataclass
class AgentSettings:
    """llamactl-agent: the assistant tab that works on llamactl itself.

    Attributes:
        model: Served name clients call (``alias`` or ``alias@preset``); the agent is off
            while empty.
        searxng_url: Base URL of a SearXNG instance for web search; empty uses DuckDuckGo.
        github_token: Optional GitHub token that lifts the API's rate limit.
        large_download_gb: Downloads above this size need a second confirmation.
        opened: How many times the agent tab was opened (the disclaimer counts it).
    """

    model: str = ""
    searxng_url: str = ""
    github_token: str = ""
    large_download_gb: float = 20.0
    opened: int = 0

    @classmethod
    def from_dict(cls, data: Any) -> "AgentSettings":
        """Build settings from JSON, ignoring unknown keys and falling back on bad values.

        Args:
            data: Raw ``agent`` object from the config file.

        Returns:
            The settings.
        """
        if not isinstance(data, dict):
            return cls()
        try:
            gb = float(data.get("large_download_gb", 20.0))
            opened = int(data.get("opened", 0))
        except (TypeError, ValueError):
            gb, opened = 20.0, 0
        return cls(model=str(data.get("model", "")),
                   searxng_url=str(data.get("searxng_url", "")),
                   github_token=str(data.get("github_token", "")),
                   large_download_gb=gb if gb > 0 else 20.0, opened=max(0, opened))

    def to_dict(self) -> dict:
        """Serialise to a JSON-able dict."""
        return asdict(self)


@dataclass
class StackSelection:
    """The agent stack: a generative LLM and a System One model served together.

    Attributes:
        llm: Generative model path.
        llm_intent: Its preset name (the intent it was tuned for).
        decision: System One model path; "" for an LLM-only stack.
        decision_intent: Its preset name (``decision`` or ``decision-context``).
    """

    llm: str = ""
    llm_intent: str = "agent"
    decision: str = ""
    decision_intent: str = "decision"

    @classmethod
    def from_dict(cls, data: Any) -> "StackSelection | None":
        """Build a selection from JSON, or None for a missing/malformed entry.

        Args:
            data: Raw ``stack`` object from the config file.

        Returns:
            The selection; None unless it names an LLM.
        """
        if not isinstance(data, dict) or not isinstance(data.get("llm"), str) \
                or not data["llm"]:
            return None
        return cls(data["llm"], str(data.get("llm_intent", "agent")),
                   str(data.get("decision", "") or ""),
                   str(data.get("decision_intent", "decision")))

    def members(self, cfg: "Config") -> tuple[tuple[str, str], ...]:
        """(model path, preset name) pairs of the stack."""
        out = [(self.llm, self.llm_intent)]
        if self.decision:
            out.append((self.decision, self.decision_intent))
        return tuple(out)

    def served_names(self, cfg: "Config") -> tuple[str, ...]:
        """Router names clients call (``alias@preset``), for each stack member."""
        names = []
        for path, preset in self.members(cfg):
            ent = cfg.models.get(path)
            names.append(f"{ent.alias}{PRESET_SEP}{preset}" if ent else preset)
        return tuple(names)

    def to_dict(self) -> dict:
        """Serialise to a JSON-able dict."""
        return asdict(self)


@dataclass
class Config:
    """Global settings, the default profile and per-model entries keyed by model path."""

    bin_dir: str = field(default_factory=lambda: str(_default_bin_dir()))
    model_dirs: list[str] = field(default_factory=lambda: list(DEFAULT_MODEL_DIRS))
    default_profile: Profile = field(default_factory=Profile)
    models: dict[str, ModelEntry] = field(default_factory=dict)
    gateway: GatewaySettings = field(default_factory=GatewaySettings)
    default_intent: str = "chat"
    gauge_interval: float = 3.0
    headroom_pct: int = 10
    onboarded: bool = False
    wsl_windows_ram: int | None = None       # bytes; None = not asked, 0 = skipped
    stack: StackSelection | None = None      # the agent stack, when one was set up
    stacks: dict[str, StackSelection] = field(default_factory=dict)  # saved stack presets
    active_stack: str = ""                   # preset the gateway is restricted to ("" = all models)
    guide: GuideSettings = field(default_factory=GuideSettings)
    agent: AgentSettings = field(default_factory=AgentSettings)
    theme: str = "signal"                        # colour theme (theme.THEMES)
    tui_engine: str = ""                         # engine the TUI is scoped to ("" = ask)
    engines: dict[str, EngineSettings] = field(default_factory=dict)   # named engine blocks
    generic_engines: list[dict] = field(default_factory=list)          # verbatim, phase 44
    android_optimizations: bool = False
    # Per-host overrides of the intent table: {intent key: {level field: value}}.
    intent_levels: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict) -> "Config":
        """Build a config from parsed JSON of any version, migrating v2 on the way.

        A v2 (or unversioned) file carries ``profiles[path]``; each becomes the model's
        "custom" preset (source "edited") and the active one. Such a file counts as onboarded
        (in memory only) when it has model presets or a non-default ``bin_dir`` /
        ``model_dirs``. Unknown keys are ignored. The file's ``intent_levels`` become the
        live intent table (see `apply_levels`).

        Args:
            raw: Parsed config.json.

        Returns:
            The config, in v3 shape.
        """
        version = raw.get("version", 0)
        saved_stacks = raw.get("stacks") if isinstance(raw.get("stacks"), dict) else {}
        raw_engines = raw.get("engines") if isinstance(raw.get("engines"), dict) else {}
        generic = raw_engines.get("generic")
        default_bin_dir = str(_default_bin_dir())
        cfg = cls(
            bin_dir=raw.get("bin_dir", default_bin_dir),
            model_dirs=list(raw.get("model_dirs", DEFAULT_MODEL_DIRS)),
            default_profile=Profile.from_dict(raw.get("default_profile", {})),
            gateway=GatewaySettings.from_dict(raw.get("gateway") or {}),
            default_intent=str(raw.get("default_intent", "chat")),
            gauge_interval=float(raw.get("gauge_interval", 3.0)),
            headroom_pct=int(raw.get("headroom_pct", 10)),
            onboarded=_parse_bool(raw.get("onboarded"), False),
            wsl_windows_ram=(int(raw["wsl_windows_ram"])
                             if isinstance(raw.get("wsl_windows_ram"), int) else None),
            stack=StackSelection.from_dict(raw.get("stack")),
            stacks={n: s for n, d in saved_stacks.items()
                    if isinstance(n, str) and isinstance(d, dict)
                    and (s := StackSelection.from_dict(d)) is not None},
            active_stack=str(raw.get("active_stack", "")),
            guide=GuideSettings.from_dict(raw.get("guide") or {}),
            agent=AgentSettings.from_dict(raw.get("agent")),
            theme=str(raw.get("theme", "signal")),
            tui_engine=str(raw.get("tui_engine", "")),
            engines={n: EngineSettings.from_dict(v) for n, v in raw_engines.items()
                     if n != "generic" and isinstance(n, str) and isinstance(v, dict)},
            generic_engines=[e for e in generic
                             if isinstance(e, dict)] if isinstance(generic, list) else [],
            android_optimizations=raw.get("android_optimizations") is True,
            intent_levels={k: dict(v) for k, v in (raw.get("intent_levels") or {}).items()
                           if isinstance(k, str) and isinstance(v, dict) and v}
            if isinstance(raw.get("intent_levels"), dict) else {},
        )
        cfg.apply_levels()
        if cfg.stack is not None and cfg.stack not in cfg.stacks.values():
            # A pre-presets stack becomes the "default" preset so it can be run.
            cfg.stacks.setdefault("default", cfg.stack)
        if cfg.active_stack not in cfg.stacks:
            cfg.active_stack = ""
        if isinstance(version, int) and version >= 3:
            for path, data in (raw.get("models") or {}).items():
                if isinstance(data, dict):
                    cfg.models[path] = ModelEntry.from_dict(data)
        else:
            for path, data in (raw.get("profiles") or {}).items():
                cfg.models[path] = ModelEntry(
                    active=CUSTOM,
                    presets={CUSTOM: Preset(CUSTOM, Profile.from_dict(data), "edited")})
        for path, ent in cfg.models.items():
            if not ent.alias:
                ent.alias = derive_alias(path, {e.alias for e in cfg.models.values()})
        if not (isinstance(version, int) and version >= 3) and not cfg.onboarded:
            # A v2 user already set llamactl up: do not walk them through first-run setup.
            # Only in memory; the file is rewritten (as v3) when something else saves it.
            cfg.onboarded = bool(cfg.models) or cfg.bin_dir != default_bin_dir or \
                cfg.model_dirs != list(DEFAULT_MODEL_DIRS)
        return cfg

    @classmethod
    def load(cls) -> "Config":
        """Load config from disk, falling back to defaults."""
        if not CONFIG_FILE.exists():
            cfg = cls()
            cfg.apply_levels()
            return cfg
        return cls.from_dict(json.loads(CONFIG_FILE.read_text()))

    def to_dict(self) -> dict:
        """Serialise to the v3 JSON shape."""
        return {
            "version": CONFIG_VERSION,
            "bin_dir": self.bin_dir,
            "model_dirs": self.model_dirs,
            "headroom_pct": self.headroom_pct,
            "gauge_interval": self.gauge_interval,
            "default_profile": self.default_profile.to_dict(),
            "default_intent": self.default_intent,
            "models": {k: v.to_dict() for k, v in self.models.items()},
            "gateway": self.gateway.to_dict(),
            "onboarded": self.onboarded,
            "wsl_windows_ram": self.wsl_windows_ram,
            "guide": self.guide.to_dict(),
            "agent": self.agent.to_dict(),
        } | ({"stack": self.stack.to_dict()} if self.stack else {}) \
          | ({"stacks": {n: s.to_dict() for n, s in self.stacks.items()}} if self.stacks else {}) \
          | ({"active_stack": self.active_stack} if self.active_stack else {}) \
          | ({"theme": self.theme} if self.theme != "signal" else {}) \
          | ({"tui_engine": self.tui_engine} if self.tui_engine else {}) \
          | ({"engines": self._engines_dict()} if self.engines or self.generic_engines else {}) \
          | ({"android_optimizations": True} if self.android_optimizations else {}) \
          | ({"intent_levels": {k: dict(v) for k, v in self.intent_levels.items() if v}}
             if any(self.intent_levels.values()) else {})

    def apply_levels(self) -> list[str]:
        """Make this config's ``intent_levels`` the live intent table used for planning.

        Returns:
            One message per intent whose saved overrides are invalid and were ignored.
        """
        from . import intents      # intents -> gguf -> config: import late to avoid a cycle
        return intents.apply_levels(self.intent_levels)

    def planning_host(self, host: Host) -> Host:
        """Apply the user's Android preference to a hardware snapshot.

        Args:
            host: Detected resources, before applying planning preferences.

        Returns:
            A snapshot with Android planning enabled only on Android after opt-in.
        """
        enabled = host.android and self.android_optimizations
        return replace(host, android_optimized=enabled) if enabled != host.android_optimized else host

    def _engines_dict(self) -> dict:
        """The ``engines`` block: named blocks plus verbatim generic entries."""
        out = {n: e.to_dict() for n, e in self.engines.items()}
        if self.generic_engines:
            out["generic"] = self.generic_engines
        return out

    def stack_models(self) -> "list[Path] | None":
        """The model files the gateway may serve while a stack preset is active.

        Returns:
            The active preset's member paths, or None when no stack restricts serving.
        """
        sel = self.stacks.get(self.active_stack)
        return [Path(p) for p, _ in sel.members(self)] if sel is not None else None

    @staticmethod
    def _backup_v2() -> None:
        """Copy a pre-v3 config file to config.v2.bak.json, once.

        Does nothing when the file is missing, already v3 or newer, or a backup exists.
        """
        backup = CONFIG_FILE.with_name(BACKUP_NAME)
        if not CONFIG_FILE.exists() or backup.exists():
            return
        try:
            version = json.loads(CONFIG_FILE.read_text()).get("version", 0)
        except (ValueError, AttributeError):
            version = 0
        if not isinstance(version, int) or version < CONFIG_VERSION:
            shutil.copy2(CONFIG_FILE, backup)

    def save(self) -> None:
        """Atomically save configuration so serving readers never see partial JSON.

        Raises:
            OSError: If the directory, backup or atomic replacement cannot be written.
        """
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        self._backup_v2()
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=CONFIG_DIR, prefix=".config-",
                                             suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(self.to_dict(), stream, indent=2)
            temporary.replace(CONFIG_FILE)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def entry(self, model: str) -> ModelEntry:
        """The model's entry, created (with a unique derived alias) when missing.

        Args:
            model: Model path.

        Returns:
            The entry; a new one is stored in `models` but not saved to disk.
        """
        ent = self.models.get(model)
        if ent is None:
            ent = self.models[model] = ModelEntry(
                alias=derive_alias(model, {e.alias for e in self.models.values()}))
        return ent

    def preset(self, model: str, name: str | None = None) -> Preset | None:
        """A preset of the model.

        Args:
            model: Model path.
            name: Preset name; None selects the active preset.

        Returns:
            The preset, or None when the model or preset does not exist.
        """
        ent = self.models.get(model)
        if ent is None:
            return None
        return ent.presets.get(ent.active if name is None else name)

    def set_preset(self, model: str, preset: Preset, activate: bool = True) -> None:
        """Store a preset under its intent name, replacing any with that name.

        Args:
            model: Model path.
            preset: The preset; its `intent` is the name it is stored under.
            activate: Make it the model's active preset.
        """
        ent = self.entry(model)
        ent.presets[preset.intent] = preset
        if activate or not ent.active:
            ent.active = preset.intent

    def delete_preset(self, model: str, name: str) -> bool:
        """Remove a preset; when it was active, the first remaining one becomes active.

        Args:
            model: Model path.
            name: Preset name.

        Returns:
            True when a preset was removed.
        """
        ent = self.models.get(model)
        if ent is None or ent.presets.pop(name, None) is None:
            return False
        if ent.active == name:
            ent.active = next(iter(ent.presets), "")
        return True

    def profile_for(self, model: str) -> Profile:
        """The active preset's profile, or the default profile when there is none."""
        p = self.preset(model)
        return p.profile if p else self.default_profile

    def has_profile(self, model: str) -> bool:
        """True when the model has any preset (a model without one is "new")."""
        ent = self.models.get(model)
        return bool(ent and ent.presets)
