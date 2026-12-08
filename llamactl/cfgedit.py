"""The settings ``llamactl config`` can show and change, with their validation.

Pure: each key has a parser that turns text into a typed value (or explains what is expected),
and `apply` validates every pair before it changes anything, so a bad value leaves the config
alone. Saving is the caller's job.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import intents, metrics, network
from .config import EVICT_MODES, Config

TRUE, FALSE = ("1", "true", "on", "yes"), ("0", "false", "off", "no")


class ConfigError(ValueError):
    """A key is unknown or a value is not acceptable (the message says what to type)."""


def _int(low: int, high: int | None = None) -> Callable[[str], int]:
    """A parser for a whole number in a range.

    Args:
        low: Smallest accepted value.
        high: Largest accepted value, None for no limit.

    Returns:
        The parser; it raises `ValueError` with the accepted range.
    """
    want = f"a whole number from {low} to {high}" if high is not None else \
        f"a whole number, {low} or more"

    def parse(text: str) -> int:
        try:
            n = int(text.strip())
        except ValueError:
            raise ValueError(f"expected {want}") from None
        if n < low or (high is not None and n > high):
            raise ValueError(f"expected {want}")
        return n

    return parse


def _bool(text: str) -> bool:
    """Parse true/false, yes/no, on/off or 1/0.

    Raises:
        ValueError: For anything else.
    """
    t = text.strip().lower()
    if t in TRUE:
        return True
    if t in FALSE:
        return False
    raise ValueError("expected true or false")


def _host(text: str) -> str:
    """Parse a listen address; ``local`` and ``lan`` stand for 127.0.0.1 and 0.0.0.0.

    Raises:
        ValueError: When it is empty or holds spaces.
    """
    return network.check_host(text)


def _intent(text: str) -> str:
    """Parse an intent key.

    Raises:
        ValueError: When no intent has that key.
    """
    t = text.strip()
    if t not in intents.by_key:
        raise ValueError(f"expected one of {', '.join(intents.by_key)}")
    return t


def _bin_dir(text: str) -> str:
    """Parse a llama.cpp binary folder: it must hold ``llama-server``.

    Raises:
        ValueError: When it does not.
    """
    folder = Path(text.strip()).expanduser()
    if not (folder / "llama-server").is_file():
        raise ValueError(f"no llama-server in {folder}")
    return str(folder)


def _dirs(text: str) -> list[str]:
    """Parse a comma-separated list of absolute model folders (they need not exist yet).

    Raises:
        ValueError: When the list is empty or a folder is not an absolute path.
    """
    items = [str(Path(s.strip()).expanduser()) for s in text.split(",") if s.strip()]
    if not items or not all(Path(s).is_absolute() for s in items):
        raise ValueError("expected absolute folders, comma-separated")
    return list(dict.fromkeys(items))


def _any(text: str) -> str:
    """Take the text as it is (an empty string clears the setting)."""
    return text


def _evict(text: str) -> str:
    """Parse an eviction mode.

    Raises:
        ValueError: When it is not one of ``owned``, ``any`` or ``never``.
    """
    t = text.strip().lower()
    if t not in EVICT_MODES:
        raise ValueError(f"expected one of {', '.join(EVICT_MODES)}")
    return t


def _exclude(text: str) -> str:
    """Parse a metrics exclusion list: endpoint names or ``/path-prefixes``.

    Raises:
        ValueError: When an entry is neither.
    """
    items = [s.strip() for s in text.split(",") if s.strip()]
    bad = [s for s in items if not s.startswith("/") and s.lower() not in metrics.ENDPOINTS]
    if bad:
        raise ValueError(f"{', '.join(bad)}: expected an endpoint "
                         f"({', '.join(metrics.ENDPOINTS)}) or a /path-prefix")
    return ", ".join(items)


@dataclass(frozen=True)
class Key:
    """One setting of ``llamactl config``.

    Attributes:
        name: The key as typed (``gateway.port``).
        parse: Text to value; raises `ValueError`.
        get: Reads the value from a config.
        put: Writes the value to a config.
        restart: Changing it does not reach a running gateway until it is restarted.
    """

    name: str
    parse: Callable[[str], Any]
    get: Callable[[Config], Any]
    put: Callable[[Config, Any], None]
    restart: bool = False


DEFAULT = "default"     # the value that drops an intent-level override


def _level_parser(name: str) -> Callable[[str], Any]:
    """A parser for one intent level; ``default`` parses to None (drop the override).

    Args:
        name: Level field (one of `intents.LEVEL_FIELDS`).

    Returns:
        The parser; it raises `ValueError` with what is expected.
    """
    if name in intents.CTX_FIELDS:
        inner: Callable[[str], Any] = intents.parse_ctx
    elif name == "slots":
        inner = _int(1, 64)
    else:
        choices = intents.KV_POLICIES if name == "kv_quant" else intents.SPILL_POLICIES

        def inner(text: str) -> str:
            """Parse one of the policy names."""
            t = text.strip().lower()
            if t not in choices:
                raise ValueError(f"expected one of {', '.join(choices)} or {DEFAULT}")
            return t

    def parse(text: str) -> Any:
        """Parse the level, or ``default`` to None."""
        return None if text.strip().lower() == DEFAULT else inner(text)

    return parse


def _level(intent: str, name: str) -> Key:
    """A key backed by one override in ``cfg.intent_levels`` (None = the built-in default).

    Args:
        intent: Intent key.
        name: Level field.

    Returns:
        The key ``intent.<intent>.<name>``.
    """
    def put(cfg: Config, value: Any) -> None:
        """Store the override, or drop it (and an emptied intent entry) for None."""
        levels = cfg.intent_levels.setdefault(intent, {})
        if value is None:
            levels.pop(name, None)
        else:
            levels[name] = value
        if not levels:
            del cfg.intent_levels[intent]

    return Key(f"intent.{intent}.{name}", _level_parser(name),
               lambda c: c.intent_levels.get(intent, {}).get(name), put)


def _gateway(attr: str, parse: Callable[[str], Any], restart: bool = True) -> Key:
    """A key backed by a field of ``cfg.gateway``."""
    return Key(f"gateway.{attr}", parse, lambda c: getattr(c.gateway, attr),
               lambda c, v: setattr(c.gateway, attr, v), restart)


KEYS: dict[str, Key] = {k.name: k for k in (
    _gateway("host", _host),
    _gateway("port", _int(1, 65535)),
    _gateway("api_key", _any),
    _gateway("models_max", _int(1)),
    _gateway("sleep_idle", _int(0)),
    _gateway("autostart", _bool, restart=False),
    _gateway("metrics", _bool, restart=False),
    _gateway("metrics_users", _bool, restart=False),
    _gateway("metrics_exclude", _exclude, restart=False),
    _gateway("evict", _evict, restart=False),
    Key("bin_dir", _bin_dir, lambda c: c.bin_dir, lambda c, v: setattr(c, "bin_dir", v),
        restart=True),
    Key("model_dirs", _dirs, lambda c: list(c.model_dirs),
        lambda c, v: setattr(c, "model_dirs", v)),
    Key("default_intent", _intent, lambda c: c.default_intent,
        lambda c, v: setattr(c, "default_intent", v)),
    Key("headroom_pct", _int(0, 50), lambda c: c.headroom_pct,
        lambda c, v: setattr(c, "headroom_pct", v)),
    Key("android.optimize", _bool, lambda c: c.android_optimizations,
        lambda c, v: setattr(c, "android_optimizations", v), restart=True),
    Key("guide.model", _any, lambda c: c.guide.model,
        lambda c, v: setattr(c.guide, "model", v)),
    *(_level(i.key, name) for i in intents.editable() for name in intents.LEVEL_FIELDS),
)}


def names() -> list[str]:
    """The settings to list in help and errors, with the intent levels as one pattern.

    Returns:
        Key names, ``intent.<intent>.<level>`` standing for every intent-level key.
    """
    return [k for k in KEYS if not k.startswith("intent.")] + ["intent.<intent>.<level>"]


def split_pair(text: str) -> tuple[str, str]:
    """Split ``KEY=VALUE``.

    Args:
        text: One argument.

    Returns:
        (key, value); the value may be empty.

    Raises:
        ConfigError: When there is no ``=``.
    """
    key, eq, value = text.partition("=")
    if not eq or not key.strip():
        raise ConfigError(f"'{text}' is not KEY=VALUE (keys: {', '.join(names())})")
    return key.strip(), value


def apply(cfg: Config, pairs: list[tuple[str, str]]) -> list[Key]:
    """Validate every pair, then set the ones that change something.

    Args:
        cfg: Config to update in place.
        pairs: (key, text) as typed.

    Returns:
        The keys whose value changed, in the order given.

    Raises:
        ConfigError: For an unknown key, a bad value, or intent levels that do not fit
            together (``ctx_min <= ctx_target <= ctx_max``); `cfg` is untouched then.
    """
    parsed: list[tuple[Key, Any]] = []
    for name, text in pairs:
        key = KEYS.get(name)
        if key is None:
            raise ConfigError(f"unknown setting '{name}' (settings: {', '.join(names())})")
        try:
            parsed.append((key, key.parse(text)))
        except ValueError as e:
            raise ConfigError(f"{name}: {e}") from None
    levels_before = deepcopy(cfg.intent_levels)
    before = {key.name: deepcopy(key.get(cfg)) for key, _ in parsed}
    for key, value in parsed:
        if key.get(cfg) != value:
            key.put(cfg, value)
    changed = list({key.name: key for key, _ in parsed
                    if key.get(cfg) != before[key.name]}.values())
    if cfg.intent_levels != levels_before:
        try:
            for name, levels in cfg.intent_levels.items():
                intents.with_levels(name, levels)
        except ValueError as e:
            cfg.intent_levels = levels_before
            raise ConfigError(str(e)) from None
        cfg.apply_levels()
    return changed


def show(cfg: Config) -> dict:
    """The settings ``config`` prints, with the API key masked.

    Args:
        cfg: The config.

    Returns:
        A JSON-able dict: ``gateway`` (host, mode, port, api_key, models_max, sleep_idle,
        autostart), ``bin_dir``, ``model_dirs``, ``default_intent``, ``headroom_pct``, ``intents`` (see `levels`), ``urls`` (what clients connect to),
        ``exposed``, and ``warnings`` / ``notes`` for an exposed bind.
    """
    g = cfg.gateway
    warning = network.key_warning(g.host, g.api_key)
    return {
        "gateway": {"host": g.host, "mode": network.bind_mode(g.host), "port": g.port,
                    "api_key": network.mask_key(g.api_key), "models_max": g.models_max,
                    "sleep_idle": g.sleep_idle, "autostart": g.autostart,
                    "metrics": g.metrics, "metrics_users": g.metrics_users,
                    "metrics_exclude": g.metrics_exclude, "evict": g.evict},
        "bin_dir": cfg.bin_dir,
        "model_dirs": list(cfg.model_dirs),
        "default_intent": cfg.default_intent,
        "headroom_pct": cfg.headroom_pct,
        "android": {"optimize": cfg.android_optimizations},
        "guide": {"model": cfg.guide.model},
        "intents": levels(cfg),
        "urls": network.client_urls(g.host, g.port),
        "exposed": network.is_exposed(g.host),
        "warnings": [warning] if warning else [],
        "notes": network.exposure_notes(g.host),
    }


def levels(cfg: Config) -> dict[str, dict[str, Any]]:
    """The planning levels of each editable intent, with the overridden fields named.

    Args:
        cfg: The config whose ``intent_levels`` are shown.

    Returns:
        {intent key: {level field: value, ..., "edited": [overridden fields]}}; context
        sizes are tokens per slot, 0 meaning the model's trained context.
    """
    out: dict[str, dict[str, Any]] = {}
    for base in intents.editable():
        saved = cfg.intent_levels.get(base.key, {})
        try:
            intent = intents.with_levels(base.key, saved)
        except (TypeError, ValueError):
            intent, saved = base, {}
        out[base.key] = {name: getattr(intent, name) for name in intents.LEVEL_FIELDS} | {
            "edited": [name for name in intents.LEVEL_FIELDS if name in saved]}
    return out
