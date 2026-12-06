"""Read-only browser reports built on the same core views as ``llamactl hw/ls/stats/engines``.

Each report runs the CLI's read-only `Services` and its ``report.*_data`` builders, so the
browser shows the numbers the CLI prints with ``--json``. Projections drop model paths, raw
errors and anything credential-shaped before data leaves this module.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Lock
import time
from typing import Any, Generic, TypedDict, TypeVar

from .. import engines as engines_mod, hardware, intents, metrics, report, schema
from ..config import Config
from ..gguf import GGUFError

T = TypeVar("T")

USAGE_GROUPS = ("model", "user", "day", "endpoint", "engine")
USAGE_PERIODS = (1, 7, 30, 0)
EDITABLE = ("ctx_size", "parallel", "gpu_layers", "n_cpu_moe", "threads", "threads_batch",
            "batch_size", "ubatch_size", "cache_type_k", "cache_type_v", "flash_attn", "load_mode",
            "cont_batching", "cache_reuse", "sleep_idle", "temp", "top_k", "top_p", "min_p",
            "repeat_penalty", "seed")
"""Preset fields the browser may edit: typed values only, never raw flags, paths or binds."""


class FieldSpec(TypedDict):
    """Editor metadata for one preset field, taken from the shared settings registry."""

    key: str
    label: str
    hint: str
    kind: str
    group: str
    choices: list[str]
    minimum: float | None
    maximum: float | None


class ReportError(Exception):
    """A report could not be built; the text is safe to show in the browser."""


class _Cached(Generic[T]):
    """Cache one slow probe (engine detection, ``--list-devices``) for a short time."""

    def __init__(self, ttl: float, clock: Callable[[], float] = time.monotonic) -> None:
        """Hold nothing until the first read.

        Args:
            ttl: Seconds a result stays valid.
            clock: Monotonic clock, swappable in tests.
        """
        self._ttl, self._clock = ttl, clock
        self._lock = Lock()
        self._value: T | None = None
        self._expires = -float("inf")

    def get(self, read: Callable[[], T], *, force: bool = False) -> T:
        """Return the cached value, reading again once it expires or when forced.

        Args:
            read: Produces a fresh value.
            force: Ignore the cached value.

        Returns:
            The current value.
        """
        with self._lock:
            if force or self._value is None or self._clock() >= self._expires:
                self._value = read()
                self._expires = self._clock() + self._ttl
            return self._value


def field_specs() -> list[FieldSpec]:
    """Describe the browser-editable preset fields for form rendering.

    Returns:
        One spec per `EDITABLE` key, in registry order.
    """
    return [{"key": s.key, "label": s.label, "hint": s.hint, "kind": s.kind.value,
             "group": s.group.value, "choices": list(s.choices or ()),
             "minimum": s.minimum, "maximum": s.maximum}
            for s in schema.SETTINGS if s.key in EDITABLE]


def field_text(value: Any) -> str:
    """Render a profile value the way `schema.validate` reads it back.

    Args:
        value: A profile attribute.

    Returns:
        Text for a form field (bools as ``true``/``false``).
    """
    return str(value).lower() if isinstance(value, bool) else str(value)


class Reports:
    """Build hardware, usage, engine and library reports for the browser."""

    def __init__(self, load: Callable[[], Config] = Config.load,
                 services: Callable[[Config], Any] | None = None,
                 requests_file: Path | None = None) -> None:
        """Create the report source.

        Args:
            load: Reads the saved config.
            services: Builds a read-only CLI `Services` for a config (swappable in tests).
            requests_file: Gateway metrics log (default: the core's location).
        """
        self._load = load
        self._services = services or _read_only_services
        self._requests = requests_file or metrics.REQUESTS_FILE
        self._hardware: _Cached[dict] = _Cached(30)
        self._engines: _Cached[dict] = _Cached(60)
        self._host: _Cached[hardware.Host] = _Cached(30)

    def host(self) -> hardware.Host:
        """Detected host, shared by Discover's fit hints (cached).

        Returns:
            The planning host for the saved config.
        """
        def read() -> hardware.Host:
            cfg = self._load()
            return cfg.planning_host(self._services(cfg).host())
        return self._host.get(read)

    def hardware(self, *, force: bool = False) -> dict:
        """Devices, RAM, CPU, calibration and the llama.cpp build (``llamactl hw``).

        Args:
            force: Detect again instead of using the cached result.

        Returns:
            The ``hw --json`` document without the binary folder path.
        """
        def read() -> dict:
            cfg = self._load()
            sv = self._services(cfg)
            found = sv.binary_found()
            data = report.hw_data(cfg.planning_host(sv.host()), sv.calibration, cfg.bin_dir,
                                  found, sv.build() if found else "", cfg.wsl_windows_ram)
            data["llama_cpp"] = {"found": found, "build": data["llama_cpp"]["build"]}
            data["at"] = time.time()
            return data
        return self._hardware.get(read, force=force)

    def engines(self, *, force: bool = False) -> dict:
        """Detected engines with state, version and capabilities (``llamactl engines``).

        Args:
            force: Detect again instead of using the cached result.

        Returns:
            ``{"engines": [...], "at": seconds}``; keys appear only as ``set``/``unset``.
        """
        def read() -> dict:
            cfg = self._load()
            data = report.engines_data(engines_mod.detect_all(cfg), cfg)
            rows = [{k: row[k] for k in ("name", "label", "enabled", "implemented", "state",
                                         "version", "tier", "caps", "key", "source", "problems")}
                    | {"location": Path(row["location"]).name if row["location"] else ""}
                    for row in data["engines"]]
            return {"engines": rows, "at": time.time()}
        return self._engines.get(read, force=force)

    def usage(self, by: str, days: int) -> dict:
        """Recorded gateway usage grouped like ``llamactl stats`` plus a daily series.

        Args:
            by: One of `USAGE_GROUPS`.
            days: One of `USAGE_PERIODS` (0 = all history).

        Returns:
            ``stats --json`` fields plus ``daily`` rows, ``recording`` and ``available``.

        Raises:
            ReportError: When the grouping or period is not offered.
        """
        if by not in USAGE_GROUPS or days not in USAGE_PERIODS:
            raise ReportError("Choose a listed grouping and period.")
        recording = self._load().gateway.metrics
        if not self._requests.is_file():
            return {"by": by, "days": days, "groups": [], "totals": None, "daily": [],
                    "recording": recording, "available": False}
        cutoff = 0.0 if days == 0 else time.time() - days * 86400
        records = list(metrics.read(self._requests, cutoff))
        data = report.stats_data(records, by, days)
        daily = metrics.aggregate(records, "day")["groups"]
        daily.sort(key=lambda row: row["key"])
        return data | {"daily": daily, "recording": recording, "available": True}

    def library(self) -> list[dict]:
        """Every local model with size, quant, fit per purpose and presets (``llamactl ls``).

        Returns:
            Rows keyed by alias, with file names instead of absolute paths.
        """
        cfg = self._load()
        sv = self._services(cfg)
        if not sv.models():
            return []  # skip hardware and build probes for an empty library
        host, build, aliases = cfg.planning_host(sv.host()), sv.build(), sv.aliases()
        rows = []
        for path in sorted(sv.models(), key=lambda p: aliases[p].casefold()):
            try:
                info, error = sv.info(path), ""
            except (GGUFError, OSError):
                info, error = None, "unreadable"
            support = sv.support.check(info.architecture, build) if info is not None else None
            row = report.model_row(path, aliases[path], info, error, cfg, host, sv.calibration,
                                   build, support)
            entry = cfg.models.get(str(path))
            rows.append({
                "alias": row["alias"], "file": path.name, "size": row["size"],
                "quant": row["quant"], "params": row["params"],
                "architecture": info.architecture if info else "",
                "training_context": info.ctx_train if info else 0,
                "moe": bool(info and any(info.expert_bytes)),
                "error": "Model metadata could not be read." if error else "",
                "fits": [{k: fit[k] for k in ("intent", "verdict", "verdict_label", "ctx_per_slot",
                                              "needs")} | {"label": _intent_label(fit["intent"])}
                         for fit in row["fits"]],
                "support": row["support"] and {"label": row["support"]["label"],
                                               "reason": row["support"]["reason"]},
                "presets": [{k: p[k] for k in ("name", "intent", "source", "active", "stale",
                                               "gen_tps")} for p in row["presets"]],
                "engine": entry.engine if entry and entry.engine else "llamacpp",
            })
        return rows


def _intent_label(key: str) -> str:
    """Display label of a purpose key (the key itself when unknown)."""
    intent = intents.by_key.get(key)
    return intent.label if intent else key


def _read_only_services(cfg: Config) -> Any:
    """The CLI's service facade in read-only mode (no cache, session or gateway writes).

    Args:
        cfg: Saved config.

    Returns:
        A `cli.Services`.
    """
    from ..cli import Services  # deferred: the CLI module is large and only needed here

    return Services(cfg, read_only=True)
