"""Command line interface: ``llamactl`` with no arguments opens the TUI, subcommands run headless.

The module is split three ways. `report` turns core objects into plain dicts, `render` turns
those into aligned text, and this file parses arguments and runs the commands. Every command is
a short ``cmd_x(args, services) -> int`` that gets everything it touches (config, host, models,
gateway, session store, tune runner, output streams, clock) from one `Services` object, built
once in `main` and replaceable wholesale in tests. Textual is imported only when the TUI is
launched, so headless commands never load it.

Exit codes: 0 success, 1 runtime failure, 2 usage error (including unknown or ambiguous models).
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import suppress
from dataclasses import replace
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TextIO

from . import (actions, advisor, cfgedit, engines as engines_mod,
               gateway as gateway_mod, hardware, hf, hub as hub_mod, installer, intents,
               library, manifest as manifest_mod, metrics as metrics_mod, network, planner,
               render, report,
               schema, credentials, stack, support as support_mod, tuner,
               update as update_mod, usage as usage_mod)
from .engines import recipes
from .usage import UsageProbe
from .actions import ActionError
from .calibration import Calibration
from .command import effective_profile
from .config import CONFIG_FILE, PRESET_SEP, Config, EngineSettings, ModelEntry, Preset, Profile
from .gateway import Gateway, GatewayError, GatewayState, looks_like_gateway
from .adapters import resolve_loras
from .gguf import GGUFError, ModelInfo, ModelInfoCache, read_model_info
from .goals import TuningGoals, TuningPolicy, parse_tiers
from .hardware import Host
from .render import Style
from .serving import http_health
from .sessions import Session, SessionStore, pid_alive
from .tuner import Runner, ServerRunner, slow_prompt_note

EXIT_OK, EXIT_FAILURE, EXIT_USAGE = 0, 1, 2
DEFAULT_TAIL = 40
FOLLOW_INTERVAL = 0.5
UNLOAD_TIMEOUT = 30.0            # seconds to wait for a model to leave memory
DEFAULT_LOAD_TIMEOUT = 300.0     # seconds to wait for a model whose file size is unknown
GATEWAY_LOG = "gateway"          # the NAME `logs` uses for the gateway's own log


class UsageError(Exception):
    """The command line asks for something that cannot be done (exit code 2)."""


class CliError(Exception):
    """A command failed at run time (exit code 1); the message is for the user."""


# --------------------------------------------------------------------------- services

class Services:
    """Everything a command touches, created once in `main` and swappable in tests.

    Expensive or side-effecting parts (host detection, the session store, the calibration file,
    the GGUF cache) are created on first use. Every argument after `cfg` is optional; leaving
    it out selects the real implementation.

    Args:
        cfg: Loaded config.
        out: Stream for results (default ``sys.stdout``).
        err: Stream for progress and messages (default ``sys.stderr``).
        colour: Emit ANSI colour on `out`; None decides from `out` (a TTY, no ``NO_COLOR``).
        read_only: Never write state: the GGUF cache, ``sessions.json`` and ``gateway.json``
            are only read.
        detect: Returns the host snapshot.
        refresh: Returns a host snapshot with current free memory, given the earlier one.
        cache: GGUF header cache.
        calibration: Measured trials.
        gateway: The router-mode gateway.
        store: Standalone and attached sessions.
        runner_factory: Returns the `Runner` a tune measures with.
        build: Returns the llama-server version string.
        health: Returns "ready", "loading" or "down" for a server URL.
        support: Architecture support checker for the configured build.
        probe: Process usage probe (for ``ps``).
        detect_engines: Runs engine detection for a config (``engines.detect_all``).
        run: ``subprocess.run`` compatible command runner (``update``).
        stream: Runs a command with output on the terminal, returns the exit code (the
            long build of ``update``).
        http: ``httpx.Client`` compatible object for engine install plans (None makes
            a real client when needed).
        confirm: Asks a [y/N] question, returns the answer (``update``).
        ask: Reads one interactive answer line (``stack`` selection prompts).
        tty: True when stdin is interactive (``update`` only asks then).
        sleep: Sleep function.
        clock: Monotonic clock in seconds.
        now: Wall clock in Unix seconds.
    """

    def __init__(self, cfg: Config, *, out: TextIO | None = None, err: TextIO | None = None,
                 colour: bool | None = None, read_only: bool = False,
                 detect: Callable[[], Host] | None = None,
                 refresh: Callable[[Host], Host] | None = None,
                 cache: ModelInfoCache | None = None, calibration: Calibration | None = None,
                 gateway: Gateway | None = None, store: SessionStore | None = None,
                 runner_factory: Callable[[], Runner] | None = None,
                 build: Callable[[], str] | None = None,
                 health: Callable[[str], str] = http_health,
                 support: support_mod.SupportChecker | None = None,
                 probe: UsageProbe | None = None,
                 detect_engines: Callable[[Config], list[engines_mod.EngineStatus]] | None = None,
                 run: Callable[..., Any] = subprocess.run,
                 stream: Callable[[list[str]], int] | None = None,
                 http: Any = None,
                 confirm: Callable[[str], bool] | None = None,
                 ask: Callable[[str], str] | None = None,
                 tty: Callable[[], bool] = sys.stdin.isatty,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 now: Callable[[], float] = time.time) -> None:
        self.cfg = cfg
        self.out = out or sys.stdout
        self.err = err or sys.stderr
        self.style = Style(render.use_colour(self.out) if colour is None else colour)
        self.read_only = read_only
        self.health = health
        self.run = run
        self.stream = stream or _stream
        self.http = http
        self.confirm = confirm or _confirm
        self.ask = ask or _ask
        self.tty = tty
        self.sleep = sleep
        self.clock = clock
        self.now = now
        self._detect = detect or (lambda: hardware.detect(cfg.bin_dir))
        self._refresh = refresh or (lambda h: hardware.refresh(h, cfg.bin_dir))
        self._build_fn = build or (lambda: ServerRunner(cfg).build())
        self._runner_factory = runner_factory
        self._cache, self._calibration = cache, calibration
        self._gateway, self._store, self._probe = gateway, store, probe
        self._support = support
        self._detect_engines = detect_engines or engines_mod.detect_all
        self._host: Host | None = None
        self._models: list[Path] | None = None
        self._build: str | None = None
        self._engine_statuses: list[engines_mod.EngineStatus] | None = None
        self._hub: list[hub_mod.HubModel] | None = None

    # -- lazily created parts ----------------------------------------------------------

    @property
    def cache(self) -> ModelInfoCache:
        """The GGUF header cache (never written to in read-only mode)."""
        if self._cache is None:
            self._cache = ModelInfoCache(writable=not self.read_only)
        return self._cache

    @property
    def calibration(self) -> Calibration:
        """Measured trials from ``tuning.json``."""
        if self._calibration is None:
            self._calibration = Calibration.load()
        self._calibration.build = self.build()
        return self._calibration

    @property
    def gateway(self) -> Gateway:
        """The gateway."""
        if self._gateway is None:
            self._gateway = Gateway(self.cfg, read_only=self.read_only,
                                    learn=self.learn_log, blocked=self.blocked_map)
        return self._gateway

    @property
    def support(self) -> support_mod.SupportChecker:
        """The architecture support checker (never writes in read-only mode)."""
        if self._support is None:
            self._support = support_mod.SupportChecker(self.cfg.bin_dir,
                                                       writable=not self.read_only)
        return self._support

    @property
    def store(self) -> SessionStore:
        """The standalone and attached sessions (not rewritten in read-only mode)."""
        if self._store is None:
            self._store = SessionStore(persist=not self.read_only)
        return self._store

    @property
    def probe(self) -> UsageProbe:
        """The process usage probe ``ps`` samples through."""
        if self._probe is None:
            self._probe = UsageProbe()
        return self._probe

    def runner(self, engine: str = engines_mod.llamacpp.NAME) -> Runner:
        """A new tune runner for `engine` (ik tunes on its own binary and dialect).

        Raises:
            CliError: When the engine's binary is missing or it cannot be tuned.
        """
        if self._runner_factory is not None:
            return self._runner_factory()
        if engine == engines_mod.llamacpp.NAME:
            return ServerRunner(self.cfg, support=self.support)
        return ServerRunner(self._engine_cfg(engine), support=self._engine_support(engine),
                            engine=engine)

    def _engine_cfg(self, engine: str) -> Config:
        """The config with ``bin_dir`` pointed at a llama.cpp-family engine's binary.

        Raises:
            CliError: When the engine is not installed.
        """
        d = self._engine_bin_dir(engine)
        return replace(self.cfg, bin_dir=str(d))

    def _engine_bin_dir(self, engine: str) -> Path:
        """The folder holding `engine`'s server binary.

        Raises:
            CliError: When it is not installed.
        """
        if engine == engines_mod.ik_llamacpp.NAME:
            d = engines_mod.ik_llamacpp.bin_dir(self.cfg)
            if d is not None:
                return d
            raise CliError("ik_llama.cpp is not installed; install it with "
                           "`llamactl engines install ik_llamacpp --from-source`")
        raise CliError(f"{engine} cannot run or tune models")

    def _engine_support(self, engine: str) -> support_mod.SupportChecker:
        """A support checker bound to `engine`'s binary folder."""
        return support_mod.SupportChecker(str(self._engine_bin_dir(engine)),
                                          writable=not self.read_only)

    def require_engine_binary(self, engine: str) -> None:
        """Fail with one actionable line when `engine`'s server binary is missing.

        Raises:
            CliError: When the binary cannot be found.
        """
        if engine == engines_mod.llamacpp.NAME:
            return self.require_binary()
        self._engine_bin_dir(engine)

    @property
    def engine_statuses(self) -> list[engines_mod.EngineStatus]:
        """Detected engines, probed once per Services (never call this on the TUI thread)."""
        if self._engine_statuses is None:
            self._engine_statuses = self._detect_engines(self.cfg)
        return self._engine_statuses

    def hub(self) -> list[hub_mod.HubModel]:
        """The model hub over every detected enabled engine's models, built once."""
        if self._hub is None:
            detected = [s.engine for s in self.engine_statuses if s.engine is not None]
            self._hub = hub_mod.build(self.cfg, detected, self.host(),
                                      fit_gguf=self._fit_gguf)
        return self._hub

    def _fit_gguf(self, path: Path, intent_key: str) -> tuple[str, str]:
        """(verdict, label) for a GGUF model under an intent, through the shared planner."""
        info = self.info(path)
        intent = intents.by_key.get(intent_key) or \
            intents.by_key.get(self.cfg.default_intent) or intents.by_key["chat"]
        plan = actions.plan_for(self.cfg, info, self.host(), intent, self.calibration,
                                _support_check(self, info))
        return plan.verdict, planner.verdict_label(plan.verdict, plan.profile, info,
                                                   plan.support)

    # -- hardware and models -----------------------------------------------------------

    def host(self) -> Host:
        """The host snapshot, detected once."""
        if self._host is None:
            self._host = self._detect()
        return self._host

    def fresh_host(self) -> Host:
        """The host with its free memory read again (before a tune or a serve)."""
        self._host = self._refresh(self.host())
        return self._host

    def models(self) -> list[Path]:
        """Model files in the configured directories, scanned once."""
        if self._models is None:
            self._models = library.discover_models(self.cfg.model_dirs)
        return self._models

    def aliases(self) -> dict[Path, str]:
        """Alias of every model."""
        return library.aliases_for(self.models(), self.cfg)

    def resolve(self, query: str) -> Path:
        """The model a user named.

        Args:
            query: Alias, file stem or unique substring.

        Returns:
            The model path.

        Raises:
            UsageError: When nothing matches or several models do.
        """
        try:
            return library.resolve_model(query, self.models(), self.cfg)
        except LookupError as e:
            raise UsageError(str(e)) from None

    def info(self, path: Path) -> ModelInfo:
        """GGUF metadata of a model, from the cache when current.

        Args:
            path: Model file.

        Returns:
            The metadata.

        Raises:
            GGUFError: When the header cannot be read.
        """
        info = self.cache.get(path)
        if info is None:
            info = read_model_info(path)
            self.cache.put(info)
        return info

    # -- llama.cpp ---------------------------------------------------------------------

    def binary_found(self) -> bool:
        """True when ``llama-server`` exists in the configured folder."""
        return (Path(self.cfg.bin_dir) / "llama-server").is_file()

    def require_binary(self) -> None:
        """Fail with one actionable line when ``llama-server`` is missing.

        Raises:
            CliError: When ``bin_dir`` does not hold ``llama-server``.
        """
        if not self.binary_found():
            raise CliError(f"llama-server not found in {self.cfg.bin_dir}; set \"bin_dir\" to "
                           f"your llama.cpp build folder in {CONFIG_FILE}")

    def build(self) -> str:
        """The llama-server version string, asked once ("" when unknown)."""
        if self._build is None:
            self._build = self._build_fn() if self.binary_found() else ""
        return self._build

    def learn_log(self, log: Path) -> None:
        """Record an ``unknown model architecture`` failure from a log file (never raises).

        Args:
            log: Log of a failed llama.cpp process.
        """
        try:
            text = log.read_text(errors="replace")
        except OSError:
            return
        if arch := support_mod.unknown_arch(text):
            self.support.record_failure(arch, self.build())

    def blocked_map(self) -> dict[str, str]:
        """Model path -> reason the configured build cannot load it (empty when all can).

        Unreadable models are left out: their header holds the architecture name.
        """
        out: dict[str, str] = {}
        for p in self.models():
            try:
                info = self.info(p)
            except (GGUFError, OSError):
                continue
            s = self.support.check(info.architecture, self.build())
            if s.blocks:
                out[str(p)] = s.reason()
        return out

    # -- output ------------------------------------------------------------------------

    def say(self, text: str = "") -> None:
        """Print a line to the result stream."""
        self.out.write(text + "\n")
        self.out.flush()

    def note(self, text: str = "") -> None:
        """Print a line to the message stream (stderr)."""
        self.err.write(text + "\n")
        self.err.flush()

    def emit(self, as_json: bool, data: dict, renderer: Callable[[dict, Style], str]) -> None:
        """Print one result as a JSON document or as text.

        Args:
            as_json: Print the dict as JSON, and nothing else, on the result stream.
            data: The result.
            renderer: Turns `data` into text.
        """
        self.say(json.dumps(data, indent=2) if as_json else renderer(data, self.style))


class Waiting:
    """Progress dots on stderr while something is awaited; ends the line on exit.

    Args:
        sv: Services (the message stream).
        label: Text printed before the dots.
    """

    def __init__(self, sv: Services, label: str) -> None:
        self.sv, self.label, self.dots = sv, label, 0

    def tick(self) -> None:
        """Print one dot."""
        if self.dots == 0:
            self.sv.err.write(self.label + " ")
        self.sv.err.write(".")
        self.sv.err.flush()
        self.dots += 1

    def __enter__(self) -> "Waiting":
        return self

    def __exit__(self, *exc: object) -> None:
        if self.dots:
            self.sv.err.write("\n")
            self.sv.err.flush()


# --------------------------------------------------------------------------- helpers

def _model_and_info(args: argparse.Namespace, sv: Services) -> tuple[Path, str, ModelInfo]:
    """Resolve the MODEL argument and read its header.

    Raises:
        UsageError: Unknown or ambiguous model.
        CliError: Unreadable GGUF file.
    """
    path = sv.resolve(args.model)
    try:
        info = sv.info(path)
    except GGUFError as e:
        raise CliError(f"cannot read {path.name}: {e}") from None
    return path, sv.aliases()[path], info


def _intent(args: argparse.Namespace, sv: Services, info: ModelInfo) -> intents.Intent:
    """The intent of ``--for``, else the configured default that fits the model.

    Raises:
        UsageError: When ``--for`` names an intent that does not apply to the model.
    """
    try:
        return actions.choose_intent(args.intent, sv.cfg.default_intent, info)
    except LookupError as e:
        raise UsageError(str(e)) from None


def _match(query: str, names: Sequence[str], what: str) -> str:
    """The one name `query` means: exact, else a unique case-insensitive substring.

    Raises:
        UsageError: When nothing or several names match.
    """
    if query in names:
        return query
    hits = [n for n in names if query.lower() in n.lower()]
    if len(hits) == 1:
        return hits[0]
    shown = ", ".join(sorted(hits or names)) or "none"
    raise UsageError(f"{'ambiguous' if hits else 'unknown'} {what} '{query}' "
                     f"({'matches' if hits else 'known'}: {shown})")


def _find_session(query: str, sessions: Sequence[Session]) -> Session:
    """The session with this id or name (exact first, then a unique substring).

    Raises:
        UsageError: When nothing or several sessions match.
    """
    for key in (lambda s: s.id, lambda s: s.name):
        hits = [s for s in sessions if key(s) == query]
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise UsageError(f"'{query}' names several servers: "
                             f"{', '.join(s.id for s in hits)}; use the id")
    pick = _match(query, [s.id for s in sessions], "server")
    return next(s for s in sessions if s.id == pick)


def _model_size(sv: Services, served: str) -> int:
    """File size of the model behind a gateway model id (``alias`` or ``alias@preset``), 0 if unknown."""
    alias = served.split(PRESET_SEP, 1)[0]
    for path, ent in sv.cfg.models.items():
        if ent.alias == alias:
            try:
                return Path(path).stat().st_size
            except OSError:
                return 0
    return 0


def _load_timeout(size: int) -> float:
    """Seconds to wait for a model of `size` bytes to load (the tuner's health timeout)."""
    return tuner.health_timeout(size) if size else DEFAULT_LOAD_TIMEOUT


def _blocked_reason(sv: Services, served: str) -> str:
    """The reason the build cannot load the model behind a served name ("" when it can).

    Args:
        sv: Services.
        served: Gateway model id (``alias`` or ``alias@preset``).
    """
    alias = served.split(PRESET_SEP, 1)[0]
    path = next((p for p, ent in sv.cfg.models.items() if ent.alias == alias), None)
    if path is None:
        return ""
    try:
        info = sv.info(Path(path))
    except (GGUFError, OSError):
        return ""
    return _support_check(sv, info).reason()


def _serve_hint(sv: Services, urls: list[str], model: str | None, info: ModelInfo,
                api_key: bool) -> None:
    """Print the endpoint(s), the model name to request and a curl example.

    Args:
        sv: Services.
        urls: Client base URLs (``network.client_urls``): loopback first, then LAN ones.
        model: Model id to request, None for a standalone server.
        info: Model metadata.
        api_key: A key is required (the curl line gets a placeholder header).
    """
    rows = [("base URL", f"{urls[0].rstrip('/')}/v1  "
             + ("(System One)" if info.is_decision else "(OpenAI compatible)"))]
    rows += [("on network", f"{u.rstrip('/')}/v1") for u in urls[1:]]
    rows += [("model", model or "(any; one model per server)"),
             ("try", actions.curl_snippet(network.primary_url(urls), model, api_key=api_key,
                                          embedding=info.is_embedding, decision=info.is_decision))]
    sv.say(render.kv(rows))


def _requested_host(args: argparse.Namespace) -> str | None:
    """The listen address asked for with ``--lan`` or ``--host``, for this start only.

    Raises:
        UsageError: When ``--host`` is not an address.
    """
    if getattr(args, "lan", False):
        return network.WILDCARD
    if getattr(args, "host", None) is None:
        return None
    try:
        return network.check_host(args.host)
    except ValueError as e:
        raise UsageError(f"--host: {e}") from None


def _warn_exposed(sv: Services, host: str, api_key: str) -> None:
    """On stderr: the no-key warning and what this machine needs, for an exposed bind."""
    if warning := network.key_warning(host, api_key):
        sv.note(f"warning: {warning}")
    for note in network.exposure_notes(host):
        sv.note(f"note: {note}")


def _gateway_host(sv: Services) -> str:
    """The listen address the gateway runs on now (the configured one when unknown)."""
    st = sv.gateway.state
    return (st.host if st is not None and st.host else sv.cfg.gateway.host)


# --------------------------------------------------------------------------- commands

def cmd_hw(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl hw``: devices, RAM, CPU, calibration factors and the llama.cpp build."""
    found = sv.binary_found()
    data = report.hw_data(sv.cfg.planning_host(sv.host()), sv.calibration, sv.cfg.bin_dir, found,
                          sv.build() if found else "", sv.cfg.wsl_windows_ram)
    sv.emit(args.json, data, render.render_hw)
    return EXIT_OK


def _support_check(sv: Services, info: ModelInfo,
                   engine: str = engines_mod.llamacpp.NAME) -> support_mod.ArchSupport:
    """The architecture support verdict of a model for `engine`'s build."""
    if engine == engines_mod.llamacpp.NAME:
        return sv.support.check(info.architecture, sv.build())
    cfg = sv._engine_cfg(engine)
    return sv._engine_support(engine).check(
        info.architecture, ServerRunner(cfg).build())


def _maybe_refresh(sv: Services, checks: Iterable[support_mod.ArchSupport]) -> bool:
    """Fetch master's arch list when a check could change with it (never for all-ok runs).

    A check only differs between ``update`` and ``unsupported`` (or is a learned failure);
    when every model is OK/UNKNOWN the upstream list would not change anything, so a
    read-only command stays offline. Best effort: a failed fetch keeps the cached list.

    Args:
        sv: Services.
        checks: The support checks already made.

    Returns:
        True when a fetch was tried; callers re-check the non-ok models then.
    """
    if (any(s.status not in (support_mod.Support.OK, support_mod.Support.UNKNOWN)
            for s in checks) and sv.support.upstream_stale()):
        sv.support.refresh_upstream()
        return True
    return False


def cmd_ls(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl ls``: every model with size, quant, plan per intent and presets.

    ``--kind``/``--engine`` filter against the model hub, which also supplies each row's
    ``kind``/``engines``/``engine``/``caps``/``fit``/``served``/``paths`` fields.
    """
    cfg, host = sv.cfg, sv.host()
    build = sv.build()                      # one --version call: presets staleness and the check
    aliases, rows = sv.aliases(), []
    infos: dict[Path, tuple[ModelInfo | None, str]] = {}
    checks: dict[Path, support_mod.ArchSupport] = {}
    for path in sorted(sv.models(), key=lambda p: aliases[p]):
        try:
            info, error = sv.info(path), ""
        except GGUFError as e:
            info, error = None, str(e)
        infos[path] = (info, error)
        if info is not None:
            checks[path] = _support_check(sv, info)
    fetched = _maybe_refresh(sv, checks.values())
    for path, (info, error) in infos.items():
        s = checks.get(path)
        if (fetched and s is not None
                and s.status not in (support_mod.Support.OK, support_mod.Support.UNKNOWN)):
            s = checks[path] = _support_check(sv, info)
        rows.append(report.model_row(path, aliases[path], info, error, cfg, host,
                                     sv.calibration, build, s))
    hub_models = sv.hub()
    by_path = {str(p): m for m in hub_models for p in m.paths}
    rows = [r | _hub_row(by_path.get(r["path"]), r["path"]) for r in rows
            if _hub_match(args, by_path.get(r["path"]))]
    for m in hub_models:                        # attached-store models have no files
        if not m.paths and _hub_match(args, m):
            rows.append(_hub_row(m, m.key) | {"alias": m.served, "size": m.size,
                                              "quant": "", "params": "", "error": "",
                                              "fits": [], "support": None,
                                              "presets": []})
    if args.json:
        sv.emit(True, {"models": rows}, lambda d, s: "")
    else:
        sv.say(render.render_ls(rows, sv.style))
    return EXIT_OK


def _hub_match(args: argparse.Namespace, m: hub_mod.HubModel | None) -> bool:
    """Whether a row's hub entry survives the ``--kind``/``--engine`` filters."""
    if args.kind and (m is None or m.kind != args.kind):
        return False
    if args.engine and (m is None or args.engine not in m.engines):
        return False
    return True


def _hub_row(m: hub_mod.HubModel | None, path: str) -> dict:
    """The hub-derived fields of an ``ls`` row (defaults when no hub entry exists)."""
    if m is None:
        return {"kind": "", "engines": [], "engine": "", "caps": [], "fit": hub_mod.FIT_UNKNOWN,
                "fit_source": "", "fit_reason": "", "served": "", "paths": [path]}
    return {"kind": m.kind, "engines": list(m.engines), "engine": m.engine,
            "caps": sorted(m.caps), "fit": m.fit, "fit_source": m.fit_source,
            "fit_reason": m.fit_reason, "served": m.served,
            "paths": [str(p) for p in m.paths]}


def _guide_apply(sv: Services, base: Profile, goals: TuningGoals,
                 proposal: "advisor.GuideProposal", assume_yes: bool
                 ) -> tuple[Profile, TuningGoals] | None:
    """Show a tuning-guide proposal and apply the parts the user approves.

    Profile/goal changes apply on a yes (or `assume_yes`, the standing approval of
    ``--yes``). Config changes need their own interactive yes; non-interactively they
    are printed as ``llamactl config`` commands instead of being applied.

    Args:
        sv: Services (notes, confirm, tty).
        base: Reviewed profile the guide proposed changes to.
        goals: Goals the guide proposed changes to.
        proposal: The validated proposal.
        assume_yes: Apply tune-local changes without asking.

    Returns:
        (base, goals) after any approval, or None when nothing was applied.
    """
    sv.note(f"Tuning guide ({sv.cfg.guide.model}) proposes:")
    for line in advisor.proposal_lines(proposal, base, goals):
        sv.note(f"  {line}")
    applied = False
    if proposal.profile or proposal.goals:
        if assume_yes or (sv.tty() and sv.confirm("Apply these to this tune?")):
            try:
                if proposal.profile:
                    base = base.merged(**proposal.profile)
                if proposal.goals:
                    goals = replace(goals, **proposal.goals)
            except ValueError as e:
                sv.note(f"  guide changes dropped ({e}); reviewed settings stand")
            else:
                applied = True
        else:
            sv.note("  tune-local changes not applied")
    if proposal.config:
        pairs = sorted(proposal.config.items())
        if sv.tty() and sv.confirm("Apply the llamactl settings the guide proposed?"):
            try:
                cfgedit.apply(sv.cfg, pairs)
                sv.cfg.save()
                applied = True
                sv.note("  saved config changes: " + ", ".join(k for k, _ in pairs))
            except cfgedit.ConfigError as e:
                sv.note(f"  config changes rejected ({e})")
        else:
            sv.note("  config changes not applied; run them yourself:")
            sv.note("    llamactl config " +
                    " ".join(f"{k}={v}" for k, v in pairs))
    return (base, goals) if applied else None


def cmd_adapters(args: argparse.Namespace, sv: Services) -> int:
    """Inspect or edit the LoRA attachments of a llama.cpp preset.

    Args:
        args: Parsed model, intent and attachment options.
        sv: Local model library and config services.

    Returns:
        Success after inspection or a saved edit.

    Raises:
        UsageError: Unsupported engine or invalid attachment.
    """
    path, alias, info = _model_and_info(args, sv)
    if _model_engine(sv, str(path)) != "llamacpp":
        raise UsageError("LoRA preset attachments require the llama.cpp engine")
    cfg = sv.cfg
    old = cfg.preset(str(path), args.intent)
    name = old.intent if old else _intent(args, sv, info).key
    current = old.profile.lora_scaled if old else ""
    if args.files or args.clear:
        try:
            value = resolve_loras(",".join(args.files), info.architecture) if args.files else ""
        except ValueError as error:
            raise UsageError(str(error)) from None
        if value != current:
            if old is None:
                intent = _intent(args, sv, info)
                plan = actions.plan_for(cfg, info, sv.host(), intent, sv.calibration)
                old = Preset(intent.key, plan.profile, goals=actions.default_goals(
                    cfg, info, sv.host(), intent.key, profile=plan.profile))
            edited = replace(old, source="edited", measured=None,
                             profile=old.profile.merged(lora_scaled=value))
            actions.save_preset(cfg, str(path), edited)
            try:
                sv.gateway.reload()
            except GatewayError as error:
                sv.note(f"Preset saved. Gateway reload failed: {error}")
        sv.say(f"{alias}@{name} on next load: {value or 'base alone'}")
    else:
        sv.say(f"{alias}@{name}: {current or 'base alone'}")
        sv.say("Local GGUF LoRA adapters:")
        for adapter in library.discover_models(cfg.model_dirs, kind="lora"):
            sv.say(f"  {adapter}")
    return EXIT_OK


def cmd_plan(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl plan MODEL``: the plan, its reasons and the exact command; ``--save`` stores it."""
    if args.all and args.save:
        raise UsageError("--save stores one intent's plan; combine it with --for, not --all")
    path, alias, info = _model_and_info(args, sv)
    cfg, host = sv.cfg, sv.host()
    s = _support_check(sv, info)
    if _maybe_refresh(sv, (s,)):
        s = _support_check(sv, info)
    if args.all:
        data = report.plan_all_data(cfg, path, alias, info, host, sv.calibration, support=s)
        sv.emit(args.json, data, render.render_plan_all)
        return EXIT_OK
    intent = _intent(args, sv, info)
    plan = actions.plan_for(cfg, info, host, intent, sv.calibration, support=s)
    sv.emit(args.json, report.plan_data(cfg, path, alias, info, host, plan, intent),
            render.render_plan)
    if args.save:
        actions.store_plan(cfg, str(path), plan, overwrite=args.force, host=host)
        sv.note(f"saved as the '{intent.key}' preset of {cfg.models[str(path)].alias} (estimated)")
    return EXIT_OK


def cmd_tune(args: argparse.Namespace, sv: Services) -> int:
    """Measure a candidate, compare it, and save only with explicit acceptance."""
    path, alias, info = _model_and_info(args, sv)
    engine = _model_engine(sv, str(path))
    s = _support_check(sv, info, engine)
    if _maybe_refresh(sv, (s,)):
        s = _support_check(sv, info, engine)
    if s.blocks:
        raise CliError(f"cannot tune {alias}: {s.reason()}")
    intent = _intent(args, sv, info)
    sv.require_engine_binary(engine)
    host = sv.fresh_host()
    overrides = {key: getattr(args, key) for key in (
        "min_effective_tps", "min_prompt_tps", "min_gen_tps", "max_context", "benchmark", "max_latency_ms")
                 if getattr(args, key) is not None}
    try:
        if args.stretch is not None:
            overrides["stretch"] = parse_tiers(args.stretch)
        goals = replace(actions.tuning_goals(sv.cfg, str(path), intent.key, host=host), **overrides)
    except ValueError as e:
        raise UsageError(str(e)) from None
    planning_host = host.for_cpu() if args.cpu_only else host
    base, source = actions.tuning_profile(sv.cfg, info, planning_host, intent, sv.calibration, goals=goals)
    updates: dict[str, Any] = {}
    for item in args.settings:
        key, sep, value = item.partition("=")
        if not sep or key not in schema.by_key:
            raise UsageError("--set expects a model setting as KEY=VALUE; keys: "
                             + ", ".join(schema.by_key))
        try:
            updates[key] = schema.validate(schema.by_key[key], value)
        except ValueError as error:
            raise UsageError(f"--set {key}: {error}") from None
    base = base.merged(**updates)
    if args.cpu_only or not host.gpus:
        base = base.merged(cpu_only=True)
    if base.cpu_only:
        try:
            base = effective_profile(base)
        except ValueError as error:
            raise UsageError(str(error)) from None
    if base.ctx_size <= 0 or base.parallel <= 0:
        raise UsageError("tuning requires explicit positive ctx_size and parallel; set them with --set")
    try:        # without a saved preset the default floors follow the reviewed placement
        goals = replace(actions.default_goals(sv.cfg, info, planning_host, intent.key,
                                              profile=base), **overrides)
    except ValueError as e:
        raise UsageError(str(e)) from None
    policy = TuningPolicy(not args.keep_cache and not TuningPolicy.pins_cache(base),
                          not args.keep_placement, not args.keep_threads,
                          info.is_decision and not args.keep_batches)
    if refusal := actions.tune_refusal(sv.cfg, str(path), intent.key, base=base, policy=policy):
        raise CliError(f"cannot tune {alias}: {refusal}")
    if args.guide and not sv.cfg.guide.model.strip():
        raise UsageError("--guide needs a guide model: llamactl config guide.model=NAME")
    if not args.no_guide and sv.cfg.guide.model.strip():
        try:
            proposal = actions.advisor_suggestion(
                sv.cfg, info, planning_host, intent, base, goals, sv.calibration, sv.gateway,
                sent=lambda msgs: sv.note(
                    f"asking the guide {sv.cfg.guide.model} (sent: model metadata, hardware, "
                    "reviewed settings, goals and the model's past tuning trials; the first "
                    "reply can take minutes while the router loads the model)"),
                on_message=lambda m: sv.note(f"  {advisor.message_line(m)[:500]}"))
        except ActionError as e:
            sv.note(f"tuning guide skipped: {e}")
        else:
            if proposal is not None:
                changed = _guide_apply(sv, base, goals, proposal, args.yes)
                if changed:
                    base, goals = changed
                    source += "; tuning guide changes applied"
    sv.note(source + ("; command-line draft overrides applied" if updates else ""))
    for setting in schema.SETTINGS:
        value = getattr(base, setting.key)
        if setting.key == "api_key":
            value = "Set" if value else "Empty"
        sv.note(f"  {setting.key} = {value}")
    sv.note(f"Goals: {goals.to_dict()}; optimizer may change: {', '.join(sorted(policy.adjustable))}")
    if note := slow_prompt_note(info, base, goals.benchmark):
        sv.note(note + " (--benchmark quick).")
    if info.is_decision:
        from .decision import DECISION_HELP
        sv.note(DECISION_HELP)
    sv.note("First trial benchmarks the reviewed profile using native System One requests. "
            "Output TPS and text sampling do not apply." if info.is_decision else
            "First trial benchmarks the reviewed profile. Slots and other settings stay fixed. "
            "Benchmarks use seed 42 / temperature 0 and a temporary loopback endpoint.")
    if not (args.run or args.yes):
        if args.json or not sv.tty():
            raise UsageError("review settings above, then use --run to benchmark without saving, "
                             "or --yes to run and accept a successful candidate")
        if not sv.confirm("Confirm these settings and start tuning?"):
            sv.note("Tuning cancelled; no benchmarks launched or settings saved.")
            return EXIT_OK
    old = sv.cfg.preset(str(path), intent.key)
    if note := tuner.oversize_note(tuner.profile_plan(intent, info, planning_host, base,
                                                      sv.calibration), planning_host):
        sv.note(f"note: {note}")
    if warning := tuner.attention_buffer_warning(info, base, planning_host, sv.cfg.headroom_pct):
        sv.note(f"WARNING: {warning}")
    sv.note(f"tuning {alias} for {intent.key}: up to {args.trials} trials, each launches "
            "llama-server (Ctrl-C cancels)")
    try:
        outcome = actions.run_tune(sv.cfg, info, host, intent, sv.runner(engine), sv.calibration,
                                   sv.gateway, trials=args.trials, force=args.force,
                                   progress=lambda e: sv.note(report.event_line(e)),
                                   goals=goals, save=False, base=base, policy=policy)
    except ActionError as e:
        raise CliError(f"cannot tune {alias}: {e}; --force tries anyway") from None
    backend = host.gpus[0].backend if host.gpus and not base.cpu_only else "cpu"
    result = outcome.result
    actions.record_tune(result, sv.calibration)
    changes = []
    if result.best is not None:
        before = old.profile.to_dict() if old else {}
        for key, value in result.best.profile.to_dict().items():
            if before.get(key) != value:
                previous = before.get(key)
                if key == "api_key":
                    previous = "Set" if previous else "Empty"
                    value = "Set" if value else "Empty"
                changes.append({"setting": key, "saved": previous, "candidate": value})
    correction = sv.calibration.evidence(host, info, result.best.profile if result.best else base)
    data = report.tune_data(alias, result, False, correction.factor)
    data["memory_calibration"] = correction.description()
    data.update(saved=False, changes=changes, goals=goals.to_dict(), source=source,
                adjustable=sorted(policy.adjustable))
    if result.ok and not result.cancelled:
        if not args.json:
            sv.say(render.render_tune(data, sv.style))
        accepted = args.yes or (not args.json and sv.tty() and sv.confirm(
            f"Save the '{intent.key}' candidate? It applies on next load; running models keep their settings."))
        if accepted:
            actions.apply_tune(sv.cfg, info, result, sv.calibration, goals=goals, record=False)
            synchronized = actions.reload_after_tune(sv.gateway, result)
            data["gateway_reloaded"] = synchronized.reloaded
            if synchronized.reload_error:
                sv.note(f"Saved, but gateway synchronization failed: {synchronized.reload_error}")
            data["saved"] = True
            if not args.json:
                sv.note("Candidate saved; applies on next load. Running models keep their settings.")
        elif not args.json:
            sv.note("Current preset kept. Use --yes to accept a candidate in noninteractive runs.")
    if args.json or not result.ok or result.cancelled:
        sv.emit(args.json, data, render.render_tune)
    if (not result.ok and not result.cancelled and result.closest is not None
            and result.relaxed is not None and not args.json and sv.tty()
            and sv.confirm(f"Save the closest candidate as '{intent.key}' with the goals it meets "
                           f"({tuner.goal_changes_text(goals, result.relaxed)})?")):
        closest = result.accept_closest()
        actions.apply_tune(sv.cfg, info, closest, sv.calibration, goals=result.relaxed, record=False)
        synchronized = actions.reload_after_tune(sv.gateway, closest)
        if synchronized.reload_error:
            sv.note(f"Saved, but gateway synchronization failed: {synchronized.reload_error}")
        sv.note("Closest candidate saved with its relaxed goals; applies on next load.")
        return EXIT_OK
    return EXIT_OK if result.ok and not result.cancelled else EXIT_FAILURE


def cmd_serve(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl serve MODEL``: ensure a preset, then load it in the gateway or run standalone.

    ``--engine E`` picks the serving engine of a model several engines can serve; the
    choice is stored on the model and non-router engines serve through the gateway as
    ``<engine>/<alias>``.
    """
    if args.engine is not None:
        _choose_engine(args, sv)
    path, alias, info = _model_and_info(args, sv)
    engine = _model_engine(sv, str(path))
    if engine not in engines_mod.IMPLEMENTED:
        raise CliError(f"{alias} is set to be served by {engine}, which is not implemented "
                       f"yet (`serve --engine` picks another)")
    if (s := _support_check(sv, info, engine)).blocks:
        raise CliError(f"cannot serve {alias}: {s.reason()}")
    if args.intent is not None:
        _intent(args, sv, info)
    if args.port is not None and not args.standalone:
        raise UsageError("--port applies to --standalone; the gateway port is a gateway setting")
    host = _requested_host(args)
    if args.standalone and engine != engines_mod.llamacpp.NAME:
        raise UsageError("--standalone runs llama.cpp only; serve through the gateway instead")
    sv.require_engine_binary(engine)
    cfg = sv.cfg
    try:
        chosen = actions.pick_preset(cfg, info, sv.fresh_host(), sv.calibration, args.intent,
                                     activate=not args.no_activate)
    except LookupError as e:
        raise UsageError(str(e)) from None
    how = "planned just now" if chosen.created else "existing"
    sv.say(f"preset '{chosen.name}' ({chosen.preset.source}, {how})")
    if chosen.created:
        sv.say("  an estimate: run `llamactl tune` to measure it on this machine")
    timeout = _load_timeout(info.size)
    if args.standalone:
        return _serve_standalone(args, sv, path, chosen.name, info, timeout, host)
    if engine != engines_mod.llamacpp.NAME:
        return _serve_engine(sv, path, engine, info, timeout, host)
    with Waiting(sv, "starting the gateway") as w:
        name = actions.serve_gateway(cfg, sv.gateway, str(path), chosen.name, clock=sv.clock,
                                     sleep=sv.sleep, tick=w.tick, host=host,
                                     learn=sv.learn_log)
    if not args.no_wait:
        with Waiting(sv, f"loading {name}") as w:
            actions.wait_loaded(sv.gateway, name, timeout, clock=sv.clock, sleep=sv.sleep,
                                tick=w.tick, learn=sv.learn_log)
    sv.say(f"{'serving' if not args.no_wait else 'loading'} {name}")
    _serve_hint(sv, actions.gateway_urls(sv.gateway, host), name, info, bool(cfg.gateway.api_key))
    _warn_exposed(sv, _gateway_host(sv), cfg.gateway.api_key)
    return EXIT_OK


def _model_engine(sv: Services, path: str) -> str:
    """The serving engine stored on a model entry (llama.cpp when unset)."""
    ent = sv.cfg.models.get(path)
    return ent.engine if ent is not None and ent.engine else engines_mod.llamacpp.NAME


def _choose_engine(args: argparse.Namespace, sv: Services) -> None:
    """``serve --engine E``: check E can serve the model, store it, then serve as usual.

    Raises:
        UsageError: E is not one of the model's engines (the message names them).
        CliError: E has no implemented adapter yet.
    """
    try:
        m = hub_mod.resolve(args.model, sv.hub())
    except LookupError as e:
        raise UsageError(str(e)) from None
    if args.engine not in m.engines:
        raise UsageError(f"{args.engine} cannot serve {m.served} "
                         f"(it can be served by: {', '.join(m.engines)})")
    ent = sv.cfg.models.get(m.key)
    if ent is None:
        ent = sv.cfg.models[m.key] = ModelEntry(alias=m.alias)
    ent.engine = args.engine
    sv.cfg.save()
    if args.engine not in engines_mod.IMPLEMENTED:
        raise CliError(f"serving through {args.engine} lands in a later phase")


def _serve_engine(sv: Services, path: Path, engine: str, info: ModelInfo,
                  timeout: float, host: str | None) -> int:
    """Serve through a non-router engine: ensure the gateway, then load its served name.

    The supervisor's control action starts the managed upstream and returns once it
    answers ``/health``, so no separate wait is needed.

    Args:
        sv: Services.
        path: Model path.
        engine: The stored engine choice.
        info: Model metadata.
        timeout: Unused (the control call owns the wait); kept for symmetry.
        host: Gateway listen override, or None.

    Returns:
        Exit code.
    """
    try:
        m = hub_mod.resolve(str(path), sv.hub())
    except LookupError as e:
        raise UsageError(str(e)) from None
    with Waiting(sv, "starting the gateway") as w:
        try:
            actions.ensure_gateway(sv.gateway, clock=sv.clock, sleep=sv.sleep, tick=w.tick,
                                   host=host, learn=sv.learn_log)
        except GatewayError as e:
            raise CliError(str(e)) from None
    try:
        sv.gateway.load(m.served)
    except GatewayError as e:
        raise CliError(str(e)) from None
    sv.say(f"serving {m.served}")
    _serve_hint(sv, actions.gateway_urls(sv.gateway, host), m.served, info,
                bool(sv.cfg.gateway.api_key))
    _warn_exposed(sv, _gateway_host(sv), sv.cfg.gateway.api_key)
    return EXIT_OK


def _serve_standalone(args: argparse.Namespace, sv: Services, path: Path, preset: str,
                      info: ModelInfo, timeout: float, host: str | None = None) -> int:
    """Launch a standalone server for a preset and wait for it to answer."""
    try:
        sess = sv.store.launch_server(sv.cfg, str(path), preset, port=args.port, host=host)
    except (LookupError, RuntimeError, OSError) as e:
        raise CliError(f"cannot start {path.name}: {e}") from None
    if not args.no_wait:
        with Waiting(sv, f"loading {sess.name}") as w:
            actions.wait_server_ready(sess, sv.health, timeout, clock=sv.clock, sleep=sv.sleep,
                                      tick=w.tick, learn=sv.learn_log)
    sv.say(f"{'serving' if not args.no_wait else 'started'} {sess.name} on its own port "
           f"(pid {sess.pid}, log {sess.log})")
    prof = sv.cfg.profile_for(str(path))
    _serve_hint(sv, sess.urls, None, info, bool(prof.api_key))
    _warn_exposed(sv, host if host is not None else prof.host, prof.api_key)
    return EXIT_OK


def cmd_up(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl up``: start the gateway (nothing happens when it already runs).

    With ``--foreground`` the command owns the gateway: it forgets a stale state file, starts
    the router, copies its log to stdout, stops it on SIGTERM or SIGINT, and returns when the
    router exits (for a container's main process or a service manager).

    Raises:
        UsageError: With ``--foreground`` when another live gateway is running.
    """
    if args.foreground:
        return _up_foreground(args, sv)
    host = _requested_host(args)
    sv.require_binary()
    gw = sv.gateway
    with Waiting(sv, "starting the gateway") as w:
        st, started = actions.ensure_gateway(gw, clock=sv.clock, sleep=sv.sleep, tick=w.tick,
                                             host=host, learn=sv.learn_log)
    urls = ", ".join(actions.gateway_urls(gw, host))
    if not started:
        sv.say(f"gateway already running at {urls} (pid {st.pid})")
        return EXIT_OK
    count = actions.count_presets(gateway_mod.PRESETS_FILE)
    sv.say(f"gateway running at {urls} (pid {st.pid}); {count} preset{'s' * (count != 1)} "
           "written; models load on first use or with `llamactl load`")
    for problem in gw.problems:
        sv.note(f"warning: {problem}")
    _warn_exposed(sv, _gateway_host(sv), sv.cfg.gateway.api_key)
    return EXIT_OK


def _forget_stale_gateway(sv: Services) -> None:
    """Drop a ``gateway.json`` whose process is gone or is not a gateway any more.

    Args:
        sv: Services.

    Raises:
        UsageError: When a live gateway is recorded.
    """
    st = GatewayState.load()
    if st is None:
        return
    mine = st.pid in (os.getpid(), os.getppid())
    if not mine and pid_alive(st.pid) and looks_like_gateway(st.pid):
        raise UsageError(f"a gateway already runs (pid {st.pid}); `llamactl down` stops it")
    GatewayState.clear()


def _copy_log(path: Path, pos: int, out: TextIO) -> int:
    """Write what a log gained since `pos` to `out`.

    Args:
        path: The log file.
        pos: Byte offset already copied.
        out: Destination stream.

    Returns:
        The new offset (0 when the file shrank, so it is read again from the start).
    """
    try:
        size = path.stat().st_size
        if size < pos:
            pos = 0
        if size > pos:
            with path.open("rb") as fh:
                fh.seek(pos)
                chunk = fh.read(size - pos)
            out.write(chunk.decode(errors="replace"))
            out.flush()
            pos += len(chunk)
    except OSError:
        pass
    return pos


def _up_foreground(args: argparse.Namespace, sv: Services,
                   stop: threading.Event | None = None) -> int:
    """``up --foreground``: run the gateway as this process's job until a signal or its exit.

    Args:
        args: Parsed arguments (``--lan`` / ``--host``).
        sv: Services.
        stop: Set to stop the gateway; None installs SIGTERM / SIGINT handlers that set it.

    Returns:
        `EXIT_OK` after a requested stop, `EXIT_FAILURE` when the router exits on its own.

    Raises:
        UsageError: When another gateway is running.
    """
    host = _requested_host(args)
    sv.require_binary()
    _forget_stale_gateway(sv)
    if stop is None:
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
    gw = sv.gateway
    st, _ = actions.ensure_gateway(gw, clock=sv.clock, sleep=sv.sleep, host=host,
                                   learn=sv.learn_log)
    urls = ", ".join(actions.gateway_urls(gw, host))
    sv.note(f"gateway running at {urls} (pid {st.pid}); stops on SIGTERM or Ctrl-C")
    for problem in gw.problems:
        sv.note(f"warning: {problem}")
    _warn_exposed(sv, _gateway_host(sv), sv.cfg.gateway.api_key)
    log, pos = Path(st.log), st.log_offset
    while not stop.is_set():
        pos = _copy_log(log, pos, sv.out)
        if not gw.running:
            sv.note("error: the gateway exited; the end of its log is above")
            return EXIT_FAILURE
        stop.wait(FOLLOW_INTERVAL)
    sv.note("stopping the gateway and its models")
    gw.stop()
    _copy_log(log, pos, sv.out)
    return EXIT_OK


def cmd_apply(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl apply MANIFEST``: serve exactly the models a TOML manifest lists.

    Downloads missing files with ``--pull``, gives each model its alias and a planned preset
    for its intent, saves the config, and reloads a running gateway.

    Returns:
        `EXIT_OK` when every entry was planned or kept, else `EXIT_FAILURE` (the other entries
        are still applied).

    Raises:
        UsageError: For an invalid manifest or no models folder (nothing is changed).
    """
    try:
        man = manifest_mod.load(Path(args.manifest))
    except manifest_mod.ManifestError as e:
        raise UsageError(str(e)) from None
    cfg = sv.cfg
    folder = args.dir or (cfg.model_dirs[0] if cfg.model_dirs else "")
    if not folder:
        raise UsageError("no models folder: set model_dirs with `llamactl config` or pass --dir")
    models_dir = Path(folder).expanduser()
    problems: list[str] = []
    if args.pull:
        shown: dict[str, int] = {}

        def progress(done: int, total: int, name: str) -> None:
            """Print each tenth of the download once."""
            step = done * 10 // total if total else 0
            if shown.get(name, -1) < step:
                shown[name] = step
                sv.note(f"  {name}: {done / 1e9:.1f} / {total / 1e9:.1f} GB")

        problems = manifest_mod.pull(man, models_dir, token=hf.load_token(),
                                     progress=progress, say=sv.note)
    host = sv.host()

    def plan(info: ModelInfo, intent: intents.Intent) -> planner.Plan:
        """Plan an intent for a model on this host."""
        return actions.plan_for(cfg, info, host, intent, sv.calibration,
                                support=_support_check(sv, info))

    result = manifest_mod.apply(cfg, man, models_dir, info=sv.info, plan=plan,
                                prune=args.prune, force=args.force)
    cfg.save()
    if sv.gateway.running:
        try:
            sv.gateway.reload()
        except GatewayError as e:
            problems.append(f"the running gateway did not reload its presets: {e}")
    sv.emit(args.json, result.to_dict() | {"problems": problems}, render.render_apply)
    return EXIT_OK if result.ok and not problems else EXIT_FAILURE


def cmd_down(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl down``: stop the gateway and the models it runs (idempotent)."""
    if sv.gateway.stop():
        sv.say("gateway stopped (its loaded models went with it; standalone servers keep running)")
    else:
        sv.say("gateway was not running")
    return EXIT_OK


def cmd_config(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl config``: show the gateway and planning settings, or change them.

    ``KEY=VALUE`` pairs are validated together and saved; ``--new-api-key`` generates a key,
    saves it and prints it once (it is masked everywhere else).

    Raises:
        UsageError: For a malformed pair, an unknown key or a bad value (nothing is saved).
    """
    try:
        pairs = [cfgedit.split_pair(p) for p in args.pairs]
    except cfgedit.ConfigError as e:
        raise UsageError(str(e)) from None
    cfg = sv.cfg
    new_key = ""
    if args.new_api_key:
        if any(k == "gateway.api_key" for k, _ in pairs):
            raise UsageError("give gateway.api_key=VALUE or --new-api-key, not both")
        new_key = network.new_api_key()
        pairs.append(("gateway.api_key", new_key))
    if pairs:
        try:
            changed = cfgedit.apply(cfg, pairs)
        except cfgedit.ConfigError as e:
            raise UsageError(str(e)) from None
        if changed:
            cfg.save()
            sv.note("saved " + ", ".join(k.name for k in changed))
            stale = [k.name for k in changed if k.restart]
            if stale and sv.gateway.running:
                sv.note(f"the running gateway keeps its old {', '.join(stale)} until you run "
                        "`llamactl down` and `llamactl up`")
        else:
            sv.note("nothing changed")
    data = cfgedit.show(cfg)
    if new_key:
        data["new_api_key"] = new_key
    if args.json:
        sv.emit(True, data, render.render_config)
        return EXIT_OK
    sv.say(render.render_config(data, sv.style))
    if new_key:
        sv.say("")
        sv.say(f"new API key (saved; shown only now): {new_key}")
    return EXIT_OK


def _engine_name(args: argparse.Namespace) -> str:
    """The NAME argument of an ``engines`` action, checked against `engines.KNOWN`.

    Raises:
        UsageError: When NAME is missing or not a known engine.
    """
    name = getattr(args, "name", None)
    if not name:
        raise UsageError(f"engines {args.action} needs a NAME")
    if name not in engines_mod.KNOWN:
        raise UsageError(f"unknown engine '{name}' "
                         f"(known: {', '.join(engines_mod.KNOWN)})")
    return name


def _engine_key(args: argparse.Namespace, name: str, sv: Services) -> int:
    """``engines key NAME [--clear]``: store or remove an engine API key, never echoing it."""
    if args.clear:
        sv.say(f"key cleared for {name}" if credentials.clear_key(name)
               else f"no key for {name}")
        return EXIT_OK
    key = (getpass.getpass(f"API key for {name}: ") if sv.tty()
           else sys.stdin.readline()).strip()
    if not key:
        raise UsageError("no key given")
    credentials.set_key(name, key)
    sv.say(f"key stored for {name}")
    return EXIT_OK


def _dep_runner(sv: Services, plan: installer.InstallPlan) -> "Callable | None":
    """How `execute` runs the plan's apt commands, or None when sudo cannot ask.

    On a TTY the stream runner inherits the terminal, so sudo prompts for the
    password itself; off a TTY only passwordless sudo works.
    """
    if not plan.packages:
        return None
    if sv.tty():
        return sv.stream
    r = sv.run(["sudo", "-n", "true"], capture_output=True, text=True)
    return sv.stream if getattr(r, "returncode", 1) == 0 else None


def _engines_install(args: argparse.Namespace, sv: Services,
                     recipe: recipes.Recipe, serving: bool) -> int:
    """``engines install``: plan, confirm, download/build, activate."""
    try:
        plan = installer.plan_install(
            sv.cfg, recipe, version=args.version or "", backend=args.backend or "",
            from_source=args.from_source, serving=serving, http=sv.http, host=sv.host(),
            run=sv.run)
    except installer.InstallError as e:
        raise CliError(str(e)) from None
    for line in plan.lines():
        sv.say(line)
    if not args.yes and not sv.tty():
        sv.note("stdin is not a terminal; pass --yes to install")
        return EXIT_FAILURE
    if not args.yes and not sv.confirm(f"Install {recipe.name} {plan.version}?"):
        sv.say("  skipped")
        return EXIT_OK
    change = plan.config_change
    accept = args.yes or bool(
        change and change.ask and sv.tty()
        and sv.confirm(f"Point {change.field} at the llamactl install?"))
    dep_run = _dep_runner(sv, plan)
    if plan.packages and dep_run is None:
        sv.note("install the system packages first: sudo apt-get install -y "
                + " ".join(plan.packages))
        return EXIT_FAILURE
    try:
        done = installer.execute(plan, sv.cfg, http=sv.http, run=sv.run,
                                 stream=sv.stream, progress=sv.say, accept_config=accept,
                                 dep_runner=dep_run)
    except installer.InstallError as e:
        raise CliError(str(e)) from None
    sv.say(f"{recipe.name} {done.version} installed"
           + ("" if done.current else f"; activate it with "
              f"`llamactl engines use {recipe.name} {done.version}`"))
    return EXIT_OK


def _engines_versions(args: argparse.Namespace, sv: Services,
                      recipe: recipes.Recipe) -> int:
    """``engines versions``: installed versions plus the newest available tag."""
    installed = installer.installed_versions(recipe.name)
    backend = installer.default_backend(recipe, sv.host(), sv.run)
    newest = installer.newest_version(sv.http, recipe, backend=backend)
    data = {"name": recipe.name, "newest": newest,
            "installed": [{"version": v.version, "method": v.method, "backend": v.backend,
                           "path": str(v.path), "current": v.current, "pinned": v.pinned}
                          for v in installed]}
    if args.json:
        sv.emit(True, data, lambda d, s: "")
        return EXIT_OK
    for v in installed:
        marks = [m for m, on in (("current", v.current), ("pinned", v.pinned)) if on]
        sv.say(f"  {v.version} ({v.method}, {v.backend})"
               + (f"  [{', '.join(marks)}]" if marks else ""))
    sv.say(f"newest available: {newest}" if newest else
           "newest available: could not check (github unreachable)")
    if not installed:
        sv.say(f"  nothing installed; `llamactl engines install {recipe.name}` installs one")
    return EXIT_OK


def _engines_manage(args: argparse.Namespace, name: str, sv: Services) -> int:
    """The install/versions/use/uninstall engines actions (SPEC 22.12)."""
    recipe = recipes.RECIPES.get(name)
    if recipe is None:
        raise CliError(f"cannot install {name} with llamactl "
                       f"(installable: {', '.join(recipes.RECIPES)})")
    if args.action != "install" and (args.backend or args.from_source):
        raise UsageError("--backend/--from-source only apply to `engines install`")
    if args.action not in ("install", "uninstall") and args.version:
        raise UsageError("--version only applies to `engines install` and `uninstall`")
    serving = sv.gateway.running or any(s.alive for s in sv.store.sessions)
    if args.action == "install":
        return _engines_install(args, sv, recipe, serving)
    if args.action == "versions":
        return _engines_versions(args, sv, recipe)
    try:
        if args.action == "use":
            version = args.target
            if not version:
                raise UsageError("engines use NAME VERSION needs a version")
            done = installer.use_version(name, version, serving)
            sv.say(f"{name} {done.version} is now current")
            return EXIT_OK
        plan = installer.plan_uninstall(name, sv.cfg, args.version or "")
        for line in plan.lines():
            sv.say(line)
        if not args.yes and not sv.tty():
            sv.note("stdin is not a terminal; pass --yes to uninstall")
            return EXIT_FAILURE
        if not args.yes and not sv.confirm(f"Remove {name}? "):
            sv.say("  skipped")
            return EXIT_OK
        installer.uninstall(plan, sv.cfg, serving=serving)
        sv.say(f"{name} removed")
        return EXIT_OK
    except installer.InstallError as e:
        raise CliError(str(e)) from None


def cmd_engines(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl engines``: detected engines, or enable/disable/key/install for one."""
    if args.action is None:
        if args.clear:
            raise UsageError("--clear only applies to `engines key`")
        sv.emit(args.json, report.engines_data(sv.engine_statuses, sv.cfg),
                render.render_engines)
        return EXIT_OK
    name = _engine_name(args)
    if args.action == "key":
        return _engine_key(args, name, sv)
    if args.clear:
        raise UsageError("--clear only applies to `engines key`")
    if args.action in ("install", "versions", "use", "uninstall"):
        return _engines_manage(args, name, sv)
    if args.action == "disable" and name == engines_mod.llamacpp.NAME:
        raise UsageError("llama.cpp is always enabled")
    sv.cfg.engines.setdefault(name, EngineSettings()).enabled = \
        args.action == "enable"
    sv.cfg.save()
    sv.say(f"{name} {args.action}d")
    return EXIT_OK


def cmd_ps(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl ps``: the gateway with its models, and standalone or attached servers."""
    gw = sv.gateway
    status = gw.status()
    models, error = None, ""
    residents: dict[str, dict] = {}
    if status.running:
        try:
            models = gw.models()
        except GatewayError as e:
            error = str(e)
        if models is not None:
            read_residency = getattr(gw, "residency", None)
            if read_residency is not None:
                try:
                    residents = {r["served"]: r for r in read_residency()}
                except GatewayError:
                    pass                    # residency is best-effort display data
    state = gw.state
    sessions = list(sv.store.sessions)
    states = {s.id: sv.health(s.url) for s in sessions}
    used: dict[str, usage_mod.Usage] = {}
    if status.running or sessions:
        probe, estimate = sv.probe, _usage_estimator(sv)
        usage_mod.served_usage(probe, status, models, sessions, estimate)   # prime CPU baselines
        sv.sleep(usage_mod.CPU_SAMPLE)
        used = usage_mod.served_usage(probe, status, models, sessions, estimate)
    data = report.ps_data(status, models, error, sessions, states, sv.now(),
                          state.started if state else 0.0, usage=used,
                          residency=residents)
    sv.emit(args.json, data, render.render_ps)
    return EXIT_OK


def cmd_stats(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl stats``: what the gateway served, by user, model, day, endpoint or engine."""
    cutoff = 0.0 if args.since <= 0 else sv.now() - args.since * 86400
    records = list(metrics_mod.read(metrics_mod.REQUESTS_FILE, cutoff))
    sv.emit(args.json, report.stats_data(records, args.by, args.since),
            render.render_stats)
    return EXIT_OK


def _stack_inputs(sv: Services) -> tuple[dict[str, ModelInfo],
                                       dict[str, support_mod.ArchSupport]]:
    """Readable models by path plus each one's architecture support check."""
    aliases = sv.aliases()
    infos: dict[str, ModelInfo] = {}
    checks: dict[str, support_mod.ArchSupport] = {}
    for path in sorted(sv.models(), key=lambda p: aliases[p]):
        try:
            info = sv.info(path)
        except GGUFError:
            continue
        infos[str(path)] = info
        checks[str(path)] = _support_check(sv, info)
    if _maybe_refresh(sv, checks.values()):
        for path, info in infos.items():
            if checks[path].status not in (support_mod.Support.OK, support_mod.Support.UNKNOWN):
                checks[path] = _support_check(sv, info)
    return infos, checks


def _stack_report(args: argparse.Namespace, sv: Services,
                  inputs: tuple[dict[str, ModelInfo],
                                dict[str, support_mod.ArchSupport]] | None = None
                  ) -> "stack.StackReport":
    """Evaluate the library for an agent stack.

    Args:
        args: ``--model``/``--decision``/``--intent``/``--decision-intent`` filters.
        sv: Services (models, headers, support checks, host, calibration).
        inputs: Precomputed (models, support checks) from ` _stack_inputs` when the
            caller needs them too.

    Returns:
        The recommendation.

    Raises:
        UsageError: On an unknown intent or an unresolvable forced model.
    """
    cfg = sv.cfg
    infos, checks = inputs if inputs is not None else _stack_inputs(sv)
    try:
        return stack.recommend(infos, cfg, sv.host(), sv.calibration, checks,
                               llm_intent=args.intent,
                               decision_intent=args.decision_intent,
                               llm=str(sv.resolve(args.model)) if args.model else None,
                               decision=(str(sv.resolve(args.decision)) if args.decision
                                         else None))
    except LookupError as e:
        raise UsageError(str(e)) from None


def _stack_goals(cfg: Config, member: "stack.StackMember",
                 benchmark: str | None, latency_ms: float | None = None) -> TuningGoals:
    """A stack member's tuning goals, with ``--benchmark``/``--max-latency-ms`` applied.

    Args:
        cfg: Configuration holding model presets.
        member: The member being tuned.
        benchmark: Optional workload suite override.
        latency_ms: Optional latency limit; applies to decision members only.

    Returns:
        The member's saved or intent-default goals with the overrides applied.
    """
    goals = actions.tuning_goals(cfg, member.model, member.intent.key)
    try:
        if latency_ms is not None and member.intent.key in stack.DECISION_INTENTS:
            goals = replace(goals, max_latency_ms=latency_ms)
        return replace(goals, benchmark=benchmark) if benchmark else goals
    except ValueError as e:
        raise UsageError(str(e)) from None


def _stack_pick(args: argparse.Namespace, sv: Services, rep: "stack.StackReport",
                infos: dict[str, ModelInfo],
                checks: dict[str, support_mod.ArchSupport]) -> "stack.StackChoice | None":
    """Walk the user through picking an LLM and a System One model; None on cancel.

    ``c`` at either prompt lists the viable pairs (best first) to pick directly;
    a pair that cannot stay resident is explained and the pick repeats.

    Args:
        args: ``--model``/``--decision`` pre-answer a step; ``--intent`` and
            ``--decision-intent`` shape the plans.
        sv: Services (asks on the message stream).
        rep: The library-wide recommendation (its ``considered`` fills compare).
        infos: Models by path.
        checks: Support checks by path.

    Returns:
        The picked pair carrying co-resident plans, or None.

    Raises:
        UsageError: On a forced model that cannot fill its role, or a forced pair
            that cannot stay resident.
    """
    cfg, host = sv.cfg, sv.host()
    intent = intents.by_key[args.intent]
    aliases = sv.aliases()

    def alias_of(path: str) -> str:
        return aliases.get(Path(path), Path(path).stem)

    def mark(path: str) -> str:
        ent = cfg.models.get(path)
        return "new" if not (ent and ent.presets) else f"has {len(ent.presets)} preset(s)"

    llms, ds = stack.candidates(infos, intent, checks)
    if not llms:
        return None

    def compare() -> "stack.StackChoice | None":
        if not rep.considered:
            sv.note("  (no viable pair on this host)")
            return None
        sv.note("viable pairs, best first:")
        for i, c in enumerate(rep.considered, 1):
            names = " + ".join(f"{alias_of(m.model)}{PRESET_SEP}{m.intent.key}"
                               for m in c.members())
            sv.note(f"  {i}) {names}  ~{c.combined / 1e9:.1f} GB")
        ans = sv.ask("pair number (empty = back): ").lower()
        if not ans:
            return None
        try:
            return rep.considered[int(ans) - 1]
        except (ValueError, IndexError):
            sv.note("  not a pair number")
            return None

    def menu(title: str, options: list[tuple[str, ModelInfo]], extra: str) -> str:
        sv.note(title)
        for i, (path, info) in enumerate(options, 1):
            sv.note(f"  {i}) {alias_of(path)}  {info.size / 1e9:.1f} GB  ({mark(path)})")
        sv.note(extra)
        return sv.ask("> ").lower()

    llm: tuple[str, ModelInfo] | None = None
    if args.model:
        want = str(sv.resolve(args.model))
        llm = next((c for c in llms if c[0] == want), None)
        if llm is None:
            raise UsageError(f"{args.model} is not usable as the stack LLM")
    step = "decision" if llm is not None else "llm"
    while True:
        if step == "llm":
            ans = menu(f"pick the stack LLM (tuned for '{intent.key}'):", llms,
                       "  c) compare viable pairs   q) cancel")
            if ans in ("q", ""):
                return None
            if ans == "c":
                if picked := compare():
                    return picked
                continue
            try:
                llm = llms[int(ans) - 1]
            except (ValueError, IndexError):
                sv.note("  not a number")
                continue
            step = "decision"
            continue
        dec: tuple[str, ModelInfo] | None = None
        forced = args.decision is not None
        if forced:
            want = str(sv.resolve(args.decision))
            dec = next((c for c in ds if c[0] == want), None)
            if dec is None:
                raise UsageError(f"{args.decision} is not a System One (decision) model")
        else:
            ans = menu("pick the System One model:", ds,
                       "  n) no decision model   b) back   c) compare   q) cancel")
            if ans in ("q", ""):
                return None
            if ans == "b":
                step = "llm"
                continue
            if ans == "c":
                if picked := compare():
                    return picked
                continue
            if ans != "n":
                try:
                    dec = ds[int(ans) - 1]
                except (ValueError, IndexError):
                    sv.note("  not a number")
                    continue
        choice = stack.evaluate(intent, llm, dec, cfg, host, sv.calibration, checks,
                                decision_intent=args.decision_intent)
        if choice is not None:
            return choice
        lp = stack.solo_plan(intent, llm[1], host, cfg, sv.calibration, checks.get(llm[0]))
        sv.note(f"  cannot stay loaded together: {alias_of(llm[0])} alone is "
                f"{lp.verdict} ~{lp.budget.total() / 1e9:.1f} GB")
        if dec is not None:
            dintent = intents.by_key[args.decision_intent or "decision"]
            dp = stack.solo_plan(dintent, dec[1], host, cfg, sv.calibration,
                                 checks.get(dec[0]))
            sv.note(f"  {alias_of(dec[0])} alone is {dp.verdict} "
                    f"~{dp.budget.total() / 1e9:.1f} GB")
        if forced:
            raise UsageError(f"{args.model or llm[0]} and {args.decision} cannot stay "
                             "loaded together on this host")


def _stack_followup(args: argparse.Namespace, sv: Services,
                    choice: "stack.StackChoice") -> None:
    """After an interactive pick: offer to save the pair as a preset and run it."""
    if args.save:
        return                          # --save already recorded it
    name = sv.ask("save as a stack preset? name (empty = skip): ")
    if not name:
        return
    try:
        actions.save_stack(sv.cfg, choice, name)
    except (ActionError, OSError) as e:
        sv.note(f"cannot save the stack preset: {e}")
        return
    sv.note(f"stack preset '{name}' saved")
    if sv.confirm(f"run '{name}' now? only its models will be served"):
        _stack_run(sv, name)


def _stack_run(sv: Services, name: str) -> bool:
    """Activate a stack preset and reload a running gateway; returns success."""
    cfg = sv.cfg
    try:
        sel = actions.run_stack(cfg, name)
    except ActionError as e:
        sv.note(f"cannot run the stack preset: {e}")
        return False
    if sv.gateway.running:
        try:
            sv.gateway.reload()
        except GatewayError as e:
            sv.note(f"stack '{name}' active, but the gateway reload failed: {e}")
            return True
    sv.note(f"stack preset '{name}' active: only {' + '.join(sel.served_names(cfg))} "
            f"is served (models_max {cfg.gateway.models_max}); "
            "`llamactl stack --off` serves everything again")
    return True


def _stack_use(args: argparse.Namespace, sv: Services) -> int:
    """``stack --use NAME``: activate a saved stack preset (restricted serving)."""
    if not _stack_run(sv, args.use):
        raise CliError(f"stack preset '{args.use}' was not activated")
    return EXIT_OK


def _stack_off(args: argparse.Namespace, sv: Services) -> int:
    """``stack --off``: lift the stack restriction; every preset is served again."""
    cfg = sv.cfg
    name = actions.stop_stack(cfg)
    if not name:
        sv.note("no stack preset is active")
        return EXIT_OK
    if sv.gateway.running:
        try:
            sv.gateway.reload()
        except GatewayError as e:
            sv.note(f"stack '{name}' off, but the gateway reload failed: {e}")
            return EXIT_OK
    sv.note(f"stack preset '{name}' deactivated; all presets are served again")
    return EXIT_OK


def _stack_presets_list(args: argparse.Namespace, sv: Services) -> int:
    """``stack --presets``: list the saved stack presets."""
    cfg = sv.cfg
    data = {"presets": {name: {"members": list(sel.served_names(cfg)),
                               "active": name == cfg.active_stack}
                        for name, sel in sorted(cfg.stacks.items())},
            "active_stack": cfg.active_stack}
    sv.emit(args.json, data, render.render_stack_presets)
    return EXIT_OK


def cmd_stack(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl stack``: pick an LLM + System One pair; ``--run``/``--yes`` tune it."""
    cfg = sv.cfg
    if args.presets:
        return _stack_presets_list(args, sv)
    if args.off:
        return _stack_off(args, sv)
    if args.use:
        return _stack_use(args, sv)
    if args.run or args.yes:
        sv.fresh_host()
    inputs = _stack_inputs(sv)
    rep = _stack_report(args, sv, inputs)
    interactive = (sv.tty() and not args.json and not args.yes
                   and not (args.model and args.decision))
    if interactive:
        picked = _stack_pick(args, sv, rep, *inputs)
        if picked is not None:
            rep = stack.StackReport(picked, rep.considered, rep.notes)
    data = report.stack_data(cfg, rep, sv.host())
    if not (args.run or args.yes):
        if args.save and rep.choice is not None:
            _stack_save_flag(sv, rep.choice, args.save, data)
        sv.emit(args.json, data, render.render_stack)
        if rep.choice is not None and not args.json:
            if interactive:
                _stack_followup(args, sv, rep.choice)
            else:
                sv.note("use --run to benchmark both members, --yes to tune and save "
                        "the stack, --save NAME to keep it as a preset")
        return EXIT_OK if rep.choice is not None else EXIT_FAILURE
    if rep.choice is None:
        sv.emit(args.json, data, render.render_stack)
        return EXIT_FAILURE
    sv.require_binary()
    choice = rep.choice
    host, aliases = sv.host(), sv.aliases()
    results: dict[str, tuner.TuneResult] = {}
    saved = False
    for member in choice.members():
        which = "llm" if member is choice.llm else "decision"
        mhost = stack.member_host(host, choice, which, cfg.headroom_pct)
        alias = aliases.get(Path(member.model), Path(member.model).stem)
        goals = _stack_goals(cfg, member, args.benchmark, args.max_latency_ms)
        base, source = actions.tuning_profile(cfg, member.info, mhost, member.intent,
                                              sv.calibration, goals=goals)
        if base.ctx_size <= 0 or base.parallel <= 0:
            raise CliError(f"cannot tune {alias}: the plan has no explicit context/slots")
        policy = TuningPolicy(batches=member.info.is_decision)
        if refusal := actions.tune_refusal(cfg, member.model, member.intent.key,
                                           base=base, policy=policy):
            raise CliError(f"cannot tune {alias}: {refusal}")
        partner = "its partner's memory is reserved" if choice.decision else \
                  "no partner reserved"
        if note := slow_prompt_note(member.info, base, goals.benchmark):
            sv.note(f"{alias}: {note} (--benchmark quick).")
        lat = (f"; latency <= {goals.max_latency_ms:g} ms"
               if member.intent.key in stack.DECISION_INTENTS and goals.max_latency_ms
               else "")
        sv.note(f"tuning {alias} for {member.intent.key} ({source}; {partner}{lat}): up to "
                f"{args.trials} trials, each launches llama-server (Ctrl-C cancels)")
        try:
            outcome = actions.run_tune(cfg, member.info, mhost, member.intent, sv.runner(),
                                       sv.calibration, sv.gateway, trials=args.trials,
                                       force=args.force,
                                       progress=lambda e: sv.note(report.event_line(e)),
                                       goals=goals, save=False, base=base, policy=policy)
        except ActionError as e:
            raise CliError(f"cannot tune {alias}: {e}; --force tries anyway") from None
        actions.record_tune(outcome.result, sv.calibration)
        results[which] = outcome.result
        if not outcome.result.ok or outcome.result.cancelled:
            break
    ok = len(results) == len(choice.members()) and all(
        r.ok and not r.cancelled for r in results.values())
    if ok and (args.yes or (not args.json and sv.tty() and sv.confirm(
            "Save both presets as the stack and activate them?"))):
        for member in choice.members():
            which = "llm" if member is choice.llm else "decision"
            actions.apply_tune(cfg, member.info, results[which], sv.calibration,
                               goals=_stack_goals(cfg, member, args.benchmark,
                                                  args.max_latency_ms), record=False)
        actions.apply_stack(cfg, choice)
        saved = True
        if sv.gateway.running:
            try:
                sv.gateway.reload()
            except GatewayError as e:
                sv.note(f"Saved, but gateway reload failed: {e}")
    for member in choice.members():
        which = "llm" if member is choice.llm else "decision"
        if which in results:
            data["choice"][which]["tune"] = report.tune_data(
                data["choice"][which]["alias"], results[which], False, 1.0)
    data.update(saved=saved, ok=ok)
    if ok and args.save:
        _stack_save_flag(sv, choice, args.save, data)
    sv.emit(args.json, data, render.render_stack)
    if saved:
        names = cfg.stack.served_names(cfg) if cfg.stack else ()
        sv.note(f"stack saved: {' + '.join(names)}; the gateway keeps "
                f"{cfg.gateway.models_max} models loaded")
    elif ok and not args.json:
        sv.note("Stack not saved; run again with --yes to accept in noninteractive runs.")
    if interactive and ok:
        _stack_followup(args, sv, choice)
    return EXIT_OK if ok else EXIT_FAILURE


def _stack_save_flag(sv: Services, choice: "stack.StackChoice", name: str,
                     data: dict) -> None:
    """``--save NAME``: record the pair as a named stack preset and reload the INI.

    Args:
        sv: Services.
        choice: The pair to record.
        name: Preset name.
        data: The report dict emitted to the user (gets ``saved_preset``).

    Raises:
        CliError: When the preset cannot be saved.
    """
    try:
        actions.save_stack(sv.cfg, choice, name)
    except (ActionError, OSError) as e:
        raise CliError(f"cannot save the stack preset: {e}") from e
    try:
        sv.gateway.reload()
    except GatewayError as e:
        sv.note(f"preset saved, but the gateway reload failed: {e}")
    data["saved_preset"] = name


def _usage_estimator(sv: Services) -> Callable[[str], tuple[int | None, str]]:
    """`usage.estimator` bound to the service's config, host, calibration and GGUF cache."""
    def info_for(path: str) -> ModelInfo | None:
        try:
            return sv.info(Path(path))
        except (GGUFError, OSError):
            return None
    return usage_mod.estimator(sv.cfg, sv.host(), sv.calibration, info_for)


def _require_gateway(sv: Services) -> list[str]:
    """Model ids of the running gateway.

    Raises:
        CliError: When the gateway is not running.
    """
    if not sv.gateway.running:
        raise CliError("the gateway is not running; start it with `llamactl up` "
                       "(or `llamactl serve MODEL`)")
    return [m.name for m in sv.gateway.models()]


def _served_names(sv: Services) -> list[str]:
    """Every id the gateway serves: router names plus engine-prefixed ones."""
    names = _require_gateway(sv)
    served = getattr(sv.gateway, "served_names", None)   # older test doubles lack it
    if served is None:
        return names
    try:
        return names + [n for n in served() if n not in names]
    except GatewayError:
        return names


def cmd_load(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl load NAME``: ask the gateway to load a model and wait until it has."""
    name = _match(args.name, _served_names(sv), "gateway model")
    if "/" in name:
        sv.gateway.load(name)       # the control action waits for the upstream's /health
        sv.say(f"{name} is loaded")
        return EXIT_OK
    if why := _blocked_reason(sv, name):
        raise CliError(f"cannot load {name}: {why}")
    current = next(m for m in sv.gateway.models() if m.name == name)
    if current.state in (gateway_mod.LOADED, gateway_mod.SLEEPING):
        sv.say(f"{name} is already {current.state}")
        return EXIT_OK
    if current.state != gateway_mod.LOADING:
        sv.gateway.load(name)
    if not args.no_wait:
        with Waiting(sv, f"loading {name}") as w:
            actions.wait_loaded(sv.gateway, name, _load_timeout(_model_size(sv, name)),
                                clock=sv.clock, sleep=sv.sleep, tick=w.tick,
                                learn=sv.learn_log)
    sv.say(f"{name} is {'loading' if args.no_wait else 'loaded'}")
    return EXIT_OK


def cmd_unload(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl unload NAME``: ask the gateway to unload a model."""
    name = _match(args.name, _served_names(sv), "gateway model")
    sv.gateway.unload(name)
    if "/" in name:
        sv.say(f"{name} unloaded")  # a managed upstream stops synchronously
        return EXIT_OK
    if actions.wait_unloaded(sv.gateway, name, UNLOAD_TIMEOUT, clock=sv.clock, sleep=sv.sleep):
        sv.say(f"{name} unloaded")
    else:
        sv.say(f"{name}: unload requested, but the gateway still lists it as running")
    return EXIT_OK


def cmd_stop(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl stop NAME | --all``: stop standalone servers; the gateway is never touched."""
    if args.all == bool(args.name):
        raise UsageError("give a server NAME or --all")
    sessions = list(sv.store.sessions)
    if args.name == GATEWAY_LOG:
        raise UsageError("that is the gateway; stop it with `llamactl down`")
    targets = sessions if args.all else [_find_session(args.name, sessions)]
    for s in targets:
        sv.store.stop(s)
        sv.say(f"{'detached' if s.external else 'stopped'} {s.id}")
    if not targets:
        sv.say("no standalone or attached servers")
    if sv.gateway.running:
        sv.say("the gateway was not touched; stop it with `llamactl down`")
    return EXIT_OK


def tail_lines(path: Path, count: int, block: int = 65536) -> list[str]:
    """The last `count` lines of a file, reading from its end.

    Args:
        path: File to read.
        count: Number of lines wanted (0 gives none).
        block: Bytes read per step.

    Returns:
        The lines without line breaks.

    Raises:
        OSError: When the file cannot be read.
    """
    if count <= 0:
        return []
    with path.open("rb") as fh:
        end = fh.seek(0, 2)
        data, pos = b"", end
        while pos > 0 and data.count(b"\n") <= count:
            pos = max(0, pos - block)
            fh.seek(pos)
            data = fh.read(min(block, end - pos)) + data
    return data.decode(errors="replace").splitlines()[-count:]


def _log_path(name: str, sv: Services) -> Path:
    """File behind a log NAME: ``gateway``, or a standalone session's id or name.

    Raises:
        UsageError: Unknown server name.
        CliError: No log file for it.
    """
    if name == GATEWAY_LOG:
        st = sv.gateway.state
        path = Path(st.log) if st and st.log else gateway_mod.LOG_DIR / gateway_mod.LOG_NAME
    else:
        sess = _find_session(name, sv.store.sessions)
        if sess.external or not sess.log:
            raise CliError(f"'{sess.name}' is an attached server; llamactl has no log for it")
        path = Path(sess.log)
    if not path.is_file():
        raise CliError(f"no log at {path}")
    return path


def cmd_logs(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl logs NAME``: print the end of a log; ``-f`` follows it until Ctrl-C."""
    path = _log_path(args.name, sv)
    for line in tail_lines(path, args.lines):
        sv.say(line)
    if not args.follow:
        return EXIT_OK
    try:
        sv.out.flush()
        pos = path.stat().st_size
        while True:
            sv.sleep(FOLLOW_INTERVAL)
            size = path.stat().st_size
            if size < pos:                  # truncated or replaced: start over
                pos = 0
            if size > pos:
                with path.open("rb") as fh:
                    fh.seek(pos)
                    chunk = fh.read(size - pos)
                pos += len(chunk)
                sv.out.write(chunk.decode(errors="replace"))
                sv.out.flush()
    except KeyboardInterrupt:
        return EXIT_OK
    except OSError as e:
        raise CliError(f"cannot follow {path}: {e}") from None


# --------------------------------------------------------------------------- update

def _stream(argv: list[str]) -> int:
    """Run a long command with its output on the terminal; return the exit code."""
    return subprocess.run(argv).returncode


def _confirm(question: str) -> bool:
    """Prompt ``<question> [y/N]`` on stdin; False on EOF or a non-y answer."""
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _ask(prompt: str) -> str:
    """Write `prompt` on the message stream and read one answer line; "" on EOF."""
    sys.stderr.write(prompt)
    sys.stderr.flush()
    return sys.stdin.readline().strip()


def _update_part(args: argparse.Namespace, sv: Services, lines: list[str],
                 steps: list[update_mod.Step], question: str) -> str:
    """Print one part's report, list its steps and run them unless told not to.

    Args:
        args: Parsed arguments (``--check``, ``--yes``).
        sv: Services.
        lines: The report lines.
        steps: The planned commands.
        question: The [y/N] question.

    Returns:
        ``ok`` when every step ran, ``failed`` when one failed, ``skipped`` when nothing
        ran (no steps, ``--check``, no TTY or a declined prompt).
    """
    for line in lines:
        sv.say(line)
    if not steps:
        return "skipped"
    for s in steps:
        sv.say(f"  $ {' '.join(s.argv)}")
    if args.check:
        return "skipped"
    if not args.yes and not sv.tty():
        sv.note("stdin is not a terminal; pass --yes to apply these steps")
        return "skipped"
    if not args.yes and not sv.confirm(question):
        sv.say("  skipped")
        return "skipped"
    return "ok" if update_mod.apply_steps(sv.run, sv.stream, steps, sv.say, sv.note) else "failed"


def _update_engines(args: argparse.Namespace, sv: Services) -> str:
    """The engines part of ``llamactl update``: llamactl-installed engines only.

    One report line per installed recipe; an offered update plans with the current
    manifest's method and backend and runs through `installer.execute`.

    Args:
        args: Parsed arguments (``--check``, ``--yes``).
        sv: Services.

    Returns:
        ``ok``, ``failed`` or ``skipped`` like `_update_part`.
    """
    try:
        updates = installer.plan_engine_updates(
            sv.cfg, http=sv.http, run=sv.run, host=sv.host(),
            serving=sv.gateway.running or any(s.alive for s in sv.store.sessions))
    except installer.InstallError as e:
        sv.note(str(e))
        return "failed"
    failed = False
    ran = False
    for u in updates:
        sv.say(u.line)
        if u.plan is None:
            continue
        for line in u.plan.lines():
            sv.say(f"  {line}")
        if args.check:
            continue
        if not args.yes and not sv.tty():
            sv.note("stdin is not a terminal; pass --yes to install updates")
            continue
        if not args.yes and not sv.confirm(f"Update {u.name}?"):
            sv.say("  skipped")
            continue
        ran = True
        try:
            installer.execute(u.plan, sv.cfg, http=sv.http, run=sv.run,
                              stream=sv.stream, progress=sv.say, accept_config=True)
        except installer.InstallError as e:
            sv.note(f"  failed: {e}")
            failed = True
    return "failed" if failed else ("ok" if ran else "skipped")


def cmd_update(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl update``: report what is pending, then pull and rebuild (asks first)."""
    parts = {args.only} if args.only else {"llamactl", "llama.cpp", "engines"}
    failed = False
    if "llamactl" in parts:
        src, by_uv = update_mod.llamactl_source(sv.run)
        st = update_mod.repo_status(src, sv.run) if src is not None else None
        lines, steps, question = update_mod.plan_llamactl(st, by_uv)
        outcome = _update_part(args, sv, lines, steps, question)
        if outcome == "ok":
            sv.say("llamactl updated; restart llamactl to use the new version")
        failed = outcome == "failed"
    if "llama.cpp" in parts:
        found = update_mod.llama_source(sv.cfg.bin_dir)
        if found is None:
            sv.say(update_mod.no_source_line(sv.cfg.bin_dir))
        else:
            src, build_dir = found
            st = update_mod.repo_status(src, sv.run)
            built = update_mod.built_commit(sv.build())
            serving = sv.gateway.running or any(s.alive for s in sv.store.sessions)
            lines, steps, question = update_mod.plan_llama(st, build_dir, built, serving)
            outcome = _update_part(args, sv, lines, steps, question)
            if outcome == "ok":
                sv.say(f"llama-server is now "
                       f"{update_mod.new_version(sv.run, sv.cfg.bin_dir)}")
                sv.say("tuned presets are now stale; Home suggests re-tuning; architecture "
                       "checks pick up the new build automatically")
            failed |= outcome == "failed"
    if "engines" in parts:
        failed |= _update_engines(args, sv) == "failed"
    return EXIT_FAILURE if failed else EXIT_OK


# --------------------------------------------------------------------------- docs

def _docs_root() -> Path:
    """The bundled documentation site inside the installed package."""
    return Path(__file__).resolve().parent / "site"


class _DocsHandler(SimpleHTTPRequestHandler):
    """Serves the bundled site without a log line per request."""

    def log_message(self, format: str, *args: object) -> None:
        """Stay quiet: ``llamactl docs`` announces its URL and nothing else."""


def _docs_server(host: str, port: int) -> ThreadingHTTPServer:
    """Bind the docs server; raises CliError when the address cannot be taken.

    Args:
        host: Listen address.
        port: Port, or 0 for a free one chosen by the OS.

    Returns:
        A bound (not yet serving) HTTP server whose ``serve_forever`` the caller runs.

    Raises:
        CliError: When the site is missing or the bind fails.
    """
    root = _docs_root()
    if not (root / "index.html").is_file():
        raise CliError("the bundled docs site is missing from this install")
    try:
        return ThreadingHTTPServer((host, port), partial(_DocsHandler, directory=str(root)))
    except OSError as e:
        raise CliError(f"cannot serve the docs on {host}:{port}: {e}") from e


def cmd_docs(args: argparse.Namespace, sv: Services) -> int:
    """``llamactl docs``: serve the bundled documentation site, or ``--search`` it in the terminal."""
    if args.search:
        sv.say(advisor.search_docs(args.search, advisor.llamactl_docs()))
        return EXIT_OK
    host = _requested_host(args) or "127.0.0.1"
    httpd = _docs_server(host, args.port)
    port = httpd.server_address[1]
    url = f"http://127.0.0.1:{port}" if host == network.WILDCARD else f"http://{host}:{port}"
    if host == network.WILDCARD:
        sv.say(f"docs listening on {network.WILDCARD}:{port} "
               f"(open {url} on this machine; Ctrl-C to stop)")
    else:
        sv.say(f"docs at {url} (Ctrl-C to stop)")
    if not args.no_browser and sv.tty():
        with suppress(Exception):
            webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        sv.note("docs server stopped")
    finally:
        httpd.server_close()
    return EXIT_OK


# --------------------------------------------------------------------------- parser

def _positive(text: str) -> int:
    """argparse type: an integer of at least 1."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def _version() -> str:
    """Installed package version, or "unknown"."""
    try:
        return metadata.version("llama-tui")
    except metadata.PackageNotFoundError:
        return "unknown"


def _add_bind(sp: argparse.ArgumentParser) -> None:
    """Add ``--lan`` / ``--host`` (mutually exclusive) to a subcommand."""
    group = sp.add_mutually_exclusive_group()
    group.add_argument("--lan", action="store_true",
                       help="listen on every interface (0.0.0.0) for this start only")
    group.add_argument("--host", metavar="ADDR",
                       help="listen on this address for this start only (not saved)")


def build_parser() -> argparse.ArgumentParser:
    """The argument parser with all subcommands.

    Returns:
        The parser; ``parse_args`` yields ``command=None`` when no subcommand is given.
    """
    p = argparse.ArgumentParser(
        prog="llamactl",
        description="Plan, tune and serve llama.cpp models. Without a command, opens the TUI.")
    p.add_argument("--version", action="version", version=f"llamactl {_version()}")
    p.add_argument("--termux", action="store_true",
                   help="open the TUI with Android hardware handling in Termux")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    def add(name: str, func: Callable[..., int], help: str, *, json_out: bool = False,
            model: bool = False, intent: bool = False) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help, description=help)
        sp.set_defaults(func=func)
        if model:
            sp.add_argument("model", metavar="MODEL", help="alias, file stem or unique substring")
        if intent:
            sp.add_argument("--for", dest="intent", choices=list(intents.by_key), metavar="INTENT",
                            help=f"one of {', '.join(intents.by_key)} "
                                 "(default: the configured default intent)")
        if json_out:
            sp.add_argument("--json", action="store_true",
                            help="print one JSON document and nothing else on stdout")
        return sp

    sub.add_parser("web", help="open the local management web listener (127.0.0.1:8765)")
    add("hw", cmd_hw, "show devices, RAM, CPU, calibration and the llama.cpp build", json_out=True)
    sp = add("ls", cmd_ls, "list models with plans per intent and presets", json_out=True)
    sp.add_argument("--kind", choices=("text", "embed", "decision", "image", "speech",
                                       "transcribe"), metavar="K",
                    help="only models of this kind")
    sp.add_argument("--engine", choices=list(engines_mod.KNOWN), metavar="E",
                    help="only models this engine can serve")
    sp = add("adapters", cmd_adapters, "list or change LoRA adapters for one llama.cpp preset",
             model=True, intent=True)
    edit = sp.add_mutually_exclusive_group()
    edit.add_argument("--set", dest="files", nargs="+", metavar="FILE[:SCALE]",
                      help="replace the complete adapter list (default scale 1)")
    edit.add_argument("--clear", action="store_true", help="detach every LoRA from the preset")
    sp = add("plan", cmd_plan, "show the plan for a model; changes nothing unless --save",
             json_out=True, model=True, intent=True)
    sp.add_argument("--all", action="store_true", help="compare every applicable intent")
    sp.add_argument("--save", action="store_true", help="store the plan as an estimated preset")
    sp.add_argument("--force", action="store_true",
                    help="with --save: replace a tuned or edited preset")
    sp = add("tune", cmd_tune, "measure and compare a candidate; save after acceptance",
             json_out=True, model=True, intent=True)
    sp.add_argument("--trials", type=_positive, default=tuner.DEFAULT_TRIALS, metavar="N",
                    help=f"most launches (default {tuner.DEFAULT_TRIALS}; MoE models get {tuner.MOE_EXTRA_TRIALS} more)")
    sp.add_argument("--cpu-only", action="store_true", help="tune using CPU/RAM only, even on a GPU host")
    sp.add_argument("--run", action="store_true", help="confirm benchmark launch without accepting a candidate")
    sp.add_argument("--set", dest="settings", action="append", default=[], metavar="KEY=VALUE",
                    help="override any model setting in this draft (repeatable; use schema keys)")
    sp.add_argument("--keep-cache", action="store_true", help="keep reviewed cache types and flash attention")
    sp.add_argument("--keep-placement", action="store_true", help="keep reviewed GPU/expert placement")
    sp.add_argument("--keep-threads", action="store_true", help="keep reviewed generation and batch threads")
    sp.add_argument("--keep-batches", action="store_true", help="keep reviewed decision batch/microbatch sizes")
    sp.add_argument("--force", action="store_true", help="skip the free-memory check")
    sp.add_argument("-y", "--yes", action="store_true", help="confirm launch and accept a successful candidate for the next load")
    sp.add_argument("--guide", action="store_true",
                    help="ask the guide.model gateway model to propose the starting settings")
    sp.add_argument("--no-guide", action="store_true",
                    help="skip the tuning guide even when guide.model is set")
    sp.add_argument("--min-effective-tps", type=float, help="minimum effective output tokens/s (default 20 on GPU; 0 when offloaded)")
    sp.add_argument("--max-latency-ms", type=float, help="maximum request latency in ms (0 = off; decisions use workload medians)")
    sp.add_argument("--min-prompt-tps", type=float, help="optional input-processing floor")
    sp.add_argument("--min-gen-tps", type=float, help="optional output-generation floor")
    sp.add_argument("--max-context", type=_positive, help="maximum context tokens per request")
    sp.add_argument("--benchmark", choices=("quick", "normal", "full"), help="benchmark workload level")
    sp.add_argument("--stretch", metavar="TIERS",
                    help='larger contexts accepted at slower floors, at most three, e.g. '
                    '"256k: gen=8, eff=0; 192k: gen=10" (floors gen, eff, prompt; omitted ones '
                    'keep the normal floor; "" clears saved tiers)')
    sp = add("serve", cmd_serve, "make sure a preset exists, then serve it",
             model=True, intent=True)
    sp.add_argument("--engine", metavar="E",
                    help=f"serve through this engine ({', '.join(engines_mod.KNOWN)}); "
                         "non-llamacpp engines serve through the gateway")
    sp.add_argument("--standalone", action="store_true",
                    help="run its own llama-server on its own port instead of the gateway")
    sp.add_argument("--port", type=_positive, help="with --standalone: listen port")
    sp.add_argument("--no-wait", action="store_true", help="do not wait until the model is loaded")
    sp.add_argument("--no-activate", action="store_true",
                    help="with --for: serve as NAME@INTENT and keep the active preset")
    _add_bind(sp)
    sp = add("up", cmd_up, "start the gateway")
    _add_bind(sp)
    sp.add_argument("--foreground", action="store_true",
                    help="run in the foreground: print the gateway log, stop it on SIGTERM or "
                         "Ctrl-C, exit when it exits (containers and service managers)")
    sp = add("apply", cmd_apply, "serve the models a TOML manifest lists, planned for this host",
             json_out=True)
    sp.add_argument("manifest", metavar="MANIFEST", help="TOML file of [[model]] entries")
    sp.add_argument("--pull", action="store_true",
                    help="download missing files of entries that name a Hugging Face repo")
    sp.add_argument("--prune", action="store_true",
                    help="serve only the manifest: other models and presets lose their presets")
    sp.add_argument("--force", action="store_true",
                    help="replace tuned or hand-edited presets with fresh estimates")
    sp.add_argument("--dir", metavar="FOLDER",
                    help="folder of the model files (default: the first of model_dirs)")
    add("down", cmd_down, "stop the gateway")
    sp = add("config", cmd_config, "show or change gateway and planning settings", json_out=True)
    sp.add_argument("pairs", nargs="*", metavar="KEY=VALUE",
                    help=f"settings to save ({', '.join(cfgedit.names())}); "
                         "gateway.host also takes 'local' and 'lan'")
    sp.add_argument("--new-api-key", action="store_true",
                    help="generate a gateway API key, save it and print it once")
    add("ps", cmd_ps, "show gateway models and standalone servers", json_out=True)
    sp = add("stats", cmd_stats, "request usage the gateway recorded: tokens by user, "
             "model, day, endpoint or engine", json_out=True)
    sp.add_argument("--since", type=int, default=7, metavar="DAYS",
                    help="days of history to include (0 = all; default 7)")
    sp.add_argument("--by", choices=("user", "model", "day", "endpoint", "engine"),
                    default="user",
                    help="group rows by (default: user)")
    sp = add("engines", cmd_engines, "detected inference engines; "
             "enable/disable them, manage their API keys and install engine builds",
             json_out=True)
    sp.add_argument("action", nargs="?",
                    choices=("enable", "disable", "key", "install", "versions", "use",
                             "uninstall"),
                    help="enable/disable/key manage an engine; install/versions/use/"
                         "uninstall manage llamactl's own installs; without one, list")
    sp.add_argument("name", nargs="?", metavar="NAME", help="an engine name (see the list)")
    sp.add_argument("target", nargs="?", metavar="VERSION",
                    help="with `use`: the installed version to switch to")
    sp.add_argument("--version", metavar="V",
                    help="with `install`/`uninstall`: this exact version")
    sp.add_argument("--backend", choices=("cuda", "rocm", "vulkan", "metal", "cpu"),
                    metavar="B", help="with `install`: this backend instead of the "
                    "detected one")
    sp.add_argument("--from-source", action="store_true",
                    help="with `install`: build from source instead of a release download")
    sp.add_argument("--yes", "-y", action="store_true",
                    help="confirm the action; for install also accepts the offered "
                    "config location change")
    sp.add_argument("--clear", action="store_true", help="with `key`: remove the stored key")
    sp = add("stack", cmd_stack, "pick an LLM and a System One model that stay loaded "
             "together; --run/--yes tune both", json_out=True)
    sp.add_argument("--model", metavar="MODEL",
                    help="force this model as the LLM (alias, stem or substring)")
    sp.add_argument("--decision", metavar="MODEL",
                    help="force this model as the System One model")
    sp.add_argument("--intent", metavar="INTENT", default=stack.LLM_INTENT,
                    help=f"intent the LLM is tuned for (default: {stack.LLM_INTENT})")
    sp.add_argument("--decision-intent", choices=stack.DECISION_INTENTS, default=None,
                    metavar="INTENT", help="force the System One intent "
                    "(default: recommended from the hardware)")
    sp.add_argument("--trials", type=_positive, default=tuner.DEFAULT_TRIALS, metavar="N",
                    help=f"most launches per member (default {tuner.DEFAULT_TRIALS})")
    sp.add_argument("--benchmark", choices=("quick", "normal", "full"),
                    help="benchmark workload level")
    sp.add_argument("--max-latency-ms", type=float, metavar="MS",
                    help="latency limit for the System One member in ms "
                    "(default: 500 decision / 2000 decision-context; 0 disables)")
    sp.add_argument("--run", action="store_true",
                    help="benchmark both members without saving")
    sp.add_argument("--save", metavar="NAME",
                    help="save the selected pair as a named stack preset")
    sp.add_argument("--use", metavar="NAME",
                    help="run a saved stack preset: only its models are served")
    sp.add_argument("--off", action="store_true",
                    help="lift the stack restriction; every preset is served again")
    sp.add_argument("--presets", action="store_true",
                    help="list the saved stack presets")
    sp.add_argument("--force", action="store_true", help="skip the free-memory check")
    sp.add_argument("-y", "--yes", action="store_true",
                    help="tune and save the stack without asking")
    sp = add("load", cmd_load, "load a model in the gateway")
    sp.add_argument("name", metavar="NAME", help="model id as `llamactl ps` lists it")
    sp.add_argument("--no-wait", action="store_true", help="do not wait until it is loaded")
    sp = add("unload", cmd_unload, "unload a model from the gateway")
    sp.add_argument("name", metavar="NAME", help="model id as `llamactl ps` lists it")
    sp = add("stop", cmd_stop, "stop standalone servers (never the gateway)")
    sp.add_argument("name", nargs="?", metavar="NAME", help="server name or id")
    sp.add_argument("--all", action="store_true", help="stop every standalone server")
    sp = add("logs", cmd_logs, "print or follow a log")
    sp.add_argument("name", metavar="NAME", help=f"'{GATEWAY_LOG}', or a standalone server's name or id")
    sp.add_argument("-f", "--follow", action="store_true", help="keep printing new lines (Ctrl-C ends)")
    sp.add_argument("-n", "--lines", type=int, default=DEFAULT_TAIL, metavar="LINES",
                    help=f"lines to show first (default {DEFAULT_TAIL})")
    sp = add("update", cmd_update, "pull and rebuild llamactl and llama.cpp (asks before changing anything)")
    sp.add_argument("--check", action="store_true", help="only report what is pending")
    sp.add_argument("-y", "--yes", action="store_true", help="apply without asking")
    sp.add_argument("--only", choices=["llamactl", "llama.cpp", "engines"], metavar="PART",
                    help="update only this part")
    sp = add("docs", cmd_docs, "serve the user documentation site locally and open it")
    sp.add_argument("--port", type=int, default=0, metavar="PORT",
                    help="listen on this port (default: a free one)")
    sp.add_argument("--no-browser", action="store_true",
                    help="print the URL without opening a browser")
    sp.add_argument("--search", metavar="WORDS",
                    help="print the best matching documentation sections instead of serving")
    _add_bind(sp)
    experts = sub.add_parser("experts", help="inspect MoE expert routing traces")
    actions = experts.add_subparsers(dest="expert_action", required=True)
    report = actions.add_parser("report", help="summarize a local LMT1 trace")
    report.add_argument("trace", type=Path, help="path to the LMT1 trace file")
    trace = actions.add_parser("trace", help="capture routing with a standalone instrumented llama-cli")
    trace.add_argument("model", type=Path, help="GGUF path (first shard for a split model)")
    trace.add_argument("--binary", type=Path, required=True, help="instrumented llama-cli executable")
    trace.add_argument("--output", type=Path, required=True, help="new LMT1 output file")
    trace.add_argument("--prompt", help="override the built-in calibration prompt")
    trace.add_argument("--tokens", type=int, default=64, help="generated tokens (default: 64)")
    trace.add_argument("--context", type=int, default=512, help="context size (default: 512)")
    trace.add_argument("--cpu-moe", type=int, help="leading MoE layers on CPU (default: all)")
    return p


def is_read_only(args: argparse.Namespace) -> bool:
    """True for invocations that must not write any state file."""
    return args.command in ("hw", "ls", "ps", "logs", "stats", "docs") or (
        args.command == "adapters" and not (args.files or args.clear)) or (
        args.command == "plan" and not args.save) or (
        args.command == "stack" and not (args.run or args.yes or args.use or args.off
                                         or args.save)) or (
        args.command == "config" and not args.pairs and not args.new_api_key) or (
        args.command == "engines" and (not args.action or args.action == "versions"))


def launch_tui(*, termux: bool = False) -> int:
    """Open Textual with the selected platform behavior for this TUI run.

    Args:
        termux: Force Android handling for the TUI and processes it launches.

    Returns:
        The success exit code after the TUI exits.
    """
    previous = os.environ.get(hardware.TERMUX_ENV)
    if termux:
        os.environ[hardware.TERMUX_ENV] = "1"
    try:
        from . import app
        app.main()
    finally:
        if termux:
            if previous is None:
                os.environ.pop(hardware.TERMUX_ENV, None)
            else:
                os.environ[hardware.TERMUX_ENV] = previous
    return EXIT_OK


def main(argv: list[str] | None = None, services: Services | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Arguments without the program name; None reads ``sys.argv``.
        services: Prebuilt services (tests); None builds the real ones from the config file.

    Returns:
        The exit code: 0 success, 1 runtime failure, 2 usage error.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        if args.termux:
            if args.command is not None:
                parser.error("--termux opens the TUI and cannot be combined with a subcommand")
            if not (sys.platform == "android" or sys.platform.startswith("linux")):
                parser.error("--termux requires Android or Linux")
    except SystemExit as e:                 # argparse exits 2 on bad usage and 0 on --version/--help
        return e.code if isinstance(e.code, int) else EXIT_USAGE if e.code else EXIT_OK
    if args.command is None:
        return launch_tui(termux=True) if args.termux else launch_tui()
    err = services.err if services else sys.stderr
    if args.command == "web":
        from .web.server import run
        try:
            run()
        except OSError as e:
            err.write(f"llamactl: error: cannot serve the web view: {e}\n")
            return EXIT_FAILURE
        return EXIT_OK
    if args.command == "experts":
        from .experts import CALIBRATION_PROMPT, ExpertTraceError, capture_trace, write_report

        out = services.out if services else sys.stdout
        try:
            if args.expert_action == "report":
                write_report(args.trace, out)
            else:
                capture_trace(args.binary, args.model, args.output,
                              prompt=args.prompt if args.prompt is not None else CALIBRATION_PROMPT,
                              tokens=args.tokens, context=args.context, cpu_moe=args.cpu_moe)
                out.write(f"Saved expert trace to {args.output}\n")
        except (ExpertTraceError, OSError) as e:
            err.write(f"llamactl: error: expert trace {args.expert_action}: {e}\n")
            return EXIT_FAILURE
        except KeyboardInterrupt:
            err.write("\nllamactl: interrupted\n")
            return EXIT_FAILURE
        return EXIT_OK
    try:
        sv = services or Services(Config.load(), read_only=is_read_only(args))
    except (OSError, ValueError) as e:
        err.write(f"llamactl: error: cannot read the config {CONFIG_FILE}: {e}\n")
        return EXIT_FAILURE
    try:
        return args.func(args, sv)
    except UsageError as e:
        err.write(f"llamactl: error: {e}\n")
        return EXIT_USAGE
    except (CliError, ActionError, GatewayError, GGUFError, OSError) as e:
        err.write(f"llamactl: error: {e}\n")
        return EXIT_FAILURE
    except KeyboardInterrupt:
        err.write("\nllamactl: interrupted\n")
        return EXIT_FAILURE
