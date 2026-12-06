"""Multi-step operations shared by the CLI and the TUI.

Everything here sits between the pure core (planner, tuner, gateway) and a front end: choosing
or creating the preset to serve, getting a model loaded in the gateway, waiting for it, and
running a tune end to end. No Textual, no printing; waiting takes injectable `clock` / `sleep`
functions and a `tick` callback so a front end can show progress and tests never sleep.
"""
from __future__ import annotations

import json
import subprocess
import time
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from . import advisor, intents, network, planner, tuner
from .calibration import Calibration
from .command import effective_profile, extra_args_items, extra_setting_overrides
from .config import ESTIMATED, PRESET_SEP, Config, Preset, Profile, StackSelection
from .gateway import (LOADED, LOADING, SLEEPING, Gateway, GatewayError, GatewayModel,
                      GatewayState, log_reason, startup_error)
from .gguf import ModelInfo
from .goals import TuningGoals, TuningPolicy
from .hardware import Host
from .intents import Intent
from .planner import Plan
from .sessions import Session
from .support import ArchSupport

GATEWAY_START_TIMEOUT = 30.0     # seconds for a started router to answer /health
POLL_INTERVAL = 1.0              # seconds between checks while waiting
UNLOADED_GRACE = 10.0            # a model the router still lists as unloaded this long after load failed

Clock = Callable[[], float]
Sleep = Callable[[float], None]
Tick = Callable[[], None]


class ActionError(RuntimeError):
    """An operation was refused or failed in a way the user can act on (message is for them)."""


# --------------------------------------------------------------------------- intents and presets

def choose_intent(key: str | None, default: str, info: ModelInfo) -> Intent:
    """The intent to use for a model.

    Args:
        key: Intent the user asked for, or None for "whatever fits the default".
        default: The configured default intent key.
        info: Model metadata.

    Returns:
        With a `key`, exactly that intent; without one, `intents.resolve(default, info)`.

    Raises:
        LookupError: When `key` names no intent, or an intent that does not apply to the model
            (for instance ``embed`` for a text model).
    """
    if key is None:
        return intents.resolve(default, info)
    intent = intents.by_key.get(key)
    options = intents.applicable(info)
    if intent is None or intent not in options:
        what = "no such intent" if intent is None else "does not apply to this model"
        raise LookupError(f"intent '{key}': {what} (use one of: "
                          f"{', '.join(i.key for i in options)})")
    return intent


def plan_for(cfg: Config, info: ModelInfo, host: Host, intent: Intent,
             calibration: Calibration | None = None,
             support: ArchSupport | None = None, *, goals: TuningGoals | None = None) -> Plan:
    """Plan an intent with the config's default profile, headroom and the measured calibration.

    Args:
        cfg: Config supplying the base profile and headroom.
        info: Model metadata.
        host: Host snapshot.
        intent: What the model is for.
        calibration: Measured data, or None.
        support: The architecture support check of the model; a blocking one gives
            ``VERDICT_UNSUPPORTED``.
        goals: Unsaved goals to preview; otherwise use the preset's stored goals.

    Returns:
        The plan.
    """
    host = cfg.planning_host(host)
    resolved = tuning_goals(cfg, str(info.path), intent.key, goals, host=host)
    return planner.plan(resolved.resolve_intent(intent), info, host, cfg.default_profile, cfg.headroom_pct, calibration,
                        support)


def tuning_goals(cfg: Config, model: str, key: str,
                 goals: TuningGoals | None = None, *, host: Host | None = None) -> TuningGoals:
    """Resolve draft, saved, or inherited tuning constraints.

    Args:
        cfg: Configuration holding model presets.
        model: Model file path.
        key: Preset name.
        goals: Explicit draft goals, if provided.
        host: Hardware snapshot for new Android defaults, if available.

    Returns:
        Validated goals without mutating configuration.
    """
    preset = cfg.preset(model, key)
    if goals is not None or preset is not None:
        return goals if goals is not None else preset.goals
    return _new_goals(cfg, host, key)


def _new_goals(cfg: Config, host: Host | None, key: str, placement: str = "GPU") -> TuningGoals:
    """Return initial goals with a 4K context for opted-in Android chat and speed."""
    goals = TuningGoals.for_intent(key, placement)
    if host is not None and host.android and cfg.android_optimizations and key in ("chat", "speed"):
        return replace(goals, max_context=4096)
    return goals


def profile_placement(profile: Profile, host: Host) -> str:
    """Where a profile puts the model, as a planner verdict, for choosing default goals.

    Args:
        profile: Launch settings.
        host: Host snapshot.

    Returns:
        "CPU", "GPU" or "GPU+CPU".
    """
    return planner.VERDICT_CPU if profile.cpu_only else tuner.trial_verdict(profile, host)


def default_goals(cfg: Config, info: ModelInfo, host: Host, key: str, *,
                  profile: Profile | None = None,
                  calibration: Calibration | None = None) -> TuningGoals:
    """Saved goals of the preset, else the intent's defaults for the planned placement.

    Args:
        cfg: Configuration holding model presets.
        info: Model metadata.
        host: Host snapshot.
        key: Preset (intent) name.
        profile: The profile the goals are for (a reviewed tune draft); None plans one
            from the application defaults.
        calibration: Optional measured memory correction for that plan.

    Returns:
        Validated goals; saved goals are never replaced.
    """
    preset = cfg.preset(str(info.path), key)
    if preset is not None:
        return preset.goals
    host = cfg.planning_host(host)
    if profile is None:
        intent = intents.resolve(key, info)
        plan = plan_for(cfg, info, host, intent, calibration)
        profile, placement = plan.profile, plan.verdict
        placement = planner.VERDICT_CPU if profile.cpu_only else placement
    else:
        placement = profile_placement(profile, host)
    return _new_goals(cfg, host, key, placement)


def store_plan(cfg: Config, model: str, plan: Plan, *, activate: bool = False,
               overwrite: bool = False, save: bool = True, host: Host | None = None) -> Preset:
    """Store a plan as the model's ``estimated`` preset named after its intent.

    A preset of that name that is tuned or hand-edited is kept unless `overwrite` is set; an
    existing estimated one is simply replaced.

    Args:
        cfg: Config to update.
        model: Model path (the key of ``cfg.models``).
        plan: The plan to store.
        activate: Make it the model's active preset (it becomes active anyway when the model
            has none).
        overwrite: Replace a tuned or edited preset too.
        save: Write the config to disk.
        host: Hardware used to create the plan, for Android goals on a new preset.

    Returns:
        The stored preset.

    Raises:
        ActionError: When a tuned or edited preset of that name exists and `overwrite` is off.
        OSError: When the config cannot be written.
    """
    old = cfg.preset(model, plan.intent)
    if old is not None and old.source != ESTIMATED and not overwrite:
        raise ActionError(f"the '{plan.intent}' preset is {old.source}; it would be replaced "
                          "by an estimate (use --force to do that)")
    placement = planner.VERDICT_CPU if plan.profile.cpu_only else plan.verdict
    preset = Preset(plan.intent, plan.profile, ESTIMATED,
                    goals=old.goals if old else _new_goals(cfg, host, plan.intent, placement))
    if save:
        save_preset(cfg, model, preset, activate=activate)
    else:
        cfg.set_preset(model, preset, activate=activate)
    return preset


def save_preset(cfg: Config, model: str, preset: Preset, *, activate: bool = False) -> None:
    """Persist an accepted preset, rolling back memory if the write fails.

    Args:
        cfg: Configuration to update.
        model: Model file path.
        preset: Explicitly accepted settings and goals.
        activate: Also select it as the default for clients.

    Raises:
        OSError: If the configuration cannot be saved.
    """
    previous = deepcopy(cfg.models.get(model))
    cfg.set_preset(model, preset, activate=activate)
    try:
        cfg.save()
    except OSError:
        if previous is None:
            cfg.models.pop(model, None)
        else:
            cfg.models[model] = previous
        raise


def apply_stack(cfg: Config, choice: "stack.StackChoice") -> StackSelection:
    """Record the chosen pair as the stack: activate its presets and keep both loaded.

    Each member's preset must already exist (a stored plan or an accepted tune). Both are
    made active so the router serves them as ``alias`` as well as ``alias@preset``, and
    ``gateway.models_max`` is raised to the member count so both can stay resident.

    Args:
        cfg: Config to update and save.
        choice: The recommended pair.

    Returns:
        The stored `StackSelection`.

    Raises:
        ActionError: When a member has no preset of its intent to activate.
        OSError: When the config cannot be written.
    """
    missing = [m.intent.key for m in choice.members() if cfg.preset(m.model, m.intent.key) is None]
    if missing:
        raise ActionError(f"no preset to activate for: {', '.join(missing)}")
    for m in choice.members():
        cfg.models[m.model].active = m.intent.key
    decision = choice.decision
    cfg.stack = StackSelection(choice.llm.model, choice.llm.intent.key,
                               decision.model if decision else "",
                               decision.intent.key if decision else "")
    cfg.gateway.models_max = max(cfg.gateway.models_max, len(choice.members()))
    cfg.save()
    return cfg.stack


def ensure_stack_presets(cfg: Config, choice: "stack.StackChoice", *, save: bool = True) -> list[str]:
    """Give every stack member a preset of its intent, estimating when missing.

    A member whose intent preset is tuned or hand-edited is left alone; only a
    missing or previously ``estimated`` one is (re)planned and stored.

    Args:
        cfg: Config to update and save.
        choice: The pair to preset.
        save: Persist each preset immediately; disable when staging a stack save.

    Returns:
        The intent keys whose existing presets were kept.

    Raises:
        OSError: When the config cannot be written.
    """
    kept: list[str] = []
    for m in choice.members():
        try:
            store_plan(cfg, m.model, m.plan, save=save)
        except ActionError:
            kept.append(m.intent.key)
    return kept


def save_stack(cfg: Config, choice: "stack.StackChoice", name: str) -> StackSelection:
    """Record a picked pair as a named stack preset, without activating it.

    Each member gets an ``estimated`` preset when it has none (a tuned or edited
    one is kept), so the stack preset can be run later.

    Args:
        cfg: Config to update and save.
        choice: The pair to record.
        name: Preset name; an existing stack of the same name is replaced.

    Returns:
        The stored `StackSelection`.

    Raises:
        ActionError: When the name is blank.
        OSError: When the config cannot be written.
    """
    name = name.strip()
    if not name:
        raise ActionError("the stack preset needs a name")
    # Stage member presets and the named stack together so a failed save leaves neither behind.
    staged = replace(cfg, models=deepcopy(cfg.models), stacks=dict(cfg.stacks))
    ensure_stack_presets(staged, choice, save=False)
    decision = choice.decision
    staged.stacks[name] = StackSelection(choice.llm.model, choice.llm.intent.key,
                                         decision.model if decision else "",
                                         decision.intent.key if decision else "")
    staged.save()
    cfg.models, cfg.stacks = staged.models, staged.stacks
    return cfg.stacks[name]


def run_stack(cfg: Config, name: str) -> StackSelection:
    """Activate a stack preset: the gateway then serves only its models.

    Each member's preset becomes its model's active one, ``gateway.models_max``
    is raised to the member count, and `active_stack` marks the preset so the
    gateway's preset file lists only the stack's models — every other model is
    unavailable until `stop_stack`.

    Args:
        cfg: Config to update and save.
        name: A key of ``cfg.stacks``.

    Returns:
        The activated `StackSelection`.

    Raises:
        ActionError: When the preset is unknown or a member has no preset.
        OSError: When the config cannot be written.
    """
    sel = cfg.stacks.get(name)
    if sel is None:
        known = ", ".join(sorted(cfg.stacks)) or "none saved"
        raise ActionError(f"unknown stack preset '{name}' (saved: {known})")
    missing = [pname for path, pname in sel.members(cfg)
               if cfg.preset(path, pname) is None]
    if missing:
        raise ActionError(f"stack '{name}' cannot run: no preset for "
                          f"{', '.join(missing)}")
    for path, pname in sel.members(cfg):
        cfg.models[path].active = pname
    cfg.active_stack = name
    cfg.stack = sel
    cfg.gateway.models_max = max(cfg.gateway.models_max, len(sel.members(cfg)))
    cfg.save()
    return sel


def stop_stack(cfg: Config) -> str:
    """Lift the stack restriction: the gateway serves every preset again.

    Args:
        cfg: Config to update and save.

    Returns:
        The preset that was active, or "" when none was.
    """
    name = cfg.active_stack
    if name:
        cfg.active_stack = ""
        cfg.save()
    return name


@dataclass(frozen=True)
class Chosen:
    """The preset a serve will use.

    Attributes:
        name: Preset name (the key in ``ModelEntry.presets``).
        preset: The preset.
        created: It did not exist and was planned just now (stored as ``estimated``).
    """

    name: str
    preset: Preset
    created: bool


def pick_preset(cfg: Config, info: ModelInfo, host: Host, calibration: Calibration | None,
                intent_key: str | None = None, *, activate: bool = True,
                save: bool = True) -> Chosen:
    """The preset to serve, planning and storing an estimated one when it is missing.

    With an explicit `intent_key` that intent's preset is used (made active when `activate`).
    Without one, the model's active preset is used as it is; a model with none gets a preset
    for the default intent, which becomes its active preset. An existing preset is never
    re-planned.

    Args:
        cfg: Config to update.
        info: Model metadata; ``info.path`` is the model.
        host: Host snapshot.
        calibration: Measured data for the plan, or None.
        intent_key: Intent asked for explicitly, or None.
        activate: With an explicit intent: make its preset the active one.
        save: Write the config when something changed.

    Returns:
        The chosen preset.

    Raises:
        LookupError: When `intent_key` is unknown or does not apply to the model.
        OSError: When the config cannot be written.
    """
    model = str(info.path)
    if intent_key is None:
        active = cfg.preset(model)
        if active is not None:
            return Chosen(cfg.models[model].active, active, False)
    intent = choose_intent(intent_key, cfg.default_intent, info)
    keep_active = intent_key is not None and not activate
    existing = cfg.preset(model, intent.key)
    if existing is not None:
        if not keep_active and cfg.models[model].active != intent.key:
            cfg.models[model].active = intent.key
            if save:
                cfg.save()
        return Chosen(intent.key, existing, False)
    preset = store_plan(cfg, model, plan_for(cfg, info, host, intent, calibration),
                        activate=not keep_active, save=save, host=host)
    return Chosen(intent.key, preset, True)


def served_name(cfg: Config, model: str, preset_name: str) -> str:
    """The model id clients request for a preset: ``alias`` for the active one, else ``alias@name``.

    Args:
        cfg: Config holding the entry.
        model: Model path.
        preset_name: Preset name.

    Returns:
        The id as the gateway lists it.
    """
    ent = cfg.entry(model)
    return ent.alias if preset_name == ent.active else f"{ent.alias}{PRESET_SEP}{preset_name}"


# --------------------------------------------------------------------------- waiting

def _wait_until(done: Callable[[], bool], timeout: float, *, interval: float, clock: Clock,
                sleep: Sleep, tick: Tick | None) -> bool:
    """Poll `done` until it is true or `timeout` seconds passed.

    Args:
        done: Check; may raise to abort the wait.
        timeout: Seconds to wait.
        interval: Seconds between checks.
        clock: Monotonic clock.
        sleep: Sleep function.
        tick: Called once per pause (progress dots), or None.

    Returns:
        True when `done` returned true, False on timeout.
    """
    deadline = clock() + timeout
    while not done():
        if clock() >= deadline:
            return False
        if tick is not None:
            tick()
        sleep(interval)
    return True


def gateway_urls(gw: Gateway, host: str | None = None) -> list[str]:
    """The base URLs a client can use for the gateway, running or about to start.

    Args:
        gw: The gateway.
        host: Listen address it would start with, when that is not the configured one.

    Returns:
        `network.client_urls_for` the running gateway's address, else `host` or the
        configured one: loopback first, then one URL per LAN address for a wildcard bind.
    """
    st = gw.state
    if st is not None:
        return network.client_urls_for(st.url, st.host or gw.cfg.gateway.host)
    return network.client_urls_for(gw.listen_url, host or gw.cfg.gateway.host)


def bind_conflict(gw: Gateway, host: str) -> str:
    """Why a running gateway cannot be asked to listen on another address.

    Args:
        gw: The gateway.
        host: The listen address wanted.

    Returns:
        A message with the fix, or "" when the gateway is not running or listens there already.
    """
    st = gw.state
    if st is None:
        return ""
    have = st.host or gw.cfg.gateway.host
    if network.normalise(have) == network.normalise(host):
        return ""
    return (f"the gateway is already running and listens on {have}, not {host}; "
            "run `llamactl down` first, then start it again")


def ensure_gateway(gw: Gateway, *, timeout: float = GATEWAY_START_TIMEOUT,
                   clock: Clock = time.monotonic, sleep: Sleep = time.sleep,
                   tick: Tick | None = None, host: str | None = None,
                   learn: Callable[[Path], None] | None = None) -> tuple[GatewayState, bool]:
    """Make sure the gateway runs and answers ``/health``, starting it when needed.

    Args:
        gw: The gateway.
        timeout: Seconds a started router gets to become healthy.
        clock: Monotonic clock.
        sleep: Sleep function.
        tick: Progress callback, called once per pause.
        host: Listen address for this start only (never saved); None uses the configured one.
        learn: Called with the gateway's log file when it exits, so an
            ``unknown model architecture`` line can be remembered (or None).

    Returns:
        (state, started): `started` is False when it was already running.

    Raises:
        GatewayError: When it cannot be started, exits, or stays unhealthy past `timeout`, or
            when it already runs on a different address than `host`.
    """
    if host is not None:
        if problem := bind_conflict(gw, host):
            raise GatewayError(problem)
        gw.host_override = host
    started = gw.state is None
    st = gw.start()

    def healthy() -> bool:
        if not gw.running:
            if learn is not None:
                learn(Path(st.log))
            raise startup_error(Path(st.log), st.log_offset)
        return gw.status().healthy

    if not _wait_until(healthy, timeout, interval=0.5, clock=clock, sleep=sleep, tick=tick):
        raise GatewayError(f"the gateway at {st.url} did not answer within {timeout:.0f} s "
                           f"(log: {st.log})")
    return st, started


def serve_gateway(cfg: Config, gw: Gateway, model: str, preset_name: str, *,
                  clock: Clock = time.monotonic, sleep: Sleep = time.sleep,
                  tick: Tick | None = None, host: str | None = None,
                  learn: Callable[[Path], None] | None = None) -> str:
    """Get a preset loading in the gateway: write the presets, start it if needed, reload, load.

    Returns as soon as the router accepted the load request; use `wait_loaded` to wait for it.
    A model the router already runs (loaded, loading or sleeping) is not loaded again.

    Args:
        cfg: Config holding the preset (already stored).
        gw: The gateway.
        model: Model path.
        preset_name: Preset to serve.
        clock: Monotonic clock.
        sleep: Sleep function.
        tick: Progress callback while the gateway starts.
        host: Listen address for this start only (see `ensure_gateway`).
        learn: Called with the gateway's log file when it exits (see `ensure_gateway`).

    Returns:
        The model id to request (``alias`` or ``alias@preset``).

    Raises:
        GatewayError: When the gateway cannot start, runs on another address than `host`, does
            not know the preset (the message lists presets that could not be written), or
            refuses the load.
    """
    name = served_name(cfg, model, preset_name)
    ensure_gateway(gw, clock=clock, sleep=sleep, tick=tick, host=host, learn=learn)
    models = gw.reload()
    target = next((m for m in models if m.name == name), None)
    if target is None:
        extra = f" ({'; '.join(gw.problems)})" if gw.problems else ""
        raise GatewayError(f"the gateway does not list '{name}' after reloading its presets"
                           f"{extra}")
    if target.state not in (LOADED, LOADING, SLEEPING):
        gw.load(name)
    return name


def wait_loaded(gw: Gateway, name: str, timeout: float, *, clock: Clock = time.monotonic,
                sleep: Sleep = time.sleep, tick: Tick | None = None,
                interval: float = POLL_INTERVAL,
                learn: Callable[[Path], None] | None = None) -> GatewayModel:
    """Wait until the router reports a model as loaded (or sleeping, which wakes on a request).

    Args:
        gw: The gateway.
        name: Model id.
        timeout: Seconds to wait.
        clock: Monotonic clock.
        sleep: Sleep function.
        tick: Progress callback, called once per pause.
        interval: Seconds between checks.
        learn: Called with the gateway's log file when the model fails, so an
            ``unknown model architecture`` line can be remembered (or None).

    Returns:
        The model as the router last reported it.

    Raises:
        GatewayError: When the model failed (the message has the exit code and the last error
            line of the gateway log), vanished, stayed unloaded, or `timeout` passed.
    """
    seen: list[GatewayModel] = []
    first = clock()

    def ready() -> bool:
        found = next((m for m in gw.models() if m.name == name), None)
        if found is None:
            raise GatewayError(f"the gateway no longer lists '{name}'")
        seen[:] = [found]
        if found.state == "failed":
            st = gw.state
            log = st.log if st else ""
            if learn is not None and log:
                learn(Path(log))
            code = f" (exit code {found.exit_code})" if found.exit_code is not None else ""
            why = log_reason(Path(log)) if log else "no log"
            raise GatewayError(f"'{name}' failed to load{code}: {why}"
                               + (f" (log: {log})" if log else ""))
        if found.state == "unloaded" and clock() - first >= UNLOADED_GRACE:
            raise GatewayError(f"the gateway reports '{name}' as unloaded after the load "
                               "request; see the gateway log")
        return found.state in (LOADED, SLEEPING)

    if not _wait_until(ready, timeout, interval=interval, clock=clock, sleep=sleep, tick=tick):
        raise GatewayError(f"'{name}' is still {seen[0].state if seen else 'loading'} after "
                           f"{timeout:.0f} s; it may yet come up (llamactl logs gateway -f)")
    return seen[0]


def wait_unloaded(gw: Gateway, name: str, timeout: float, *, clock: Clock = time.monotonic,
                  sleep: Sleep = time.sleep, tick: Tick | None = None,
                  interval: float = 0.5) -> bool:
    """Wait until the router no longer reports a model as loaded, loading or sleeping.

    The router answers an unload request before the model is gone.

    Args:
        gw: The gateway.
        name: Model id.
        timeout: Seconds to wait.
        clock: Monotonic clock.
        sleep: Sleep function.
        tick: Progress callback, called once per pause.
        interval: Seconds between checks.

    Returns:
        True when the model is down, False when `timeout` passed first.

    Raises:
        GatewayError: When the gateway cannot be asked.
    """
    def gone() -> bool:
        found = next((m for m in gw.models() if m.name == name), None)
        return found is None or found.state not in (LOADED, LOADING, SLEEPING)

    return _wait_until(gone, timeout, interval=interval, clock=clock, sleep=sleep, tick=tick)


def wait_server_ready(session: Session, health: Callable[[str], str], timeout: float, *,
                      clock: Clock = time.monotonic, sleep: Sleep = time.sleep,
                      tick: Tick | None = None, interval: float = 0.5,
                      learn: Callable[[Path], None] | None = None) -> None:
    """Wait until a standalone server answers ``/health`` with 200.

    Args:
        session: The server just launched.
        health: Returns "ready", "loading" or "down" for a base URL.
        timeout: Seconds to wait.
        clock: Monotonic clock.
        sleep: Sleep function.
        tick: Progress callback, called once per pause.
        interval: Seconds between checks.
        learn: Called with the server's log file when it exits, so an
            ``unknown model architecture`` line can be remembered (or None).

    Raises:
        ActionError: When the process exits (with the last error line of its log) or
            `timeout` passes.
    """
    def ready() -> bool:
        if not session.alive:
            if learn is not None:
                learn(Path(session.log))
            raise ActionError(f"the server exited: {log_reason(Path(session.log))} "
                              f"(log: {session.log})")
        return health(session.url) == "ready"

    if not _wait_until(ready, timeout, interval=interval, clock=clock, sleep=sleep, tick=tick):
        raise ActionError(f"{session.url} did not become ready within {timeout:.0f} s "
                          f"(log: {session.log})")


# --------------------------------------------------------------------------- tuning

@dataclass(frozen=True)
class TuneOutcome:
    """What `run_tune` did.

    Attributes:
        result: The tuner's result (trials are recorded and the winner saved already).
        reloaded: A running gateway was told to re-read the presets.
        reload_error: Why that failed, "" when it did not.
    """

    result: tuner.TuneResult
    reloaded: bool = False
    reload_error: str = ""


def tuning_profile(cfg: Config, info: ModelInfo, host: Host, intent: Intent,
                   calibration: Calibration | None = None, *,
                   goals: TuningGoals | None = None) -> tuple[Profile, str]:
    """Resolve the starting profile and name its source without changing configuration.

    Args:
        cfg: Saved presets and application defaults.
        info: Model metadata.
        host: Hardware used to plan a missing preset.
        intent: Target purpose/preset name.
        calibration: Optional measured memory correction.
        goals: Optional draft constraints.

    Returns:
        A copied profile with explicit slots/context, and its source description.
    """
    preset = cfg.preset(str(info.path), intent.key)
    resolved = tuning_goals(cfg, str(info.path), intent.key, goals, host=host).resolve_intent(intent)
    profile = (preset.profile if preset else plan_for(cfg, info, host, intent, calibration,
                                                     goals=goals).profile)
    source = (f"Saved {intent.key} preset ({preset.source})" if preset else
              f"No {intent.key} preset; estimated plan from application defaults")
    slots = profile.parallel or intent.slots
    context = profile.ctx_size or info.ctx_train or planner.ctx_ceiling(resolved, info) * slots
    if not profile.parallel or not profile.ctx_size:
        source += "; automatic slots/context resolved explicitly for repeatable measurements"
    return profile.merged(parallel=slots, ctx_size=context,
                          cpu_only=profile.cpu_only or not host.gpus), source


def advisor_suggestion(cfg: Config, info: ModelInfo, host: Host, intent: Intent,
                       base: Profile, goals: TuningGoals, calibration: Calibration,
                       gateway: Gateway, *, run: Callable[..., object] = subprocess.run,
                       sent: Callable[[list[dict]], None] | None = None,
                       on_message: Callable[[dict], None] | None = None,
                       ) -> advisor.GuideProposal | None:
    """Ask the configured tuning-guide model to review a tune's starting settings.

    The guide model must be served by the gateway under ``cfg.guide.model`` (a loaded or
    sleeping entry of ``GET /models``). It sees the model, host, reviewed profile, goals,
    the planner's estimate and recent trials, may look things up, and answers JSON that
    `advisor.validate` splits into approved changes and rejections. Nothing is applied
    here — the caller shows the proposal and applies what the user approves.

    Args:
        cfg: Config (``guide.model``, editable config keys and current values).
        info: Model metadata of the model being tuned.
        host: Hardware snapshot the tune will run on.
        intent: What the model is being tuned for.
        base: Reviewed starting profile.
        goals: Current tuning goals.
        calibration: Trial history shown to the guide.
        gateway: Gateway serving the guide model.
        run: ``subprocess.run``-compatible launcher for ``llama-server --help``.
        sent: Called once with the opening system/user messages before the guide is
            asked, so a caller can show exactly what was sent.
        on_message: Forwarded to `advisor.advise`; receives each transcript message.

    Returns:
        The validated proposal, or None when no guide model is configured.

    Raises:
        ActionError: When the gateway is down, the guide model is not loaded, the guide
            call fails, or it never produced a usable answer.
    """
    name = cfg.guide.model.strip()
    if not name:
        return None
    try:
        models = gateway.models()
    except GatewayError as e:
        raise ActionError(f"the tuning guide needs a running gateway ({e}); "
                          "the deterministic search works without it") from e
    match = next((m for m in models if m.name == name), None)
    if match is None:
        raise ActionError(f"guide model '{name}' is not known to the gateway; set "
                          "guide.model to a name from llamactl ps")
    if match.state not in (LOADED, SLEEPING, LOADING):
        raise ActionError(f"guide model '{name}' is {match.state}; "
                          f"llamactl load {name} first")
    plan = tuner.profile_plan(intent, info, host, base, calibration)
    messages = advisor.build_messages(cfg, info, host, intent, base, goals, plan,
                                      calibration.trials)
    if sent is not None:
        sent(messages)
    docs = advisor.llamactl_docs()
    tools = {
        "search_docs": lambda q: advisor.search_docs(q, docs),
        "llamacpp_help": lambda q: advisor.llamacpp_help(cfg.bin_dir, q, run),
    }

    def call(msgs: list[dict]) -> str:
        try:
            return gateway.chat(name, msgs)
        except GatewayError as e:
            raise ActionError(f"the guide call failed: {e}") from e

    outcome = advisor.advise(messages, call, tools, on_message=on_message)
    if outcome.proposal is None:
        raise ActionError(f"the tuning guide gave no usable answer ({outcome.error}); "
                          "the deterministic search works without it")
    return advisor.validate(outcome.proposal, cfg, tool_log=outcome.tool_log,
                            attempts=outcome.attempts)


def agent_chat(cfg: Config, gateway: Gateway) -> Callable[[list[dict], list[dict] | None], dict]:
    """The model call of llamactl-agent: the configured chat preset, served by the gateway.

    Args:
        cfg: Config (``agent.model``).
        gateway: Gateway serving the model.

    Returns:
        A function taking (messages, tool specs or None) and returning the assistant message.
        It raises `agent.loop.ToolsRejected` when the server refuses the tool specs, and
        `ActionError` for any other failure.

    Raises:
        ActionError: When no agent model is set, the gateway is down, or the model is not
            known or not loaded.
    """
    from .agent.loop import ToolsRejected          # the agent package imports actions' peers
    name = cfg.agent.model.strip()
    if not name:
        raise ActionError("no agent model is set; choose one under Settings > Agent")
    try:
        models = gateway.models()
    except GatewayError as e:
        raise ActionError(f"the agent needs a running gateway ({e}); start it with llamactl up") from e
    match = next((m for m in models if m.name == name), None)
    if match is None:
        raise ActionError(f"agent model '{name}' is not known to the gateway; "
                          "choose one under Settings > Agent")
    if match.state not in (LOADED, SLEEPING, LOADING):
        raise ActionError(f"agent model '{name}' is {match.state}; llamactl load {name} first")

    def chat(messages: list[dict], tools: list[dict] | None) -> dict:
        try:
            return gateway.chat_message(name, messages, tools=tools)
        except GatewayError as e:
            if tools and any(w in str(e).lower() for w in ("tool", "function")):
                raise ToolsRejected(str(e)) from e
            raise ActionError(f"the agent call failed: {e}") from e

    return chat


def tune_refusal(cfg: Config, model: str, intent_key: str, *, base: Profile | None = None,
                 policy: TuningPolicy | None = None) -> str | None:
    """Validate reviewed settings before allowing the search to launch.

    Args:
        cfg: Saved presets and defaults.
        model: Model path.
        intent_key: Target preset name.
        base: Reviewed draft, otherwise the matching preset or defaults.
        policy: Settings the user allows the optimizer to change.

    Returns:
        Actionable refusal, or None. Conflicting extra flags must move to typed fields.
    """
    preset = cfg.preset(model, intent_key)
    profile = base if base is not None else preset.profile if preset else cfg.default_profile
    if not profile.cpu_only and profile.override_tensor and (policy or TuningPolicy()).placement:
        return "disable automatic placement to keep tensor overrides, or remove the tensor overrides to tune placement"
    try:
        effective_profile(profile)
        overrides = extra_setting_overrides(profile)
        reserved = {"m", "model", "model-url", "hf", "hf-repo", "hf-file", "api-key-file"}
        if any(key in reserved for key, _ in extra_args_items(profile.extra_args)):
            return "remove model-source or API-key-file flags from extra arguments before tuning"
    except ValueError as error:
        return str(error)
    if overrides:
        return ("move these extra-argument overrides into their model setting fields before tuning: "
                + ", ".join(overrides))
    return None


def search_tune(cfg: Config, info: ModelInfo, host: Host, intent: Intent, runner: tuner.Runner,
                calibration: Calibration, *, trials: int = tuner.DEFAULT_TRIALS, force: bool = False,
                progress: Callable[[tuner.TrialEvent], None] | None = None,
                cancel: Callable[[], bool] | None = None,
                goals: TuningGoals | None = None, base: Profile | None = None,
                policy: TuningPolicy | None = None) -> tuner.TuneResult:
    """Preflight and search: the part of a tune that needs no write access to the config.

    The saved preset supplies the base settings when present. The search returns
    candidates without changing that preset.

    Args:
        cfg: Config supplying the base profile and headroom.
        info: Model metadata.
        host: Host snapshot with current free memory.
        intent: What to tune for.
        runner: Launches and measures candidates.
        calibration: Corrects the estimates (read only here).
        trials: Most launches to make.
        force: Skip the preflight memory check.
        progress: Called with every trial event.
        cancel: Polled between trials and by the runner during one; True stops the search.
        goals: Draft goals or None to use the saved preset's constraints.
        base: Reviewed model parameters; None resolves the matching preset or new plan.
        policy: Groups the search may change; slots and other settings stay fixed.

    Returns:
        The tuner's result (nothing is saved).

    Raises:
        ActionError: When the preflight refuses (and `force` is off).
    """
    host = cfg.planning_host(host)
    resolved = tuning_goals(cfg, str(info.path), intent.key, goals, host=host)
    if base is None:
        base, _ = tuning_profile(cfg, info, host, intent, calibration, goals=resolved)
    if refusal := tune_refusal(cfg, str(info.path), intent.key, base=base, policy=policy):
        raise ActionError(refusal)
    if base.cpu_only or not host.gpus:
        base, host = effective_profile(base.merged(cpu_only=True)), host.for_cpu()
    elif base.device:
        host = host.for_android_devices(base.device)
    plan = tuner.profile_plan(intent, info, host, base, calibration)
    if not force and (refusal := tuner.preflight(plan, host)):
        raise ActionError(refusal)
    return tuner.tune(intent, info, host, base, runner,
                      headroom_pct=cfg.headroom_pct, calibration=calibration,
                      max_trials=trials, progress=progress, cancel=cancel, goals=resolved,
                      baseline=True, policy=policy)


def apply_tune(cfg: Config, info: ModelInfo, result: tuner.TuneResult,
               calibration: Calibration, *, goals: TuningGoals | None = None,
               record: bool = True) -> None:
    """Record a tune's trials and store its winner as the model's tuned preset; save both files.

    This is the step that writes ``tuning.json``, mutates the config and saves it. A front end
    with a UI thread runs it there, never on the worker that searched.

    Args:
        cfg: Config to update and save.
        info: Model metadata.
        result: What `search_tune` returned.
        calibration: Store receiving the trials.
        goals: Accepted draft goals or None to preserve stored goals.
        record: Record trials unless the review screen already recorded them.

    Raises:
        OSError: When tuning.json or the config cannot be written.
    """
    if record:
        record_tune(result, calibration)
    if result.ok and not result.cancelled and result.best is not None and result.measurement is not None:
        accepted = tuning_goals(cfg, str(info.path), result.intent, goals)
        save_preset(cfg, str(info.path), Preset(result.intent, result.best.profile, "tuned",
                                               result.measurement, accepted))


def record_tune(result: tuner.TuneResult, calibration: Calibration) -> None:
    """Retain benchmark history without accepting a candidate configuration.

    Args:
        result: Completed or cancelled search.
        calibration: Trial history to update and persist.

    Raises:
        OSError: If benchmark history cannot be saved.
    """
    if result.trials:
        for trial in result.trials:
            calibration.record(trial)
        calibration.save()


def reload_after_tune(gw: Gateway, result: tuner.TuneResult) -> TuneOutcome:
    """Tell a running gateway to re-read the presets after a successful tune.

    Args:
        gw: The gateway.
        result: The tune's result.

    Returns:
        The outcome; ``reloaded`` or ``reload_error`` is set when a reload was attempted.
    """
    if not result.ok or not gw.running:
        return TuneOutcome(result)
    try:
        gw.reload()
    except GatewayError as e:
        return TuneOutcome(result, False, str(e))
    return TuneOutcome(result, True)


def run_tune(cfg: Config, info: ModelInfo, host: Host, intent: Intent, runner: tuner.Runner,
             calibration: Calibration, gw: Gateway, *, trials: int = tuner.DEFAULT_TRIALS, force: bool = False,
             progress: Callable[[tuner.TrialEvent], None] | None = None,
             cancel: Callable[[], bool] | None = None, save: bool = True,
             goals: TuningGoals | None = None, base: Profile | None = None,
             policy: TuningPolicy | None = None) -> TuneOutcome:
    """Tune a model for an intent end to end: preflight, search, save, reload the gateway.

    Trials are recorded in ``tuning.json`` even when the tune failed or was cancelled; a
    successful winner is stored as the model's tuned preset; a running gateway then re-reads
    the presets. With ``save=False`` only the search runs (`search_tune`): the caller applies
    the result itself, on the right thread, with `apply_tune` and `reload_after_tune`.

    Args:
        cfg: Config to update and save.
        info: Model metadata.
        host: Host snapshot with current free memory.
        intent: What to tune for.
        runner: Launches and measures candidates.
        calibration: Store receiving the trials; also corrects the estimates.
        gw: The gateway, reloaded when running.
        trials: Most launches to make.
        force: Skip the preflight memory check.
        progress: Called with every trial event.
        cancel: Polled between trials and by the runner during one; True stops the search.
        save: Save the result and reload the gateway (the CLI); off for the TUI worker.
        goals: Draft constraints or None for the stored preset's goals.
        base: Reviewed starting model parameters; None resolves the matching preset.
        policy: Settings the user permits the search to recalculate.

    Returns:
        The outcome.

    Raises:
        ActionError: When the preflight refuses (and `force` is off).
        OSError: When tuning.json or the config cannot be written (only with `save`).
    """
    result = search_tune(cfg, info, host, intent, runner, calibration, trials=trials,
                         force=force, progress=progress, cancel=cancel, goals=goals,
                         base=base, policy=policy)
    if not save:
        return TuneOutcome(result)
    apply_tune(cfg, info, result, calibration, goals=goals)
    return reload_after_tune(gw, result)


# --------------------------------------------------------------------------- hints

def count_presets(ini: Path) -> int:
    """Number of model sections in a rendered preset file (the ``[*]`` section not counted).

    Args:
        ini: The ``gateway.ini`` path.

    Returns:
        The count; 0 when the file cannot be read.
    """
    try:
        lines = ini.read_text().splitlines()
    except OSError:
        return 0
    return sum(1 for ln in lines if ln.startswith("[") and ln != "[*]")


def curl_snippet(base_url: str, model: str | None, *, api_key: bool = False,
                 embedding: bool = False, decision: bool = False) -> str:
    """A one-line ``curl`` call against the model's native endpoint.

    Args:
        base_url: Server URL without ``/v1``.
        model: Model id to put in the request, or None to leave it out (standalone servers).
        api_key: Add an Authorization header with a ``YOUR_API_KEY`` placeholder.
        embedding: Call ``/v1/embeddings`` instead of chat completions.
        decision: Call ``/v1/systemone`` with a typed decision request.

    Returns:
        The command line.
    """
    body: dict = {"input": "Hello"} if embedding else {
        "messages": [{"role": "user", "content": "Hello"}]}
    if decision:
        body = {"state": "Checkout is failing and orders are blocked.", "questions": {
            "route": {"type": "choice", "instructions": "Which team should handle this?",
                      "criteria": {"billing": "Payments", "technical": "Bugs or outages"}}}}
    if model:
        body = {"model": model, **body}
    path = "/v1/systemone" if decision else "/v1/embeddings" if embedding else "/v1/chat/completions"
    auth = " -H 'Authorization: Bearer YOUR_API_KEY'" if api_key else ""
    return (f"curl {base_url.rstrip('/')}{path} -H 'Content-Type: application/json'{auth} "
            f"-d '{json.dumps(body)}'")
