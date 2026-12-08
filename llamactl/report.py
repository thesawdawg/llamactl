"""Plain-data views of the core objects, for ``--json`` output and for text rendering.

Every function returns JSON-able dicts and lists (numbers in bytes, seconds, tokens), so a
front end can print them as JSON or format them itself. Nothing here prints or does I/O except
reading a model file's modification time through `Calibration.is_stale`.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import actions, hardware, hf, metrics, network, planner, stack
from .calibration import Calibration
from .command import build_command, command_string
from .config import PRESET_SEP, Config, ModelEntry
from .fmt import duration_str, params_str
from .gateway import GatewayModel, GatewayStatus
from .gguf import ModelInfo
from .guidance import context_guidance, measurement_guidance
from .hardware import Host
from .intents import Intent, applicable
from .measure import Measurement
from .planner import Plan
from .sessions import BASE_PORT, Session
from .support import ArchSupport
from .tuner import TrialEvent, TuneResult
from .usage import Usage

if TYPE_CHECKING:
    from .engines import EngineStatus


def hw_data(host: Host, calibration: Calibration, bin_dir: str, found: bool, build: str,
            windows_ram: int | None = None) -> dict:
    """Hardware summary.

    Args:
        host: Host snapshot.
        calibration: Measured data; supplies a factor per backend present.
        bin_dir: Configured llama.cpp binary folder.
        found: ``llama-server`` exists in `bin_dir`.
        build: llama-server version string, "" when unknown.
        windows_ram: The Windows machine's RAM in bytes (0/None = unknown); only used under WSL.

    Returns:
        Dict with devices, ram, cpu, unified, calibration, llama_cpp and wsl (null off WSL).
    """
    summaries = calibration.summaries(host, build)
    return {
        "devices": [asdict(g) for g in host.gpus],
        "ram": {"total": host.ram_total, "free": host.ram_free},
        "cpu": {"name": host.cpu_name, "threads": host.cpu_threads, "cores": host.cpu_cores},
        "unified": host.unified,
        "calibration": {name: {"factor": round(e.factor, 4), "trials": e.samples,
                               "models": e.models, "scope": e.scope, "legacy": e.legacy,
                               "workload": e.workload, "description": e.description()}
                        for name, e in summaries.items()},
        "llama_cpp": {"bin_dir": bin_dir, "found": found, "build": build},
        "wsl": wsl_data(host, windows_ram),
    } | ({"device_probe": asdict(host.device_probe)} if host.device_probe.status != "unknown" else {}) \
      | ({"android": {"available_cpus": host.cpu_available,
                       "performance_cpus": host.cpu_performance or None,
                       "optimize": host.android_optimized}} if host.android else {})


def wsl_data(host: Host, windows_ram: int | None) -> dict | None:
    """The WSL section of `hw_data`: the mode and the RAM advice, or None off WSL.

    Args:
        host: Host snapshot (what the WSL VM sees).
        windows_ram: The Windows machine's RAM in bytes, or None/0 when unknown.

    Returns:
        ``{"mode", "visible_ram", "windows_ram", "advice"}`` (advice null when unknown), or
        None when this is not WSL.
    """
    mode = network.wsl_mode()
    if mode is None:
        return None
    advice = hardware.wsl_advice(host, windows_ram)
    return {"mode": mode, "visible_ram": host.ram_total, "windows_ram": windows_ram or 0,
            "advice": ({"suggested_gib": advice.suggested_gib, "gain": advice.gain,
                        "worth": advice.worth, "text": advice.text, "snippet": advice.snippet}
                       if advice else None)}


def quant_of(path: Path) -> str:
    """Quantisation tag guessed from the file name, as the TUI shows it ("" when none)."""
    return hf.quant_of(path.name)


def preset_rows(entry: ModelEntry | None, path: Path, calibration: Calibration,
                build: str) -> list[dict]:
    """The model's presets, active one first.

    Args:
        entry: The model's config entry, or None.
        path: Model file.
        calibration: Used to tell whether a tuned preset is stale.
        build: Current llama-server build string ("" when unknown).

    Returns:
        One dict per preset: name, intent, source, active, stale and the measured speed.
    """
    if entry is None:
        return []
    out = []
    for name in sorted(entry.presets, key=lambda n: (n != entry.active, n)):
        p = entry.presets[name]
        m = p.measured
        out.append({"name": name, "intent": p.intent, "source": p.source,
                    "active": name == entry.active,
                    "stale": calibration.is_stale(p, path, build),
                    "gen_tps": m.gen_tps if m and m.ok else None,
                    "effective_tps": m.effective_tps if m and m.ok else None,
                    "measurement_summary": measurement_guidance(m),
                    "latency_ms": m.latency_ms if m and m.ok and m.benchmark_kind == "decision" else None,
                    "goals": p.goals.to_dict()})
    return out


def plan_summary(plan: Plan, slots: int, info: ModelInfo) -> dict:
    """One intent's plan in compact form (for the ``ls`` column and ``plan --all``).

    Args:
        plan: The plan.
        slots: Parallel slots of the intent.
        info: Model metadata (for the MoE verdict label).

    Returns:
        Dict with intent, verdict (plus its display label), ctx_per_slot, slots, cache type,
        total bytes, warnings and MoE expert placement bytes.
    """
    return {"intent": plan.intent, "verdict": plan.verdict,
            "verdict_label": planner.verdict_label(plan.verdict, plan.profile, info,
                                                   plan.support),
            "ctx_per_slot": plan.ctx_per_slot,
            "slots": slots, "cache_type": plan.profile.cache_type_k,
            "needs": plan.budget.total(), "warnings": list(plan.warnings),
            "expert_ram": plan.expert_ram, "layer_gain": plan.layer_gain}


def model_row(path: Path, alias: str, info: ModelInfo | None, error: str, cfg: Config,
              host: Host, calibration: Calibration, build: str,
              support: ArchSupport | None = None) -> dict:
    """One model of ``llamactl ls``.

    Args:
        path: Model file.
        alias: Name clients use for it.
        info: Parsed GGUF header, or None when it could not be read.
        error: Why `info` is None ("" otherwise).
        cfg: Config (default profile, headroom, presets).
        host: Host snapshot.
        calibration: Measured data.
        build: Current llama-server build string.
        support: The architecture support check of the model, or None.

    Returns:
        Dict with alias, path, size, quant, params, error, fits (one summary per applicable
        intent), support (status/label/reason/arch of a blocking check, else None) and presets.
    """
    size = info.size if info else _size(path)
    fits: list[dict] = []
    if info is not None:
        for intent, plan in _plans(cfg, info, host, calibration, support):
            fits.append(plan_summary(plan, intent.slots, info))
    sup = ({"status": support.status.value, "label": support.label(),
            "reason": support.reason(), "arch": support.arch}
           if support is not None and support.blocks else None)
    return {"alias": alias, "path": str(path), "size": size, "quant": quant_of(path),
            "params": params_str(info.parameter_count) if info else "", "error": error,
            "fits": fits, "support": sup,
            "presets": preset_rows(cfg.models.get(str(path)), path, calibration, build)}


def _size(path: Path) -> int:
    """File size, 0 when unreadable."""
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _plans(cfg: Config, info: ModelInfo, host: Host, calibration: Calibration,
           support: ArchSupport | None = None) -> list[tuple[Intent, Plan]]:
    """Plans for every intent that applies to the model."""
    return [(i, actions.plan_for(cfg, info, host, i, calibration, support))
            for i in applicable(info)]


def plan_all_data(cfg: Config, path: Path, alias: str, info: ModelInfo, host: Host,
                  calibration: Calibration, support: ArchSupport | None = None) -> dict:
    """Every applicable intent's plan side by side.

    Args:
        cfg: Config.
        path: Model file.
        alias: Name clients use for it.
        info: Model metadata.
        host: Host snapshot.
        calibration: Measured data.
        support: The architecture support check of the model, or None.

    Returns:
        Dict with the model and a list of `plan_summary` dicts under "plans".
    """
    return {"model": _model(path, alias, info),
            "plans": [plan_summary(p, i.slots, info)
                      for i, p in _plans(cfg, info, host, calibration, support)]}


def _model(path: Path, alias: str, info: ModelInfo) -> dict:
    """Identity block of a model."""
    return {"alias": alias, "path": str(path), "size": info.size, "quant": quant_of(path),
            "params": params_str(info.parameter_count), "layers": info.n_layer}


def plan_data(cfg: Config, path: Path, alias: str, info: ModelInfo, host: Host, plan: Plan,
              intent: Intent) -> dict:
    """Everything ``llamactl plan`` prints for one intent.

    Args:
        cfg: Config (headroom, binary folder, existing presets).
        path: Model file.
        alias: Name clients use for it.
        info: Model metadata.
        host: Host snapshot.
        plan: The plan.
        intent: The intent it was made for.

    Returns:
        Dict with model, intent, verdict, ctx, budget, memory, reasons, warnings, profile,
        existing preset source and the exact command.
    """
    b = plan.budget
    pct = cfg.headroom_pct
    existing = cfg.preset(str(path), plan.intent)
    host = cfg.planning_host(host).for_android_devices(plan.profile.device)
    goals = actions.tuning_goals(cfg, str(path), plan.intent, host=host)
    planned_intent = goals.resolve_intent(intent) if host.android_optimized else intent
    return {
        "model": _model(path, alias, info),
        "intent": {"key": intent.key, "label": intent.label, "description": intent.description,
                   "ctx_min": planner.ctx_bounds(planned_intent, info)[2],
                   "slots": intent.slots},
        "verdict": plan.verdict,
        "verdict_label": planner.verdict_label(plan.verdict, plan.profile, info, plan.support),
        "ctx_per_slot": plan.ctx_per_slot,
        "slots": intent.slots,
        "ctx_total": plan.profile.ctx_size,
        "context_guidance": context_guidance(
            info, intent, goals),
        "budget": {"weights": b.weights, "kv": b.kv, "compute": b.compute,
                   "overhead": b.overhead, "scale": b.scale, "total": b.total(),
                   "uncalibrated_total": b.raw_total(), "calibration": b.calibration_note,
                   "cache_description": b.cache_description, "kv_attention": b.kv_attention,
                   "cpu_only": b.cpu_only},
        "memory": {"vram_total": host.vram_total, "vram_free": host.vram_free,
                   "vram_usable": planner.gpu_limit(host, pct),
                   "ram_total": host.ram_total, "ram_free": host.ram_free,
                   "unified": host.unified, "headroom_pct": pct,
                   "devices": len(host.gpus)},
        "reasons": dict(plan.reasons),
        "warnings": list(plan.warnings),
        "expert_ram": plan.expert_ram,
        "layer_gain": plan.layer_gain,
        "profile": plan.profile.to_dict(),
        "existing_preset": existing.source if existing else None,
        "command": command_string(build_command(cfg, str(path), plan.profile,
                                                plan.profile.port or BASE_PORT)),
    }


def measurement_data(m: Measurement | None) -> dict | None:
    """A measurement as a dict, or None."""
    return m.to_dict() if m else None


def tune_data(alias: str, result: TuneResult, reloaded: bool, factor: float) -> dict:
    """Result of ``llamactl tune``.

    Args:
        alias: Model alias.
        result: What the tuner returned.
        reloaded: The running gateway was told to re-read the presets.
        factor: Calibration factor of the host backend after recording the trials.

    Returns:
        Dict with intent, ok, cancelled, message, the winner and every trial.
    """
    best = result.best
    return {
        "model": alias, "intent": result.intent, "ok": result.ok, "cancelled": result.cancelled,
        "message": result.message, "why": result.why,
        "baseline": None if result.baseline is None else {
            "profile": result.baseline_profile.to_dict() if result.baseline_profile else None,
            "measurement": measurement_data(result.baseline)},
        "best": None if best is None else {
            "how": best.how, "ctx_per_slot": best.ctx_per_slot, "verdict": best.verdict,
            "cache_type": best.profile.cache_type_k, "profile": best.profile.to_dict(),
            "measurement": measurement_data(result.measurement)},
        "closest": None if result.closest is None else {
            "how": result.closest.how, "ctx_per_slot": result.closest.ctx_per_slot,
            "verdict": result.closest.verdict, "profile": result.closest.profile.to_dict(),
            "measurement": measurement_data(result.closest_measurement)},
        "relaxed_goals": None if result.relaxed is None else result.relaxed.to_dict(),
        "stretch": None if result.stretch is None else asdict(result.stretch),
        "fallback": None if result.fallback is None else {
            "how": result.fallback.how, "ctx_per_slot": result.fallback.ctx_per_slot,
            "verdict": result.fallback.verdict, "profile": result.fallback.profile.to_dict(),
            "measurement": measurement_data(result.fallback_measurement)},
        "trials": [{"verdict": t.verdict, "ctx_size": t.profile.get("ctx_size"),
                    "cache_type": t.profile.get("cache_type_k"),
                    "measurement": t.measurement.to_dict()} for t in result.trials],
        "gateway_reloaded": reloaded, "calibration_factor": round(factor, 4),
    }


def event_line(e: TrialEvent) -> str:
    """One progress line for a trial event.

    Args:
        e: The event.

    Returns:
        E.g. ``[2/4] start  ctx down: 8192 ctx, f16 KV, GPU``.
    """
    head = f"[{e.index}/{e.total}]"
    if e.phase == "start" or e.measurement is None:
        eta = f"  (at most ~{duration_str(e.eta_s)} left)" if e.eta_s else ""
        return f"{head} trying  {e.summary}{eta}"
    m = e.measurement
    if not m.ok:
        return f"{head} failed  {e.summary}: {m.error}"
    speed = f"{m.gen_tps:.1f} tok/s" if m.gen_tps else f"{m.prompt_tps:.1f} prompt tok/s"
    if m.benchmark_kind == "decision":
        speed = f"{m.latency_ms:.1f} ms decision latency"
    return f"{head} ok      {e.summary}: {m.vram_used / 1e9:.1f} GB VRAM, {speed}, load {m.load_s:.0f} s"


def ps_data(status: GatewayStatus, models: list[GatewayModel] | None, error: str,
            sessions: list[Session], states: dict[str, str], now: float,
            started: float = 0.0, usage: dict[str, Usage] | None = None,
            residency: dict[str, dict] | None = None) -> dict:
    """Gateway and standalone/attached servers.

    Args:
        status: Gateway process status.
        models: The router's models, or None when they could not be fetched.
        error: Why `models` is None ("" otherwise).
        sessions: Standalone and attached sessions.
        states: Health state by session id ("ready", "loading", "down").
        now: Current Unix time.
        started: Gateway start time (Unix), 0 when unknown.
        usage: Per-process usage by row key ("gw:<model>", "s:<session id>"), or None.
        residency: The supervisor's resident footprints by served name
            (``{"vram", "ram", "source"}``), or None when not supervised.

    Returns:
        Dict with "gateway" and "sessions"; each has ``url`` (what llamactl connects to) and
        ``urls`` (what a client should use: LAN URLs too for a wildcard bind). Each model and
        session gets ``usage`` (pid, cpu_pct, rss, vram, vram_source) or None.
    """
    used = usage or {}
    res = residency or {}

    def u_dict(key: str) -> dict | None:
        u = used.get(key)
        return None if u is None else {
            "pid": u.pid, "cpu_pct": u.cpu_pct, "rss": u.rss,
            "vram": u.vram, "vram_source": u.vram_source}

    model_rows = None if models is None else [
        {"name": m.name, "state": m.state, "exit_code": m.exit_code,
         "usage": u_dict(f"gw:{m.name}"),
         "residency": res.get(m.name)}
        for m in models]
    if model_rows is not None:                  # non-router residents have no router row
        known = {m["name"] for m in model_rows}
        model_rows += [{"name": s, "state": "loaded", "exit_code": None, "usage": None,
                        "residency": res[s]} for s in res if s not in known]
    return {
        "gateway": {"running": status.running, "url": status.url,
                    "urls": network.client_urls_for(status.url, status.host),
                    "healthy": status.healthy,
                    "pid": status.pid, "uptime_s": int(now - started) if started else None,
                    "error": error,
                    "models": model_rows},
        "sessions": [{"id": s.id, "name": s.name, "url": s.url,
                      "urls": [s.url] if s.external else s.urls, "pid": s.pid,
                      "external": s.external, "log": s.log,
                      "state": states.get(s.id, "down"),
                      "uptime_s": int(now - s.started) if s.started else None,
                      "usage": u_dict(f"s:{s.id}")}
                     for s in sessions],
    }


def engines_data(statuses: "list[EngineStatus]",
                 cfg: "Config | None" = None) -> dict:
    """Engine statuses for ``llamactl engines`` (also what ``--json`` prints).

    Args:
        statuses: Result of `engines.detect_all`.
        cfg: The config; given, each row gets ``source`` — ``llamactl <version>`` for
            llamactl's own install, ``user`` for a configured path, ``system`` for PATH.

    Returns:
        ``{"engines": [...]}`` with name, label, enabled, state (``found`` / ``missing`` /
        ``disabled`` / ``not supported yet``), version, location, tier, caps,
        ``key`` (``set``|``unset`` — never the key itself), ``source`` and problems
        per engine.
    """
    from . import installer
    out = []
    for s in statuses:
        state = ("disabled" if not s.enabled else
                 "not supported yet" if not s.implemented else
                 "found" if s.info is not None else "missing")
        info = s.info
        out.append({
            "name": s.name, "label": s.label, "enabled": s.enabled,
            "implemented": s.implemented, "state": state,
            "version": info.version if info else "",
            "location": info.location if info else "",
            "tier": info.tier if info else "",
            "caps": sorted(info.caps) if info else [],
            "key": "set" if s.key_set else "unset",
            "source": installer.engine_source(s.name, cfg) if cfg is not None else "",
            "problems": list(s.problems),
        })
    return {"engines": out}


def stats_data(records: list[metrics.RequestRecord], by: str = "user", days: int = 7) -> dict:
    """Gateway request usage for ``llamactl stats``.

    Args:
        records: The metrics records (already filtered by time).
        by: Grouping: "user", "model", "day", "endpoint" or "engine".
        days: Days of history the records cover (0 = all).

    Returns:
        ``by``/``days``, plus ``groups`` (one row per key) and ``totals`` — see
        `metrics.aggregate`.
    """
    return {"by": by, "days": days, **metrics.aggregate(records, by)}


def stack_data(cfg: Config, rep: "stack.StackReport", host: Host) -> dict:
    """Everything ``llamactl stack`` prints: the recommendation and the current stack.

    Args:
        cfg: Config (aliases, existing presets, the stored stack).
        rep: What `stack.recommend` evaluated.
        host: Host snapshot the plans were made for.

    Returns:
        ``choice`` (member rows with verdicts, contexts, needs and existing preset
        sources, plus the combined footprint), runner-up ``alternatives``, ``notes``,
        the ``current`` stored stack and the ``memory`` it was compared against.
    """
    def member(m: "stack.StackMember", role: str) -> dict:
        ent = cfg.models.get(m.model)
        alias = ent.alias if ent and ent.alias else Path(m.model).stem
        p, existing = m.plan, cfg.preset(m.model, m.intent.key)
        ctk, ctv = p.profile.cache_type_k, p.profile.cache_type_v
        return {"role": role, "model": m.model, "alias": alias,
                "served": f"{alias}{PRESET_SEP}{m.intent.key}",
                "intent": m.intent.key, "verdict": p.verdict,
                "verdict_label": planner.verdict_label(p.verdict, p.profile, m.info, p.support),
                "ctx_per_slot": p.ctx_per_slot, "slots": p.profile.parallel,
                "cache": ctk if ctk == ctv else f"{ctk}/{ctv}",
                "needs": p.budget.total(), "size": m.info.size,
                "warnings": list(p.warnings),
                "existing_preset": existing.source if existing else None}

    def choice_data(c: "stack.StackChoice") -> dict:
        return {"llm": member(c.llm, "llm"),
                "decision": member(c.decision, "decision") if c.decision else None,
                "combined": c.combined, "note": c.note}

    current = None
    if cfg.stack is not None:
        names = cfg.stack.served_names(cfg)
        current = {"llm": names[0], "decision": names[1] if len(names) > 1 else None,
                   "models_max": cfg.gateway.models_max}
    presets = {name: {"members": list(sel.served_names(cfg)),
                      "active": name == cfg.active_stack}
               for name, sel in sorted(cfg.stacks.items())}
    return {"choice": choice_data(rep.choice) if rep.choice else None,
            "alternatives": [choice_data(c) for c in rep.considered[1:4]],
            "notes": list(rep.notes), "current": current,
            "presets": presets, "active_stack": cfg.active_stack,
            "memory": {"vram_total": host.vram_total, "vram_free": host.vram_free,
                       "vram_usable": planner.gpu_limit(host, cfg.headroom_pct),
                       "ram_free": host.ram_free, "devices": len(host.gpus),
                       "unified": host.unified, "headroom_pct": cfg.headroom_pct}}
