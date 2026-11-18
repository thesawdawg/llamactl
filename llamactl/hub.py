"""The model hub: one catalog over every detected engine's models (SPEC 22.6).

`build` merges the `models()` of every detected, enabled, implemented engine into one list
of `HubModel`s. The same file reached through two folders (or reported by two engines) is one
entry by realpath; different paths with equal size merge only when the SHA-256 of their first
bytes agrees, and are reported as "same file content", never "same model". `resolve` is the
hub-level counterpart of `library.resolve_model`.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from . import actions, intents, library, planner
from .calibration import Calibration
from .config import Config, derive_alias
from .engines import KNOWN
from .engines.base import Engine, EngineModel
from .gguf import GGUFError, ModelInfoCache, read_model_info
from .hardware import Host
from .render import gb
from .support import SupportChecker
from .tuner import ServerRunner

FIT_FITS, FIT_SPILLS, FIT_TOO_BIG, FIT_UNKNOWN = "fits", "spills", "too_big", "unknown"
"""`HubModel.fit` values: how the model would sit in this host's memory."""

_PATH_KEYED = ("llamacpp", "ik_llamacpp", "koboldcpp")
"""llama.cpp-family engines: their hub keys are absolute paths, not ``<engine>:<ref>``."""

_KIND_INTENT = {"embed": "embed", "decision": "decision", "image": "image",
                "speech": "speech", "transcribe": "transcribe"}
"""Fit intent for non-text kinds (text uses the configured default intent)."""

HEAD_BYTES = 4 << 20
"""Bytes of a file `head_digest` covers."""


@dataclass(frozen=True)
class HubModel:
    """One model in the hub, possibly reachable through several paths or engines.

    Attributes:
        key: Config key: the absolute first path for file-backed models, else
            ``"<engine>:<ref>"``.
        alias: Name clients use; unique across the hub.
        served: Served name: the bare alias for llama.cpp-family engines,
            ``"<engine>/<alias>"`` otherwise.
        kind: text | embed | decision | image | speech | transcribe.
        size: Bytes on disk; 0 for stores that do not report one.
        format: "gguf" today; engines add theirs later.
        paths: Every path holding this content (duplicates); empty for attached stores.
        engines: Engines that can serve it, in `KNOWN` order.
        engine: The chosen engine: the config's pick when it can serve it, else the
            first of `engines`.
        caps: Capabilities of the chosen engine's `EngineModel`.
        fit: One of the ``FIT_*`` values.
        fit_source: Which rule produced `fit`: "planner", "engine" or "size"
            ("" when `build` ran with ``assess_fit=False``).
        fit_reason: One line naming the numbers behind `fit`.
        present: Files exist (or the engine reports the model).
        engine_model: The chosen engine's `EngineModel`, for `engine.upstream`.
    """

    key: str
    alias: str
    served: str
    kind: str
    size: int
    format: str
    paths: tuple[Path, ...]
    engines: tuple[str, ...]
    engine: str
    caps: frozenset[str]
    fit: str
    fit_source: str
    fit_reason: str
    present: bool
    engine_model: EngineModel


def head_digest(path: Path, size: int = HEAD_BYTES) -> str:
    """The SHA-256 hex digest of the first `size` bytes of `path` (4 MiB by default).

    Args:
        path: File to read.
        size: How much of the head to cover.

    Returns:
        Hex digest.

    Raises:
        OSError: When the file cannot be opened (the caller keeps the paths separate).
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read(size))
    return h.hexdigest()


def resolve(query: str, models: Sequence[HubModel]) -> HubModel:
    """The hub model `query` means: exact served/alias, then key, then a unique substring.

    Args:
        query: What the user typed.
        models: The hub's entries.

    Returns:
        The matching `HubModel`.

    Raises:
        LookupError: When nothing matches, or several models do (the same error type and
            messages `library.resolve_model` raises).
    """
    q = query.strip()
    if not q:
        raise LookupError("empty model name" + _available(models))
    steps = (
        [m for m in models if m.served == q or m.alias == q],
        [m for m in models if m.key == q],
        [m for m in models if q.lower() in m.served.lower()
         or q.lower() in m.alias.lower() or q.lower() in m.key.lower()],
    )
    for hits in steps:
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            names = ", ".join(sorted(m.served for m in hits))
            raise LookupError(f"'{query}' is ambiguous; it matches: {names}")
    raise LookupError(f"no model matches '{query}'" + _available(models))


def _available(models: Sequence[HubModel]) -> str:
    """Suffix listing the hub's served names for an error message."""
    if not models:
        return " (no models found; check the model directories)"
    names = sorted(m.served for m in models)
    more = (f", ... ({len(names) - library.MAX_LISTED} more)"
            if len(names) > library.MAX_LISTED else "")
    return ". Available: " + ", ".join(names[:library.MAX_LISTED]) + more


@dataclass
class _Contribution:
    """One engine's `EngineModel` inside a merged hub entry."""

    engine: Engine
    model: EngineModel


def build(cfg: Config, engines: Sequence[Engine], host: Host | None, *,
          assess_fit: bool = True,
          fit_gguf: Callable[[Path, str], tuple[str, str]] | None = None,
          digest: Callable[[Path], str] = head_digest) -> list[HubModel]:
    """Merge every engine's `models()` into hub entries.

    Grouping: the same realpath of a model's first file is one entry; entries of equal size
    then compare `digest` (computed only on that collision) and merge equal digests into one
    entry holding every path. Models without files (attached stores) never merge.

    Args:
        cfg: The config (aliases, `ModelEntry.engine`, default intent, headroom).
        engines: Engine objects of the detected, enabled, implemented engines.
        host: Host snapshot (may be None only with ``assess_fit=False``).
        assess_fit: Assess fit verdicts; False (the supervisor's route build) skips all
            planning and hardware probing — every entry gets ``unknown``/""/"".
        fit_gguf: (path, intent key) -> (verdict, label) for llama.cpp-family models;
            the default plans with `actions.plan_for`, the call `report.model_row` uses.
        digest: Content digest of a file's head, consulted only on size collisions.

    Returns:
        One `HubModel` per entry, sorted by key.
    """
    if assess_fit:
        fit_gguf = fit_gguf or _default_fit_gguf(cfg, host)
    groups = _groups(cfg, engines, digest)
    taken = {e.alias for e in cfg.models.values() if e.alias}
    return [_hub_model(cfg, host, g, taken, fit_gguf, assess_fit)
            for g in sorted(groups, key=_sort_key)]


def _sort_key(g: list[_Contribution]) -> str:
    """Deterministic entry order: first path, else the first engine's ``<engine>:<ref>``."""
    paths = _paths(g)
    return paths[0].as_posix() if paths else _first_ref(g)


def _groups(cfg: Config, engines: Sequence[Engine],
            digest: Callable[[Path], str]) -> list[list[_Contribution]]:
    """Contributions merged by realpath, then by size + content digest."""
    groups: list[list[_Contribution]] = []
    by_real: dict[str, list[_Contribution]] = {}
    for eng in engines:
        for m in eng.models(cfg):
            c = _Contribution(eng, m)
            if not m.files:
                groups.append([c])      # attached stores never merge
                continue
            real = os.path.realpath(m.files[0])
            if real not in by_real:
                by_real[real] = []
                groups.append(by_real[real])
            by_real[real].append(c)
    sizes = [max((c.model.size for c in g), default=0) for g in groups]
    merged: list[list[_Contribution]] = []
    by_digest: dict[tuple[int, str], list[_Contribution]] = {}
    for g, size in zip(groups, sizes):
        if not size or sizes.count(size) == 1:
            merged.append(g)
            continue
        try:
            key = (size, digest(g[0].model.files[0]))
        except OSError:
            merged.append(g)            # unreadable heads never merge
            continue
        if key not in by_digest:
            by_digest[key] = []
            merged.append(by_digest[key])
        by_digest[key].extend(g)
    return merged


def _paths(g: list[_Contribution]) -> list[Path]:
    """Every distinct file path the group's models report, sorted."""
    seen: dict[str, Path] = {}
    for c in g:
        for p in c.model.files:
            seen.setdefault(str(p), p)
    return [seen[k] for k in sorted(seen)]


def _first_ref(g: list[_Contribution]) -> str:
    """``<engine>:<ref>`` for the group's first engine in `KNOWN` order (store models)."""
    order = list(KNOWN)
    name = min((c.engine.name for c in g),
               key=lambda n: order.index(n) if n in order else len(order))
    return f"{name}:{next(c.model.ref for c in g if c.engine.name == name)}"


def _hub_model(cfg: Config, host: Host | None, g: list[_Contribution], taken: set[str],
               fit_gguf: Callable[[Path, str], tuple[str, str]] | None,
               assess_fit: bool) -> HubModel:
    """Assemble one `HubModel` from a merged contribution group.

    Aliases: a configured `cfg.models[key].alias` wins; otherwise one is derived from the
    model's ref, unique across the hub — for llama.cpp paths that is exactly what
    `library.aliases_for` derives today.
    """
    order = list(KNOWN)
    paths = _paths(g)
    names = tuple(sorted({c.engine.name for c in g},
                         key=lambda n: order.index(n) if n in order else len(order)))
    # A duplicate keeps the key of the path the config already knows, so its presets stay.
    key = next((str(q) for q in paths if str(q) in cfg.models), str(paths[0])) if paths \
        else _first_ref(g)
    ent = cfg.models.get(key)
    chosen = ent.engine if ent is not None and ent.engine in names else names[0]
    chosen_c = next(c for c in g if c.engine.name == chosen)
    if ent is not None and ent.alias:
        alias = ent.alias
    else:
        alias = derive_alias(chosen_c.model.ref, taken)
        taken.add(alias)
    kind, size = chosen_c.model.kind, max((c.model.size for c in g), default=0)
    # Only the private router serves bare aliases; ik is llama.cpp-family for keys
    # and fit but has no router mode, so it routes like every other engine.
    served = alias if chosen == "llamacpp" else f"{chosen}/{alias}"
    if assess_fit:
        fit, source, reason = _fit(cfg, host, paths, names, chosen_c, kind, size, fit_gguf)
    else:
        fit, source, reason = FIT_UNKNOWN, "", ""
    return HubModel(key=key, alias=alias, served=served, kind=kind, size=size,
                    format="gguf" if paths else "", paths=tuple(paths), engines=names,
                    engine=chosen, caps=chosen_c.model.caps,
                    fit=fit, fit_source=source, fit_reason=reason,
                    present=any(p.exists() for p in paths) if paths else True,
                    engine_model=chosen_c.model)


def _fit(cfg: Config, host: Host, paths: list[Path], names: tuple[str, ...],
         chosen_c: _Contribution, kind: str, size: int,
         fit_gguf: Callable[[Path, str], tuple[str, str]]) -> tuple[str, str, str]:
    """(fit, source, reason): the planner for llama.cpp-family, the engine's optional
    `fit` hook, else the byte-size rule."""
    if any(n in _PATH_KEYED for n in names):
        intent = _KIND_INTENT.get(kind, cfg.default_intent)
        try:
            verdict, label = fit_gguf(paths[0], intent)
        except (GGUFError, OSError) as e:
            return FIT_UNKNOWN, "planner", f"cannot read it: {e}"
        if verdict == planner.VERDICT_GPU:
            return FIT_FITS, "planner", label
        if verdict == planner.VERDICT_SPILL:
            return FIT_SPILLS, "planner", "spills to CPU"
        if verdict == planner.VERDICT_CPU:
            return FIT_SPILLS, "planner", "runs on CPU only"
        if verdict == planner.VERDICT_NO:
            return FIT_TOO_BIG, "planner", label
        return FIT_UNKNOWN, "planner", label or "the planner cannot assess it"
    hook = getattr(chosen_c.engine, "fit", None)
    if hook is not None:
        try:
            out = hook(cfg, chosen_c.model, host)
        except Exception:        # an engine hook must never break `ls`
            out = None
        if out is not None:
            return out[0], "engine", out[1]
    return _size_fit(size, host, cfg.headroom_pct)


def _size_fit(size: int, host: Host, headroom_pct: float) -> tuple[str, str, str]:
    """The byte-size fallback (source "size"): free VRAM, then VRAM + free RAM."""
    if size <= 0:
        return FIT_UNKNOWN, "size", "size unknown"
    headroom = planner.headroom_bytes(host.vram_total, headroom_pct)
    if size + headroom <= host.vram_free:
        return FIT_FITS, "size", \
            f"{gb(size)} + {headroom_pct}% headroom fits in {gb(host.vram_free)} free VRAM"
    if size + headroom <= host.vram_free + host.ram_free:
        return FIT_SPILLS, "size", \
            (f"{gb(size)} exceeds free VRAM ({gb(host.vram_free)}) "
             f"but fits with {gb(host.ram_free)} free RAM")
    return FIT_TOO_BIG, "size", \
        f"{gb(size)} exceeds free VRAM + RAM ({gb(host.vram_free + host.ram_free)})"


def _default_fit_gguf(cfg: Config, host: Host) -> Callable[[Path, str], tuple[str, str]]:
    """The planner-based `fit_gguf`: the same `actions.plan_for` `report.model_row` calls.

    Reads GGUF headers through the read-only cache, plans with the stored calibration and
    the architecture support check, and returns (verdict, verdict label).
    """
    cache = ModelInfoCache(writable=False)
    checker = SupportChecker(cfg.bin_dir, writable=False)
    state: dict[str, Any] = {}

    def fit(path: Path, intent_key: str) -> tuple[str, str]:
        """The (verdict, label) pair for `path` under the `intent_key` intent."""
        info = cache.get(path)
        if info is None:
            info = read_model_info(path)
            cache.put(info)                    # in-memory only: the cache is not writable
        if "cal" not in state:
            state["cal"] = Calibration.load()
            state["build"] = ServerRunner(cfg).build()
            state["cal"].build = state["build"]
        intent = intents.by_key.get(intent_key) or intents.by_key.get(cfg.default_intent) \
            or intents.by_key["chat"]
        sup = checker.check(info.architecture, state["build"])
        plan = actions.plan_for(cfg, info, host, intent, state["cal"], sup)
        return plan.verdict, planner.verdict_label(plan.verdict, plan.profile, info,
                                                   plan.support)
    return fit
