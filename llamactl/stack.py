"""Agent stack: an LLM plus a System One decision model kept loaded together.

`recommend` plans every compatible pair with the partner's memory reserved, ranks the
pairs that can stay resident, and returns the best one with the reasoning. `member_host`
yields the reduced host each member is tuned on, so the measured candidate is sized for
co-residency. Everything here is planning arithmetic: nothing writes config or launches
a process.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from . import planner
from .calibration import Calibration
from .config import Config, Profile
from .gguf import ModelInfo
from .hardware import Host
from .intents import Intent, by_key
from .planner import (VERDICT_CPU, VERDICT_GPU, VERDICT_NO, VERDICT_SPILL,
                      VERDICT_UNSUPPORTED, Plan, device_usable, gpu_limit)
from .support import ArchSupport

LLM_INTENT = "agent"                                # default intent the LLM is tuned for
DECISION_INTENTS = ("decision", "decision-context")  # System One intents, cheap first

_FITS = (VERDICT_GPU, VERDICT_SPILL, VERDICT_CPU)
_RANK = {VERDICT_UNSUPPORTED: -1, VERDICT_NO: 0, VERDICT_CPU: 1,
         VERDICT_SPILL: 2, VERDICT_GPU: 3}


@dataclass(frozen=True)
class StackMember:
    """One half of the stack: a model, its intent and its co-resident plan.

    Attributes:
        model: Model file path.
        info: Model metadata.
        intent: The intent it is planned and tuned for.
        plan: The plan, computed with the partner's footprint already reserved.
    """

    model: str
    info: ModelInfo
    intent: Intent
    plan: Plan


@dataclass(frozen=True)
class StackChoice:
    """A pair that can stay loaded at once, or an LLM alone when no decision model exists.

    Attributes:
        llm: The generative model.
        decision: The System One model, or None when none is available/viable.
        note: Why this shape was chosen (e.g. the decision intent recommendation).
    """

    llm: StackMember
    decision: StackMember | None = None
    note: str = ""

    @property
    def combined(self) -> int:
        """Bytes both members would keep resident at once (estimated)."""
        total = self.llm.plan.budget.total()
        return total + (self.decision.plan.budget.total() if self.decision else 0)

    def members(self) -> tuple[StackMember, ...]:
        """Both members, LLM first."""
        return (self.llm,) + ((self.decision,) if self.decision else ())


@dataclass(frozen=True)
class StackReport:
    """The outcome of evaluating the library for a stack.

    Attributes:
        choice: The recommended pair, or None when nothing can be co-resident.
        considered: Viable pairs, best first (choice included).
        notes: Explanations: why nothing was chosen, or caveats about the choice.
    """

    choice: StackChoice | None
    considered: tuple[StackChoice, ...] = ()
    notes: tuple[str, ...] = ()


def reserved_host(host: Host, plan: Plan, headroom_pct: float = 10) -> Host:
    """A host view that treats `plan`'s estimated footprint as already resident.

    GPU plans subtract from the devices' ``reserved`` bytes (shared across devices in
    proportion to their usable memory, like a tensor split); CPU plans and the RAM part
    of a spill subtract from free RAM. ``Device.reserved`` shrinks both ``vram_free``
    and the planner's ``gpu_limit`` without changing the hardware identity, so tuning
    trials still record under this machine's calibration key.

    Args:
        host: Real resource snapshot.
        plan: The partner's plan (its ``budget`` is the resident footprint).
        headroom_pct: Headroom used to split the reservation across devices.

    Returns:
        The reduced host; `host` unchanged when the plan cannot fit anyway.
    """
    total = plan.budget.total()
    if plan.verdict not in _FITS or total <= 0:
        return host
    if plan.budget.cpu_only or plan.verdict == VERDICT_CPU or not host.gpus:
        return replace(host, ram_free=max(0, host.ram_free - total))
    vram = min(total, gpu_limit(host, headroom_pct)) if plan.verdict == VERDICT_SPILL else total
    weights = [device_usable(g.total, headroom_pct) for g in host.gpus]
    pool = sum(weights) or 1
    gpus = [replace(g, reserved=g.reserved + int(vram * w / pool))
            for g, w in zip(host.gpus, weights)]
    return replace(host, gpus=gpus, ram_free=max(0, host.ram_free - (total - vram)))


def member_host(host: Host, choice: StackChoice, member: str,
                headroom_pct: float = 10) -> Host:
    """The host one member is planned/tuned on: the real host minus its partner.

    Args:
        host: Real resource snapshot.
        choice: The recommended pair.
        member: "llm" or "decision".
        headroom_pct: Forwarded to `reserved_host`.

    Returns:
        The reduced host (the real one when there is no partner or `member` is unknown).
    """
    partner = {"llm": choice.decision, "decision": choice.llm}.get(member)
    if partner is None:
        return host
    return reserved_host(host, partner.plan, headroom_pct)


def _plan(intent: Intent, info: ModelInfo, host: Host, base: Profile, cfg: Config,
          calibration: Calibration | None, support: ArchSupport | None) -> Plan:
    """`planner.plan` with the config's default profile and headroom."""
    return planner.plan(intent, info, host, base, cfg.headroom_pct, calibration, support)


def _pair(intent: Intent, llm: tuple[str, ModelInfo], decision: tuple[str, ModelInfo, Intent],
          cfg: Config, host: Host, calibration: Calibration | None,
          support: Mapping[str, ArchSupport]) -> StackChoice | None:
    """Plan one LLM/decision pair with symmetric reservation; None when not co-resident.

    The decision model is planned first (its intents are rigid), its footprint reserved,
    then the LLM is planned in what remains. The decision plan is finally recomputed with
    the LLM's footprint reserved so both members carry their co-resident plan.
    """
    l_path, l_info = llm
    d_path, d_info, d_intent = decision
    first = _plan(d_intent, d_info, host, cfg.default_profile, cfg, calibration,
                  support.get(d_path))
    if first.verdict not in _FITS:
        return None
    l_plan = _plan(intent, l_info, reserved_host(host, first, cfg.headroom_pct),
                   cfg.default_profile, cfg, calibration, support.get(l_path))
    if l_plan.verdict not in _FITS:
        return None
    d_plan = _plan(d_intent, d_info, reserved_host(host, l_plan, cfg.headroom_pct),
                   cfg.default_profile, cfg, calibration, support.get(d_path))
    if d_plan.verdict not in _FITS:
        return None
    return StackChoice(StackMember(l_path, l_info, intent, l_plan),
                       StackMember(d_path, d_info, d_intent, d_plan))


def _score(choice: StackChoice) -> tuple:
    """Sort key: GPU residency, then LLM context and size, then the decision side."""
    llm, dec = choice.llm, choice.decision
    return (_RANK[llm.plan.verdict], llm.plan.ctx_per_slot,
            llm.info.parameter_count or llm.info.size,
            _RANK[dec.plan.verdict] if dec else 0,
            dec.info.size if dec else 0)


def _decision_pick(candidates: list[StackChoice]) -> StackChoice:
    """The better decision intent for one (llm, decision-model) pair.

    ``decision-context`` is recommended when it costs the LLM nothing and stays on the
    GPU; otherwise the short-state ``decision`` intent wins for latency. Candidates are
    the same pair under each decision intent.
    """
    if len(candidates) == 1:
        return candidates[0]
    best = max(candidates, key=_score)
    tied = [c for c in candidates
            if _score(c)[:3] == _score(best)[:3] and c.decision is not None]
    bigger = [c for c in tied if c.decision.intent.key == "decision-context"
              and c.decision.plan.verdict == VERDICT_GPU]
    if bigger:
        return replace(bigger[0], note="decision-context recommended: the larger state "
                                       "stays on the GPU next to the LLM")
    return replace(best, note="")


def candidates(models: Mapping[str, ModelInfo], intent: Intent,
               support: Mapping[str, ArchSupport] | None = None
               ) -> tuple[list[tuple[str, ModelInfo]], list[tuple[str, ModelInfo]]]:
    """The models a user may pick for each stack role.

    Args:
        models: Readable models by path (``str(path) -> ModelInfo``).
        intent: The generative intent the LLM would be tuned for.
        support: Architecture checks by path; blocking ones exclude a model.

    Returns:
        (llm candidates, decision candidates), in the mapping's order.
    """
    support = support or {}
    blocked = {p for p, s in support.items() if s.blocks}
    llms = [(p, i) for p, i in models.items() if intent.applies(i) and p not in blocked]
    ds = [(p, i) for p, i in models.items() if i.is_decision and p not in blocked]
    return llms, ds


def solo_plan(intent: Intent, info: ModelInfo, host: Host, cfg: Config,
              calibration: Calibration | None = None,
              support: ArchSupport | None = None) -> Plan:
    """The plan a model would get alone; explains why a picked pair cannot fit.

    Args:
        intent: The intent to plan for.
        info: Model metadata.
        host: Host resource snapshot.
        cfg: Config (default profile, headroom).
        calibration: Measured corrections, or None.
        support: The model's architecture check, or None.

    Returns:
        The solo plan.
    """
    return _plan(intent, info, host, cfg.default_profile, cfg, calibration, support)


def evaluate(intent: Intent, llm: tuple[str, ModelInfo],
             decision: tuple[str, ModelInfo] | None, cfg: Config, host: Host,
             calibration: Calibration | None = None,
             support: Mapping[str, ArchSupport] | None = None,
             *, decision_intent: str | None = None) -> StackChoice | None:
    """Plan one user-picked pair (or an LLM alone) for co-residency.

    Args:
        intent: The intent the LLM is tuned for.
        llm: (path, info) of the generative model.
        decision: (path, info) of the System One model, or None for an LLM-only stack.
        cfg: Config (default profile, headroom).
        host: Host resource snapshot.
        calibration: Measured corrections, or None.
        support: Architecture checks by path.
        decision_intent: Force ``decision`` or ``decision-context``; None picks per pair.

    Returns:
        The pair carrying both members' co-resident plans, or None when they
        cannot stay loaded together.
    """
    support = support or {}
    if decision is None:
        plan = solo_plan(intent, llm[1], host, cfg, calibration, support.get(llm[0]))
        return (StackChoice(StackMember(llm[0], llm[1], intent, plan))
                if plan.verdict in _FITS else None)
    keys = (decision_intent,) if decision_intent else DECISION_INTENTS
    pairs = [c for k in keys
             if (c := _pair(intent, llm, (decision[0], decision[1], by_key[k]),
                            cfg, host, calibration, support)) is not None]
    return _decision_pick(pairs) if pairs else None


def recommend(models: Mapping[str, ModelInfo], cfg: Config, host: Host,
              calibration: Calibration | None = None,
              support: Mapping[str, ArchSupport] | None = None,
              *, llm_intent: str = LLM_INTENT, decision_intent: str | None = None,
              llm: str | None = None, decision: str | None = None) -> StackReport:
    """Pick the best LLM + System One pair that can stay loaded on this host.

    Args:
        models: Readable models by path (``str(path) -> ModelInfo``).
        cfg: Config (default profile, headroom).
        host: Host resource snapshot.
        calibration: Measured corrections, or None.
        support: Architecture checks by path; blocking ones exclude a model.
        llm_intent: Intent the LLM is tuned for.
        decision_intent: Force ``decision`` or ``decision-context``; None lets the
            hardware recommendation pick per pair.
        llm: Force this model path as the LLM.
        decision: Force this model path as the decision model.

    Returns:
        The report: the chosen pair (or LLM alone / nothing) plus the reasons.

    Raises:
        LookupError: On an unknown intent key.
    """
    support = support or {}
    generative = tuple(i.key for i in by_key.values() if i.key not in DECISION_INTENTS + ("embed",))
    if llm_intent not in generative:
        raise LookupError(f"'{llm_intent}' is not a generative intent ({', '.join(generative)})")
    if decision_intent is not None and decision_intent not in DECISION_INTENTS:
        raise LookupError(f"'{decision_intent}' is not a decision intent "
                          f"({', '.join(DECISION_INTENTS)})")
    intent = by_key[llm_intent]
    all_llms, all_ds = candidates(models, intent, support)
    llms = [(p, i) for p, i in all_llms if llm is None or p == llm]
    d_models = [(p, i) for p, i in all_ds if decision is None or p == decision]
    notes: list[str] = []
    if not llms:
        why = (f"{llm} is not usable as the stack LLM" if llm else
               f"no generative models suit the '{llm_intent}' intent")
        return StackReport(None, notes=(why,))
    groups: list[list[StackChoice]] = []
    for d_path, d_info in d_models:
        keys = (decision_intent,) if decision_intent else DECISION_INTENTS
        for l_path, l_info in llms:
            if l_path == d_path:
                continue
            pairs = [p for p in (_pair(intent, (l_path, l_info), (d_path, d_info, by_key[k]),
                                       cfg, host, calibration, support)
                                 for k in keys) if p is not None]
            if pairs:
                groups.append(pairs)
    considered = sorted((_decision_pick(g) for g in groups), key=_score, reverse=True)
    if not d_models:
        notes.append(f"{decision} is not a System One (decision) model" if decision else
                     "no System One (decision) models found; the stack is LLM-only until "
                     "one is added")
    elif not considered:
        notes.append("no LLM and decision model pair fits in memory together")
    if considered:
        best = considered[0]
        if best.note:
            notes.append(best.note)
        return StackReport(best, tuple(considered), tuple(notes))
    if d_models:
        return StackReport(None, (), tuple(notes))
    # No decision model at all: plan the strongest LLM alone so the stack still works.
    solo = [StackChoice(StackMember(p, i, intent, _plan(intent, i, host, cfg.default_profile,
                                                      cfg, calibration, support.get(p))))
            for p, i in llms]
    viable = [c for c in solo if c.llm.plan.verdict in _FITS]
    viable.sort(key=_score, reverse=True)
    if not viable:
        notes.append("no generative model fits this host")
        return StackReport(None, (), tuple(notes))
    return StackReport(viable[0], tuple(viable), tuple(notes))
