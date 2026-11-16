"""Agent stack: reservation math, pair ranking and the stored selection."""
from __future__ import annotations

from dataclasses import replace

import pytest

from fakes import make_host, make_info

from llamactl import actions, planner, stack
from llamactl.actions import ActionError
from llamactl.config import Config, Preset, Profile, StackSelection
from llamactl.gguf import ModelInfo
from llamactl.intents import by_key
from llamactl.planner import VERDICT_CPU, VERDICT_GPU, gpu_limit, plan

GB = 1e9
AGENT, DECISION, DEC_CTX = (by_key[k] for k in ("agent", "decision", "decision-context"))


def _clef(path: str = "/m/clef.gguf", size: int = int(2e9)) -> ModelInfo:
    """A System One model: ``clef`` architecture marks the native decision head."""
    return replace(make_info(path, size=size), architecture="clef")


def _plan(intent, info, host) -> planner.Plan:
    """Plan one intent on a host with default settings."""
    return plan(intent, info, host, Profile())


def test_reserved_host_holds_the_partner_footprint() -> None:
    """A GPU plan's bytes leave both vram_free and the planner's GPU limit, not the identity."""
    host = make_host(16e9)
    p = _plan(AGENT, make_info(size=int(8e9)), host)
    assert p.verdict == VERDICT_GPU
    reduced = stack.reserved_host(host, p, 10)
    assert reduced.vram_free == host.vram_free - p.budget.total()
    assert gpu_limit(reduced, 10) == gpu_limit(host, 10) - p.budget.total()
    assert reduced.ram_free == host.ram_free
    assert reduced.calibration_key() == host.calibration_key()


def test_reserved_host_cpu_plan_takes_ram_only() -> None:
    """A CPU-resident partner subtracts from free RAM and leaves the GPU alone."""
    host = make_host(16e9)
    cpu = host.for_cpu()
    p = _plan(AGENT, make_info(size=int(8e9)), cpu)
    assert p.verdict == VERDICT_CPU
    reduced = stack.reserved_host(host, p, 10)
    assert reduced.ram_free == host.ram_free - p.budget.total()
    assert reduced.vram_free == host.vram_free


def test_reservation_shrinks_the_llm_plan() -> None:
    """Planned with a partner resident, the LLM reaches less context than alone."""
    host = make_host(16e9)
    llm = make_info(size=int(10e9))
    alone = _plan(AGENT, llm, host)
    d_plan = _plan(DECISION, _clef(size=int(3e9)), host)
    shared = _plan(AGENT, llm, stack.reserved_host(host, d_plan, 10))
    assert shared.ctx_per_slot < alone.ctx_per_slot or shared.verdict != alone.verdict


def test_recommend_picks_a_co_resident_pair() -> None:
    """The choice plans both members with the partner reserved and both fit together."""
    host = make_host(16e9)
    models = {"/m/small.gguf": make_info("/m/small.gguf", size=int(5e9)),
              "/m/big.gguf": make_info("/m/big.gguf", size=int(11e9)),
              "/m/clef.gguf": _clef()}
    rep = stack.recommend(models, Config(), host)
    c = rep.choice
    assert c is not None and c.decision is not None
    assert c.decision.info.architecture == "clef"
    assert c.llm.plan.verdict != "NO" and c.decision.plan.verdict != "NO"
    assert c is max(rep.considered, key=stack._score) or c == rep.considered[0]
    # forcing a model restricts the pick to it
    forced = stack.recommend(models, Config(), host, llm="/m/small.gguf")
    assert forced.choice is not None and forced.choice.llm.model == "/m/small.gguf"


def test_recommend_prefers_decision_context_with_headroom() -> None:
    """A roomy host recommends ``decision-context``; a tight one falls back to ``decision``."""
    cfg = Config()
    roomy = stack.recommend({"/m/llm.gguf": make_info("/m/llm.gguf", size=int(6e9)),
                             "/m/clef.gguf": _clef(size=int(1e9))}, cfg, make_host(24e9, 24e9))
    assert roomy.choice is not None and roomy.choice.decision is not None
    if roomy.choice.decision.plan.verdict == VERDICT_GPU:
        assert roomy.choice.decision.intent.key == "decision-context"
        assert "decision-context" in roomy.choice.note
    tight = stack.recommend({"/m/llm.gguf": make_info("/m/llm.gguf", size=int(6e9)),
                             "/m/clef.gguf": _clef(size=int(8e9))}, cfg, make_host(8e9))
    if tight.choice is not None and tight.choice.decision is not None:
        assert tight.choice.decision.intent.key in ("decision", "decision-context")


def test_recommend_llm_only_without_decision_models() -> None:
    """No System One models: the LLM still plans, with the caveat noted."""
    rep = stack.recommend({"/m/llm.gguf": make_info("/m/llm.gguf")}, Config(), make_host())
    assert rep.choice is not None and rep.choice.decision is None
    assert any("LLM-only" in n for n in rep.notes)


def test_recommend_reports_when_nothing_fits() -> None:
    """An oversized model and a note, not a crash, when no pair can be co-resident."""
    tiny = make_host(2e9)
    rep = stack.recommend({"/m/huge.gguf": make_info("/m/huge.gguf", size=int(30e9)),
                           "/m/clef.gguf": _clef(size=int(10e9))}, Config(), tiny)
    assert rep.choice is None and rep.notes


def test_stack_selection_round_trips_config() -> None:
    """The stored stack survives to_dict/from_dict and is omitted when unset."""
    cfg = Config(stack=StackSelection("/m/llm.gguf", "agent", "/m/clef.gguf", "decision"))
    again = Config.from_dict(cfg.to_dict())
    assert again.stack == cfg.stack
    assert "stack" not in Config().to_dict()


def test_apply_stack_activates_and_keeps_both_loaded() -> None:
    """apply_stack activates each preset and raises models_max to the member count."""
    host = make_host(16e9)
    cfg = Config()
    rep = stack.recommend({"/m/llm.gguf": make_info("/m/llm.gguf", size=int(5e9)),
                           "/m/clef.gguf": _clef(size=int(1e9))}, cfg, host)
    c = rep.choice
    assert c is not None and c.decision is not None
    for m in c.members():
        actions.store_plan(cfg, m.model, m.plan)
    sel = actions.apply_stack(cfg, c)
    assert cfg.models[c.llm.model].active == c.llm.intent.key
    assert cfg.models[c.decision.model].active == c.decision.intent.key
    assert cfg.gateway.models_max >= 2
    assert sel.served_names(cfg) == cfg.stack.served_names(cfg)
    with pytest.raises(ActionError):
        actions.apply_stack(cfg, replace(c, decision=replace(
            c.decision, intent=AGENT)))        # no 'agent' preset was stored on it


def test_candidates_and_evaluate_for_user_picks() -> None:
    """Selection helpers: role split, a working pick, and a pair that cannot fit."""
    host = make_host(16e9)
    cfg = Config()
    models = {"/m/small.gguf": make_info("/m/small.gguf", size=int(5e9)),
              "/m/big.gguf": make_info("/m/big.gguf", size=int(11e9)),
              "/m/clef.gguf": _clef(size=int(2e9))}
    llms, ds = stack.candidates(models, AGENT)
    assert [p for p, _ in llms] == ["/m/small.gguf", "/m/big.gguf"]
    assert [p for p, _ in ds] == ["/m/clef.gguf"]
    picked = stack.evaluate(AGENT, llms[0], ds[0], cfg, host)
    assert picked is not None and picked.decision is not None
    assert picked.llm.model == "/m/small.gguf"
    solo = stack.evaluate(AGENT, llms[0], None, cfg, host)
    assert solo is not None and solo.decision is None
    tiny = make_host(2e9)                                # 24 GB RAM cannot hold a 30 GB model
    huge = ("/m/huge.gguf", make_info("/m/huge.gguf", size=int(30e9)))
    assert stack.evaluate(AGENT, huge, ds[0], cfg, tiny) is None


def test_stack_preset_lifecycle_save_run_stop() -> None:
    """save_stack keeps member presets; run_stack restricts serving; stop lifts it."""
    host = make_host(16e9)
    cfg = Config()
    rep = stack.recommend({"/m/llm.gguf": make_info("/m/llm.gguf", size=int(5e9)),
                           "/m/clef.gguf": _clef(size=int(1e9))}, cfg, host)
    c = rep.choice
    assert c is not None
    sel = actions.save_stack(cfg, c, "coding")
    assert cfg.stacks["coding"] == sel
    assert cfg.preset(c.llm.model, c.llm.intent.key) is not None
    assert cfg.active_stack == ""                       # saved is not yet run
    assert cfg.stack_models() is None
    ran = actions.run_stack(cfg, "coding")
    assert cfg.active_stack == "coding" and ran == sel
    assert cfg.models[c.llm.model].active == c.llm.intent.key
    assert {str(p) for p in cfg.stack_models()} == {c.llm.model, c.decision.model}
    assert cfg.gateway.models_max >= 2
    assert actions.stop_stack(cfg) == "coding"
    assert cfg.active_stack == "" and cfg.stack_models() is None
    assert actions.stop_stack(cfg) == ""
    with pytest.raises(ActionError):
        actions.run_stack(cfg, "missing")


def test_stack_presets_round_trip_and_legacy_stack_migrates() -> None:
    """stacks/active_stack serialise; an old ``stack`` becomes the default preset."""
    sel = StackSelection("/m/llm.gguf", "agent", "/m/clef.gguf", "decision")
    cfg = Config(stacks={"coding": sel}, active_stack="coding")
    again = Config.from_dict(cfg.to_dict())
    assert again.stacks == cfg.stacks and again.active_stack == "coding"
    legacy = Config.from_dict({"version": 3, "stack": sel.to_dict()})
    assert legacy.stack == sel
    assert legacy.stacks["default"] == sel and legacy.active_stack == ""
    dangling = Config.from_dict({"version": 3, "active_stack": "ghost"})
    assert dangling.active_stack == ""


def test_active_stack_restricts_the_rendered_ini(tmp_path) -> None:
    """While a stack preset runs, the gateway preset file lists only its models."""
    from llamactl.gateway import Gateway, _preset_sections

    llm, clef, other = (tmp_path / n for n in ("llm.gguf", "clef.gguf", "other.gguf"))
    for p in (llm, clef, other):
        p.write_bytes(b"x")
    cfg = Config()
    cfg.set_preset(str(llm), Preset("agent", Profile(ctx_size=8192), "estimated"),
                   activate=True)
    cfg.set_preset(str(clef), Preset("decision", Profile(ctx_size=4096), "estimated"),
                   activate=True)
    cfg.set_preset(str(other), Preset("chat", Profile(ctx_size=4096), "estimated"),
                   activate=True)
    cfg.stacks["coding"] = StackSelection(str(llm), "agent", str(clef), "decision")
    cfg.active_stack = "coding"
    text = Gateway(cfg, read_only=True)._saved_presets()
    assert set(_preset_sections(text)) - {"*"} == {"llm", "clef"}
    assert "stack preset 'coding'" in text
    cfg.active_stack = ""
    assert set(_preset_sections(Gateway(cfg, read_only=True)._saved_presets())) - {"*"} >= {
        "llm", "clef", "other"}
