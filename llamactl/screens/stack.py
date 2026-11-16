"""StackScreen: pick an LLM + System One pair (or a saved preset), then act."""
from __future__ import annotations

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Label, OptionList, Static
from textual.widgets.option_list import Option

from .. import actions, intents, stack
from ..actions import ActionError
from ..config import PRESET_SEP, Config
from ..fmt import FITS_STYLE
from ..gguf import ModelInfo
from ..planner import verdict_label
from ..support import ArchSupport
from ..widgets import layout
from ..widgets.buttonbar import ButtonBar
from .prompt import PromptScreen

GB = 1e9


def _alias(cfg: Config, model: str) -> str:
    """The configured alias of a model, else its file stem."""
    ent = cfg.models.get(model)
    return ent.alias if ent and ent.alias else model.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def _model_line(cfg: Config, path: str, info: ModelInfo) -> Text:
    """One pick-list row: alias, file size, parameter count and preset status."""
    ent = cfg.models.get(path)
    have = "new" if not (ent and ent.presets) else f"{len(ent.presets)} preset(s)"
    params = f"{info.parameter_count / 1e9:.1f}B" if info.parameter_count else "?"
    return Text.assemble((f"{_alias(cfg, path):<30}"),
                         f"{info.size / GB:6.1f} GB  {params:<6}  {have}")


def _member_line(cfg: Config, m: stack.StackMember, role: str, have: str) -> Text:
    """One member row: role, alias@intent, verdict, context, cache and estimated need."""
    served = f"{_alias(cfg, m.model)}{PRESET_SEP}{m.intent.key}"
    v = verdict_label(m.plan.verdict, m.plan.profile, m.info, m.plan.support)
    p = m.plan.profile
    kv = p.cache_type_k if p.cache_type_k == p.cache_type_v else f"{p.cache_type_k}/{p.cache_type_v}"
    return Text.assemble(
        (f"{role:<10}", "dim"), (f"{served:<30}"), (f"{v:<12}", FITS_STYLE.get(v, "")),
        f"{m.plan.ctx_per_slot:>7,} ctx   {kv:<5}  ~{m.plan.budget.total() / GB:5.1f} GB   {have}")


def _body(cfg: Config, rep: stack.StackReport) -> Text:
    """The recommendation text: member rows, the combined footprint and the notes."""
    t = Text()
    if rep.choice is None:
        t.append("No pair fits this machine together.\n\n", style="yellow")
        for n in rep.notes:
            t.append(f"  {n}\n")
        return t
    c = rep.choice
    t.append("Selected pair (estimates; tuning verifies them):\n\n")
    for member, role in ((c.llm, "LLM"), (c.decision, "Decision")):
        if member is None:
            continue
        preset = cfg.preset(member.model, member.intent.key)
        t.append_text(_member_line(cfg, member, role, preset.source if preset else "new"))
        t.append("\n")
        for w in member.plan.warnings:
            t.append(f"           ! {w}\n", style="yellow")
    t.append(f"\nTogether ~{c.combined / GB:.1f} GB resident; each member is tuned with the "
             "other's memory reserved.")
    if c.note:
        t.append(f"\n{c.note}", style="dim")
    for n in rep.notes:
        if n != c.note:
            t.append(f"\n{n}", style="dim")
    if len(rep.considered) > 1:
        t.append("\n\nAlternatives:", style="bold")
        for alt in rep.considered[1:4]:
            names = [f"{_alias(cfg, m.model)}{PRESET_SEP}{m.intent.key}"
                     for m in alt.members()]
            t.append(f"\n  {' + '.join(names)}   ~{alt.combined / GB:.1f} GB", style="dim")
    cur = cfg.stack
    if cur is not None:
        t.append(f"\n\nCurrent stack: {' + '.join(cur.served_names(cfg))} "
                 f"(models_max {cfg.gateway.models_max})", style="dim")
    return t


class StackScreen(Screen[tuple | None]):
    """Pick stack members or a saved preset, compare viable pairs, then act.

    Dismisses with ``("tune", choice)`` (the app chains a tune screen per member),
    ``("saved", choice)`` after storing estimated presets, ``("ran", name)`` or
    ``("off", name)`` after (de)activating a stack preset, or None on cancel.
    """

    BINDINGS = [
        Binding("t", "tune", "Tune && save"),
        Binding("e", "estimates", "Save estimates"),
        Binding("p", "save_preset", "Save preset"),
        Binding("r", "run", "Run preset"),
        Binding("b", "back", "Back"),
        Binding("escape", "cancel", "Cancel"),
    ]
    HORIZONTAL_BREAKPOINTS = layout.HORIZONTAL_BREAKPOINTS
    VERTICAL_BREAKPOINTS = layout.VERTICAL_BREAKPOINTS
    CSS = """
    #st_body { padding: 0 2; }
    #st_msg { height: auto; padding: 0 2; color: $text-muted; }
    #st_scroll { display: none; }
    #st_pick { height: 1fr; border: none; padding: 0; }
    """

    def __init__(self) -> None:
        super().__init__()
        self.report: stack.StackReport | None = None
        self.choice: stack.StackChoice | None = None
        self.checks: dict[str, ArchSupport] = {}
        self.llms: list[tuple[str, ModelInfo]] = []
        self.ds: list[tuple[str, ModelInfo]] = []
        self._llm: tuple[str, ModelInfo] | None = None
        self._phase = "llm"
        self._saved_name = ""

    def compose(self) -> ComposeResult:
        """Title, the pick list, the result text, a message line and the buttons."""
        yield Header()
        with Vertical(id="st_body"):
            yield Label(Text.assemble(("Agent stack", "b"),
                        ("  -  an LLM plus a System One decision model kept loaded together",
                         "dim")), id="st_title")
            yield OptionList(id="st_pick")
            with VerticalScroll(id="st_scroll"):
                yield Static("Evaluating the library...", id="st_text", markup=False)
            yield Static("", id="st_msg", markup=False)
        with Horizontal(id="st_buttons"):
            with ButtonBar():
                yield Button("Tune && save (t)", id="tune", variant="primary", disabled=True)
                yield Button("Save estimates (e)", id="estimates", disabled=True)
                yield Button("Save preset (p)", id="preset", disabled=True)
                yield Button("Run (r)", id="run", disabled=True)
                yield Button("Back (b)", id="back", disabled=True)
                yield Button("Cancel", id="cancel")
        yield Footer()

    def on_mount(self) -> None:
        """Evaluate the library in a worker (support checks are cached)."""
        a = self.app

        def work() -> tuple[stack.StackReport | None, dict[str, ArchSupport], str]:
            try:
                checks = {p: a.support.check(i.architecture, a.build)
                          for p, i in a.infos.items()}
                return stack.recommend(a.infos, a.cfg, a.host, a.calibration, checks), checks, ""
            except (LookupError, ValueError) as e:
                return None, {}, str(e)

        a.run_bg(work, label="Evaluating the stack", group="stack", done=self._show)

    # -- phases ------------------------------------------------------------------------

    def _show(self, result: tuple[stack.StackReport | None, dict[str, ArchSupport], str]) -> None:
        """The report is in: start the pick at the LLM list (or show the failure)."""
        rep, checks, error = result
        if error:
            self.query_one("#st_pick", OptionList).display = False
            self.query_one("#st_scroll", VerticalScroll).display = True
            self.query_one("#st_text", Static).update(Text(error, style="red"))
            return
        self.report, self.checks = rep, checks
        intent = intents.by_key[stack.LLM_INTENT]
        self.llms, self.ds = stack.candidates(self.app.infos, intent, checks)
        if not self.llms:
            self._show_result_text(_body(self.app.cfg, rep))
            return
        self._populate_llms()

    def _pick_list(self) -> OptionList:
        """The option list widget."""
        return self.query_one("#st_pick", OptionList)

    def _picker(self, title: str, options: list[Option]) -> None:
        """Show the pick list with a heading; hide the result text."""
        self.query_one("#st_scroll", VerticalScroll).display = False
        lst = self._pick_list()
        lst.display = True
        lst.clear_options()
        lst.add_options(options)
        self.query_one("#st_title", Label).update(Text.assemble(("Agent stack", "b"),
                                                                (f"  -  {title}", "dim")))
        lst.focus()

    def _populate_llms(self) -> None:
        """Phase 1: saved presets first, then the LLM candidates and compare."""
        self._phase = "llm"
        cfg = self.app.cfg
        options: list[Option] = []
        for name in sorted(cfg.stacks):
            sel = cfg.stacks[name]
            tag = "  [active: Enter lifts it]" if name == cfg.active_stack else ""
            options.append(Option(Text.assemble(
                (f"stack preset '{name}'{tag}", "b"),
                (f"\n   {' + '.join(sel.served_names(cfg))}", "dim")), id=f"p:{name}"))
        if options:
            options.append(Option(Text("— pick the stack LLM —", style="dim italic"),
                                  id="x:hdr", disabled=True))
        options += [Option(_model_line(cfg, p, i), id=f"l:{p}") for p, i in self.llms]
        options.append(Option(Text("compare viable pairs…", style="italic"), id="x:compare"))
        self._picker(f"pick the stack LLM (tuned for '{stack.LLM_INTENT}')", options)

    def _populate_decisions(self) -> None:
        """Phase 2: the System One candidates, LLM-only, compare and back."""
        self._phase = "decision"
        cfg = self.app.cfg
        options = [Option(_model_line(cfg, p, i), id=f"d:{p}") for p, i in self.ds]
        options.append(Option(Text("no decision model (LLM only)", style="dim"), id="d:"))
        options.append(Option(Text("compare viable pairs…", style="italic"), id="x:compare"))
        options.append(Option(Text("← back to the LLM list", style="dim italic"), id="x:back"))
        who = _alias(cfg, self._llm[0]) if self._llm else ""
        self._picker(f"pick the System One model for {who}", options)

    def _populate_compare(self) -> None:
        """The viable pairs the evaluation found, best first."""
        self._phase = "compare"
        cfg = self.app.cfg
        options: list[Option] = []
        for i, c in enumerate(self.report.considered):
            names = " + ".join(f"{_alias(cfg, m.model)}{PRESET_SEP}{m.intent.key}"
                               for m in c.members())
            options.append(Option(Text.assemble(names, (f"   ~{c.combined / GB:.1f} GB",
                                                        "dim")), id=f"c:{i}"))
        if not options:
            options.append(Option(Text("no viable pair on this host", style="yellow"),
                                  id="x:none", disabled=True))
        options.append(Option(Text("← back", style="dim italic"), id="x:back"))
        self._picker("viable pairs, best first", options)

    def _evaluate(self, decision: tuple[str, ModelInfo] | None) -> None:
        """Plan the picked pair; a miss is explained and the pick list stays."""
        a = self.app
        intent = intents.by_key[stack.LLM_INTENT]
        choice = stack.evaluate(intent, self._llm, decision, a.cfg, a.host,
                                a.calibration, self.checks)
        if choice is not None:
            return self._result(choice)
        lp = stack.solo_plan(intent, self._llm[1], a.host, a.cfg, a.calibration,
                             self.checks.get(self._llm[0]))
        bits = [f"{_alias(a.cfg, self._llm[0])} alone: {lp.verdict}"]
        if decision is not None:
            dp = stack.solo_plan(intents.by_key["decision"], decision[1], a.host, a.cfg,
                                 a.calibration, self.checks.get(decision[0]))
            bits.append(f"{_alias(a.cfg, decision[0])} alone: {dp.verdict}")
        self.query_one("#st_msg", Static).update(
            "They cannot stay loaded together (" + "; ".join(bits) + ") — pick another.")

    def _result(self, choice: stack.StackChoice) -> None:
        """Phase 3: the picked pair's plan with the action buttons armed."""
        self.choice = choice
        self._phase = "result"
        rep = stack.StackReport(choice, self.report.considered, self.report.notes)
        self._show_result_text(_body(self.app.cfg, rep))
        for bid in ("tune", "estimates", "preset", "run", "back"):
            self.query_one(f"#{bid}", Button).disabled = False
        self.query_one("#st_msg", Static).update(
            "Tune && save benchmarks each member on the reserved host; Save estimates "
            "stores the plans; Save preset keeps the pair as a named stack; Run serves "
            "only its models.")

    def _show_result_text(self, text: Text) -> None:
        """Show the scrollable body instead of the pick list."""
        self._pick_list().display = False
        self.query_one("#st_scroll", VerticalScroll).display = True
        self.query_one("#st_text", Static).update(text)

    def _msg(self, text: str) -> None:
        """Write to the message line."""
        self.query_one("#st_msg", Static).update(text)

    # -- picks --------------------------------------------------------------------------

    @on(OptionList.OptionSelected)
    def _picked(self, event: OptionList.OptionSelected) -> None:
        """Dispatch on the option id prefix: preset, model, compare or back."""
        oid = event.option.id or ""
        if oid == "x:back":
            if self._phase == "compare" and self._llm is not None:
                return self._populate_decisions()
            return self._populate_llms()
        if oid == "x:compare":
            return self._populate_compare()
        if oid.startswith("p:"):
            return self._preset_picked(oid[2:])
        if oid.startswith("l:"):
            self._llm = next((c for c in self.llms if c[0] == oid[2:]), None)
            if self._llm is not None:
                return self._populate_decisions()
            return
        if oid.startswith("d:"):
            dec = next((c for c in self.ds if c[0] == oid[2:]), None)
            return self._evaluate(dec)
        if oid.startswith("c:"):
            return self._result(self.report.considered[int(oid[2:])])

    def _preset_picked(self, name: str) -> None:
        """A saved preset was picked: run it, or lift the restriction when active."""
        cfg = self.app.cfg
        if name == cfg.active_stack:
            try:
                actions.stop_stack(cfg)
            except OSError as e:
                return self._msg(f"cannot deactivate '{name}': {e}")
            return self.dismiss(("off", name))
        try:
            actions.run_stack(cfg, name)
        except (ActionError, OSError) as e:
            return self._msg(f"cannot run '{name}': {e}")
        self.dismiss(("ran", name))

    # -- actions ------------------------------------------------------------------------

    def action_cancel(self) -> None:
        """Close without changing anything."""
        self.dismiss(None)

    def action_back(self) -> None:
        """Leave the result/compare view for the LLM list."""
        if self._phase in ("result", "compare", "decision"):
            self._populate_llms()

    def action_tune(self) -> None:
        """Hand the choice back so the app can chain a tune per member."""
        if self.choice is not None:
            self.dismiss(("tune", self.choice))

    def action_estimates(self) -> None:
        """Store both plans as ``estimated`` presets and record the stack."""
        if self.choice is None:
            return
        a, choice = self.app, self.choice
        try:
            kept = actions.ensure_stack_presets(a.cfg, choice)
            actions.apply_stack(a.cfg, choice)
        except (ActionError, OSError) as e:
            self.app.fail(f"cannot save the stack: {e}")
            return
        if kept:
            self.app.say(f"kept existing {', '.join(kept)} preset(s); the stack uses them")
        self.dismiss(("saved", choice))

    def action_save_preset(self) -> None:
        """Name the picked pair and keep it as a stack preset (not activated)."""
        if self.choice is None:
            return
        self.app.push_screen(
            PromptScreen("Name this stack preset", "e.g. coding — run it later with "
                         "'llamactl stack --use NAME'"),
            self._named_save)

    def _named_save(self, name: str | None) -> None:
        """The name prompt closed: save the preset under it."""
        if not name:
            return
        try:
            actions.save_stack(self.app.cfg, self.choice, name)
        except (ActionError, OSError) as e:
            return self._msg(f"cannot save the stack preset: {e}")
        self._saved_name = name
        self._msg(f"saved as stack preset '{name}'; press r to run it "
                  "(only its models will be served)")

    def action_run(self) -> None:
        """Activate the picked pair as a stack preset: only its models are served."""
        if self.choice is None:
            return
        if self._saved_name:
            return self._run_name(self._saved_name)
        self.app.push_screen(
            PromptScreen("Run this stack — name the preset first",
                         "saved under this name, then activated"),
            self._named_run)

    def _named_run(self, name: str | None) -> None:
        """The run-name prompt closed: save, then activate the preset."""
        if not name:
            return
        try:
            actions.save_stack(self.app.cfg, self.choice, name)
        except (ActionError, OSError) as e:
            return self._msg(f"cannot save the stack preset: {e}")
        self._saved_name = name
        self._run_name(name)

    def _run_name(self, name: str) -> None:
        """Activate `name` and close with the result for the app."""
        try:
            actions.run_stack(self.app.cfg, name)
        except (ActionError, OSError) as e:
            return self._msg(f"cannot run '{name}': {e}")
        self.dismiss(("ran", name))

    @on(Button.Pressed, "#tune")
    def _tune(self) -> None:
        self.action_tune()

    @on(Button.Pressed, "#estimates")
    def _estimates(self) -> None:
        self.action_estimates()

    @on(Button.Pressed, "#preset")
    def _preset(self) -> None:
        self.action_save_preset()

    @on(Button.Pressed, "#run")
    def _run(self) -> None:
        self.action_run()

    @on(Button.Pressed, "#back")
    def _back(self) -> None:
        self.action_back()

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)
