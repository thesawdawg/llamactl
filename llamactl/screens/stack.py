"""StackScreen: the recommended LLM + System One pair, and what to do with it."""
from __future__ import annotations

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Label, Static

from .. import actions, stack
from ..actions import ActionError
from ..config import PRESET_SEP, Config
from ..fmt import FITS_STYLE
from ..planner import verdict_label
from ..widgets import layout
from ..widgets.buttonbar import ButtonBar

GB = 1e9


def _alias(cfg: Config, model: str) -> str:
    """The configured alias of a model, else its file stem."""
    ent = cfg.models.get(model)
    return ent.alias if ent and ent.alias else model.rsplit("/", 1)[-1].rsplit(".", 1)[0]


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
    t.append("Recommended (estimates; tuning verifies them):\n\n")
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
    """Show the recommended agent stack; tune both members or store the plans as estimates.

    Dismisses with ``("tune", choice)`` (the app chains a tune screen per member),
    ``("saved", choice)`` after storing estimated presets, or None on cancel.
    """

    BINDINGS = [
        Binding("t", "tune", "Tune && save"),
        Binding("e", "estimates", "Save estimates"),
        Binding("escape", "cancel", "Cancel"),
    ]
    HORIZONTAL_BREAKPOINTS = layout.HORIZONTAL_BREAKPOINTS
    VERTICAL_BREAKPOINTS = layout.VERTICAL_BREAKPOINTS
    CSS = """
    #st_body { padding: 0 2; }
    #st_msg { height: auto; padding: 0 2; color: $text-muted; }
    """

    def __init__(self) -> None:
        super().__init__()
        self.report: stack.StackReport | None = None

    def compose(self) -> ComposeResult:
        """Title, the recommendation, a message line and the action buttons."""
        yield Header()
        with Vertical(id="st_body"):
            yield Label(Text.assemble(("Agent stack", "b"),
                        ("  -  an LLM plus a System One decision model kept loaded together",
                         "dim")))
            with VerticalScroll(id="st_scroll"):
                yield Static("Evaluating the library...", id="st_text", markup=False)
            yield Static("", id="st_msg", markup=False)
        with Horizontal(id="st_buttons"):
            with ButtonBar():
                yield Button("Tune && save (t)", id="tune", variant="primary", disabled=True)
                yield Button("Save estimates (e)", id="estimates", disabled=True)
                yield Button("Cancel", id="cancel")
        yield Footer()

    def on_mount(self) -> None:
        """Evaluate the library in a worker (support checks are cached)."""
        a = self.app

        def work() -> tuple[stack.StackReport | None, str]:
            try:
                checks = {p: a.support.check(i.architecture, a.build)
                          for p, i in a.infos.items()}
                return stack.recommend(a.infos, a.cfg, a.host, a.calibration, checks), ""
            except (LookupError, ValueError) as e:
                return None, str(e)

        a.run_bg(work, label="Evaluating the stack", group="stack", done=self._show)

    def _show(self, result: tuple[stack.StackReport | None, str]) -> None:
        """Fill the body and arm the buttons once the report is in."""
        rep, error = result
        if error:
            self.query_one("#st_text", Static).update(Text(error, style="red"))
            return
        self.report = rep
        self.query_one("#st_text", Static).update(_body(self.app.cfg, rep))
        ok = rep is not None and rep.choice is not None
        self.query_one("#tune", Button).disabled = not ok
        self.query_one("#estimates", Button).disabled = not ok
        if ok:
            self.query_one("#st_msg", Static).update(
                "Tune && save benchmarks each member on the reserved host, then activates "
                "both presets; Save estimates stores the plans without benchmarking.")

    def action_cancel(self) -> None:
        """Close without changing anything."""
        self.dismiss(None)

    def action_tune(self) -> None:
        """Hand the choice back so the app can chain a tune per member."""
        if self.report is not None and self.report.choice is not None:
            self.dismiss(("tune", self.report.choice))

    def action_estimates(self) -> None:
        """Store both plans as ``estimated`` presets and record the stack."""
        if self.report is None or self.report.choice is None:
            return
        a, choice = self.app, self.report.choice
        kept: list[str] = []
        try:
            for m in choice.members():
                try:
                    actions.store_plan(a.cfg, m.model, m.plan)
                except ActionError:
                    kept.append(m.intent.key)   # a tuned/edited preset already exists; keep it
            actions.apply_stack(a.cfg, choice)
        except (ActionError, OSError) as e:
            self.app.fail(f"cannot save the stack: {e}")
            return
        if kept:
            self.app.say(f"kept existing {', '.join(kept)} preset(s); the stack uses them")
        self.dismiss(("saved", choice))

    @on(Button.Pressed, "#tune")
    def _tune(self) -> None:
        self.action_tune()

    @on(Button.Pressed, "#estimates")
    def _estimates(self) -> None:
        self.action_estimates()

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)
