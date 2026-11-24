"""OptimalScreen: walk through the recommended settings for the largest fast-enough context."""
from __future__ import annotations

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.validation import Number
from textual.widgets import Button, Input, Label, Static

from ..calibration import Calibration
from ..config import Profile
from ..gguf import ModelInfo
from ..hardware import Host
from ..intents import Intent
from ..optimal import SPEED_FLOOR, Recommendation, recommend
from ..widgets.buttonbar import ButtonBar


class OptimalScreen(ModalScreen["Recommendation | None"]):
    """A page-by-page explanation of the recommended settings; Apply returns them.

    Dismisses with the `Recommendation` when the user applies it, else None.

    Args:
        info: Model metadata.
        host: Host snapshot.
        intent: What the model is for.
        base: The reviewed profile the recommendation starts from.
        headroom_pct: Percentage of each device kept free.
        calibration: Tuning history, or None.
    """

    BINDINGS = [Binding("escape", "cancel", "Close"),
                Binding("left", "back", "Back", show=False),
                Binding("right", "next", "Next", show=False)]
    CSS = """
    OptimalScreen { align: center middle; }
    OptimalScreen #op_box { width: 90%; max-width: 92; height: 90%; padding: 1 2;
        border: round $accent; background: $surface; }
    OptimalScreen #op_title { text-style: bold; color: $accent; }
    OptimalScreen #op_floor_row { height: 1; margin: 1 0 0 0; }
    OptimalScreen #op_floor_row Label { width: auto; padding: 0 1 0 0; }
    OptimalScreen #op_floor { width: 12; }
    OptimalScreen #op_page { height: auto; color: $text-muted; }
    OptimalScreen #op_scroll { height: 1fr; border: round $panel; padding: 0 1; }
    OptimalScreen #op_value { text-style: bold; margin: 1 0; }
    OptimalScreen #op_warn { color: $warning; margin-top: 1; }
    OptimalScreen #op_buttons { margin-top: 1; }
    """

    def __init__(self, info: ModelInfo, host: Host, intent: Intent, base: Profile,
                 headroom_pct: float, calibration: Calibration | None) -> None:
        super().__init__()
        self.info, self.host, self.intent, self.base = info, host, intent, base
        self.headroom_pct, self.calibration = headroom_pct, calibration
        self.floor = SPEED_FLOOR
        self.rec: Recommendation = self._compute()
        self.page = 0

    def _compute(self) -> Recommendation:
        """Recommend for the current floor."""
        return recommend(self.info, self.host, self.intent, self.base, self.headroom_pct,
                         self.calibration, self.floor)

    def compose(self) -> ComposeResult:
        with Vertical(id="op_box"):
            yield Label("Optimal settings", id="op_title")
            with Horizontal(id="op_floor_row"):
                yield Label("Minimum tok/s")
                yield Input(f"{self.floor:g}", id="op_floor", validators=[Number(minimum=0.5)],
                            compact=True)
            yield Static("", id="op_page")
            with VerticalScroll(id="op_scroll"):
                yield Static("", id="op_value", markup=False)
                yield Static("", id="op_why", markup=False)
                yield Static("", id="op_warn", markup=False)
            with ButtonBar(id="op_buttons"):
                yield Button("Back", id="op_back")
                yield Button("Next", id="op_next", variant="primary")
                yield Button("Apply", id="op_apply", variant="success")
                yield Button("Close", id="op_close")

    def on_mount(self) -> None:
        """Show the first page."""
        self._draw()

    def _draw(self) -> None:
        """Render the current page and the buttons that apply to it."""
        steps = self.rec.steps
        step = steps[self.page]
        last = self.page == len(steps) - 1
        self.query_one("#op_page", Static).update(
            Text(f"Step {self.page + 1} of {len(steps)}: {step.title}"))
        self.query_one("#op_value", Static).update(step.value)
        self.query_one("#op_why", Static).update(step.why)
        warn = "\n".join(f"! {w}" for w in self.rec.warnings) if last else ""
        self.query_one("#op_warn", Static).update(warn)
        self.query_one("#op_back", Button).disabled = self.page == 0
        self.query_one("#op_next", Button).display = not last
        self.query_one("#op_apply", Button).display = last
        (self.query_one("#op_apply") if last else self.query_one("#op_next")).focus()

    @on(Input.Changed, "#op_floor")
    def _floor_changed(self, event: Input.Changed) -> None:
        """A valid new floor recomputes the recommendation and restarts the walkthrough."""
        if not event.validation_result or not event.validation_result.is_valid:
            return
        self.floor = float(event.value)
        self.rec, self.page = self._compute(), 0
        self._draw()

    @on(Button.Pressed, "#op_next")
    def action_next(self) -> None:
        """Go to the next page."""
        if self.page < len(self.rec.steps) - 1:
            self.page += 1
            self._draw()

    @on(Button.Pressed, "#op_back")
    def action_back(self) -> None:
        """Go to the previous page."""
        if self.page > 0:
            self.page -= 1
            self._draw()

    @on(Button.Pressed, "#op_apply")
    def _apply(self) -> None:
        """Hand the recommendation back to the editor."""
        self.dismiss(self.rec)

    @on(Button.Pressed, "#op_close")
    def action_cancel(self) -> None:
        """Close without applying."""
        self.dismiss(None)
