"""GuideProposalScreen: show a tuning-guide proposal and let the user approve it."""
from __future__ import annotations

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static

from .. import advisor
from ..config import Profile
from ..goals import TuningGoals
from ..widgets import layout
from ..widgets.buttonbar import ButtonBar


class GuideProposalScreen(ModalScreen[bool]):
    """Modal listing a tuning-guide proposal; dismisses True to apply, False to discard.

    Args:
        model: The guide model's served name.
        proposal: The validated proposal.
        base: The profile it would change (shown as old -> new).
        goals: The goals it would change.
    """

    BINDINGS = [
        Binding("y", "yes", "Apply", show=False),
        Binding("n", "no", "Discard", show=False),
        Binding("escape", "no", "Discard"),
    ]
    HORIZONTAL_BREAKPOINTS = layout.HORIZONTAL_BREAKPOINTS
    VERTICAL_BREAKPOINTS = layout.VERTICAL_BREAKPOINTS
    CSS = """
    GuideProposalScreen { align: center middle; }
    GuideProposalScreen #box { width: 90%; max-width: 110; height: auto; max-height: 90%;
        padding: 1 2; border: round $accent; background: $surface; }
    GuideProposalScreen #g_text { height: auto; max-height: 24; }
    GuideProposalScreen #gbuttons { margin-top: 1; }
    """

    def __init__(self, model: str, proposal: advisor.GuideProposal,
                 base: Profile, goals: TuningGoals) -> None:
        super().__init__()
        self.model = model
        self.proposal = proposal
        self.base = base
        self.goals = goals

    def compose(self) -> ComposeResult:
        lines = advisor.proposal_lines(self.proposal, self.base, self.goals)
        if not lines:
            lines = ["The guide has no changes to propose; the reviewed settings stand."]
        with Vertical(id="box"):
            yield Label(f"Tuning guide ({self.model}) proposes — applied only if you confirm")
            with VerticalScroll(id="g_text"):
                yield Static("\n".join(lines), markup=False)
            with ButtonBar(id="gbuttons"):
                yield Button("Apply (y)", id="yes", variant="success")
                yield Button("Discard (n)", id="no")

    def action_yes(self) -> None:
        self.dismiss(True)

    def action_no(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#yes")
    def _yes(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#no")
    def _no(self) -> None:
        self.dismiss(False)
