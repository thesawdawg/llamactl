"""AgentApproval: the prompt before the agent changes anything, and the second one for
changes that cannot be undone."""
from __future__ import annotations

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Static

from ..widgets.buttonbar import ButtonBar


class AgentApproval(ModalScreen[bool]):
    """Shows exactly what the agent wants to do; dismisses True (go ahead) or False.

    With `word` set this is the second confirmation of an irreversible change: the confirm
    button stays disabled until that word is typed.

    Args:
        what: The call, as the tool describes it.
        detail: A diff or sizes for the user to check (may be empty).
        word: The word to type for an irreversible change, or None for a plain approval.
    """

    BINDINGS = [Binding("escape", "deny", "Deny")]
    CSS = """
    AgentApproval { align: center middle; }
    AgentApproval #aa_box { width: 90%; max-width: 96; height: auto; max-height: 92%;
        padding: 1 2; border: round $warning; background: $surface; }
    AgentApproval #aa_box.-final { border: heavy $error; }
    AgentApproval #aa_title { text-style: bold; color: $warning; }
    AgentApproval .-final #aa_title { color: $error; }
    AgentApproval #aa_what { margin: 1 0; text-style: bold; }
    AgentApproval #aa_box.-tall { height: 92%; }
    AgentApproval .-tall #aa_scroll { height: 1fr; margin-bottom: 1; }
    AgentApproval #aa_word { margin-bottom: 1; }
    AgentApproval #aa_buttons { margin-top: 1; }
    """

    def __init__(self, what: str, detail: str = "", word: str | None = None) -> None:
        super().__init__()
        self.what, self.detail, self.word = what, detail, word

    def compose(self) -> ComposeResult:
        final = self.word is not None
        classes = " ".join(c for c, on in (("-final", final), ("-tall", bool(self.detail))) if on)
        with Vertical(id="aa_box", classes=classes):
            yield Label("This cannot be undone. Are you sure?" if final
                        else "llamactl-agent wants to make a change", id="aa_title")
            yield Static(Text(self.what), id="aa_what")
            if self.detail:
                with VerticalScroll(id="aa_scroll"):
                    yield Static(Text(self.detail))
            if final:
                yield Label(f"Type  {self.word}  to confirm:")
                yield Input(placeholder=self.word, id="aa_word")
            with ButtonBar(id="aa_buttons"):
                yield Button("Yes, do it permanently" if final else "Approve", id="aa_yes",
                             variant="error" if final else "success", disabled=final)
                yield Button("Deny (Esc)", id="aa_no")

    def on_mount(self) -> None:
        """Focus the safe choice, or the word box."""
        self.query_one("#aa_word" if self.word else "#aa_no").focus()

    @on(Input.Changed, "#aa_word")
    def _typed(self, event: Input.Changed) -> None:
        """Enable the confirm button once the word matches."""
        self.query_one("#aa_yes", Button).disabled = (
            event.value.strip().lower() != (self.word or "").lower())

    @on(Button.Pressed, "#aa_yes")
    def _yes(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#aa_no")
    def action_deny(self) -> None:
        """Say no."""
        self.dismiss(False)
