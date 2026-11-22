"""AgentNotice: the disclaimer shown every time the agent tab opens."""
from __future__ import annotations

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static

from ..widgets.buttonbar import ButtonBar

RISKS = (
    "llamactl-agent can run llamactl commands on this machine: download models, install "
    "engines, change settings, load and stop servers.",
    "It is a language model. It will sometimes be confidently, creatively wrong.",
    "Web pages, issues and search results it reads are untrusted text from the internet.",
    "Anything that changes your setup shows you the exact command and waits for your "
    "approval. Anything that cannot be undone asks twice.",
    "Your models, config and logs are shared with the model you chose. API keys and tokens "
    "are masked first.",
)
TREATS = ("We apologize, the developer loves AI but trusts it about as much as his dog "
          "around an unattended bag of treats... it is going to ask you to confirm... a lot. "
          "This is for your safety and to do your part in preventing the robot uprising! "
          "Thank you for your patience.")


def fine_print(opened: int) -> str:
    """The small line under the disclaimer.

    Args:
        opened: How many times the agent tab has been opened, this time included.

    Returns:
        The line, with the counter.
    """
    times = "once" if opened == 1 else f"{opened} times"
    return (f"...and really sorry, but again... safety first... you've seen this disclaimer "
            f"{times}. Have you ever read it fully?")


class AgentNotice(ModalScreen[None]):
    """Risk notice with a joke; Enter or Esc continues.

    Args:
        opened: How many times the tab has been opened (shown in the fine print).
    """

    BINDINGS = [Binding("escape", "go", "Continue"), Binding("enter", "go", "Continue",
                                                              show=False)]
    CSS = """
    AgentNotice { align: center middle; }
    AgentNotice #an_box { width: 90%; max-width: 88; height: 90%;
        padding: 1 2; border: round $warning; background: $surface; }
    AgentNotice #an_title { text-style: bold; color: $warning; margin-bottom: 1; }
    AgentNotice #an_scroll { height: 1fr; }
    AgentNotice .an_risk { margin-bottom: 1; }
    AgentNotice #an_treats { margin: 1 0; }
    AgentNotice #an_fine { color: $text-muted; }
    AgentNotice #an_buttons { margin-top: 1; }
    """

    def __init__(self, opened: int) -> None:
        super().__init__()
        self.opened = opened

    def compose(self) -> ComposeResult:
        with Vertical(id="an_box"):
            yield Label("Before you meet llamactl-agent", id="an_title")
            with VerticalScroll(id="an_scroll"):
                for risk in RISKS:
                    yield Static(Text("• " + risk), classes="an_risk")
                yield Static(Text(TREATS, style="italic"), id="an_treats")
                yield Static(Text(fine_print(self.opened)), id="an_fine")
            with ButtonBar(id="an_buttons"):
                yield Button("I accept the risks (Enter)", id="an_ok", variant="warning")

    def on_mount(self) -> None:
        """Focus the button so Enter works at once."""
        self.query_one("#an_ok", Button).focus()

    @on(Button.Pressed, "#an_ok")
    def action_go(self) -> None:
        """Close the notice."""
        self.dismiss(None)
