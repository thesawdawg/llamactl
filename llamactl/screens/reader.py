"""ReaderScreen: long text (a tune result, a guide transcript) in a roomy, scrollable modal."""
from __future__ import annotations

from rich.console import RenderableType
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static

from ..widgets.buttonbar import ButtonBar


class ReaderScreen(ModalScreen[None]):
    """Read-only text at full width with generous spacing, so a result is easy to follow.

    Inline panes stay small; anything the user must read to decide opens here instead.

    Args:
        title: Heading line.
        body: One renderable per block (styled `Text`, a rich `Table`, ...), shown in order
            with a blank line between blocks.
    """

    BINDINGS = [Binding("escape", "close", "Close"), Binding("q", "close", "Close", show=False)]
    CSS = """
    ReaderScreen { align: center middle; }
    ReaderScreen #rd_box { width: 95%; max-width: 120; height: 92%; padding: 0 2;
        border: round $accent; background: $surface; }
    ReaderScreen #rd_title { text-style: bold; margin: 1 0 0 0; }
    ReaderScreen #rd_hint { color: $text-muted; }
    ReaderScreen #rd_scroll { height: 1fr; margin: 1 0; padding: 0 1;
        border: round $panel; scrollbar-size-vertical: 2; }
    ReaderScreen .rd_block { margin-bottom: 1; }
    ReaderScreen #rd_buttons { margin-top: 0; }
    """

    def __init__(self, title: str, body: list[RenderableType]) -> None:
        super().__init__()
        self.heading, self.body = title, body

    def compose(self) -> ComposeResult:
        """Title, key hint, the scrolling blocks and a Close button."""
        with Vertical(id="rd_box"):
            yield Label(self.heading, id="rd_title")
            yield Label("Up / Down, PgUp / PgDn, Home / End to scroll. Esc closes.", id="rd_hint")
            with VerticalScroll(id="rd_scroll"):
                for block in self.body:
                    yield Static(block, classes="rd_block")
            with ButtonBar(id="rd_buttons", classes="-docked"):
                yield Button("Close (Esc)", id="rd_close", variant="primary")

    def on_mount(self) -> None:
        """Focus the text so the arrow keys scroll it."""
        self.query_one("#rd_scroll", VerticalScroll).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Close from the button.

        Args:
            event: The pressed button.
        """
        event.stop()
        self.dismiss(None)

    def action_close(self) -> None:
        """Close the reader."""
        self.dismiss(None)
