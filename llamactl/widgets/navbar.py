"""NavBar: the A4 top bar — wordmark, numbered view tabs, gateway pill, gauges."""
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Static

from ..serving import GW_RUNNING, GW_STARTING
from ..theme import FAINT
from .gauges import ResourceGauges


class NavTab(Static):
    """One numbered view tab; clicking it jumps to that view.

    Args:
        index: The view's number key (``1`` … ``6``).
        name: The view id, e.g. ``home``.
        label: The verbose label shown on the tab.
    """

    def __init__(self, index: int, name: str, label: str) -> None:
        super().__init__(f"[{FAINT}]{index}[/] {label}", classes="tab",
                         id=f"tab-{name}")
        self.view_name = name

    def on_click(self) -> None:
        """Jump to this tab's view."""
        self.post_message(NavBar.Jump(self.view_name))


class NavBar(Horizontal):
    """Top bar: ``▟ llamactl`` + tabs left, gateway pill and resource gauges right.

    Attributes:
        Jump: Posted with the target view id when a tab is clicked.
    """

    class Jump(Message):
        """A tab was clicked: `view` is the view id to switch to."""

        def __init__(self, view: str) -> None:
            super().__init__()
            self.view = view

    def __init__(self, views: tuple[tuple[str, str], ...]) -> None:
        """Build the bar.

        Args:
            views: ``(view id, verbose label)`` pairs in tab order; position in the
                tuple is the number key.
        """
        super().__init__(id="topnav")
        self._views = views

    def compose(self) -> ComposeResult:
        yield Static("▟ llamactl", id="wm")
        for i, (name, label) in enumerate(self._views, 1):
            yield NavTab(i, name, label)
        yield Static("", id="nav_spacer")
        yield Static("○ gateway", id="gw_pill")
        yield ResourceGauges(id="gauges", compact=True)

    def set_active(self, name: str) -> None:
        """Underline the tab of the visible view.

        Args:
            name: The view id now shown.
        """
        for view_name, _ in self._views:
            self.query_one(f"#tab-{view_name}", NavTab).set_class(
                view_name == name, "sel")

    def set_gateway(self, state: str, port: int) -> None:
        """Update the live gateway pill.

        Args:
            state: `gateway_state()`: "running", "starting", "stopped", …
            port: Configured listen port shown on the pill.
        """
        live = state in (GW_RUNNING, GW_STARTING)
        self.query_one("#gw_pill", Static).update(
            f"● :{port}" if live else f"○ :{port}")
        self.query_one("#gw_pill", Static).set_class(live, "on")
