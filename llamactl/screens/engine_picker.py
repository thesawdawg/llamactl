"""EnginePickerScreen: the engine the TUI runs against, picked once at launch.

Shown when ``config.tui_engine`` is unset (first run) or from the Engines tab.
One row per detected engine; the card pane describes the highlighted engine and
tags it recommended / not recommended for this host's hardware. The pick is
persisted and scopes the models list, the preset editor's settings and which
actions are offered — one engine per session (SPEC: engine-first TUI).
"""
from __future__ import annotations

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import DataTable, Footer, Label, Static

from .. import engines
from ..engines import EngineStatus
from ..engines.cards import CARDS
from ..hardware import Host


class EnginePickerScreen(ModalScreen[str | None]):
    """Choose the session engine; dismisses with the engine name (None = keep default).

    Args:
        statuses: Detected engines (`engines.detect_all`), only usable ones are
            listed — picking an engine that isn't there makes no sense.
        host: Host snapshot for the card's hardware verdict.
        current: Engine to highlight first (the saved one when switching).
    """

    BINDINGS = [Binding("escape", "cancel", "Keep default")]
    CSS = """
    EnginePickerScreen { align: center middle; }
    EnginePickerScreen #ep_box { width: 92%; max-width: 120; height: 85%;
        padding: 1 2; border: round $accent; background: $surface; }
    EnginePickerScreen #ep_table { height: 1fr; max-height: 12; }
    EnginePickerScreen #ep_card { height: 8; border: round $line; padding: 0 1;
        border-title-color: $muted; }
    EnginePickerScreen .hint { color: $text-muted; }
    """

    def __init__(self, statuses: list[EngineStatus], host: Host,
                 current: str = "") -> None:
        super().__init__()
        self.statuses = [s for s in statuses if s.info is not None]
        self.host, self.current = host, current
        self._names = [s.name for s in self.statuses]

    def compose(self) -> ComposeResult:
        """Heading, the engine table, the guide card and the hint line."""
        with Vertical(id="ep_box"):
            yield Label("[b]Which engine does llamactl manage this session?[/b]",
                        markup=True)
            yield Label("Enter picks it; the choice is saved and scopes models, "
                        "presets and tuning. Switch later on the Engines tab.",
                        classes="hint")
            yield DataTable(id="ep_table", cursor_type="row")
            yield Static(id="ep_card")
            yield Label("Esc skips for now — llamactl asks again next launch",
                        classes="hint")
        yield Footer()

    def on_mount(self) -> None:
        """Fill the table with detected engines and show the first card."""
        table = self.query_one("#ep_table", DataTable)
        table.add_columns("ENGINE", "VERSION", "FITS")
        for s in self.statuses:
            card = CARDS.get(s.name)
            rec, why = card.verdict(self.host) if card else (True, "")
            fits = "recommended" if rec else "not recommended"
            table.add_row(s.label, s.info.version or "found", fits, key=s.name)
        if self._names:
            idx = self._names.index(self.current) if self.current in self._names else 0
            table.move_cursor(row=idx)
            self._show_card(self._names[idx])
        table.focus()

    @on(DataTable.RowHighlighted, "#ep_table")
    def _highlighted(self, event: DataTable.RowHighlighted) -> None:
        """Show the highlighted engine's guide card."""
        self._show_card(self._names[event.cursor_row]
                        if 0 <= event.cursor_row < len(self._names) else "")

    def _show_card(self, name: str) -> None:
        """Render `name`'s card: hardware verdict then the fact lines."""
        w = self.query_one("#ep_card", Static)
        label = engines.KNOWN.get(name, name)
        card = CARDS.get(name)
        if card is None:
            w.border_title = "about"
            w.update(f"[b]{label}[/]\n[$muted]no guide entry yet[/]")
            return
        rec, why = card.verdict(self.host)
        tag = ("[b $success]● recommended[/]" if rec
               else "[b $warning]○ not recommended[/]")
        w.border_title = f"about {label}"
        w.update("\n".join([
            f"{tag}  [$muted]{why}[/]",
            card.blurb,
            f"[$accent]good   [/]{'; '.join(card.strengths)}",
            f"[$accent]watch  [/]{'; '.join(card.weaknesses)}",
            f"[$accent]use    [/]{card.use}",
            f"[$accent]models [/]{card.models}",
        ]))

    @on(DataTable.RowSelected, "#ep_table")
    def _picked(self, event: DataTable.RowSelected) -> None:
        """An engine was chosen: close with its name."""
        row_key = event.row_key.value
        self.dismiss(row_key if isinstance(row_key, str) else None)

    def action_cancel(self) -> None:
        """Close without choosing: the session falls back to llama.cpp."""
        self.dismiss(None)
