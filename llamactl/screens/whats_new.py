"""WhatsNew: Discover's modal of new Hugging Face models that fit this machine."""
from __future__ import annotations

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Label, TabbedContent, TabPane

from .. import whatsnew
from ..engines import KNOWN
from ..fmt import FITS_STYLE, human, params_str
from ..hardware import Host
from ..widgets import layout
from ..widgets.buttonbar import ButtonBar
from ..support import SupportChecker
from ..widgets.hfcells import arch_cell

Pick = tuple[list[dict], int]
"""What the modal returns: the shown feed's repos and the index of the picked one."""

COLUMNS: tuple[tuple[str, int | None], ...] = (
    ("Repo (Enter = open)", 40), ("Fits", None), ("Best file", 14), ("Size", None),
    ("Params", None), ("Arch", 14), ("Date", None), ("Downloads", None), ("Likes", None))
"""Column labels and widths (None = fit the content): the fit comes first and long names are
cut, so a narrow terminal still shows what fits."""


class WhatsNew(ModalScreen[Pick | None]):
    """Tabs of new repos (Updated / Uploaded / Trending), each loaded the first time it shows.

    Every listed repo is served by an enabled engine and has a file that fits the host,
    judged weights only. Picking one dismisses with the tab's repos and the picked index, so
    Discover can show them in its repo list and open the picked repo's files.

    Args:
        sources: Sources the enabled engines serve (`whatsnew.sources_for`).
        host: Host snapshot the files are judged against.
        headroom_pct: Percentage of each device kept free.
        token: HF token, or None.
        support: Architecture support checker (hides repos no text engine runs, marks updates).
        build: The llama.cpp build identity.
    """

    BINDINGS = [Binding("escape", "close", "Close")]
    HORIZONTAL_BREAKPOINTS = layout.HORIZONTAL_BREAKPOINTS
    VERTICAL_BREAKPOINTS = layout.VERTICAL_BREAKPOINTS
    CSS = """
    WhatsNew { align: center middle; }
    WhatsNew #wn_dialog { width: 95%; max-width: 160; height: 90%;
        border: round $accent; background: $surface; padding: 0 1; }
    WhatsNew #wn_title { text-style: bold; }
    WhatsNew TabbedContent, WhatsNew ContentSwitcher, WhatsNew TabPane {
        height: 1fr; min-height: 0; }
    WhatsNew TabPane { padding: 0; }
    WhatsNew Tabs Tab { width: auto; }
    WhatsNew DataTable { height: 1fr; }
    WhatsNew #wn_note { color: $text-muted; height: auto; width: 100%; }
    """

    def __init__(self, sources: list[whatsnew.Source], host: Host, headroom_pct: float,
                 token: str | None, support: SupportChecker, build: str) -> None:
        super().__init__()
        self.sources = sources
        self.host = host
        self.headroom_pct = headroom_pct
        self.token = token
        self.support = support
        self.build = build
        self.models: dict[str, list[whatsnew.NewModel]] = {}   # feed key -> rows shown
        self.started: set[str] = set()                         # feed keys loading or loaded

    def compose(self) -> ComposeResult:
        with Vertical(id="wn_dialog"):
            yield Label("What's new on Hugging Face", id="wn_title")
            with TabbedContent(id="wn_tabs"):
                for feed in whatsnew.FEEDS:
                    with TabPane(feed.label, id=f"wn_{feed.key}"):
                        yield DataTable(id=f"wn_t_{feed.key}", cursor_type="row")
            yield Label("", id="wn_note")
            with ButtonBar(id="wn_buttons"):
                yield Button("Open in Discover (Enter)", id="wn_open", variant="primary")
                yield Button("Close (Esc)", id="wn_close")

    def on_mount(self) -> None:
        for feed in whatsnew.FEEDS:
            t = self.query_one(f"#wn_t_{feed.key}", DataTable)
            for label, width in COLUMNS:
                t.add_column(label, width=width)
        if not self.sources:
            served = ", ".join(sorted({KNOWN.get(e, e) for s in whatsnew.SOURCES
                                       for e in s.engines}))
            return self._note(f"None of your enabled engines has a feed yet (covered: {served}). "
                              "Enable one in Engines.")
        self.load(whatsnew.FEEDS[0])

    def _note(self, msg: str) -> None:
        """Show one line under the tabs."""
        self.query_one("#wn_note", Label).update(msg)

    def _feed(self) -> whatsnew.Feed:
        """The feed of the tab on show."""
        active = self.query_one("#wn_tabs", TabbedContent).active.removeprefix("wn_")
        return next((f for f in whatsnew.FEEDS if f.key == active), whatsnew.FEEDS[0])

    @on(TabbedContent.TabActivated)
    def _tab(self, event: TabbedContent.TabActivated) -> None:
        """Load a feed the first time its tab shows; otherwise restate its count."""
        feed = self._feed()
        if feed.key not in self.started:
            self.load(feed)
        elif feed.key in self.models:
            self._summary(feed)

    def load(self, feed: whatsnew.Feed) -> None:
        """Fetch and judge one feed in a worker.

        Args:
            feed: The feed to load.
        """
        if not self.sources:
            return
        self.started.add(feed.key)
        self._note(f"{feed.label}: checking the newest repos for files that fit this machine...")
        self.app.run_bg(  # type: ignore[attr-defined]
            lambda: whatsnew.fetch(feed, self.sources, self.host, self.token,
                                   headroom_pct=self.headroom_pct, arch_ok=self._arch_ok),
            label=f"Loading {feed.label}", group=f"whatsnew_{feed.key}", quiet=True,
            done=lambda rows: self._fill(feed, rows),
            failed=lambda e: self._failed(feed, e))

    def _arch_ok(self, arch: str) -> bool:
        """False for an architecture no text engine runs (projector, draft, unsupported)."""
        return not arch or self.support.check(arch, self.build).status not in whatsnew.HIDDEN

    def _failed(self, feed: whatsnew.Feed, error: Exception) -> None:
        """Show the error and let a later visit to the tab try again."""
        self.started.discard(feed.key)
        if self.is_attached and self._feed() == feed:
            self._note(f"[red]{error}[/red]")

    def _fill(self, feed: whatsnew.Feed, rows: list[whatsnew.NewModel]) -> None:
        """Fill one tab's table (dropped when the modal closed meanwhile)."""
        if not self.is_attached:
            return
        self.models[feed.key] = rows
        t = self.query_one(f"#wn_t_{feed.key}", DataTable)
        t.clear()
        for m in rows:
            r, g, b = m.repo, m.repo.get("gguf") or {}, m.best
            t.add_row(r["id"] + (" [gated]" if r.get("gated") else ""),
                      Text(b.verdict + (" \u2605" if b.best else ""),
                           style=FITS_STYLE.get(b.verdict, "")),
                      b.quant or b.path, human(b.size), params_str(g.get("total")),
                      arch_cell(self.support, self.build, g.get("architecture", ""))[0],
                      str(r.get(feed.date_field, ""))[:10], f"{r.get('downloads', 0):,}",
                      r.get("likes", 0))
        if self._feed() == feed:
            self._summary(feed)
            t.focus()

    def _summary(self, feed: whatsnew.Feed) -> None:
        """The note for a loaded tab."""
        n = len(self.models[feed.key])
        kinds = ", ".join(s.label for s in self.sources)
        self._note(f"{feed.label}: {n} new {kinds} repo(s) fit this machine. Fits counts the "
                   "best file's weights only (\u2605 all on GPU). Enter opens it in Discover."
                   if n else f"{feed.label}: none of the newest {kinds} repos fit this machine.")

    def _pick(self, feed: whatsnew.Feed, row: int) -> None:
        """Dismiss with the tab's repos and the picked row."""
        rows = self.models.get(feed.key) or []
        if 0 <= row < len(rows):
            self.dismiss(([m.repo for m in rows], row))

    @on(DataTable.RowSelected)
    def _selected(self, event: DataTable.RowSelected) -> None:
        self._pick(self._feed(), event.cursor_row)

    @on(Button.Pressed, "#wn_open")
    def _open(self) -> None:
        feed = self._feed()
        self._pick(feed, self.query_one(f"#wn_t_{feed.key}", DataTable).cursor_row)

    @on(Button.Pressed, "#wn_close")
    def action_close(self) -> None:
        """Close without picking."""
        self.dismiss(None)
