"""UsageView: request metrics recorded by the gateway — summary cards, a daily
activity chart and a breakdown table, like an admin usage dashboard."""
from __future__ import annotations

import time
from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, DataTable, Select, Static

from .. import metrics
from ..fmt import tokens_str
from .base import BaseView

PERIODS = (("Last 7 days", 7), ("Last 30 days", 30), ("Last 90 days", 90), ("All", 0))
GROUPS = (("User", "user"), ("Model", "model"), ("Endpoint", "endpoint"), ("Day", "day"))
CARDS = (("Requests", "requests"), ("Tokens", "total_tokens"), ("Errors", "errors"),
         ("Users", "users"), ("Avg gen t/s", "gen_tps"))
COLUMNS = ("Requests", "Errors", "Prompt", "Completion", "Cached", "Total", "Avg ms",
           "Gen T/S")
CHART_DAYS = 31                  # most recent days drawn in the activity chart
BAR_WIDTH = 40                   # a full bar is this many cells at the period's maximum


def _since(days: int) -> float:
    """The cutoff timestamp for a `PERIODS` day count (0 = everything)."""
    return 0.0 if days <= 0 else time.time() - days * 86400


def _load(days: int, by: str) -> dict[str, Any]:
    """Read the request log once and aggregate it for the view (worker thread).

    Args:
        days: Period length, 0 = all recorded requests.
        by: The breakdown grouping (`GROUPS` value).

    Returns:
        The breakdown aggregation, the per-day aggregation and the totals.
    """
    records = list(metrics.read(metrics.REQUESTS_FILE, _since(days)))
    return {"groups": metrics.aggregate(records, by),
            "daily": metrics.aggregate(records, "day")}


def _card_text(value: int | float | None, key: str) -> str:
    """The big number of a summary card."""
    if value is None:
        return "-"
    if key == "gen_tps":
        return f"{value:.1f}"
    if key == "total_tokens":
        return tokens_str(int(value))
    return f"{int(value):,}"


def _chart(daily: list[dict[str, Any]]) -> list[str]:
    """One text line per day: a horizontal bar scaled to the busiest day.

    Args:
        daily: `aggregate` rows for ``by="day"`` (any order).

    Returns:
        Monospace lines, newest day last; only the most recent `CHART_DAYS`.
    """
    days = sorted(daily, key=lambda r: r["key"])[-CHART_DAYS:]
    peak = max((r["requests"] for r in days), default=0)
    lines = []
    for r in days:
        bar = "█" * max(1, round(r["requests"] / peak * BAR_WIDTH)) if peak else ""
        lines.append(f"{r['key']}  {bar}  {r['requests']} req · "
                     f"{tokens_str(r['total_tokens'])} tok")
    return lines


class UsageView(BaseView):
    """The request-usage dashboard: who used the gateway, how much and when."""

    BINDINGS = [Binding("u", "refresh_usage", "Refresh")]

    SCOPED_CSS = False
    DEFAULT_CSS = """
    #us_controls { height: auto; padding: 0 1; overflow-x: auto; }
    #us_controls Select { width: 1fr; max-width: 18; min-width: 10; }
    #us_controls Button { margin-left: 2; }
    #us_cards { height: 5; padding: 0 1; }
    #us_cards .card { width: 1fr; border: round $primary; padding: 0 1; }
    #us_chart_box { height: auto; max-height: 12; margin: 0 1; border: round $accent; }
    #us_chart_box Static { padding: 0 1; }
    #us_table { height: 1fr; margin: 0 1; }
    #us_empty { height: auto; padding: 0 1; color: $text-muted; }
    """

    def compose(self) -> ComposeResult:
        """Controls, summary cards, the daily chart and the breakdown table."""
        with Horizontal(id="us_controls"):
            yield Select(PERIODS, value=7, allow_blank=False, id="us_period", compact=True)
            yield Select(GROUPS, value="user", allow_blank=False, id="us_group", compact=True)
            yield Button("Refresh (u)", id="us_refresh", compact=True)
        with Horizontal(id="us_cards"):
            for label, key in CARDS:
                card = Static("", classes="card", id=f"us_card_{key}")
                card.border_title = label
                yield card
        with VerticalScroll(id="us_chart_box"):
            yield Static("", id="us_chart", markup=False)
        yield DataTable(id="us_table", cursor_type="row")
        yield Static("", id="us_empty")

    def on_mount(self) -> None:
        """Add the breakdown columns and show the empty state until data arrives."""
        self._add_columns("user")
        self.query_one("#us_chart_box").border_title = "Requests per day"
        self._empty("Loading…")

    def on_activate(self) -> None:
        """Reload whenever the view is shown, then focus the table."""
        self.reload()
        self.query_one("#us_table", DataTable).focus()

    def on_config_changed(self) -> None:
        """Settings were saved; the metrics switches may have changed — reload."""
        self.reload()

    # ------------------------------------------------------------------ data

    def _add_columns(self, by: str) -> None:
        """(Re)build the table columns; the first one's label follows the grouping."""
        label = {"user": "User", "model": "Model", "endpoint": "Endpoint",
                 "day": "Day"}.get(by, "Key")
        t = self.query_one("#us_table", DataTable)
        t.clear(columns=True)
        t.add_column(label, key="key")
        for name in COLUMNS:
            t.add_column(name, key=name.lower().replace(" ", "_"))

    @property
    def _days(self) -> int:
        """The selected period length in days."""
        return int(self.query_one("#us_period", Select).value)

    @property
    def _by(self) -> str:
        """The selected grouping."""
        return str(self.query_one("#us_group", Select).value)

    def reload(self) -> None:
        """Read the request log off the UI thread and render what comes back."""
        self.app.run_bg(lambda: _load(self._days, self._by), label="Reading request metrics",
                        group="usage", exclusive=True, done=self._show, quiet=True)

    def _empty(self, msg: str) -> None:
        """Show a one-line state under the table."""
        self.query_one("#us_empty", Static).update(msg)

    def _show(self, data: dict[str, Any]) -> None:
        """Render one finished `_load` result on the UI thread."""
        groups = data["groups"]
        totals = groups["totals"]
        for _, key in CARDS:
            card = self.query_one(f"#us_card_{key}", Static)
            card.update(f"\n[bold]{_card_text(totals.get(key), key)}[/bold]")
        self.query_one("#us_chart", Static).update(
            "\n".join(_chart(data["daily"]["groups"])))
        t = self.query_one("#us_table", DataTable)
        t.clear()
        for g in groups["groups"]:
            t.add_row(g["key"], f"{g['requests']:,}", f"{g['errors']:,}",
                      f"{g['prompt_tokens']:,}", f"{g['completion_tokens']:,}",
                      f"{g['cached_tokens']:,}", f"{g['total_tokens']:,}",
                      f"{g['avg_ms']:,}",
                      "-" if g["gen_tps"] is None else f"{g['gen_tps']:.1f}")
        if totals["requests"]:
            t.add_row("(total)", f"{totals['requests']:,}", f"{totals['errors']:,}",
                      f"{totals['prompt_tokens']:,}", f"{totals['completion_tokens']:,}",
                      f"{totals['cached_tokens']:,}", f"{totals['total_tokens']:,}",
                      f"{totals['avg_ms']:,}",
                      "-" if totals["gen_tps"] is None else f"{totals['gen_tps']:.1f}")
        days = self._days
        span = "all recorded requests" if not days else f"the last {days} days"
        if not totals["requests"]:
            off = "" if self.app.cfg.gateway.metrics else \
                " — gateway.metrics is off (Settings)"
            self._empty(f"No gateway requests recorded in {span}{off}.")
        else:
            self._empty("")

    # ------------------------------------------------------------------ events

    @on(Select.Changed, "#us_period")
    def _period_changed(self) -> None:
        """Another period: reload."""
        self.reload()

    @on(Select.Changed, "#us_group")
    def _group_changed(self) -> None:
        """Another grouping: rebuild the first column's label and reload."""
        self._add_columns(self._by)
        self.reload()

    @on(Button.Pressed, "#us_refresh")
    def _refresh_pressed(self) -> None:
        """The Refresh button."""
        self.reload()

    def action_refresh_usage(self) -> None:
        """The `u` binding."""
        self.reload()
