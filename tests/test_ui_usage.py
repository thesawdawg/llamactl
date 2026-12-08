"""Pilot tests: the Usage view (recorded gateway request metrics)."""
from __future__ import annotations

import time
from types import SimpleNamespace

from textual.widgets import DataTable, Static

from fakes import plain, wait_for
from llamactl import metrics
from llamactl.metrics import MetricsLog, RequestRecord
from test_ui_shell import SIZE, make_app


def seed(**fields) -> None:
    """Append one metrics record to the app's request log."""
    MetricsLog(metrics.REQUESTS_FILE).append(RequestRecord(ts=time.time(), **fields))


async def open_usage(pilot, app):
    """Show the Usage view."""
    app.screen.set_focus(None)
    await pilot.press("4")
    await pilot.pause(0.1)
    return app.views["usage"]


async def test_usage_view_shows_cards_chart_and_breakdown(ui_env: SimpleNamespace) -> None:
    seed(user="sawyer", user_id="u1", endpoint="chat", model="qwen3-8b",
         prompt_tokens=100, completion_tokens=50, total_tokens=150, status=200)
    seed(user="local", endpoint="models", status=200)
    app = make_app(ui_env)
    async with app.run_test(size=SIZE) as pilot:
        v = await open_usage(pilot, app)
        t = v.query_one("#us_table", DataTable)
        assert await wait_for(pilot, lambda: t.row_count == 3)   # 2 users + total row
        rows = [[str(c) for c in t.get_row_at(i)] for i in range(t.row_count)]
        sawyer = next(r for r in rows if r[0] == "sawyer")
        assert sawyer[1] == "1" and sawyer[6] == "150"           # requests, total tokens
        assert rows[-1][0] == "(total)" and rows[-1][1] == "2"
        assert "2" in plain(v.query_one("#us_card_requests", Static))
        assert "150" in plain(v.query_one("#us_card_total_tokens", Static))
        day = time.strftime("%Y-%m-%d")
        assert day in plain(v.query_one("#us_chart", Static))
        assert "█" in plain(v.query_one("#us_chart", Static))


async def test_usage_view_empty_state(ui_env: SimpleNamespace) -> None:
    app = make_app(ui_env)
    async with app.run_test(size=SIZE) as pilot:
        v = await open_usage(pilot, app)
        empty = v.query_one("#us_empty", Static)
        assert await wait_for(pilot, lambda: "No gateway requests recorded" in plain(empty))
