"""Pilot coverage for the saved calibration trace viewer."""

import struct
import threading

import pytest
from pathlib import Path

from textual.app import App
from textual.widgets import Button, DataTable, Input, Static


async def test_saved_expert_trace(tmp_path: Path) -> None:
    """Show valid rows and clear them if a subsequent load fails."""
    from llamactl.screens.experts import ExpertUsageScreen

    trace = tmp_path / "routing.bin"
    trace.write_bytes(struct.pack("<4sII4Q", b"LMT1", 2, 2, 0, 5, 3, 4))
    app: App[None] = App()
    async with app.run_test() as pilot:
        screen = ExpertUsageScreen("example.gguf", 2)
        await app.push_screen(screen)
        path = screen.query_one("#expert_path", Input)
        path.value = str(trace)
        screen.query_one("#expert_open", Button).press()
        await pilot.pause()
        table = screen.query_one(DataTable)
        assert table.get_row_at(0) == ["0", "5", "1/2"]
        assert table.get_row_at(1) == ["1", "7", "2/2"]
        path.value = str(tmp_path / "missing")
        screen.query_one("#expert_open", Button).press()
        await pilot.pause()
        assert table.row_count == 0
        assert "Could not open" in str(screen.query_one("#expert_status", Static).render())
        await pilot.press("escape")
        assert app.screen is not screen


async def test_capture_updates_viewer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture on a worker for the selected model and display the new file."""
    from fakes import wait_for
    from llamactl.screens import experts

    model, binary, trace = (tmp_path / name for name in ("model.gguf", "llama-cli", "out.bin"))
    ui_thread = threading.get_ident()

    def capture(chosen_binary: Path, chosen_model: Path, output: Path) -> None:
        assert threading.get_ident() != ui_thread
        assert (chosen_binary, chosen_model, output) == (binary, model, trace)
        output.write_bytes(struct.pack("<4sIIQ", b"LMT1", 1, 1, 4))

    monkeypatch.setattr(experts, "capture_trace", capture)
    app: App[None] = App()
    async with app.run_test() as pilot:
        screen = experts.ExpertUsageScreen(str(model), 1)
        await app.push_screen(screen)
        screen.query_one("#expert_path", Input).value = str(trace)
        screen.query_one("#expert_binary", Input).value = str(binary)
        screen.query_one("#expert_capture", Button).press()
        table = screen.query_one(DataTable)
        assert await wait_for(pilot, lambda: table.row_count == 1)
        assert table.get_row_at(0) == ["0", "4", "1/1"]
        assert not screen.query_one("#expert_capture", Button).disabled
