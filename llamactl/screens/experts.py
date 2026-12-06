"""Capture and view MoE calibration traces from Tuning."""

import asyncio

from pathlib import Path

from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Input, Static

from ..experts import ExpertTraceError, capture_trace, read_trace


class ExpertUsageScreen(ModalScreen[None]):
    """Show observed routing from a manually selected LMT1 file."""

    BINDINGS = [("escape", "close_viewer", "Close")]
    DEFAULT_CSS = """
    ExpertUsageScreen { align: center middle; }
    ExpertUsageScreen #expert_box {
        width: 90%; height: 85%; max-width: 100;
        background: $surface; border: round $accent; padding: 1 2;
    }
    ExpertUsageScreen Horizontal { height: auto; }
    ExpertUsageScreen DataTable { height: 1fr; }
    ExpertUsageScreen Static { height: auto; }
    """

    def __init__(self, model: str, layers: int) -> None:
        """Initialize the viewer for the selected model and its layer limit."""
        super().__init__()
        self.model = model
        self.layer_limit = layers
        self.capturing = False

    def compose(self) -> ComposeResult:
        """Render trace selection and the per-layer summary."""
        with Vertical(id="expert_box"):
            yield Static(f"Expert Usage — {Path(self.model).name}", markup=False)
            yield Static("Saved calibration only, not live usage or a placement recommendation. "
                         "Choose a trace from this model; LMT1 files do not identify the model.")
            yield Input(placeholder="Trace path (use a new file for capture)", id="expert_path")
            yield Input(placeholder="Path to instrumented llama-cli (capture only)", id="expert_binary")
            yield Static("Capture uses RAM and VRAM. It does not unload served models.")
            with Horizontal(id="expert_controls"):
                yield Button("Open trace", id="expert_open", variant="primary")
                yield Button("Capture new trace", id="expert_capture")
                yield Button("Close", id="expert_close")
            yield Static("No trace open.", id="expert_status", markup=False)
            yield DataTable(id="expert_layers", cursor_type="row")

    def on_mount(self) -> None:
        """Initialize table headings and focus the path field."""
        self.query_one(DataTable).add_columns("Layer", "Selections", "Observed experts")
        self.query_one("#expert_path", Input).focus()

    @on(Button.Pressed, "#expert_open")
    @on(Input.Submitted, "#expert_path")
    def open_trace(self) -> None:
        """Replace the table with validated counts or show a readable error."""
        if self.capturing:
            return
        table = self.query_one(DataTable)
        status = self.query_one("#expert_status", Static)
        table.clear()
        try:
            path = Path(self.query_one("#expert_path", Input).value.strip()).expanduser()
            if not path.is_file():
                raise ExpertTraceError("enter the path to an existing trace file")
            rows = read_trace(path)
            if len(rows) > self.layer_limit:
                raise ExpertTraceError("trace has more layers than the selected model")
        except (ExpertTraceError, OSError, RuntimeError) as exc:
            status.update(f"Could not open trace: {exc}")
            return
        table.add_rows((str(layer), str(sum(row)), f"{sum(n > 0 for n in row)}/{len(row)}")
                       for layer, row in enumerate(rows))
        status.update(f"Loaded {path.name} · {len(rows)} layer rows")

    @on(Button.Pressed, "#expert_capture")
    def start_capture(self) -> None:
        """Start one calibration run using a user-selected binary and new path."""
        if self.capturing:
            return
        status = self.query_one("#expert_status", Static)
        binary = self.query_one("#expert_binary", Input).value.strip()
        output = self.query_one("#expert_path", Input).value.strip()
        if not binary or not output:
            status.update("Enter an instrumented llama-cli path and a new output trace path.")
            return
        try:
            source, target = Path(binary).expanduser(), Path(output).expanduser()
        except (OSError, RuntimeError) as exc:
            status.update(f"Invalid capture path: {exc}")
            return
        self._set_capturing(True)
        status.update("Capturing calibration trace… This may take several minutes.")
        self._capture(source, target)

    def _set_capturing(self, active: bool) -> None:
        """Keep paths and actions stable while the worker owns the capture."""
        self.capturing = active
        for widget in self.query("Input, Button"):
            widget.disabled = active

    @work(exit_on_error=False)
    async def _capture(self, binary: Path, output: Path) -> None:
        """Run inference off the UI thread and load only a successful result."""
        try:
            await asyncio.to_thread(capture_trace, binary, Path(self.model), output)
        except (ExpertTraceError, OSError) as exc:
            self.query_one("#expert_status", Static).update(f"Capture failed: {exc}")
            return
        finally:
            self._set_capturing(False)
        self.open_trace()

    @on(Button.Pressed, "#expert_close")
    def action_close_viewer(self) -> None:
        """Return to Tuning once no capture is running."""
        if not self.capturing:
            self.dismiss()
