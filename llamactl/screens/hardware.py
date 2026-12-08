"""Hardware details grouped by resources, empirical estimates and runtime."""
from __future__ import annotations

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Static, TabbedContent, TabPane

from .. import hardware, network
from ..calibration import Calibration, MemoryCalibration
from ..hardware import Host
from ..widgets.buttonbar import ButtonBar


def calibration_details(evidence: MemoryCalibration) -> Text:
    """Present one evidence group as readable facts rather than a dense sentence.

    Args:
        evidence: Selected backend/workload summary.

    Returns:
        Counts, correction and confidence information on separate lines.
    """
    if not evidence.samples:
        return Text("No comparable measurements yet. Using model-based estimates.",
                    style="dim")
    samples = f"{evidence.samples} usable candidate measurement"
    models = f"{evidence.models} model revision"
    text = Text(f"Evidence: {samples}{'s' if evidence.samples != 1 else ''} from "
                f"{models}{'s' if evidence.models != 1 else ''}\n")
    text.append(f"Total memory correction: ×{evidence.factor:.2f}\n")
    text.append("A factor above 1 raises the estimate; below 1 lowers it.\n", style="dim")
    text.append("Identity: " + ("legacy / unverified hardware or build" if evidence.legacy
                                else "matching hardware and llama.cpp build"))
    if evidence.samples < 3 or evidence.models < 3:
        text.append("\nLimited evidence: fewer than 3 measurements or model revisions.",
                    style="yellow")
    return text


class HardwareDetails(ModalScreen[None]):
    """Scrollable hardware snapshot with separate resource, estimate and runtime tabs.

    Args:
        host: Detected resource snapshot.
        calibration: Saved measurements; only summaries for this host/build are shown.
        bin_dir: Configured llama.cpp binary directory.
        found: Whether llama-server is installed there.
        build: Detected llama.cpp build, empty when unknown.
        windows_ram: Configured Windows RAM for WSL advice, if known.
    """

    BINDINGS = [Binding("escape", "close", "Close"),
                Binding("h", "close", "Close", show=False),
                Binding("w", "copy_wsl", "Copy .wslconfig", show=False)]
    CSS = """
    HardwareDetails { align: center middle; }
    HardwareDetails #hardware_dialog { width: 95%; max-width: 110; height: 90%;
        border: round $accent; background: $surface; padding: 0 1; }
    HardwareDetails #hardware_title { text-style: bold; }
    HardwareDetails TabbedContent, HardwareDetails ContentSwitcher,
        HardwareDetails TabPane { height: 1fr; min-height: 0; }
    HardwareDetails TabPane { padding: 0; }
    HardwareDetails VerticalScroll { height: 1fr; overflow-x: hidden; padding: 0 1; }
    HardwareDetails Static { width: 1fr; height: auto; text-wrap: wrap;
        text-overflow: fold; }
    HardwareDetails .section { text-style: bold; margin-top: 1; color: $accent; }
    HardwareDetails .hint { color: $text-muted; }
    HardwareDetails #hardware_actions { margin-top: 0; }
    """

    def __init__(self, host: Host, calibration: Calibration, bin_dir: str,
                 found: bool, build: str, windows_ram: int | None = None) -> None:
        """Capture the resources, evidence and installation described above.

        Args:
            host: Resource snapshot.
            calibration: Historical measurements.
            bin_dir: Runtime binary directory.
            found: Whether llama-server exists.
            build: Current build identity.
            windows_ram: Configured Windows memory in bytes.
        """
        super().__init__()
        self.host = host
        self.summaries = calibration.summaries(host, build)
        self.bin_dir, self.found, self.build = bin_dir, found, build
        self.is_wsl = network.wsl_mode() is not None
        self.advice = hardware.wsl_advice(host, windows_ram) if self.is_wsl else None

    def compose(self) -> ComposeResult:
        """Group facts into tabs while keeping Close outside scrolling content.

        Returns:
            Widgets for the captured hardware and calibration snapshot.
        """
        with Vertical(id="hardware_dialog"):
            yield Static("Hardware details", id="hardware_title")
            yield Static("Snapshot when opened · reopen to refresh · Esc or h to close",
                         classes="hint")
            with TabbedContent():
                with TabPane("Resources", id="hardware_resources"):
                    with VerticalScroll():
                        yield from self._resources()
                with TabPane("Memory estimates", id="hardware_estimates"):
                    with VerticalScroll():
                        yield from self._estimates()
                with TabPane("Runtime", id="hardware_runtime"):
                    with VerticalScroll():
                        yield from self._runtime()
            with ButtonBar(id="hardware_actions"):
                if self.advice:
                    yield Button("Copy .wslconfig (w)", id="hardware_copy_wsl")
                yield Button("Close", id="hardware_close", variant="primary")

    def _resources(self) -> ComposeResult:
        """Describe available devices and explain shared memory accounting.

        Returns:
            Resource facts and units, without estimating any specific model.
        """
        h = self.host
        yield Static("GPU / offload devices", classes="section")
        for device in h.gpus:
            yield Static(Text(f"{device.id} · {device.name}\n"
                              f"Backend: {device.backend}\n"
                              f"Memory: {device.free / 1e9:.1f} GB free / "
                              f"{device.total / 1e9:.1f} GB total · "
                              f"{(device.total - device.free) / 1e9:.1f} GB used"))
        if not h.gpus:
            yield Static("No GPU found. Models run on the CPU.")
        yield Static("System RAM", classes="section")
        yield Static(f"{h.ram_free / 1e9:.1f} GB available / {h.ram_total / 1e9:.1f} GB total")
        yield Static("RAM availability includes reclaimable memory; GPU figures describe "
                     "the device pool. GB here means 1,000,000,000 bytes.", classes="hint")
        if h.unified:
            yield Static("Unified memory: the GPU and CPU share RAM. These figures "
                         "are not separate capacities to add together.")
        yield Static("CPU", classes="section")
        yield Static(Text(f"{h.cpu_name or 'CPU name unknown'}\n"
                          f"{h.cpu_threads} logical threads · {h.cpu_cores} physical cores"))
        yield Static("Available memory changes as other applications run. Plans also "
                     "reserve headroom; free memory alone does not establish model speed.",
                     classes="hint")

    def _estimates(self) -> ComposeResult:
        """Explain available evidence before the matching rules and limits.

        Returns:
            Evidence groups, interpretation and calibration methodology.
        """
        yield Static("Available tuning evidence", classes="section")
        yield Static("Counts refer to individual candidate measurements, not whole tuning "
                     "runs. One run can test many candidates. These are backend-wide "
                     "summaries; a model's Budget panel shows the evidence actually used.")
        for group, evidence in self.summaries.items():
            backend = group.split("/", 1)[0]
            pool = "CPU · RAM" if backend == "cpu" else f"{backend.upper()} · device memory"
            kind = {"generation": "Text generation", "decision": "Decision / System One",
                    "embedding": "Embeddings"}[evidence.workload]
            yield Static(f"{pool} · {kind}", classes="section")
            yield Static(calibration_details(evidence))
        yield Static("How a plan selects evidence", classes="section")
        yield Static("1. Comparable measurements of the same model revision.\n"
                     "2. Comparable measurements of the same architecture.\n"
                     "3. A fallback across the execution backend.\n"
                     "4. Model-based estimates when no usable evidence exists.")
        yield Static("Matching considers cache precision, slots, flash attention, memory "
                     "and placement settings, and context/batch sizes within 2×. Known "
                     "hardware, build and model-revision mismatches are excluded. CPU/GPU "
                     "and generation/decision/embedding evidence stay separate. Verified "
                     "identity takes priority within each scope; older history can remain "
                     "a labelled, unverified fallback.")
        yield Static("How corrections affect memory", classes="section")
        yield Static("Comparable allocation logs can correct attention KV cache and "
                     "working buffers separately (0.25–4×). A residual multiplier "
                     "(0.8–1.5×) then corrects the remaining discrepancy, so corrections "
                     "are applied once. Without component logs, only the total is "
                     "adjusted. Missing log values mean unknown, not zero allocation.")
        yield Static("Each model revision contributes equally through per-model medians. "
                     "Repeatedly tuning one model cannot outweigh all other models. "
                     "History retains raw estimates so learning does not compound.")
        yield Static("What these measurements can tell you", classes="section")
        yield Static("Successful, fully GPU or CPU-only allocation measurements improve "
                     "memory-fit estimates even if the candidate misses its speed target "
                     "or you do not accept it. Failed benchmarks, hybrid placement and "
                     "invalid allocations are excluded.")
        yield Static("Other processes and CPU file caching can affect memory snapshots. "
                     "These corrections do not predict tokens per second, decision "
                     "latency or model accuracy. Tune representative workloads to verify "
                     "your performance goals; small evidence sets remain provisional.",
                     classes="hint")

    def _runtime(self) -> ComposeResult:
        """Show installation identity and actionable WSL configuration separately.

        Returns:
            Full build/path facts and optional WSL advice and snippet.
        """
        yield Static("llama.cpp installation", classes="section")
        yield Static("llama-server found" if self.found else "llama-server not found")
        yield Static(Text(f"Build: {self.build or 'unknown'}\nDirectory: {self.bin_dir}"))
        if self.host.device_probe.detail:
            yield Static(Text(f"Device probe: {self.host.device_probe.detail}"))
        if self.host.android:
            yield Static(Text(f"Android CPUs available: {self.host.cpu_available or 'unknown'}\n"
                              f"Performance tier: {self.host.cpu_performance or 'unknown'}\n"
                              f"Android optimizations: {'enabled' if self.host.android_optimized else 'off'}"))
        yield Static("The build identifies the runtime used when matching tuning "
                     "evidence. Known different builds are excluded; an unknown build "
                     "leaves evidence unverified.", classes="hint")
        if self.is_wsl:
            yield Static("WSL memory allowance", classes="section")
            if self.advice:
                yield Static(Text(self.advice.text))
                yield Static("Suggested Windows .wslconfig:")
                yield Static(Text(self.advice.snippet.rstrip()))
                yield Static("Copy the snippet into your Windows .wslconfig, then run "
                             "wsl --shutdown in Windows to apply it. Copying does not "
                             "change your configuration.", classes="hint")
            else:
                yield Static("Windows RAM unknown: set it in Settings to see whether "
                             "WSL can use more memory.")

    @on(Button.Pressed, "#hardware_copy_wsl")
    def action_copy_wsl(self) -> None:
        """Copy the WSL suggestion without applying it.

        Returns:
            None.
        """
        if self.advice:
            self.app.copy_to_clipboard(self.advice.snippet)
            self.notify("Copied .wslconfig; apply it in Windows, then run wsl --shutdown")

    @on(Button.Pressed, "#hardware_close")
    def action_close(self) -> None:
        """Close the details and restore the underlying Home view.

        Returns:
            None.
        """
        self.dismiss(None)
