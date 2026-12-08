"""TuneScreen: a measured tune with live trials, cancel and a summary against the estimate."""
from __future__ import annotations

import re
import threading
import time
from dataclasses import replace
from pathlib import Path

from rich.console import RenderableType
from rich.table import Table
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (Button, Checkbox, Collapsible, DataTable, Input, Label,
                             LoadingIndicator, Select, Static)
from textual.validation import Integer, Number

from .. import actions, advisor, cfgedit, hardware, schema, stack, tuner
from ..actions import ActionError, TuneOutcome
from ..gateway import LOADED, LOADING, SLEEPING, GatewayError
from ..gguf import ModelInfo
from ..goals import TuningGoals, TuningPolicy, format_tiers, parse_tiers
from ..guidance import BENCHMARK_HELP, SPEED_HELP, context_guidance, launch_guidance, measurement_guidance
from ..command import effective_profile
from ..fmt import duration_str
from ..config import Preset, Profile
from .model_workspace import goal_changes, profile_changes
from .preset_editor import PresetEditor
from .reader import ReaderScreen
from ..hardware import Host
from ..decision import DECISION_HELP
from ..intents import Intent
from ..measure import Measurement
from ..planner import GB, Plan
from ..widgets import layout
from ..widgets.buttonbar import ButtonBar

COLUMNS = (("#", "n"), ("change", "how"), ("ctx", "ctx"), ("CPU MoE", "moe"),
           ("load s", "load"), ("VRAM / RAM", "vram"),
           ("input TPS", "pp"), ("generation TPS", "tg"),
           ("effective TPS", "effective"), ("outcome", "out"))
SUMMARY_RE = re.compile(r"^(?P<how>[^:]+): (?P<ctx>\d+) ctx, (?P<kv>\S+) KV, (?P<verdict>[^,]+)"
                        r"(?:, (?P<threads>\d+) threads)?$")
DEFAULT_TRIALS = tuner.DEFAULT_TRIALS
ERRORS = (GatewayError, ActionError, LookupError, ValueError, OSError)
ELAPSED_EVERY = 1.0          # seconds between progress line refreshes while running
OUTCOME_WIDTH = 60           # characters of an error shown in the outcome column

SETUP = "setup"
CHECKING, REFUSED, RUNNING, SAVING, DONE = "checking", "refused", "running", "saving", "done"


def split_summary(summary: str) -> tuple[str, str]:
    """Split a trial summary (``ctx down: 8192 ctx, f16 KV, GPU``) into "change" and "ctx" cells.

    Args:
        summary: `Candidate.summary` as carried by a `TrialEvent`.

    Returns:
        (change text such as ``ctx down, f16 KV, GPU``, context per slot); the whole text and
        "-" when it does not parse.
    """
    m = SUMMARY_RE.match(summary)
    if m is None:
        return summary, "-"
    extra = f", {m['threads']} threads" if m["threads"] else ""
    return f"{m['how']}, {m['kv']} KV, {m['verdict']}{extra}", m["ctx"]


def trial_cells(index: int, summary: str, m: Measurement | None,
                note: str = "", n_cpu_moe: int = 0, *, cpu_only: bool = False) -> tuple:
    """Cells of one trial row; a running trial (no measurement) shows dots.

    Args:
        index: 1-based trial number.
        summary: The trial's `Candidate.summary`.
        m: Its measurement, None while it runs.
        note: Why a loaded trial did not count as fitting (`TrialEvent.note`); it replaces
            the green "ok" in the outcome column.
        n_cpu_moe: The trial's ``--n-cpu-moe`` (shown in the CPU MoE column, "-" when 0).
        cpu_only: Show measured RAM instead of VRAM for CPU-only trials.

    Returns:
        The ten cells, including effective TPS and the trial outcome.
    """
    change, ctx = split_summary(summary)
    moe = str(n_cpu_moe) if n_cpu_moe else "-"
    if m is None:
        return (str(index), change, ctx, moe, "...", "", "", "", "", Text("running", style="yellow"))
    if m.cancelled:
        return (str(index), change, ctx, moe, "-", "-", "-", "-", "-",
                Text("cancelled", style="yellow"))
    if not m.ok:
        return (str(index), change, ctx, moe, f"{m.load_s:.0f}" if m.load_s else "-",
                "-", "-", "-", "-", Text(m.error.split(" (log:")[0][:OUTCOME_WIDTH], style="red"))
    out = Text(note[:OUTCOME_WIDTH], style="yellow") if note else Text("ok", style="green")
    memory = f"{m.ram_used / GB:.1f} GB RAM" if cpu_only else f"{m.vram_used / GB:.1f} GB"
    return (str(index), change, ctx, moe, f"{m.load_s:.0f}", memory,
            f"{m.prompt_tps:.0f}", f"{m.gen_tps:.1f}" if m.gen_tps else "-",
            f"{m.latency_ms:.1f}" if m.benchmark_kind == "decision" else
            f"{m.effective_tps:.1f}" if m.effective_tps else "-", out)


def summary_text(plan: Plan, outcome: TuneOutcome, active: bool) -> Text:
    """The result of a tune against the estimate it started from.

    Args:
        plan: The estimate (calibrated plan) shown before the tune.
        outcome: What `actions.run_tune` returned.
        active: The tuned preset is the model's active one.

    Returns:
        Multi-line styled text.
    """
    r = outcome.result
    t = Text()
    if r.baseline is not None:
        t.append("Reviewed baseline (same suite)  ", style="bold")
        if r.baseline_profile is not None:
            slots = max(1, r.baseline_profile.parallel)
            ctx = r.baseline_profile.ctx_size // slots
            t.append(f"{ctx:,} tokens/request, {slots} slot(s); ")
        if r.baseline.ok:
            cpu = bool(r.baseline_profile and r.baseline_profile.cpu_only)
            size = r.baseline.ram_used if cpu else r.baseline.vram_used
            t.append(measurement_guidance(r.baseline, detailed=False) +
                     f" {size / GB:.1f} GB {'RAM' if cpu else 'VRAM'}.\n")
        else:
            t.append(f"Failed: {r.baseline.error}\n", style="yellow")
    if not r.ok or r.best is None or r.measurement is None:
        t.append(r.message or "nothing loaded", style="red")
        return t
    best, m = r.best, r.measurement
    if r.baseline is not None and r.baseline.ok and r.baseline_profile is not None:
        ctx = r.baseline_profile.ctx_size // max(1, r.baseline_profile.parallel)
        t.append((f"Candidate change: {best.ctx_per_slot - ctx:+,} tokens/request; "
                  f"{m.latency_ms - r.baseline.latency_ms:+.1f} ms request latency.\n")
                 if m.benchmark_kind == "decision" else
                 f"Candidate change: {best.ctx_per_slot - ctx:+,} tokens/request; "
                 f"{m.effective_tps - r.baseline.effective_tps:+.1f} effective TPS; "
                 f"{m.gen_tps - r.baseline.gen_tps:+.1f} generation TPS.\n")
    size = m.ram_used if best.profile.cpu_only else m.vram_used
    memory_kind = "RAM" if best.profile.cpu_only else "VRAM"
    t.append("Candidate  ", style="bold")
    t.append(f"{best.ctx_per_slot} ctx per slot, {best.profile.cache_type_k} KV, {best.verdict}, "
             + (f"{m.gen_tps:.1f} tok/s generation" if m.gen_tps else f"{m.prompt_tps:.0f} input tok/s")
             + f", {size / GB:.1f} GB {memory_kind}, loads in {m.load_s:.0f} s\n")
    if r.why:
        t.append("Why  ", style="bold")
        t.append(r.why + "\n")
    est = plan.budget.total()
    ratio = f" (measured is x{m.vram_used / est:.2f} of the estimate)" if est and m.vram_used and plan.profile == best.profile else ""
    t.append("Estimate (reviewed starting profile)  ", style="bold")
    t.append(f"{plan.ctx_per_slot} ctx per slot, {plan.profile.cache_type_k} KV, {plan.verdict}, "
             f"needs {est / GB:.1f} GB{ratio}\n")
    t.append(r.message + "\n", style="dim")
    effective = getattr(m, "effective_tps", 0.0)
    if effective:
        t.append(f"Effective output: {effective:.1f} tok/s per turn "
                 "(new input + generation over a reused prefix).\n")
    t.append(measurement_guidance(m) + "\n")
    t.append("Candidate only — no saved settings have changed.\n", style="bold yellow")
    t.append("Save candidate replaces this preset for its next load. Running models and "
             "the client default are unchanged. Keep current settings discards the candidate.")
    return t


class TuneScreen(ModalScreen[str | None]):
    """Measure candidates and compare them before changing a preset.

    Completed trials are recorded independently of candidate acceptance. Closing or
    keeping current settings never replaces a saved configuration; acceptance saves
    the chosen candidate for its next load without changing the client default.

    Args:
        model: Model path.
        info: Model metadata.
        intent: Purpose to tune for.
        trials: Maximum candidate launches.
        goals: Optional draft goals; otherwise use saved preset goals.
    """

    BINDINGS = [Binding("escape", "close", "Close (cancels a running tune)"),
                Binding("r", "read", "Read in full", show=False)]
    HORIZONTAL_BREAKPOINTS = layout.HORIZONTAL_BREAKPOINTS
    VERTICAL_BREAKPOINTS = layout.VERTICAL_BREAKPOINTS
    CSS = """
    TuneScreen { align: center middle; }
    TuneScreen #tbox { width: 96%; height: 96%; padding: 0 2; border: round $accent;
        background: $surface; }
    TuneScreen #t_title { text-style: bold; margin-top: 1; }
    TuneScreen .t_scroll { height: auto; max-height: 30%; margin: 1 0; }
    TuneScreen #t_trials { height: 1fr; min-height: 4; }
    TuneScreen #t_comparison, TuneScreen #t_workloads { height: auto; max-height: 12; }
    TuneScreen #t_progress { height: auto; color: $text-muted; }
    TuneScreen #t_buttons { margin-top: 1; }
    TuneScreen.-setup .t_scroll { height: 1fr; max-height: 100%; }
    TuneScreen #t_setup { height: auto; }
    TuneScreen #t_setup Input, TuneScreen #t_setup Select { margin-bottom: 1; }
    TuneScreen.-short #t_title { margin-top: 0; }
    TuneScreen.-short .t_scroll { max-height: 20%; margin: 0; }
    TuneScreen.-short #t_trials { min-height: 3; }
    TuneScreen.-short #t_buttons { margin-top: 0; }
    TuneScreen #t_guide { display: none; height: auto; max-height: 24; margin: 1 0;
        padding: 0 1; border: round $primary; }
    TuneScreen #t_guide_title { text-style: bold; }
    TuneScreen #t_guide_busy { display: none; height: 1; }
    TuneScreen #t_guide_status { height: auto; color: $text-muted; }
    TuneScreen #t_guide_scroll { height: auto; max-height: 14; }
    TuneScreen #t_guide_buttons { margin-top: 1; }
    """

    def __init__(self, model: str, info: ModelInfo, intent: Intent,
                 trials: int = DEFAULT_TRIALS, *, goals: TuningGoals | None = None,
                 partner: Plan | None = None, engine: str = "llamacpp") -> None:
        super().__init__()
        self.model, self.info, self.intent, self.trials = model, info, intent, trials
        self.engine = engine
        self.goals = goals
        self._draft_goals = goals is not None     # goals handed in by the caller stay as given
        self.partner = partner          # a co-resident model's plan; its memory is reserved
        self._saved: Preset | None = None
        self.state = SETUP
        self.base: Profile | None = None
        self.policy = TuningPolicy()
        self._gpu_placement_choice = True
        self.source = ""
        self.plan: Plan | None = None
        self.host: Host | None = None
        self.loaded: list[str] = []
        self.outcome: TuneOutcome | None = None
        self.error = ""
        self._cancel = threading.Event()
        self._t0 = 0.0
        self._last = ""
        self._trials: dict[int, tuple[str, Measurement | None, int]] = {}
        self._hard_refusal = ""              # a refusal "Tune anyway" cannot skip
        self._guide_log: list[str] = []      # transcript lines shown in the guide panel
        self._guide_proposal: advisor.GuideProposal | None = None
        self._guide_gen = 0                  # bumped per ask/stop; stale workers check it
        self._guide_busy = False             # a guide call is in flight
        self._guide_t0 = 0.0                 # when the in-flight call started
        self._guide_phase = ""               # what the panel's status line is counting
        self._guide_worker = None            # the in-flight ask worker, for Stop

    def compose(self) -> ComposeResult:
        """Title, pre-flight text, trial table, progress, summary and buttons."""
        with Vertical(id="tbox"):
            yield Label("", id="t_title")
            with VerticalScroll(id="t_intro", classes="t_scroll"):
                yield Static("", id="t_pre", markup=False)
                with Vertical(id="t_setup"):
                    yield Static("", id="t_source", markup=False)
                    yield Checkbox("CPU-only tuning (ignore available GPUs)", False, id="t_cpu_only")
                    yield Static("Useful for edge and decision models. CPU-only mode uses RAM, "
                                 "disables all GPU offload and keeps every trial on the CPU. "
                                 "Adjust speed floors for the latency you need; saving retains "
                                 "CPU-only execution for this preset.", markup=False)
                    yield Static("", id="t_starting", markup=False)
                    with Collapsible(title="All starting model settings", collapsed=True):
                        yield Static("", id="t_parameters", markup=False)
                    yield Label("Maximum context/request (0 = purpose ceiling)")
                    yield Input("0", id="t_context", validators=[Integer(minimum=0)])
                    yield Static("", id="t_context_hint", markup=False)
                    yield Label("Minimum effective output TPS (0 = off)")
                    yield Input("20", id="t_effective", validators=[Number(minimum=0)],
                                disabled=self.info.is_embedding or self.info.is_decision)
                    yield Label("Maximum request latency in milliseconds (0 = off)")
                    yield Input("0", id="t_latency", validators=[Number(minimum=0)])
                    yield Label("Generation TPS: N/A for native decisions" if self.info.is_decision else
                                "Minimum generation TPS (0 = off; 18 for streaming)")
                    yield Input("0", id="t_generation", validators=[Number(minimum=0)],
                                disabled=self.info.is_embedding or self.info.is_decision)
                    yield Label("Minimum input TPS (0 = off)")
                    yield Input("0", id="t_prompt", validators=[Number(minimum=0)])
                    yield Label("Stretch tiers: larger contexts accepted at slower floors, largest "
                                "kept (CONTEXT: gen=N, eff=N, prompt=N; blank floor = normal, 0 = off)")
                    yield Input("", id="t_stretch", placeholder="256k: gen=8, eff=0; 192k: gen=10",
                                disabled=self.info.is_embedding or self.info.is_decision)
                    yield Label("Benchmark suite")
                    yield Select([("Quick", "quick"), ("Normal", "normal"), ("Full", "full")],
                                 value="normal", allow_blank=False, id="t_benchmark",
                                 disabled=self.info.is_embedding)
                    yield Static("", id="t_slow_prompt", markup=False)
                    yield Checkbox("Allow cache precision / flash-attention changes", True, id="t_cache")
                    yield Checkbox("Allow GPU / expert placement changes", True, id="t_placement")
                    if any(self.info.expert_bytes):
                        yield Button("Expert Usage", id="t_expert_usage")
                    yield Checkbox("Allow thread changes (planner and an all-cores trial)", True, id="t_threads")
                    if self.info.is_decision:
                        yield Checkbox("Allow decision batch sizes to follow context", True, id="t_batches")
                    yield Static(DECISION_HELP if self.info.is_decision else
                                 "Context is searched up to your ceiling. Unchecked groups and all "
                                 "other parameters, including slots and batch sizes, stay fixed. "
                                 "Edit any starting parameter with Edit model settings.\n"
                                 "The first launch benchmarks this reviewed profile. The baseline "
                                 "counts toward the trial budget, even outside the search ceiling. "
                                 "Benchmarks use fixed seed 42 / temperature 0; test servers use "
                                 "loopback, a temporary port, no API key and no idle sleep. "
                                 "Sampling defaults remain in the saved candidate.", markup=False)
                with Collapsible(title="Speed metrics and benchmark coverage", collapsed=True):
                    yield Static(DECISION_HELP if self.info.is_decision else SPEED_HELP + "\n" + BENCHMARK_HELP, markup=False)
            yield DataTable(id="t_trials", cursor_type="row")
            yield Label("", id="t_progress")
            with VerticalScroll(id="t_results", classes="t_scroll"):
                yield Static("", id="t_summary")
                yield DataTable(id="t_comparison")
                yield DataTable(id="t_workloads")
            with Vertical(id="t_guide"):
                yield Label("", id="t_guide_title")
                yield LoadingIndicator(id="t_guide_busy")
                yield Label("", id="t_guide_status")
                with Collapsible(title="What the guide was sent", collapsed=True):
                    yield Static("", id="t_guide_sent", markup=False)
                with VerticalScroll(id="t_guide_scroll"):
                    yield Static("", id="t_guide_log", markup=False)
                with ButtonBar(id="t_guide_buttons"):
                    yield Button("Stop", id="g_stop", variant="warning")
                    yield Button("Read in full", id="g_read")
                    yield Button("Apply proposal", id="g_apply", variant="success")
                    yield Button("Discard", id="g_discard")
            with ButtonBar(id="t_buttons", classes="-docked"):
                yield Button("Confirm settings and start tune", id="start", variant="primary")
                yield Button("Edit model settings", id="edit")
                yield Button("Ask tuning guide", id="guide")
                yield Button("Back to tune setup", id="setup")
                yield Button("Cancel tune", id="cancel", variant="warning")
                yield Button("Unload gateway models and retry", id="unload", variant="primary")
                yield Button("Tune anyway", id="anyway", variant="error")
                yield Button("Save candidate for next load", id="use", variant="success")
                yield Button("Save closest with relaxed goals", id="closest", variant="warning")
                yield Button("Read result (R)", id="read", variant="primary")
                yield Button("Keep current settings", id="keep")
                yield Button("Close", id="close")

    def on_mount(self) -> None:
        """Fill the title and columns, then run the pre-flight check."""
        a = self.app
        self._saved = a.cfg.preset(self.model, self.intent.key)
        self._draft_goals = self.goals is not None
        self.goals = actions.tuning_goals(a.cfg, self.model, self.intent.key, self.goals, host=a.host)
        comparison = self.query_one("#t_comparison", DataTable)
        comparison.add_columns("Setting", "Saved / reviewed baseline", "Candidate")
        comparison.display = False
        workloads = self.query_one("#t_workloads", DataTable)
        workloads.add_columns("Workload", "New input", "Cached", "Output", "Request s",
                              "Latency ms" if self.info.is_decision else "Turn TPS",
                              "In TPS", "Out TPS", "Samples")
        workloads.display = False
        self.query_one("#t_title", Label).update(
            f"Tune {a.alias_of(self.model)} for {self.intent.label}  "
            f"({Path(self.model).name}, up to "
            f"{tuner.trial_budget(self.info, self.trials)} trials)")
        t = self.query_one("#t_trials", DataTable)
        for label, key in COLUMNS:
            t.add_column("latency ms" if key == "effective" and self.info.is_decision else label, key=key)
        self.set_interval(ELAPSED_EVERY, self._tick)
        self._buttons()
        host = (stack.reserved_host(a.host, self.partner, a.cfg.headroom_pct)
                if self.partner is not None else a.host)
        self.base, self.source = actions.tuning_profile(a.cfg, self.info, host, self.intent,
                                                       a.calibration, goals=self.goals)
        if not self._draft_goals:
            self.goals = actions.default_goals(a.cfg, self.info, host, self.intent.key,
                                               profile=self.base)
        self._fill_goals(self.goals)
        if TuningPolicy.pins_cache(self.base):
            cache = self.query_one("#t_cache", Checkbox)
            cache.value = False
            cache.label = (f"Allow cache precision changes (kept: your preset uses "
                           f"{self.base.cache_type_k}/{self.base.cache_type_v})")
        self._slow_prompt_hint()
        self._show_setup()

    def _fill_goals(self, goals: TuningGoals) -> None:
        """Put goals into the setup form.

        Args:
            goals: Goals to show.

        Returns:
            None.
        """
        for key, value in (("context", goals.max_context), ("effective", goals.min_effective_tps),
                           ("generation", goals.min_gen_tps), ("prompt", goals.min_prompt_tps),
                           ("latency", goals.max_latency_ms)):
            self.query_one(f"#t_{key}", Input).value = str(value)
        self.query_one("#t_benchmark", Select).value = goals.benchmark
        self.query_one("#t_stretch", Input).value = format_tiers(goals.stretch)

    def _show_setup(self) -> None:
        """Show the reviewed launch source and all parameters without starting work.

        Returns:
            None.
        """
        assert self.base is not None
        self.state = SETUP
        self._hard_refusal = ""
        self.loaded = []
        self.query_one("#t_source", Static).update(self.source)
        self.query_one("#t_cpu_only", Checkbox).value = self.base.cpu_only
        placement = self.query_one("#t_placement", Checkbox)
        if self.base.cpu_only:
            if not placement.disabled:
                self._gpu_placement_choice = placement.value
            placement.value = False
        elif placement.disabled:
            placement.value = self._gpu_placement_choice
        placement.disabled = self.base.cpu_only
        try:
            preview = effective_profile(self.base)
        except ValueError:
            preview = self.base
        self.query_one("#t_starting", Static).update(launch_guidance(preview, self.info))
        self.query_one("#t_parameters", Static).update("\n".join(
            f"{s.label}: " + ("Set" if preview.api_key else "Empty") if s.key == "api_key"
            else f"{s.label}: {getattr(preview, s.key)}" for s in schema.SETTINGS))
        self._say_pre("Review settings, edit any model parameters, then confirm to launch benchmarks. "
                      "Changes here are drafts until you accept a result.")
        self._buttons()

    @on(Checkbox.Changed, "#t_cpu_only")
    def _cpu_mode_changed(self, event: Checkbox.Changed) -> None:
        """Change draft execution mode and refresh the settings that will be measured.

        Args:
            event: Explicit CPU-only selection.

        Returns:
            None.
        """
        if self.base is None or self.state != SETUP:
            return
        before = actions.default_goals(self.app.cfg, self.info, self.app.host, self.intent.key,
                                       profile=self.base)
        self.base = self.base.merged(cpu_only=event.value)
        after = actions.default_goals(self.app.cfg, self.info, self.app.host, self.intent.key,
                                      profile=self.base)
        try:
            untouched = not self._draft_goals and self._read_goals() == before
        except (ValueError, OverflowError):
            untouched = False
        if untouched and after != before:      # still the defaults: follow the new placement
            self.goals = after
            self._fill_goals(after)
        self._show_setup()

    def _read_goals(self) -> TuningGoals:
        """Validate the setup goals before launching or editing parameters.

        Returns:
            Validated draft goals.

        Raises:
            ValueError: If any field is invalid.
        """
        return TuningGoals(
            max_context=int(self.query_one("#t_context", Input).value),
            min_effective_tps=0 if self.info.is_decision else float(self.query_one("#t_effective", Input).value),
            min_gen_tps=0 if self.info.is_decision else float(self.query_one("#t_generation", Input).value),
            min_prompt_tps=float(self.query_one("#t_prompt", Input).value),
            max_latency_ms=float(self.query_one("#t_latency", Input).value),
            benchmark=str(self.query_one("#t_benchmark", Select).value),
            stretch=() if self.info.is_decision or self.info.is_embedding
            else parse_tiers(self.query_one("#t_stretch", Input).value))

    @on(Input.Changed, "#t_context")
    def _context_changed(self) -> None:
        """Refresh the effective ceiling as the setup form changes.

        Returns:
            None.
        """
        try:
            goals = self._read_goals()
        except (ValueError, OverflowError):
            return
        self.query_one("#t_context_hint", Static).update(context_guidance(self.info, self.intent, goals))

    @on(Select.Changed, "#t_benchmark")
    def _slow_prompt_hint(self) -> None:
        """Refresh the MoE slow-prompt note when the suite or placement draft changes.

        Returns:
            None.
        """
        if self.base is None:
            return
        benchmark = str(self.query_one("#t_benchmark", Select).value)
        self.query_one("#t_slow_prompt", Static).update(
            tuner.slow_prompt_note(self.info, self.base, benchmark))

    @on(Button.Pressed, "#t_expert_usage")
    def expert_usage(self) -> None:
        """Open saved calibration data without changing the tuning draft."""
        from .experts import ExpertUsageScreen

        self.app.push_screen(ExpertUsageScreen(self.model, self.info.n_layer))

    @on(Button.Pressed, "#edit")
    def _edit_settings(self) -> None:
        """Open every model parameter in the existing editor, keeping changes draft-only.

        Returns:
            None.
        """
        if self.state != SETUP or self.base is None:
            return
        try:
            self.goals = self._read_goals()
        except (ValueError, OverflowError) as error:
            return self._say_pre(str(error))

        def edited(profile: Profile | None) -> None:
            """Return parameter edits to setup without writing a preset.

            Args:
                profile: Reviewed draft, or None when cancelled.

            Returns:
                None.
            """
            if profile is not None:
                self.base = profile
                self.source += " — edited draft" if "edited draft" not in self.source else ""
            self._show_setup()

        self.app.push_screen(PresetEditor(self.app.cfg, self.base, self.app.host, self.info,
                                          f"Tune setup / {self.intent.label}", intent=self.intent,
                                          calibration=self.app.calibration, goals=self.goals,
                                          save_label="Use settings for this tune"), edited)

    @on(Button.Pressed, "#start")
    def _confirm_start(self) -> None:
        """Snapshot validated goals and permissions after explicit confirmation.

        Returns:
            None.
        """
        if self.state != SETUP or self.base is None:
            return
        try:
            self.goals = self._read_goals()
            self.base = effective_profile(self.base)
            if self.base.ctx_size <= 0 or self.base.parallel <= 0:
                raise ValueError("Set explicit positive context and slots in Edit model settings first.")
        except (ValueError, OverflowError) as error:
            return self._say_pre(str(error))
        self.policy = TuningPolicy(
            cache=self.query_one("#t_cache", Checkbox).value,
            placement=self.query_one("#t_placement", Checkbox).value and not self.base.cpu_only,
            threads=self.query_one("#t_threads", Checkbox).value,
            batches=self.info.is_decision and self.query_one("#t_batches", Checkbox).value)
        self.preflight()

    @on(Button.Pressed, "#guide")
    def _ask_guide(self) -> None:
        """Open the guide panel and ask the configured model to review the draft.

        The panel shows exactly what was sent, then the live transcript of
        replies, lookups and tool answers; the proposal lands in the panel for
        Apply/Discard — nothing changes without the user pressing Apply.
        """
        a = self.app
        if self.state != SETUP or self.base is None:
            return
        try:
            goals_now = self._read_goals()
        except (ValueError, OverflowError) as error:
            return self._say_pre(str(error))
        base, intent, info = self.base, self.intent, self.info
        host = (stack.reserved_host(a.host, self.partner, a.cfg.headroom_pct)
                if self.partner is not None else a.host)
        self._guide_gen += 1
        gen = self._guide_gen
        self._guide_log = []
        self._guide_proposal = None
        self._guide_busy = True
        self._guide_t0 = time.monotonic()
        self._guide_phase = "contacting the gateway"
        self.query_one("#guide", Button).disabled = True
        self.query_one("#t_guide_title").update(f"Tuning guide ({a.cfg.guide.model})")
        self.query_one("#t_guide_sent").update("")
        self.query_one("#t_guide_log").update("")
        self.query_one("#t_guide_status").update(f"{self._guide_phase}  (0 s)")
        self.query_one("#t_guide_busy").display = True
        self.query_one("#g_stop").display = True
        self.query_one("#g_apply").display = False
        self.query_one("#g_discard").display = False
        self.query_one("#g_read").display = False
        self.query_one("#t_guide_buttons").display = True
        self.query_one("#t_guide").display = True

        def sent(msgs: list[dict]) -> None:
            text = "\n\n".join(f"{m['role']}:\n{m['content']}" for m in msgs)

            def fill() -> None:
                self.query_one("#t_guide_sent", Static).update(text)
                if self._guide_busy and gen == self._guide_gen:
                    self._guide_phase = "waiting for the guide's first reply"

            a.call_from_thread(fill)

        def on_message(msg: dict) -> None:
            def append() -> None:
                if gen != self._guide_gen:
                    return
                self._guide_phase = "the guide is working"
                self._guide_append(advisor.message_line(msg))

            a.call_from_thread(append)

        def work() -> advisor.GuideProposal | None:
            return actions.advisor_suggestion(a.cfg, info, host, intent, base, goals_now,
                                              a.calibration, a.gateway,
                                              sent=sent, on_message=on_message)

        def done(proposal: advisor.GuideProposal | None) -> None:
            if not self.is_attached or gen != self._guide_gen:
                return
            self._guide_busy = False
            self._guide_worker = None
            self.query_one("#guide", Button).disabled = False
            self.query_one("#t_guide_busy").display = False
            self.query_one("#g_stop").display = False
            title = self.query_one("#t_guide_title", Label)
            status = self.query_one("#t_guide_status", Label)
            if proposal is None or not proposal.changes:
                title.update(f"Tuning guide ({a.cfg.guide.model}) — no changes proposed")
                status.update("")
                self.query_one("#g_apply").display = False
                self.query_one("#g_discard").display = False
                self.query_one("#g_read").display = proposal is not None
                if proposal is not None:
                    if proposal.notes:
                        self._guide_append(f"guide notes: {proposal.notes}")
                    self._guide_log.extend(f"rejected: {item}" for item in proposal.rejected)
                    self.query_one("#t_guide_log", Static).update("\n\n".join(self._guide_log))
                return
            self._guide_proposal = proposal
            for line in advisor.proposal_lines(proposal, base, goals_now):
                self._guide_append(line)
            title.update(f"Tuning guide ({a.cfg.guide.model}) — proposal ready")
            status.update("review the proposal below")
            self.query_one("#g_apply").display = True
            self.query_one("#g_discard").display = True
            self.query_one("#g_read").display = True

        self._guide_worker = a.run_bg(
            work, label=f"Asking {a.cfg.guide.model}", group="tune-guide",
            exclusive=True, done=done, failed=lambda e: self._guide_failed(e, gen))

    def _guide_append(self, line: str) -> None:
        """Append one transcript line to the guide panel and keep the end visible.

        Args:
            line: Already-formatted line (``guide: ...`` / ``llamactl: ...`` or a
                proposal line); runs on the UI thread.

        Returns:
            None.
        """
        self._guide_log.append(line)
        self.query_one("#t_guide_log", Static).update("\n\n".join(self._guide_log))
        self.query_one("#t_guide_scroll", VerticalScroll).scroll_end(animate=False)

    def _guide_failed(self, error: Exception, gen: int) -> None:
        """Report a dead gateway/guide inside the panel and re-arm the button.

        Args:
            error: The worker's exception (usually `ActionError`).
            gen: The ask generation that failed; stale workers are ignored.

        Returns:
            None.
        """
        if not self.is_attached or gen != self._guide_gen:
            return
        self._guide_busy = False
        self._guide_worker = None
        self.query_one("#guide", Button).disabled = False
        self.query_one("#t_guide_busy").display = False
        self.query_one("#g_stop").display = False
        self.query_one("#t_guide_title").update("Tuning guide — unavailable")
        self.query_one("#t_guide_status").update(str(error))

    @on(Button.Pressed, "#g_stop")
    def _guide_stop(self) -> None:
        """Cancel the in-flight guide call; the transcript stays for diagnosis.

        Returns:
            None.
        """
        if not self._guide_busy:
            return
        self._guide_gen += 1                      # stale callbacks check this
        worker, self._guide_worker = self._guide_worker, None
        if worker is not None:
            worker.cancel()
        self._guide_busy = False
        self.query_one("#guide", Button).disabled = False
        self.query_one("#t_guide_busy").display = False
        self.query_one("#g_stop").display = False
        self.query_one("#t_guide_status").update(
            f"stopped after {time.monotonic() - self._guide_t0:.0f} s")

    @on(Button.Pressed, "#g_apply")
    def _guide_apply(self) -> None:
        """Apply the shown proposal to the draft and any approved config keys.

        Returns:
            None.
        """
        a = self.app
        proposal = self._guide_proposal
        if self.state != SETUP or proposal is None:
            return
        try:
            if proposal.profile:
                self.base = self.base.merged(**proposal.profile)
            if proposal.goals:
                self.goals = replace(self.goals, **proposal.goals)
        except ValueError as e:
            return self._guide_append(f"guide changes dropped ({e}); the draft stands.")
        for key, field in (("context", "max_context"), ("effective", "min_effective_tps"),
                           ("generation", "min_gen_tps"), ("prompt", "min_prompt_tps"),
                           ("latency", "max_latency_ms")):
            if field in proposal.goals:
                self.query_one(f"#t_{key}", Input).value = str(proposal.goals[field])
        if "benchmark" in proposal.goals:
            self.query_one("#t_benchmark", Select).value = proposal.goals["benchmark"]
        if proposal.config:
            try:
                cfgedit.apply(a.cfg, sorted(proposal.config.items()))
                a.cfg.save()
                a.config_changed()
            except cfgedit.ConfigError as e:
                self._guide_append(f"applied to the draft; config changes rejected ({e}).")
                return
        self._guide_proposal = None
        self.query_one("#t_guide_buttons").display = False
        self.query_one("#t_guide_title").update(
            "Tuning guide — proposal applied" + (" (config saved)" if proposal.config else ""))
        self._show_setup()

    @on(Button.Pressed, "#g_discard")
    def _guide_discard(self) -> None:
        """Discard the shown proposal; the reviewed draft is untouched.

        Returns:
            None.
        """
        if self._guide_proposal is None:
            return
        self._guide_proposal = None
        self.query_one("#t_guide_buttons").display = False
        self.query_one("#t_guide_title").update("Tuning guide — proposal discarded")

    @on(Button.Pressed, "#setup")
    def _back_to_setup(self) -> None:
        """Return from a refusal so settings can be corrected and confirmed again.

        Returns:
            None.
        """
        self._show_setup()

    # -- state -------------------------------------------------------------------------

    def _buttons(self) -> None:
        """Show only the buttons that make sense in the current state."""
        self.set_class(self.state == SETUP, "-setup")
        self.query_one("#t_results").display = self.state == DONE
        self.query_one("#t_setup").display = self.state == SETUP
        self.query_one("#t_trials").display = self.state not in (SETUP, CHECKING, REFUSED)
        show = {
            "start": self.state == SETUP,
            "edit": self.state == SETUP,
            "guide": self.state == SETUP and bool(self.app.cfg.guide.model.strip()),
            "setup": self.state == REFUSED,
            "cancel": self.state == RUNNING and not self._cancel.is_set(),
            "unload": self.state == REFUSED and bool(self.loaded),
            "anyway": self.state == REFUSED and not self._hard_refusal,
            "use": self.state == DONE and self._can_use(),
            "closest": self.state == DONE and self._can_use_closest(),
            "read": self.state == DONE and self.outcome is not None,
            "keep": self.state == DONE and self.outcome is not None and self.outcome.result.ok,
            "close": self.state != RUNNING or self._cancel.is_set(),
        }
        for bid, visible in show.items():
            self.query_one(f"#{bid}", Button).display = visible
        self.query_one("#t_buttons", ButtonBar).reflow()
        focus = next((b for b in ("keep", "start", "setup", "unload", "close") if show[b]), None)
        if focus:
            self.query_one(f"#{focus}", Button).focus()

    def _result_blocks(self) -> list[RenderableType]:
        """The finished tune as reader blocks: the summary, then the tables as text grids.

        Returns:
            Renderables in reading order; empty before a tune has finished.
        """
        if self.outcome is None or self.plan is None:
            return []
        ent = self.app.cfg.models.get(self.model)
        text = summary_text(self.plan, self.outcome, bool(ent and ent.active == self.intent.key))
        if self.error:
            text.append(f"\n{self.error}. Candidate cannot be saved.", style="bold red")
        if self.outcome.result.cancelled:
            text.append("\nTuning cancelled; saved configuration unchanged.", style="yellow")
        blocks: list[RenderableType] = [text]
        for title, table in (("What would change", "#t_comparison"),
                             ("Measured workloads", "#t_workloads")):
            source = self.query_one(table, DataTable)
            if not source.display or not source.row_count:
                continue
            grid = Table(title=title, title_justify="left", expand=True)
            for col in source.columns.values():
                grid.add_column(str(col.label), overflow="fold")
            for row in range(source.row_count):
                grid.add_row(*(str(c) for c in source.get_row_at(row)))
            blocks.append(grid)
        return blocks

    @on(Button.Pressed, "#read")
    def action_read(self) -> None:
        """Open what is on this screen in full: the tune result, else the guide transcript."""
        if self.state == DONE and self.outcome is not None:
            self.app.push_screen(ReaderScreen(
                f"Tune result: {self.app.alias_of(self.model)} for {self.intent.label}",
                self._result_blocks()))
        elif self._guide_log:
            self._read_guide()

    @on(Button.Pressed, "#g_read")
    def _read_guide(self) -> None:
        """Open the tuning guide's transcript and proposal in the reader."""
        self.app.push_screen(ReaderScreen(
            "Tuning guide", [Text(line) for line in self._guide_log] or [Text("Nothing yet.")]))

    def _can_use(self) -> bool:
        """Whether a successful candidate is available for explicit acceptance.

        Returns:
            True when tuning produced a candidate that met its goals.
        """
        return bool(self.outcome and not self.error and self.outcome.result.ok
                    and not self.outcome.result.cancelled and self.outcome.result.best
                    and self.outcome.result.measurement is not None)

    def _can_use_closest(self) -> bool:
        """Whether a failed tune left a closest trial the user may save with relaxed goals.

        Returns:
            True when the tune finished without a winner but with a closest trial.
        """
        r = self.outcome.result if self.outcome else None
        return bool(r and not self.error and not r.ok and not r.cancelled
                    and r.closest is not None and r.relaxed is not None)

    def _say_pre(self, text: Text | str) -> None:
        """Set the pre-flight text."""
        self.query_one("#t_pre", Static).update(text)

    # -- preflight ---------------------------------------------------------------------

    def preflight(self) -> None:
        """Read free memory and check it against the plan (worker), then start or refuse."""
        a = self.app
        self.state = CHECKING
        self._buttons()
        self._say_pre("Checking free memory...")
        if refusal := actions.tune_refusal(a.cfg, self.model, self.intent.key,
                                            base=self.base, policy=self.policy):
            self.state, self._hard_refusal = REFUSED, refusal
            self._say_pre(Text(f"Pre-flight refused: {refusal}", style="red"))
            return self._buttons()

        def work() -> tuple[Host, Host, Plan, str | None, list[str]]:
            raw = (hardware.refresh(a.host, a.cfg.bin_dir) if a.host.ram_total
                   else hardware.detect(a.cfg.bin_dir))
            host = (stack.reserved_host(raw, self.partner, a.cfg.headroom_pct)
                    if self.partner is not None else raw)
            assert self.base is not None
            plan = tuner.profile_plan(self.intent, self.info, host, self.base, a.calibration)
            refusal = tuner.preflight(plan, host)
            loaded: list[str] = []
            if refusal and a.gateway.running:
                try:
                    loaded = [m.name for m in a.gateway.models()
                              if m.state in (LOADED, LOADING, SLEEPING)]
                except GatewayError:
                    loaded = []
            return raw, host, plan, refusal, loaded

        a.run_bg(work, label="Checking free memory", group="tune-pre", done=self._preflight_done)

    def _preflight_done(self, result: tuple[Host, Host, Plan, str | None, list[str]]) -> None:
        """Pre-flight finished: start the tune, or show the refusal and the options."""
        if not self.is_attached or self.state != CHECKING:
            return
        self.app.host, self.host, self.plan, refusal, self.loaded = result
        h, plan = self.host, self.plan
        held = " (the partner's share already reserved)" if self.partner is not None else ""
        facts = (f"free VRAM {h.vram_free / GB:.1f} GB, free RAM {h.ram_free / GB:.1f} GB{held}; "
                 f"the reviewed baseline ({plan.verdict}, {plan.ctx_per_slot} ctx) needs "
                 f"{plan.budget.total() / GB:.1f} GB")
        if refusal is None:
            t = Text(f"Pre-flight ok: {facts}.", style="green")
            if note := tuner.oversize_note(plan, h):
                t.append(f"\nNote: {note}.", style="yellow")
            if warning := tuner.attention_buffer_warning(self.info, plan.profile, h,
                                                         self.app.cfg.headroom_pct):
                t.append(f"\nWarning: {warning}.", style="bold yellow")
                self.app.notify("The reviewed context and ubatch are unstable on this GPU "
                                "(see the pre-flight text).", severity="warning", timeout=12)
            self._say_pre(t)
            return self.start()
        self.state = REFUSED
        t = Text(f"Pre-flight refused: {refusal}\n", style="red")
        t.append(facts + ".\n", style="dim")
        if self.loaded:
            t.append(f"The gateway has loaded: {', '.join(self.loaded)}. Unloading them frees "
                     "memory.", style="yellow")
        self._say_pre(t)
        self._buttons()

    def unload_and_retry(self) -> None:
        """Unload every loaded gateway model (worker), then check again."""
        a = self.app
        names = list(self.loaded)
        self.state = CHECKING
        self._buttons()
        self._say_pre(f"Unloading {', '.join(names)}...")

        def work() -> None:
            for n in names:
                a.gateway.unload(n)
                actions.wait_unloaded(a.gateway, n, 30.0)

        a.run_bg(work, label="Unloading gateway models", group="tune-pre",
                 done=lambda _: self.preflight(), always=a.refresh_serving)

    # -- the tune ----------------------------------------------------------------------

    def start(self, force: bool = False) -> None:
        """Run the search in a worker; trial events flow back into the table.

        Args:
            force: Skip the free-memory check ("Tune anyway").
        """
        a = self.app
        assert self.host is not None
        host, cancel, path = self.host, self._cancel, self.model
        self.state = RUNNING
        self._t0 = time.monotonic()
        a.cancel_flags.add(cancel)
        self._buttons()

        def work() -> tuple[TuneOutcome | None, str]:
            try:
                runner = (a.runner_factory() if self.engine == "llamacpp"
                          else a.engine_runner(self.engine))
                outcome = actions.run_tune(
                    a.cfg, self.info, host, self.intent, runner, a.calibration,
                    a.gateway, trials=self.trials, force=force,
                    progress=lambda e: a.ui(self._event, e), cancel=cancel.is_set, save=False, goals=self.goals,
                    base=self.base, policy=self.policy)
            except ERRORS as e:
                return None, str(e)
            if not a.alive():          # quitting: nobody is editing the config any more, so keep
                try:                   # the finished trials now; `done` will not run
                    actions.record_tune(outcome.result, a.calibration)
                except OSError:
                    pass
            return outcome, ""

        def done(result: tuple[TuneOutcome | None, str]) -> None:
            self._searched(*result)

        def always() -> None:
            a.cancel_flags.discard(cancel)
            if self.is_attached and self.state == RUNNING:       # the worker died unexpectedly
                self._finished(None, "the tune did not finish; see the message in the status bar")

        a.run_bg(work, label=f"Tuning {a.alias_of(path)}", group="tune", done=done, always=always)

    def _searched(self, outcome: TuneOutcome | None, error: str) -> None:
        """Record measurements while leaving the saved configuration untouched.

        Args:
            outcome: Completed candidate search, or None on error.
            error: Failure description.

        Returns:
            None.
        """
        if outcome is not None:
            try:
                actions.record_tune(outcome.result, self.app.calibration)
            except OSError as exc:
                error = f"cannot save measurements: {exc}"
        if error:
            self.app.fail(f"Tune {self.app.alias_of(self.model)}: {error}")
        if self.is_attached:
            self._finished(outcome, error)

    def _event(self, e: tuner.TrialEvent) -> None:
        """A trial started or finished: update its row and the progress line."""
        t = self.query_one("#t_trials", DataTable)
        cells = trial_cells(e.index, e.summary, e.measurement, e.note, e.n_cpu_moe,
                            cpu_only=bool(self.base and self.base.cpu_only))
        key = str(e.index)
        if key in t.rows:
            for col, v in zip([c for _, c in COLUMNS], cells):
                t.update_cell(key, col, v, update_width=True)
        else:
            t.add_row(*cells, key=key)
            t.move_cursor(row=t.row_count - 1)
        self._trials[e.index] = (e.summary, e.measurement, e.n_cpu_moe)
        eta = f"; at most ~{duration_str(e.eta_s)} left" if e.phase == "start" and e.eta_s else ""
        self._last = f"trial {e.index} of up to {e.total}: {e.summary}{eta}"
        self._tick()

    def _tick(self) -> None:
        """Refresh the progress line (elapsed time, cancelling note)."""
        if self._guide_busy:
            self.query_one("#t_guide_status", Label).update(
                f"{self._guide_phase}  ({time.monotonic() - self._guide_t0:.0f} s)")
        if self.state != RUNNING:
            return
        what = "cancelling, stopping the server; " if self._cancel.is_set() else ""
        self.query_one("#t_progress", Label).update(
            f"{what}{self._last or 'starting'}  ({time.monotonic() - self._t0:.0f} s)")

    def _finished(self, outcome: TuneOutcome | None, error: str) -> None:
        """The tune ended: show the summary and the buttons for this state."""
        self.state = DONE
        self.outcome = outcome
        self.error = error
        self.query_one("#t_progress", Label).update("")
        summary = self.query_one("#t_summary", Static)
        if outcome is None:
            summary.update(Text(error or "the tune failed", style="red"))
        else:
            self._final_notes(outcome)
            ent = self.app.cfg.models.get(self.model)
            active = bool(ent and ent.active == self.intent.key)
            assert self.plan is not None
            text = summary_text(self.plan, outcome, active)
            if error:
                text.append(f"\n{error}. Candidate cannot be saved.", style="bold red")
            if outcome.result.cancelled:
                text.append("\nTuning cancelled; saved configuration unchanged.", style="yellow")
            summary.update(text)
            result = outcome.result
            if result.ok and result.best is not None and result.measurement is not None:
                comparison = self.query_one("#t_comparison", DataTable)
                comparison.clear()
                for row in profile_changes(self._saved.profile if self._saved else None,
                                           result.best.profile):
                    comparison.add_row(*row)
                if self.goals is not None:
                    for row in goal_changes(self._saved.goals if self._saved else None, self.goals):
                        comparison.add_row(*row)
                old_measurement = result.baseline
                comparison.add_row("Latency ms: reviewed baseline → candidate" if self.info.is_decision else
                                   "Effective TPS: reviewed baseline → candidate",
                                   f"{old_measurement.latency_ms:.1f}" if self.info.is_decision and old_measurement else
                                   f"{old_measurement.effective_tps:.1f}" if old_measurement and old_measurement.effective_tps else "Not measured",
                                   f"{result.measurement.latency_ms:.1f}" if self.info.is_decision else
                                   f"{result.measurement.effective_tps:.1f}")
                if result.stretch is not None:
                    fallback = result.fallback_measurement
                    comparison.add_row(
                        f"Stretch tier {result.stretch.text()}: normal floors → stretch",
                        f"{result.fallback.ctx_per_slot} ctx, {fallback.gen_tps:.1f} gen TPS"
                        if result.fallback is not None and fallback is not None else "Not met",
                        f"{result.best.ctx_per_slot} ctx, {result.measurement.gen_tps:.1f} gen TPS")
                if comparison.row_count == 0:
                    comparison.add_row("Launch settings", "Current", "Unchanged")
                comparison.display = True
                workloads = self.query_one("#t_workloads", DataTable)
                workloads.clear()
                for item in result.measurement.workloads:
                    workloads.add_row(item.label, str(item.prompt_tokens),
                                      str(item.cached_tokens), str(item.generated_tokens),
                                      f"{item.request_s:.2f}",
                                      f"{item.request_s * 1000:.1f}" if self.info.is_decision else f"{item.effective_tps:.1f}",
                                      f"{item.prompt_tps:.1f}", f"{item.gen_tps:.1f}",
                                      str(item.samples))
                workloads.display = bool(workloads.row_count)
        self._buttons()

    def _final_notes(self, outcome: TuneOutcome) -> None:
        """Re-apply the tune's final trial notes to the outcome column.

        The note a done event carried was computed against the history so far; the result's
        `notes` are computed against the full history, so a later faster trial can mark an
        earlier "ok" as a spill.
        """
        t = self.query_one("#t_trials", DataTable)
        for i, note in enumerate(outcome.result.notes):
            key = str(i + 1)
            if key in t.rows and i + 1 in self._trials:
                summary, m, n_moe = self._trials[i + 1]
                t.update_cell(key, "out", trial_cells(i + 1, summary, m, note, n_moe)[-1],
                              update_width=True)

    # -- actions -----------------------------------------------------------------------

    def action_close(self) -> None:
        """Close; a running tune is cancelled first (its trials are still recorded)."""
        self._cancel.set()
        self.dismiss(None)

    @on(Button.Pressed, "#cancel")
    def _cancel_pressed(self) -> None:
        """Cancel tune: stop the trial in flight and the search."""
        self._cancel.set()
        self._tick()
        self._buttons()

    @on(Button.Pressed, "#unload")
    def _unload_pressed(self) -> None:
        """Unload gateway models and retry."""
        self.unload_and_retry()

    @on(Button.Pressed, "#anyway")
    def _anyway_pressed(self) -> None:
        """Tune anyway: skip the free-memory check."""
        self._say_pre(Text("Tuning without the free-memory check.", style="yellow"))
        self.start(force=True)

    @on(Button.Pressed, "#use")
    def _use_pressed(self) -> None:
        """Save the reviewed candidate for its next load without selecting a client default.

        Returns:
            None.
        """
        if not self._can_use() or self.outcome is None:
            return
        try:
            actions.apply_tune(self.app.cfg, self.info, self.outcome.result,
                               self.app.calibration, goals=self.goals, record=False)
        except OSError as exc:
            self.app.fail(f"Cannot save candidate: {exc}")
            return
        self.app.presets_changed(self.model, save=False)
        self.app.say(f"Saved {self.app.alias_of(self.model)} / {self.intent.key}; "
                     "applies on next load. Running settings unchanged.")
        self.dismiss("saved")

    @on(Button.Pressed, "#closest")
    def _closest_pressed(self) -> None:
        """Save the closest trial together with the relaxed goals it meets.

        Returns:
            None.
        """
        if not self._can_use_closest() or self.outcome is None:
            return
        result = self.outcome.result
        try:
            actions.apply_tune(self.app.cfg, self.info, result.accept_closest(),
                               self.app.calibration, goals=result.relaxed, record=False)
        except OSError as exc:
            self.app.fail(f"Cannot save candidate: {exc}")
            return
        self.app.presets_changed(self.model, save=False)
        self.app.say(f"Saved the closest {self.app.alias_of(self.model)} / {self.intent.key} "
                     "candidate with relaxed goals; applies on next load.")
        self.dismiss("saved")

    @on(Button.Pressed, "#keep")
    def _keep_pressed(self) -> None:
        """Keep the saved configuration unchanged and close."""
        self.dismiss("kept")

    @on(Button.Pressed, "#close")
    def _close_pressed(self) -> None:
        """Close (cancels a running tune first)."""
        self.action_close()
