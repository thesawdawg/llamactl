"""HomeView: hardware, the gateway, what is loaded now, and the next steps."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, DataTable, OptionList, Static
from textual.widgets.option_list import Option

from .. import actions, hardware, network
from ..calibration import Calibration
from ..config import Config
from ..fmt import tokens_str
from ..hardware import Host
from ..guidance import context_guidance, measurement_guidance, named_preset
from ..intents import by_key
from ..screens.confirm import ConfirmScreen
from ..screens.hardware import HardwareDetails
from ..serving import (GW_RUNNING, GW_STARTING, GW_STOPPED, GW_STOPPING, GW_UNHEALTHY,
                       ServingSnapshot, gateway_state)
from ..suggest import Suggestion, binary_found, next_steps
import time

from .. import metrics
from ..stack import DECISION_INTENTS
from ..theme import DATA, FAINT, LIVE, MUTED

from .base import BaseView

BAR_WIDTH = 20
STATE_STYLE = {GW_RUNNING: "green", GW_STARTING: "yellow", GW_STOPPING: "yellow",
               GW_UNHEALTHY: "red", GW_STOPPED: "dim"}
MODEL_STYLE = {"loaded": "green", "loading": "yellow", "sleeping": "cyan", "failed": "red",
               "unloaded": "dim", "ready": "green", "down": "red", "crashed": "red",
               "blocked": "dim"}


def usage_bar(used: float, total: float, width: int = BAR_WIDTH) -> Text:
    """A text bar for `used` of `total`: green, yellow over 80 %, red over 95 %.

    Args:
        used: Amount in use.
        total: Capacity (0 gives an empty bar).
        width: Bar width in cells.

    Returns:
        The bar as styled text.
    """
    frac = min(1.0, used / total) if total else 0.0
    full = round(frac * width)
    style = "red" if frac > 0.95 else "yellow" if frac > 0.8 else "green"
    return Text.assemble(("█" * full, style), ("░" * (width - full), "dim"))


def _gb(n: float) -> str:
    return f"{n / 1e9:.1f}"




def _usage_line(label: str, used: float, total: float, note: str = "") -> Text:
    """``CUDA0   ████░░░░░░░░ 5.2 / 16.0 GB`` plus an optional dim note."""
    t = Text(f"{label:<8}")
    t.append_text(usage_bar(used, total))
    t.append(f"  {_gb(used)} / {_gb(total)} GB")
    if note:
        t.append(f"  {note}", style="dim")
    return t


def hardware_text(host: Host, calibration: Calibration, bin_dir: str, found: bool,
                  build: str, windows_ram: int | None = None) -> Text:
    """Summarize resources and calibration without the advanced explanation.

    Args:
        host: Host snapshot.
        calibration: Measured trials (the estimate factor per backend).
        bin_dir: Configured llama.cpp folder.
        found: ``llama-server`` exists there.
        build: llama-server version string, "" when unknown.
        windows_ram: The Windows machine's RAM in bytes (0/None = unknown); only used under WSL.

    Returns:
        The card body.
    """
    if not host.ram_total and not host.gpus:
        return Text("detecting hardware...", style="dim")
    lines: list[Text] = []
    for d in host.gpus:
        lines.append(_usage_line(d.id, d.total - d.free, d.total))
        lines.append(Text(f"{'':<8}{d.name}", style="dim"))
    if not host.gpus:
        lines.append(Text("no GPU found: models run on the CPU", style="yellow"))
    lines.append(_usage_line("RAM", host.ram_total - host.ram_free, host.ram_total,
                             "shared with the GPU" if host.unified else ""))
    lines.append(Text(f"{'CPU':<8}{host.cpu_threads} threads, {host.cpu_cores} cores"))
    count = sum(e.samples for e in calibration.summaries(host, build).values())
    status = (f"{count} usable candidate measurement{'s' if count != 1 else ''}"
              if count else "No comparable measurements yet; using model estimates")
    lines.append(Text(f"Memory calibration: {status}", style="dim"))
    lines.append(Text("llama.cpp: " + ("installed" if found else "llama-server not found"),
                      style="dim" if found else "red"))
    if network.wsl_mode() is not None:
        advice = hardware.wsl_advice(host, windows_ram)
        if advice:
            lines.append(Text("WSL: more RAM may be available; see details" if advice.worth
                              else "WSL: memory allowance checked; see details",
                              style="yellow" if advice.worth else "dim"))
        else:
            lines.append(Text("WSL: set Windows RAM in Settings for advice", style="dim"))
    return Text("\n").join(lines)


def gateway_lines(cfg: Config, state: str, urls: list[str], problems: list[str],
                  host: str = "", today: dict | None = None,
                  running: Iterable[str] = ()) -> Text:
    """The gateway card body (without the curl snippet).

    Args:
        cfg: Config holding the gateway settings.
        state: "stopped", "starting", "running", "unhealthy" or "stopping".
        urls: Base URLs clients use (``network.client_urls``): loopback first.
        problems: `Gateway.problems`: presets that could not be written.
        host: The listen address (running, else configured); "" uses the configured one.
        today: Request metrics since midnight (``requests``, ``total_tokens``, ``users``),
            or None.
        running: Router model ids currently loaded/loading (stack members show green).

    Returns:
        The card body.
    """
    g = cfg.gateway
    idle = f"unload a model after {g.sleep_idle} s unused" if g.sleep_idle > 0 else "models stay loaded"
    t = Text()
    t.append(f"{'State':<10}")
    t.append(state, style=STATE_STYLE.get(state, ""))
    t.append(f"\n{'URL':<10}{urls[0]}/v1")
    for extra in urls[1:]:
        t.append(f"\n{'':<10}{extra}/v1")
    t.append(f"\n{'Models':<10}{g.models_max} loaded at a time")
    t.append(f"\n{'Idle':<10}{idle}")
    t.append(f"\n{'API key':<10}{'required' if g.api_key else 'none'}")
    if today:
        t.append(f"\n{'Requests':<10}{today['requests']} today, "
                 f"{tokens_str(today['total_tokens'])} tokens "
                 f"({today['users']} user{'s' if today['users'] != 1 else ''})")
    t.append(f"\n{'Stack':<10}")
    if cfg.stack is None:
        t.append("not set up — press a to pick an LLM + System One pair", style="dim")
    else:
        live = set(running)
        parts: list[Text] = []
        for i, name in enumerate(cfg.stack.served_names(cfg)):
            if i:
                parts.append(Text(" + ", style="dim"))
            parts.append(Text(name, style="green" if name in live else ""))
        t.append_text(Text.assemble(*parts))
        if cfg.active_stack:
            t.append(f"   '{cfg.active_stack}' — only these are served", style="dim")
    host = host or g.host
    if warning := network.key_warning(host, g.api_key):
        t.append(f"\n! {warning}", style="yellow")
    for note in network.exposure_notes(host):
        t.append(f"\n{note}", style="dim")
    if state == GW_STOPPED:
        t.append("\n\nStopped. Press u to start it; models then load on first use.", style="dim")
    elif state == GW_UNHEALTHY:
        t.append("\n\nThe process runs but does not answer /health; see its log in Serving (3).",
                 style="red")
    for p in problems:
        t.append(f"\n! {p}", style="yellow")
    return t



def stack_lines(cfg: Config, running: Iterable[str]) -> Text:
    """The stack-preset card body.

    Args:
        cfg: Config with ``stacks`` / ``stack`` / ``active_stack``.
        running: Router model ids currently loaded/loading.

    Returns:
        The card body: preset name, member dots and roles, or how to set one up.
    """
    sel = cfg.stacks.get(cfg.active_stack) if cfg.active_stack else cfg.stack
    if sel is None:
        return Text("Not set up - press a to pick an LLM + decision model "
                    "and check they fit together.", style=MUTED)
    live = set(running)
    t = Text()
    if cfg.active_stack:
        t.append(cfg.active_stack, style=f"bold {LIVE}")
        t.append("  active - only these are served", style=MUTED)
    else:
        t.append("configured, not active", style=MUTED)
    for i, name in enumerate(sel.served_names(cfg)):
        path, preset = sel.members(cfg)[i]
        role = "decision" if preset in DECISION_INTENTS else "llm"
        on = name in live
        t.append(f"\n{'●' if on else '○'} ", style=LIVE if on else FAINT)
        t.append(name, style=LIVE if on else MUTED)
        t.append(f"  {role}", style=MUTED)
    return t


def activity_lines(limit: int = 5) -> Text:
    """The activity card body: the most recent gateway requests.

    Args:
        limit: Most lines to show.

    Returns:
        ``hh:mm endpoint model tokens`` lines, or a dim "no requests yet".
    """
    try:
        records = list(metrics.read_recent(
            metrics.REQUESTS_FILE, time.time() - 7 * 86400))
    except OSError:
        records = []
    if not records:
        return Text("No requests yet - they appear here as the gateway answers them.",
                    style=MUTED)
    t = Text()
    for rec in records[-limit:][::-1]:
        tm = time.strftime("%H:%M", time.localtime(rec.ts))
        err = rec.status >= 400
        t.append(tm, style=FAINT)
        t.append(f"  {rec.endpoint or 'request':<11} ", style=ERROR_STYLE if err else "")
        t.append(rec.model or "-", style="" if not err else ERROR_STYLE)
        if rec.total_tokens:
            t.append(f"  {tokens_str(rec.total_tokens)}", style=MUTED)
        t.append("\n")
    return t


ERROR_STYLE = "red"


class HomeView(BaseView):
    """Status at a glance, and what to do next.

    The A4 home: a hero line with gateway state and URL, four KPI tiles, then two
    columns - the left holds Now serving, Next steps and the try-it snippet; the
    right stacks Hardware, the stack preset and recent Activity. On narrow
    terminals the right column stacks under the left and the page scrolls.
    """

    BINDINGS = [
        Binding("u", "start_gateway", "Start gateway"),
        Binding("d", "stop_gateway", "Stop gateway"),
        Binding("y", "copy_url", "Copy URL"),
        Binding("c", "copy_snippet", "Copy curl"),
        Binding("h", "hardware_details", "Hardware details"),
        Binding("a", "agent_stack", "Agent stack"),
        Binding("e", "engines", "Engines"),
        Binding("w", "copy_wslconfig", "Copy .wslconfig", show=False),
    ]
    # The -narrow / -wide.-short rules key off classes of the screen (an ancestor), so this
    # CSS has to stay unscoped.
    SCOPED_CSS = False
    DEFAULT_CSS = """
    HomeView { height: 1fr; }
    #home { padding: 0 1; }
    #hero { height: auto; padding: 0 1 1 1; }
    #gw_info { width: 100%; }
    #tiles { height: 4; margin-bottom: 1; }
    .tile { border: round $line; width: 1fr; height: 4; padding: 0 1;
        margin-right: 1; }
    #tile_users { margin-right: 0; }
    #home_row { height: auto; }
    #home_left { width: 2fr; height: auto; }
    #home_right { width: 1fr; height: auto; padding-left: 1; }
    #loaded_box, #steps_box, #tryit_box, #hw_box, #stack_box, #act_box {
        border: round $line; border-title-color: $muted; border-title-style: bold;
        border-subtitle-color: $faint; padding: 0 1; margin-bottom: 1; height: auto; }
    #loaded_box:focus-within, #steps_box:focus-within, #tryit_box:focus-within,
        #hw_box:focus-within, #stack_box:focus-within, #act_box:focus-within {
        border: round $primary; }
    #hw_box { padding-bottom: 0; }
    #hardware_details { height: 1; min-width: 0; }
    #loaded { height: auto; max-height: 9; border: none; }
    #loaded_empty, #steps_empty { color: $text-muted; padding: 0 1; }
    #steps { height: auto; max-height: 8; border: none; padding: 0; }
    #gw_snippet { color: $accent; }
    #home_goal { color: $text-muted; margin-top: 1; }
    #stack_card, #activity { width: 100%; }
    .-narrow #home_row { layout: vertical; }
    .-narrow #home_left, .-narrow #home_right { width: 1fr; padding-left: 0; }
    .-narrow #loaded { max-height: 6; }
    .-narrow #steps { max-height: 6; }
    """

    def __init__(self) -> None:
        super().__init__()
        self._steps: list[Suggestion] = []

    def compose(self) -> ComposeResult:
        """Hero, tiles, serving/steps/try-it left; hardware/stack/activity right."""
        with VerticalScroll(id="home"):
            with Vertical(id="hero"):
                yield Static("", id="gw_info")
            with Horizontal(id="tiles"):
                yield Static("", id="tile_models", classes="tile")
                yield Static("", id="tile_requests", classes="tile")
                yield Static("", id="tile_tokens", classes="tile")
                yield Static("", id="tile_users", classes="tile")
            with Horizontal(id="home_row"):
                with Vertical(id="home_left"):
                    with Vertical(id="loaded_box"):
                        yield DataTable(id="loaded", cursor_type="row")
                        yield Static("Nothing is loaded. Open a model in Models (2), "
                                     "then choose Serve saved preset.",
                                     id="loaded_empty")
                    with Vertical(id="steps_box"):
                        yield OptionList(id="steps")
                        yield Static("Nothing to do: everything is set up.",
                                     id="steps_empty")
                    with Vertical(id="tryit_box"):
                        yield Static("", id="gw_snippet")
                        yield Static("", id="home_goal", markup=False)
                with Vertical(id="home_right"):
                    with Vertical(id="hw_box"):
                        yield Static("", id="hw_card")
                        yield Button("details (h)", id="hardware_details")
                    with Vertical(id="stack_box"):
                        yield Static("", id="stack_card")
                    with Vertical(id="act_box"):
                        yield Static("", id="activity")

    def on_mount(self) -> None:
        """Set the card titles, build the serving table and draw everything."""
        self.query_one("#loaded_box").border_title = "NOW SERVING"
        self.query_one("#loaded_box").border_subtitle = "↑↓ picks the try-it model"
        self.query_one("#steps_box").border_title = "NEXT STEPS"
        self.query_one("#steps_box").border_subtitle = "⏎ do it"
        self.query_one("#hw_box").border_title = "HARDWARE"
        self.query_one("#hw_box").border_subtitle = "h details"
        self.query_one("#stack_box").border_title = "STACK PRESET"
        self.query_one("#stack_box").border_subtitle = "a open"
        self.query_one("#act_box").border_title = "ACTIVITY"
        t = self.query_one("#loaded", DataTable)
        t.add_column("Model", key="name")
        t.add_column("State", key="state")
        t.add_column("Kind", key="kind")
        t.add_column("", key="note")
        self.render_all()

    # -- hooks ------------------------------------------------------------------------

    def focus_primary(self) -> None:
        """Focus the next steps when there are any, else the loaded list."""
        steps = self.query_one("#steps", OptionList)
        # scroll_visible=False: on `-narrow` the row scrolls, and auto-focus must not
        # yank it to the bottom every time the view is shown.
        (steps if self._steps else self.query_one("#loaded", DataTable)).focus(
            scroll_visible=False)

    def on_host(self, host: Host) -> None:
        """Redraw the hardware card."""
        self.render_hardware()

    def on_scan_done(self) -> None:
        """Models are known: recompute the next steps."""
        self.render_steps()
        self.render_gateway()

    def on_models(self, models: list[Path]) -> None:
        """The model list changed: recompute the next steps."""
        self.render_steps()

    def on_serving(self, snapshot: ServingSnapshot) -> None:
        """Redraw the gateway card, the loaded list and the next steps."""
        self.render_gateway()
        self.render_loaded()
        self.render_steps()

    def on_presets_changed(self, paths: Iterable[str]) -> None:
        """Presets or the build changed: redraw cards and next steps."""
        self.render_hardware()
        self.render_steps()
        self.render_gateway()

    def on_config_changed(self) -> None:
        """Settings changed: redraw everything."""
        self.render_all()

    def render_all(self) -> None:
        """Redraw every card."""
        self.render_hardware()
        self.render_gateway()
        self.render_loaded()
        self.render_steps()

    # -- cards ------------------------------------------------------------------------

    def render_hardware(self) -> None:
        """Hardware card."""
        a = self.app
        self.query_one("#hw_card", Static).update(
            hardware_text(a.host, a.calibration, a.cfg.bin_dir, binary_found(a.cfg), a.build,
                          a.cfg.wsl_windows_ram))

    def gateway_url(self) -> str:
        """Base URL to hand out: the first LAN URL when the gateway is exposed, else loopback."""
        return self.app.gateway_url()

    def render_gateway(self) -> None:
        """Hero, tiles, stack card, activity and the curl snippet."""
        a = self.app
        state = a.gateway_state()
        snap_models = a.snapshot.running_models if a.snapshot else []
        self.query_one("#gw_info", Static).update(
            gateway_lines(a.cfg, state, a.gateway_urls(), list(a.gateway.problems),
                          a.gateway_host(), a.snapshot.today if a.snapshot else None,
                          [m.name for m in snap_models]))
        self.render_tiles()
        self.render_stack()
        self.render_activity()
        name = self.snippet_name()
        snippet = self.snippet()
        self.query_one("#tryit_box").border_title = f"TRY IT · {name}" if name else "TRY IT"
        self.query_one("#tryit_box").border_subtitle = "c copies" if snippet else ""
        self.query_one("#gw_snippet", Static).update(
            Text(snippet, style=DATA) if snippet else
            Text("A ready-to-paste curl command appears here once a model has a preset.",
                 style=MUTED))

    def render_tiles(self) -> None:
        """The four KPI tiles: loaded models, requests, tokens, users (today)."""
        snap = self.app.snapshot
        running = len(snap.running_models) if snap else 0
        total = len(snap.models) if snap and snap.models else len(self.app.cfg.models)
        today = snap.today if snap else {}
        tiles = (
            ("#tile_models", (f"{running} / {total}", LIVE if running else ""),
             "models up"),
            ("#tile_requests", (f"{today.get('requests', 0)}", DATA), "requests today"),
            ("#tile_tokens", (tokens_str(today.get('total_tokens', 0)), DATA),
             "tokens today"),
            ("#tile_users", (f"{today.get('users', 0)}", DATA), "users today"),
        )
        for sel, (value, color), label in tiles:
            style = f"bold {color}" if color else "bold"
            self.query_one(sel, Static).update(
                Text.assemble((value, style), (f"\n{label}", MUTED)))

    def render_stack(self) -> None:
        """The stack-preset card."""
        snap = self.app.snapshot
        running = [m.name for m in snap.running_models] if snap else []
        self.query_one("#stack_card", Static).update(
            stack_lines(self.app.cfg, running))

    def render_activity(self) -> None:
        """The recent-requests card."""
        self.query_one("#activity", Static).update(activity_lines())

    def served_names(self) -> list[str]:
        """Model ids to build a snippet for: loaded ones first, then configured ones."""
        snap = self.app.snapshot
        names = [m.name for m in snap.running_models] if snap else []
        if not names:
            for ent in self.app.cfg.models.values():
                if ent.presets and ent.alias:
                    names.append(ent.alias)
        return names

    def snippet_name(self) -> str:
        """The model the snippet is for: the highlighted loaded one, else the first known."""
        t = self.query_one("#loaded", DataTable)
        if t.row_count:
            key = list(t.rows)[min(t.cursor_row, t.row_count - 1)].value
            if key and str(key).startswith("gw:"):
                return str(key)[3:]
        names = self.served_names()
        return names[0] if names else ""

    def snippet(self) -> str:
        """The curl line for `snippet_name`, "" when there is no model to talk to."""
        name = self.snippet_name()
        if not name:
            return ""
        alias = name.split("@", 1)[0]
        embedding = any(ent.alias == alias and p in self.app.infos
                        and self.app.infos[p].is_embedding
                        for p, ent in self.app.cfg.models.items())
        return actions.curl_snippet(self.gateway_url(), name, api_key=bool(self.app.cfg.gateway.api_key),
                                    embedding=embedding)

    def render_loaded(self) -> None:
        """"Now serving": gateway models, standalone servers, stack-blocked models."""
        snap = self.app.snapshot
        rows: dict[str, tuple[str, str, str, str]] = {}
        if snap is not None:
            for m in snap.running_models:
                note = f"exit {m.exit_code}" if m.exit_code is not None else ""
                rows[f"gw:{m.name}"] = (m.name, m.state, "gateway", note)
            for s in snap.sessions:
                rows[f"s:{s.id}"] = (s.name, snap.health.get(s.id, "down"),
                                     "attached" if s.external else "standalone", "")
        allowed = self.app.cfg.stack_models()
        if allowed is not None:
            note = f"not in '{self.app.cfg.active_stack}'"
            for path, ent in self.app.cfg.models.items():
                if Path(path) not in allowed and ent.presets:
                    rows[f"b:{path}"] = (ent.alias or Path(path).stem,
                                         "blocked", "stack", note)
        t = self.query_one("#loaded", DataTable)
        for key in [k for k in t.rows if k.value not in rows]:
            t.remove_row(key)
        for key, (name, state, kind, note) in rows.items():
            cells = (name, Text(state, style=MODEL_STYLE.get(state, "")), kind,
                     Text(note, style=MUTED))
            if key in t.rows:
                for col, v in zip(("name", "state", "kind", "note"), cells):
                    t.update_cell(key, col, v)
            else:
                t.add_row(*cells, key=key)
        t.display = bool(rows)
        self.query_one("#loaded_empty").display = not rows
        self.render_goal()

    def render_goal(self) -> None:
        """Show goals and measured coverage for the selected client name.

        Returns:
            None.
        """
        name = self.snippet_name()
        selected = named_preset(self.app.cfg, name)
        text = "Open a model to set its speed floor and maximize tested context."
        if selected:
            path, preset = selected
            info = self.app.infos.get(path)
            metric = "input" if preset.profile.embedding else "effective output"
            floor = preset.goals.min_prompt_tps if preset.profile.embedding else preset.goals.min_effective_tps
            text = f"{name}: goal ≥{floor:g} {metric} TPS (0 = no floor)."
            if info and preset.intent in by_key:
                text += "\n" + context_guidance(info, by_key[preset.intent], preset.goals)
            text += "\n" + measurement_guidance(preset.measured, detailed=False)
        self.query_one("#home_goal", Static).update(text)

    def render_steps(self) -> None:
        """"Next steps", recomputed from the current state (kept as is when unchanged)."""
        a = self.app
        lst = self.query_one("#steps", OptionList)
        if a.scanning and not a.models:
            steps: list[Suggestion] = []
            self.query_one("#steps_empty", Static).update("Scanning models...")
        else:
            steps = next_steps(
                a.cfg, a.models, a.infos, a.calibration,
                a.snapshot.status if a.snapshot else None, a.build,
                support={p: a.support.check(i.architecture, a.build)
                         for p, i in a.infos.items()})
            self.query_one("#steps_empty", Static).update("Nothing to do: everything is set up.")
        if [(s.key, s.text) for s in steps] != [(s.key, s.text) for s in self._steps]:
            self._steps = steps
            keep = lst.highlighted
            lst.clear_options()
            lst.add_options([Option(s.text, id=s.key) for s in steps])
            if steps:
                lst.highlighted = min(keep or 0, len(steps) - 1)
        lst.display = bool(steps)
        self.query_one("#steps_empty").display = not steps
        if self.display and self.app.screen.focused is None:
            self.focus_primary()            # the first render may come after the view was shown

    # -- actions ----------------------------------------------------------------------

    def action_agent_stack(self) -> None:
        """Open the agent stack recommendation and tune flow."""
        self.app.open_stack()

    def action_engines(self) -> None:
        """Open the engines screen (install, update, roll back, remove)."""
        from ..screens.engines import EnginesScreen
        self.app.push_screen(EnginesScreen())

    @on(Button.Pressed, "#hardware_details")
    def action_hardware_details(self) -> None:
        """Open the full resource, calibration and runtime snapshot.

        Returns:
            None.
        """
        a = self.app
        self.app.push_screen(HardwareDetails(
            a.cfg.planning_host(a.host), a.calibration, a.cfg.bin_dir, binary_found(a.cfg), a.build,
            a.cfg.wsl_windows_ram))

    @on(OptionList.OptionSelected, "#steps")
    def _step_chosen(self, event: OptionList.OptionSelected) -> None:
        """Enter on a next step: do what it says."""
        step = next((s for s in self._steps if s.key == event.option.id), None)
        if step is not None:
            self.app.run_suggestion(step)

    @on(DataTable.RowHighlighted, "#loaded")
    def _loaded_highlighted(self) -> None:
        """The highlighted loaded model changed: rebuild the snippet."""
        self.render_gateway()
        self.render_goal()

    def action_start_gateway(self) -> None:
        """Start the gateway."""
        state = self.app.gateway_state()
        if state in (GW_RUNNING, GW_STARTING):
            return self.say(f"The gateway is already {state}.")
        self.app.start_gateway()

    def action_stop_gateway(self) -> None:
        """Stop the gateway after a confirmation."""
        if self.app.gateway_state() == GW_STOPPED:
            return self.say("The gateway is not running.")
        n = len(self.app.snapshot.running_models) if self.app.snapshot else 0
        extra = f" {n} loaded model{'s' * (n != 1)} will be unloaded." if n else ""

        def done(ok: bool | None) -> None:
            if ok:
                self.app.stop_gateway()

        self.app.push_screen(ConfirmScreen(f"Stop the gateway?{extra}"), done)

    def action_copy_url(self) -> None:
        """Copy the OpenAI-style base URL of the gateway."""
        url = f"{self.gateway_url()}/v1"
        self.app.copy_to_clipboard(url)
        self.say(f"Copied {url}")

    def action_copy_snippet(self) -> None:
        """Copy the curl line shown in the gateway card."""
        snippet = self.snippet()
        if not snippet:
            return self.say("No model to build a snippet for yet.")
        self.app.copy_to_clipboard(snippet)
        self.say("Copied the curl command")

    def action_copy_wslconfig(self) -> None:
        """Copy the suggested .wslconfig block shown in the hardware card."""
        a = self.app
        advice = (hardware.wsl_advice(a.host, a.cfg.wsl_windows_ram)
                  if network.wsl_mode() is not None else None)
        if advice is None:
            return self.say("No .wslconfig suggestion: set Windows RAM in Settings first.")
        self.app.copy_to_clipboard(advice.snippet)
        self.say("Copied the .wslconfig block; run `wsl --shutdown` in Windows after saving")
