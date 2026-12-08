"""Concept A2 'Home': the fleshed-out start screen, themeable (ember/arctic/orchid/signal).

Every element maps to something HomeView already shows or does: gateway state and
URL, today's requests, loaded models, next steps, the curl snippet, hardware,
the stack preset, and the u/d/y/c/h/a/r/q keys.
"""
from string import Template

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Label, Static

THEMES: dict[str, dict[str, str]] = {
    "ember": dict(bg="#0a0705", surface="#15100b", raised="#231a12", line="#33261a",
                  text="#fbf3ea", muted="#a89684", faint="#57483a", live="#ff9e4d",
                  live_bg="#5a2c08", live_fg="#ffe3c7", on_live="#2a1200",
                  data="#5fd4d0", warn="#ffd166"),
    "arctic": dict(bg="#04080d", surface="#0b131b", raised="#12202c", line="#1c2a38",
                   text="#eef4fa", muted="#8496a6", faint="#3a4a58", live="#43d3e8",
                   live_bg="#073d4a", live_fg="#c8f4ff", on_live="#00202a",
                   data="#8ab4ff", warn="#ffd166"),
    "orchid": dict(bg="#0b0610", surface="#150d1d", raised="#22152e", line="#33214a",
                   text="#f8effb", muted="#a48fb3", faint="#54406a", live="#ff6eb0",
                   live_bg="#5a1238", live_fg="#ffd3e8", on_live="#2c0018",
                   data="#7de3b1", warn="#ffd166"),
    # A4: neutral ink so nothing tints the content; green means "live" the way
    # users already expect, violet marks data, amber is kept for warnings only.
    "signal": dict(bg="#060709", surface="#0e1014", raised="#181b22", line="#262b35",
                   text="#f1f3f5", muted="#8b93a1", faint="#4a5160", live="#3ee6a0",
                   live_bg="#0b3d2a", live_fg="#c9ffe6", on_live="#002716",
                   data="#a79bff", warn="#ffc857"),
}

CSS = Template("""
Screen { background: $bg; color: $text; }

/* top: wordmark, numbered tabs, live gateway pill, vram gauge */
#top { height: 3; background: $surface; padding: 1 1 0 1; }
#wm { color: $text; text-style: bold; width: auto; padding: 0 2 0 1; }
.tab { height: 1; padding: 0 1; width: auto; color: $muted; }
.tab.sel { color: $live; text-style: bold underline; }
.pill { height: 1; padding: 0 1; width: auto; }
.pill.on { background: $live_bg; color: $live_fg; text-style: bold; }
.pill.off { background: $raised; color: $muted; }
.gauge { color: $muted; }
#pill_short { display: none; }
Spacer { width: 1fr; }

#main { padding: 1 2 0 2; scrollbar-size-vertical: 1;
    scrollbar-background: $bg; scrollbar-color: $line; }

/* hero: one sentence of state, one of consequence */
#hero { height: auto; margin-bottom: 1; padding: 0 1; }
#hero Static { width: 100%; }
#hero_sub { color: $muted; }

/* KPI tiles */
#tiles { height: 4; margin-bottom: 1; }
.tile { border: round $line; padding: 0 1; margin-right: 1; height: 4; width: 1fr; }
.tile.accent { border: round $live; }
.tile.last { margin-right: 0; }
.t_val { text-style: bold; width: 100%; }
.t_lab { color: $muted; width: 100%; }

#cols { height: auto; }
#left { width: 2fr; }
#right { width: 1fr; padding-left: 1; }

.panel { border: round $line; border-title-color: $muted; border-title-style: bold;
    border-subtitle-color: $faint; padding: 0 1; margin-bottom: 1; height: auto; }
.panel.focus { border: round $live; border-title-color: $live; }
.panel > Static { width: 100%; }
.dim { color: $muted; }

.row { height: 1; }
.row.head Label { color: $faint; text-style: bold; }
.row.idle Label { color: $faint; }
.r_dot { width: 2; color: $live; }
.r_name { width: 17; }
.r_intent { width: 10; color: $muted; }
.r_state { width: 9; color: $live; }
.r_speed { width: 11; color: $data; }
.r_spark { width: 10; color: $data; }
.r_mem { color: $muted; }

.step { height: 1; padding: 0 1; }
.step.sel { background: $raised; }
#snippet { color: $data; }

/* bottom action bar */
#bar { height: 2; background: $surface; padding: 0 1; }
.chip { height: 1; padding: 0 1; margin-right: 1; background: $raised;
    color: $muted; width: auto; }
.chip.hot { background: $live; color: $on_live; }
.chip.end { margin-right: 0; }

HomeConfirm { align: center middle; background: $bg 70%; }
HomeConfirm #box { width: 60%; max-width: 62; height: auto; padding: 1 2;
    border: round $live; background: $surface; }
HomeConfirm #btitle { color: $live; text-style: bold; }
HomeConfirm #q { margin-top: 1; width: 100%; }
HomeConfirm #cbuttons { margin-top: 1; height: 2; }

/* narrow: drop wordmark, gauge and low-priority chips; stack the columns */
.-narrow #wm, .-narrow .gauge, .-narrow #pill_long, .-narrow .opt,
.-narrow .r_spark { display: none; }
.-narrow #pill_short { display: block; }
.-narrow .tab { padding: 0 1 0 0; }
.-narrow #main { padding: 1 1 0 1; }
.-narrow #cols { layout: vertical; }
.-narrow #left, .-narrow #right { width: 100%; padding-left: 0; }
.-narrow .r_name { width: 16; }
.-narrow .r_intent { width: 10; }
""")


class Spacer(Static):
    """Flexible gap that pushes later siblings to the right edge."""


class Panel(Vertical):
    """A rounded card whose title (and optional key hint) sit in the border."""

    def __init__(self, title: str, *children, hint: str = "", focus: bool = False) -> None:
        """Build the card.

        Args:
            title: Border title.
            *children: Card content.
            hint: Border subtitle, usually the key that acts on the card.
            focus: Draw the card as the focused one.
        """
        super().__init__(*children, classes="panel focus" if focus else "panel")
        self.border_title = title
        self.border_subtitle = hint


class Tile(Vertical):
    """One KPI: a bold value over a muted label."""

    def __init__(self, value: str, label: str, classes: str = "") -> None:
        """Build the tile.

        Args:
            value: The number or state, markup allowed.
            label: What the value measures.
            classes: Extra CSS classes (``accent``, ``last``).
        """
        super().__init__(Static(value, classes="t_val"), Static(label, classes="t_lab"),
                         classes=f"tile {classes}")


class Row(Horizontal):
    """One serving line: dot, name, intent, state, speed, sparkline, memory."""

    def __init__(self, *cells: str, kind: str = "") -> None:
        """Build the row.

        Args:
            *cells: The seven column texts in order.
            kind: ``head`` for the header row, ``idle`` for an unloaded model.
        """
        names = ("r_dot", "r_name", "r_intent", "r_state", "r_speed", "r_spark", "r_mem")
        super().__init__(*(Label(c, classes=n) for c, n in zip(cells, names)),
                         classes=f"row {kind}")


class HomeConfirm(ModalScreen):
    """Tinted-backdrop confirm: card, wrapped question, chip buttons."""

    def compose(self) -> ComposeResult:
        """Yield the card."""
        with Vertical(id="box"):
            yield Label("STOP THE GATEWAY", id="btitle")
            yield Label("Stop the gateway? 2 loaded models will be unloaded and clients "
                        "of stack preset 'coding' lose their API until you start it "
                        "again.", id="q")
            with Horizontal(id="cbuttons"):
                yield Static("[b]y[/] yes, stop", classes="chip hot")
                yield Static("[b]n[/] keep running", classes="chip")


class HomeApp(App):
    """The A2 start screen in one palette, live or first-run."""

    def __init__(self, theme_name: str = "arctic", first_run: bool = False) -> None:
        """Pick the palette and which state to draw.

        Args:
            theme_name: A key of `THEMES`.
            first_run: Draw the empty, guided state instead of the live one.
        """
        self.t = THEMES[theme_name]
        self.first_run = first_run
        self.CSS = CSS.substitute(self.t)
        super().__init__()

    def on_mount(self) -> None:
        """Apply the breakpoint class once the size is known."""
        self._narrow()

    def on_resize(self, event) -> None:
        """Re-apply the breakpoint class."""
        self._narrow()

    def _narrow(self) -> None:
        """Toggle `-narrow` on the screen below 100 columns."""
        self.screen.set_class(self.size.width < 100, "-narrow")

    def _bar(self, frac: float, width: int = 14) -> str:
        """A usage bar in the live colour over a faint track."""
        full = round(frac * width)
        return f"[{self.t['live']}]{'━' * full}[/][{self.t['line']}]{'━' * (width - full)}[/]"

    def compose(self) -> ComposeResult:
        """Top tabs, hero, tiles, two columns, bottom action bar."""
        t, fresh = self.t, self.first_run
        key = lambda k: f"[{t['data']}]{k}[/]"
        with Horizontal(id="top"):
            yield Static("▟ llamactl", id="wm")
            for i, name in enumerate(("home", "models", "serving", "usage", "discover",
                                      "settings"), 1):
                yield Static(f"[{t['faint']}]{i}[/] {name}",
                             classes="tab sel" if i == 1 else "tab")
            yield Spacer()
            pill = "pill off" if fresh else "pill on"
            yield Static("○ GATEWAY stopped" if fresh else "● GATEWAY :8080",
                         classes=pill, id="pill_long")
            yield Static("○ off" if fresh else "● :8080", classes=pill, id="pill_short")
            yield Static(f"{self._bar(0.03 if fresh else 0.39, 8)} "
                         f"{'0.7' if fresh else '9.4'}/24G", classes="pill gauge")
        with VerticalScroll(id="main"):
            with Vertical(id="hero"):
                if fresh:
                    yield Static(f"[b]Welcome.[/] [{t['muted']}]The gateway is stopped —"
                                 f"[/] 3 models found [{t['muted']}]in ~/models, none "
                                 "tuned yet.[/]")
                    yield Static("Follow the next steps below: tune one model, start the "
                                 "gateway, and you have an OpenAI-style API.",
                                 id="hero_sub")
                else:
                    yield Static(f"[{t['live']}]●[/] [b]Gateway is running[/]  "
                                 f"[{t['data']}]http://127.0.0.1:8080/v1[/]  "
                                 f"[{t['faint']}]y copies[/]")
                    yield Static(f"Stack [b {t['text']}]coding[/] is active — only its 2 "
                                 "models are served. Idle models unload after 300 s.",
                                 id="hero_sub")
            with Horizontal(id="tiles"):
                if fresh:
                    yield Tile("3", "models found", "accent")
                    yield Tile(f"[{t['warn']}]0[/]", "presets")
                    yield Tile(f"[{t['muted']}]0[/]", "loaded now")
                    yield Tile(f"[{t['muted']}]—[/]", "requests", "last")
                else:
                    yield Tile(f"[{t['live']}]2[/][{t['muted']}] / 3[/]", "models up",
                               "accent")
                    yield Tile(f"[{t['data']}]184[/]", "requests")
                    yield Tile(f"[{t['data']}]1.2M[/]", "tokens")
                    yield Tile(f"[{t['data']}]310[/][{t['muted']}] ms[/]",
                               "decision p50", "last")
            with Horizontal(id="cols"):
                with Vertical(id="left"):
                    yield from self._left(fresh, key)
                with Vertical(id="right"):
                    yield from self._right(fresh, key)
        with Horizontal(id="bar"):
            yield Static("[b]⏎[/] next step", classes="chip hot")
            yield Static("[b]u[/] start gateway" if fresh else "[b]d[/] stop gateway",
                         classes="chip")
            yield Static("[b]a[/] agent stack", classes="chip")
            yield Static("[b]y[/] copy url", classes="chip")
            yield Static("[b]c[/] copy curl", classes="chip opt")
            yield Static("[b]h[/] hardware", classes="chip opt")
            yield Static("[b]r[/] rescan", classes="chip opt")
            yield Spacer()
            yield Static("[b]?[/] help", classes="chip")
            yield Static("[b]q[/] quit", classes="chip end opt")

    def _left(self, fresh: bool, key) -> ComposeResult:
        """Serving table, next steps and the try-it snippet."""
        t = self.t
        if fresh:
            yield Panel("NOW SERVING", Static(
                f"Nothing is loaded yet. Open a model in {key('2')} models and choose "
                "[b]Serve saved preset[/] — it appears here with live speed and memory.",
                classes="dim"))
            steps = [("Tune qwen3-8b for agent", "measures the fastest config that fits"),
                     ("Start the gateway", "one URL for every tuned model"),
                     ("Build an agent stack", "pair an LLM with a decision model")]
        else:
            yield Panel(
                "NOW SERVING",
                Row("", "model", "intent", "state", "speed", "last 5m", "memory",
                    kind="head"),
                Row("●", "qwen3-8b", "agent", "loaded", "42.5 tok/s", "▃▅▆▅▇▆▅▇",
                    "7.1 GB gpu"),
                Row("●", "clef-1b", "decision", "loaded", "182 tok/s", "▂▂▃▂▅▃▂▃",
                    "0.9 GB gpu"),
                Row("○", "llava-13b", "vision", "blocked", "—", "", "not in stack",
                    kind="idle"),
                hint="↑↓ picks the try-it model")
            steps = [("Tune llava-13b for vision", "it has only an estimated preset"),
                     ("Raise clef-1b context", "latency headroom: 310 of 5000 ms"),
                     ("Update llama.cpp", "build b5120 is 14 days old")]
        yield Panel("NEXT STEPS", *(
            Static(f"[{t['live'] if i == 0 else t['faint']}]{'›' if i == 0 else ' '}[/] "
                   f"{'[b]' if i == 0 else ''}{text}{'[/]' if i == 0 else ''}  "
                   f"[{t['muted']}]{why}[/]",
                   classes="step sel" if i == 0 else "step")
            for i, (text, why) in enumerate(steps)), hint="⏎ do it", focus=True)
        if fresh:
            yield Panel("TRY IT", Static("A ready-to-paste curl command appears here once "
                                         "a model has a preset.", classes="dim"))
        else:
            yield Panel("TRY IT · qwen3-8b", Static(
                "curl http://127.0.0.1:8080/v1/chat/completions \\\n"
                "  -d '{\"model\":\"qwen3-8b\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"hi\"}]}'", id="snippet", markup=False), hint="c copies")

    def _right(self, fresh: bool, key) -> ComposeResult:
        """Hardware, stack preset and activity cards."""
        t = self.t
        v, r = (0.03, 0.22) if fresh else (0.39, 0.64)
        yield Panel(
            "HARDWARE",
            Static(f"vram {self._bar(v)} [b]{'0.7' if fresh else '9.4'}[/]/24 GB"),
            Static(f"ram  {self._bar(r)} [b]{'14' if fresh else '41'}[/]/64 GB"),
            Static("RTX 4090 · 32 threads", classes="dim"),
            Static(f"llama.cpp b5120 [{t['live']}]✓[/]", classes="dim"),
            Static("no measurements yet" if fresh else "12 measurements",
                   classes="dim"),
            hint="h details")
        if fresh:
            yield Panel("STACK PRESET", Static(
                f"Not set up. Press {key('a')} to pick an LLM + decision model and "
                "check they fit together.", classes="dim"), hint="a open")
            yield Panel("ACTIVITY", Static("Nothing yet — loads, tunes and stack "
                                           "changes are listed here.", classes="dim"))
        else:
            yield Panel(
                "STACK PRESET",
                Static(f"[b {t['live']}]coding[/] [{t['muted']}]· active preset[/]"),
                Static(f"[{t['live']}]●[/] qwen3-8b [{t['muted']}]llm[/]"),
                Static(f"[{t['live']}]●[/] clef-1b  [{t['muted']}]decision ≤ 5000 ms[/]"),
                hint="a change")
            yield Panel(
                "ACTIVITY",
                Static(f"[{t['faint']}]14:02[/] stack [b]coding[/] activated"),
                Static(f"[{t['faint']}]14:02[/] loaded qwen3-8b [{t['muted']}]3.1 s[/]"),
                Static(f"[{t['faint']}]13:47[/] tuned clef-1b [{t['muted']}]24 trials[/]"))


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    HomeApp(next((a for a in args if a in THEMES), "arctic"), "--first-run" in args).run()
