"""Concept A1 - 'Ops Deck · Sidebar': verbose left nav, gold edge on active."""
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Footer, Label, Static

CSS = """
App { background: #05050a; }

#top { height: 3; background: #0e0e18; padding: 1 1 0 1; }
.pill { height: 1; padding: 0 1; width: auto; }
.pill.on { background: #7a5c00; color: #ffe9a8; text-style: bold; }
.pill.dim { color: #8f8aa8; }
.bar { color: #8f8aa8; }

/* verbose nav: full words, gold edge on the active item */
#rail { width: 15; background: #0e0e18; padding-top: 1; }
#rail Static { width: 100%; color: #8f8aa8; padding: 0 0 1 1; }
#rail Static.sel { color: #ffffff; background: #1c1c2e; text-style: bold;
    border-left: tall #e8b64c; }
#railcap { color: #4a4660; padding: 1 0 0 1; }

#main { padding: 1 2; }
#kpis { height: 5; }
.kpi { width: 1fr; height: 5; border: round #2a2a3f; padding: 0 1;
    margin-right: 1; }
.kpi.hot { border: round #e8b64c; }

.panel { border: round #2a2a3f; padding: 0 1; margin-top: 1; }
.ptitle { color: #8f8aa8; text-style: bold; padding: 0 0 0 1; }
.row { height: 1; }
.r_dot { width: 2; }
.r_name { width: 22; color: #f2efff; }
.r_intent { width: 12; color: #8f8aa8; }
.r_speed { width: 12; color: #a78bff; }
.r_mem { color: #8f8aa8; }

#actions { height: 3; margin-top: 1; }
.chip { height: 1; padding: 0 1; margin-right: 1; background: #1c1c2e;
    color: #8f8aa8; width: auto; }
.chip.hot { background: #e8b64c; color: #1a1200; }

SideConfirm { align: center middle; background: #05050a 70%; }
SideConfirm #box { width: 60%; max-width: 62; height: auto; padding: 1 2;
    border: round #e8b64c; background: #0e0e18; }
SideConfirm #btitle { color: #e8b64c; text-style: bold; }
SideConfirm #q { color: #f2efff; margin-top: 1; width: 100%; }
SideConfirm #cbuttons { margin-top: 1; height: 2; }

/* narrow: nav labels shorten, gauges drop, tighter padding */
SideApp.-narrow #top .bar, SideApp.-narrow #top .pill.dim:last-child {
    display: none; }
SideApp.-narrow #rail { width: 11; }
SideApp.-narrow #main { padding: 1 1; }
SideApp.-narrow .r_intent { width: 9; }
"""


class SideConfirm(ModalScreen):
    """Tinted-backdrop confirm: card, wrapped question, chip buttons."""
    CSS = CSS

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Label("SAVE STACK PRESET", id="btitle")
            yield Label("Save qwen3-8b + clef-1b as stack preset 'coding' and "
                        "activate it? While active, only its models are served "
                        "through the API.", id="q")
            with Horizontal(id="cbuttons"):
                yield Static("[b]y[/] yes, save", classes="chip hot")
                yield Static("[b]n[/] no", classes="chip")


class SideApp(App):
    """Ops-deck home with a verbose left nav column."""
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (100, "-wide")]
    CSS = CSS

    def on_mount(self) -> None:
        self._narrow()

    def on_resize(self, event) -> None:
        self._narrow()

    def _narrow(self) -> None:
        """Toggle the narrow class so -narrow CSS rules apply at <100 cols."""
        self.set_class(self.size.width < 100, "-narrow")

    def compose(self) -> ComposeResult:
        with Horizontal(id="top"):
            yield Static("● GATEWAY ·8080", classes="pill on")
            yield Static("stack [b]coding[/] · only its models served",
                         classes="pill dim")
            yield Spacer()
            yield Static("[#e8b64c]▓▓▓▓▓[#2a2a3f]░░░[/] vram 9.4/24G",
                         classes="pill bar")
            yield Static("[#e8b64c]▓▓▓▓▓▓[#2a2a3f]░░[/] ram 41/64G",
                         classes="pill bar")
            yield Static("◷ 2.4M tok today", classes="pill dim")
        with Horizontal():
            with Vertical(id="rail"):
                yield Static("home", classes="sel")
                yield Static("models")
                yield Static("serving")
                yield Static("usage")
                yield Static("discover")
                yield Static("settings")
                yield Static("──────────", id="railcap")
                yield Static("gateway", classes="")
            with VerticalScroll(id="main"):
                with Horizontal(id="kpis"):
                    yield KPI("2/3", "models loaded")
                    yield KPI("8", "presets saved")
                    yield KPI("active", "stack preset", hot=True)
                    yield KPI("184", "requests today")
                with Vertical(classes="panel"):
                    yield Label("NOW SERVING", classes="ptitle")
                    yield Row("●", "qwen3-8b", "agent", "42.5 tok/s", "7.1 GB GPU")
                    yield Row("●", "clef-1b", "decision", "182 tok/s", "0.9 GB GPU")
                    yield Row("○", "llava-13b", "vision", "idle", "—", idle=True)
                with Horizontal(id="actions"):
                    yield Static("[b]a[/] stack", classes="chip")
                    yield Static("[b]l[/] load", classes="chip")
                    yield Static("[b]u[/] unload", classes="chip")
                    yield Static("[b]t[/] tune", classes="chip hot")
                    yield Static("[b]?[/] help", classes="chip")
        yield Footer()


class Spacer(Static):
    """Flexible gap in the status strip."""
    DEFAULT_CSS = "Spacer { width: 1fr; }"


class KPI(Static):
    """Number-over-caption card."""
    def __init__(self, num: str, cap: str, hot: bool = False) -> None:
        super().__init__(f"[b #a78bff]{num}[/]\n[#8f8aa8]{cap}[/]",
                         classes="kpi hot" if hot else "kpi")


class Row(Horizontal):
    """One serving line: status dot, name, intent, speed, footprint."""
    def __init__(self, dot: str, name: str, intent: str, speed: str,
                 footprint: str, idle: bool = False) -> None:
        super().__init__(classes="row")
        self._kids = [
            Label(dot, classes="r_dot"),
            Label(name, classes="r_name"),
            Label(intent, classes="r_intent"),
            Label(speed, classes="r_speed"),
            Label(footprint, classes="r_mem"),
        ]
        if idle:
            for k in self._kids:
                k.set_styles("color: #3a3850;")
        else:
            self._kids[0].set_styles("color: #e8b64c;")

    def compose(self) -> ComposeResult:
        yield from self._kids


if __name__ == "__main__":
    SideApp().run()
