"""Concept A2v 'Arctic': Topline deck in cool blacks, ice cyan + blue."""
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Footer, Label, Static

CSS = """
App { background: #04080d; color: #eef4fa; }

#top { height: 3; background: #0b131b; padding: 1 1 0 1; }
#wm { color: #eef4fa; text-style: bold; width: auto; padding: 0 1; }
.tab { height: 1; padding: 0 1; width: auto; color: #8496a6; }
.tab.sel { color: #43d3e8; text-style: bold underline; }
.pill { height: 1; padding: 0 1; width: auto; }
.pill.on { background: #073d4a; color: #c8f4ff; text-style: bold; }
.pill.dim { color: #8496a6; }
.bar { color: #8496a6; }

#main { padding: 1 2; }
#cols { height: auto; }
#left { width: 2fr; }
#right { width: 1fr; padding-left: 1; }

.panel { border: round #1c2a38; padding: 0 1; margin-bottom: 1; }
.ptitle { color: #8496a6; text-style: bold; padding: 0 0 0 1; }
.row { height: 1; }
.r_dot { width: 2; }
.r_name { width: 22; color: #eef4fa; }
.r_intent { width: 12; color: #8496a6; }
.r_speed { width: 12; color: #8ab4ff; }
.r_mem { color: #8496a6; }

.stat { color: #8496a6; width: 100%; padding: 0 0 1 1; }

/* bottom action bar: chips live here, not mid-layout */
#bar { height: 2; background: #0b131b; padding: 0 1; }
.chip { height: 1; padding: 0 1; margin-right: 1; background: #12202c;
    color: #8496a6; width: auto; }
.chip.hot { background: #43d3e8; color: #00202a; }

ArcConfirm { align: center middle; background: #04080d 70%; }
ArcConfirm #box { width: 60%; max-width: 62; height: auto; padding: 1 2;
    border: round #43d3e8; background: #0b131b; }
ArcConfirm #btitle { color: #43d3e8; text-style: bold; }
ArcConfirm #q { color: #eef4fa; margin-top: 1; width: 100%; }
ArcConfirm #cbuttons { margin-top: 1; height: 2; }

/* narrow: wordmark + gauges + right column drop; tabs keep the bar */
ArcApp.-narrow #wm, ArcApp.-narrow #top .bar,
ArcApp.-narrow #right { display: none; }
ArcApp.-narrow #left { width: 100%; }
ArcApp.-narrow #main { padding: 1 1; }
ArcApp.-narrow .r_intent { width: 9; }
"""


class ArcConfirm(ModalScreen):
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


class ArcApp(App):
    """Topline deck, arctic palette, chips on a bottom bar."""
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
            yield Static("llamactl", id="wm")
            yield Static("home", classes="tab sel")
            yield Static("models", classes="tab")
            yield Static("serving", classes="tab")
            yield Static("usage", classes="tab")
            yield Static("discover", classes="tab")
            yield Static("settings", classes="tab")
            yield Spacer()
            yield Static("● GATEWAY ·8080", classes="pill on")
            yield Static("[#43d3e8]▓▓▓▓▓[#1c2a38]░░░[/] 9.4/24G",
                         classes="pill bar")
        with VerticalScroll(id="main"):
            with Horizontal(id="cols"):
                with Vertical(id="left"):
                    with Vertical(classes="panel"):
                        yield Label("NOW SERVING", classes="ptitle")
                        yield Row("●", "qwen3-8b", "agent", "42.5 tok/s",
                                  "7.1 GB GPU")
                        yield Row("●", "clef-1b", "decision", "182 tok/s",
                                  "0.9 GB GPU")
                        yield Row("○", "llava-13b", "vision", "idle", "—",
                                  idle=True)
                with Vertical(id="right"):
                    with Vertical(classes="panel"):
                        yield Label("STATUS", classes="ptitle")
                        yield Static("[b]stack[/]  coding · active",
                                     classes="stat")
                        yield Static("[b]served[/] 2/3 models", classes="stat")
                        yield Static("[b]requests[/] 184 today", classes="stat")
                    with Vertical(classes="panel"):
                        yield Label("MEMORY", classes="ptitle")
                        yield Static("vram [b #8ab4ff]9.4[/]/24 GB",
                                     classes="stat")
                        yield Static("ram  [b #8ab4ff]41[/]/64 GB",
                                     classes="stat")
                    with Vertical(classes="panel"):
                        yield Label("ACTIVITY", classes="ptitle")
                        yield Static("14:02 stack coding activated",
                                     classes="stat")
                        yield Static("14:02 load qwen3-8b · 3.1s",
                                     classes="stat")
        with Horizontal(id="bar"):
            yield Static("[b]a[/] stack", classes="chip")
            yield Static("[b]l[/] load", classes="chip")
            yield Static("[b]u[/] unload", classes="chip")
            yield Static("[b]t[/] tune", classes="chip hot")
            yield Static("[b]?[/] help", classes="chip")
        yield Footer()


class Spacer(Static):
    """Flexible gap in the tab bar."""
    DEFAULT_CSS = "Spacer { width: 1fr; }"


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
                k.set_styles("color: #3a4a58;")
        else:
            self._kids[0].set_styles("color: #43d3e8;")

    def compose(self) -> ComposeResult:
        yield from self._kids


if __name__ == "__main__":
    ArcApp().run()
