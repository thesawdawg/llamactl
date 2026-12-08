"""Concept A2 - 'Ops Deck · Topline': verbose tab bar, two-column content."""
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Footer, Label, Static

CSS = """
App { background: #05050a; }

/* tab bar: wordmark + verbose tabs + status at the right edge */
#top { height: 3; background: #0e0e18; padding: 1 1 0 1; }
#wm { color: #f2efff; text-style: bold; width: auto; padding: 0 1; }
.tab { height: 1; padding: 0 1; width: auto; color: #8f8aa8; }
.tab.sel { color: #e8b64c; text-style: bold underline; }
.pill { height: 1; padding: 0 1; width: auto; }
.pill.on { background: #7a5c00; color: #ffe9a8; text-style: bold; }
.pill.dim { color: #8f8aa8; }
.bar { color: #8f8aa8; }

#main { padding: 1 2; }
#cols { height: auto; }
#left { width: 2fr; }
#right { width: 1fr; padding-left: 1; }

.panel { border: round #2a2a3f; padding: 0 1; }
.ptitle { color: #8f8aa8; text-style: bold; padding: 0 0 0 1; }
.row { height: 1; }
.r_dot { width: 2; }
.r_name { width: 22; color: #f2efff; }
.r_intent { width: 12; color: #8f8aa8; }
.r_speed { width: 12; color: #a78bff; }
.r_mem { color: #8f8aa8; }

.stat { color: #8f8aa8; width: 100%; padding: 0 0 1 1; }

#actions { height: 3; margin-top: 1; }
.chip { height: 1; padding: 0 1; margin-right: 1; background: #1c1c2e;
    color: #8f8aa8; width: auto; }
.chip.hot { background: #e8b64c; color: #1a1200; }

TopConfirm { align: center middle; background: #05050a 70%; }
TopConfirm #box { width: 60%; max-width: 62; height: auto; padding: 1 2;
    border: round #e8b64c; background: #0e0e18; }
TopConfirm #btitle { color: #e8b64c; text-style: bold; }
TopConfirm #q { color: #f2efff; margin-top: 1; width: 100%; }
TopConfirm #cbuttons { margin-top: 1; height: 2; }

/* narrow: wordmark + gauges + right column drop; tabs keep the bar */
TopApp.-narrow #wm, TopApp.-narrow #top .bar,
TopApp.-narrow #right { display: none; }
TopApp.-narrow #left { width: 100%; }
TopApp.-narrow #main { padding: 1 1; }
TopApp.-narrow .r_intent { width: 9; }
"""


class TopConfirm(ModalScreen):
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


class TopApp(App):
    """Ops-deck home with a verbose tab bar and two content columns."""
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
            yield Static("[#e8b64c]▓▓▓▓▓[#2a2a3f]░░░[/] 9.4/24G",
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
                    with Horizontal(id="actions"):
                        yield Static("[b]a[/] stack", classes="chip")
                        yield Static("[b]l[/] load", classes="chip")
                        yield Static("[b]u[/] unload", classes="chip")
                        yield Static("[b]t[/] tune", classes="chip hot")
                        yield Static("[b]?[/] help", classes="chip")
                with Vertical(id="right"):
                    with Vertical(classes="panel"):
                        yield Label("STATUS", classes="ptitle")
                        yield Static("[b]stack[/]  coding · active", classes="stat")
                        yield Static("[b]served[/] 2/3 models", classes="stat")
                        yield Static("[b]requests[/] 184 today", classes="stat")
                    with Vertical(classes="panel"):
                        yield Label("MEMORY", classes="ptitle")
                        yield Static("vram [b #a78bff]9.4[/]/24 GB",
                                     classes="stat")
                        yield Static("ram  [b #a78bff]41[/]/64 GB", classes="stat")
                    with Vertical(classes="panel"):
                        yield Label("ACTIVITY", classes="ptitle")
                        yield Static("14:02 stack coding activated",
                                     classes="stat")
                        yield Static("14:02 load qwen3-8b · 3.1s",
                                     classes="stat")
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
                k.set_styles("color: #3a3850;")
        else:
            self._kids[0].set_styles("color: #e8b64c;")

    def compose(self) -> ComposeResult:
        yield from self._kids


if __name__ == "__main__":
    TopApp().run()
