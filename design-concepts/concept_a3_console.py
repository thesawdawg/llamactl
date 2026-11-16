"""Concept A3 - 'Ops Deck · Console': verbose nav + status card in a master
column, single big working surface on the right."""
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Footer, Label, Static

CSS = """
App { background: #05050a; }

#top { height: 2; background: #0e0e18; padding: 1 1 0 1; }
#wm { color: #f2efff; text-style: bold; width: auto; }
#path { color: #8f8aa8; width: auto; padding: 0 1; }
.pill { height: 1; padding: 0 1; width: auto; }
.pill.dim { color: #8f8aa8; }

/* master column: nav card + status card stacked */
#side { width: 26; padding: 1 0 0 1; }
.card { border: round #2a2a3f; padding: 0 1; margin-bottom: 1; }
.ctitle { color: #8f8aa8; text-style: bold; padding: 0 0 0 1; }
.navitem { width: 100%; color: #8f8aa8; height: 1; padding-left: 1; }
.navitem.sel { color: #ffffff; text-style: bold;
    border-left: tall #e8b64c; }
.navkey { color: #a78bff; }
.sline { color: #8f8aa8; width: 100%; padding: 0 0 1 1; }

#main { padding: 1 1 0 1; }

.panel { border: round #2a2a3f; padding: 0 1; margin-bottom: 1; }
.ptitle { color: #8f8aa8; text-style: bold; padding: 0 0 0 1; }
.row { height: 1; }
.r_dot { width: 2; }
.r_name { width: 22; color: #f2efff; }
.r_intent { width: 12; color: #8f8aa8; }
.r_speed { width: 12; color: #a78bff; }
.r_mem { width: 12; color: #8f8aa8; }
.r_lat { color: #8f8aa8; }

#actions { height: 2; }
.chip { height: 1; padding: 0 1; margin-right: 1; background: #1c1c2e;
    color: #8f8aa8; width: auto; }
.chip.hot { background: #e8b64c; color: #1a1200; }

ConConfirm { align: center middle; background: #05050a 70%; }
ConConfirm #box { width: 60%; max-width: 62; height: auto; padding: 1 2;
    border: round #e8b64c; background: #0e0e18; }
ConConfirm #btitle { color: #e8b64c; text-style: bold; }
ConConfirm #q { color: #f2efff; margin-top: 1; width: 100%; }
ConConfirm #cbuttons { margin-top: 1; height: 2; }

/* narrow: master column collapses; status card defers to the top strip */
ConApp.-narrow #side { width: 17; }
ConApp.-narrow #side .card:last-child { display: none; }
ConApp.-narrow #main { padding: 1 1 0 0; }
ConApp.-narrow .r_lat { display: none; }
ConApp.-narrow .r_intent { width: 9; }
"""


class ConConfirm(ModalScreen):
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


class ConApp(App):
    """Ops-deck home: verbose nav + status in a master column, work surface."""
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
            yield Static("› home", id="path")
            yield Spacer()
            yield Static("◷ 2.4M tok today", classes="pill dim")
        with Horizontal():
            with Vertical(id="side"):
                with Vertical(classes="card"):
                    yield Label("MENU", classes="ctitle")
                    yield NavItem("1", "home", sel=True)
                    yield NavItem("2", "models")
                    yield NavItem("3", "serving")
                    yield NavItem("4", "usage")
                    yield NavItem("5", "discover")
                    yield NavItem("6", "settings")
                with Vertical(classes="card"):
                    yield Label("GATEWAY", classes="ctitle")
                    yield Static("[gold]●[/] [b]up[/] on :8080", classes="sline")
                    yield Static("stack [b]coding[/] active", classes="sline")
                    yield Static("vram [b #a78bff]9.4[/]/24G", classes="sline")
                    yield Static("ram  [b #a78bff]41[/]/64G", classes="sline")
            with VerticalScroll(id="main"):
                with Vertical(classes="panel"):
                    yield Label("NOW SERVING", classes="ptitle")
                    yield Row("●", "qwen3-8b", "agent", "42.5 tok/s",
                              "7.1 GB GPU", "p50 1.2s")
                    yield Row("●", "clef-1b", "decision", "182 tok/s",
                              "0.9 GB GPU", "p50 0.4s")
                    yield Row("○", "llava-13b", "vision", "idle", "—", "—",
                              idle=True)
                with Vertical(classes="panel"):
                    yield Label("STACK PRESETS", classes="ctitle")
                    yield Static("[gold]●[/] coding   qwen3-8b + clef-1b  "
                                 "[#8f8aa8]active[/]", classes="sline")
                    yield Static("  vision   llava-13b only    "
                                 "[#8f8aa8]saved[/]", classes="sline")
                with Horizontal(id="actions"):
                    yield Static("[b]a[/] stack", classes="chip")
                    yield Static("[b]l[/] load", classes="chip")
                    yield Static("[b]u[/] unload", classes="chip")
                    yield Static("[b]t[/] tune", classes="chip hot")
                    yield Static("[b]?[/] help", classes="chip")
        yield Footer()


class Spacer(Static):
    """Flexible gap in the top strip."""
    DEFAULT_CSS = "Spacer { width: 1fr; }"


class NavItem(Static):
    """Verbose menu line: number key + label."""
    def __init__(self, key: str, label: str, sel: bool = False) -> None:
        super().__init__(f"[#a78bff]{key}[/] {label}",
                         classes="navitem sel" if sel else "navitem")


class Row(Horizontal):
    """Serving line with an extra latency column for the wider surface."""
    def __init__(self, dot: str, name: str, intent: str, speed: str,
                 footprint: str, lat: str, idle: bool = False) -> None:
        super().__init__(classes="row")
        self._kids = [
            Label(dot, classes="r_dot"),
            Label(name, classes="r_name"),
            Label(intent, classes="r_intent"),
            Label(speed, classes="r_speed"),
            Label(footprint, classes="r_mem"),
            Label(lat, classes="r_lat"),
        ]
        if idle:
            for k in self._kids:
                k.set_styles("color: #3a3850;")
        else:
            self._kids[0].set_styles("color: #e8b64c;")

    def compose(self) -> ComposeResult:
        yield from self._kids


if __name__ == "__main__":
    ConApp().run()
