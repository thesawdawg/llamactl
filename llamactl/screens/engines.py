"""EnginesScreen: every known engine, its state, and install/update/rollback/remove.

SPEC 22.12: llama.cpp and ik_llama.cpp can be installed into llamactl's data
directory; other engines are detected but managed by the user. All probing,
planning and executing runs in workers — the UI thread only draws.

`install_flow` is shared with onboarding's "Install llama.cpp" action: plan in a
worker, confirm with the plan lines, confirm a config change that asks, execute
in a worker with progress lines into a caller-provided log.
"""
from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING, Any, Callable

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Label, RichLog, Static

from .. import engines, installer
from ..engines.cards import CARDS
from ..engines.recipes import RECIPES, Recipe
from .confirm import ConfirmScreen

if TYPE_CHECKING:
    from ..app import LlamaCtl


def _serving(app: "LlamaCtl") -> bool:
    """True when a gateway or a session is running (call off the UI thread)."""
    return app.gateway.running or any(s.alive for s in app.store.sessions)


def _progress(app: "LlamaCtl", cb: Callable[[str], None]) -> Callable[[str], None]:
    """Wrap a UI callback so a worker can feed progress lines through `app.ui`."""
    return lambda line: app.ui(cb, line)


def install_flow(app: "LlamaCtl", recipe: Recipe, *,
                 log: Callable[[str], None] = lambda line: None,
                 done: Callable[[bool], None] = lambda ok: None,
                 plan_kw: dict[str, Any] | None = None) -> None:
    """Plan (worker) → confirm → confirm config change → execute (worker).

    The install plan and its execution are injected through `installer`'s public
    surface, so tests monkeypatch there. Progress lines reach `log` on the UI
    thread; `done(True)` fires after a successful install.

    Args:
        app: The running app (config, gateway, workers).
        recipe: The engine recipe to install.
        log: Progress-line sink on the UI thread.
        done: Called with True on success, False when declined or failed.
        plan_kw: Extra `plan_install` keywords (the update key passes the current
            manifest's backend and ``from_source``).
    """
    kw = dict(plan_kw or {})

    def plan() -> installer.InstallPlan:
        return installer.plan_install(app.cfg, recipe, serving=_serving(app),
                                      host=app.host, **kw)

    def planned(p: installer.InstallPlan) -> None:
        def confirmed(ok: bool) -> None:
            if not ok:
                return done(False)
            cc = p.config_change
            if cc is not None and cc.ask:
                app.push_screen(ConfirmScreen(
                    f"Point {cc.field} at llamactl's install instead of {cc.old}?"),
                    lambda ans: run(bool(ans)))
            else:
                run(True)

        def run(accept_config: bool) -> None:
            if p.packages and installer.missing_tools(recipe, p.backend, shutil.which):
                if not _run_deps(app, p, log):
                    return done(False)

            def work() -> None:
                installer.execute(p, app.cfg, run=subprocess.run,
                                  stream=installer.line_stream(_progress(app, log)),
                                  progress=_progress(app, log),
                                  accept_config=accept_config)

            app.run_bg(work, label=f"Installing {recipe.name}",
                       done=lambda _: (_refresh(app), done(True)),
                       failed=lambda _: done(False))

        app.push_screen(ConfirmScreen("\n".join(p.lines())), confirmed)

    app.run_bg(plan, label=f"Planning {recipe.name}", done=planned,
               failed=lambda _: done(False))


def _run_deps(app: "LlamaCtl", plan: installer.InstallPlan,
              log: Callable[[str], None]) -> bool:
    """Install a plan's system packages in a suspended shell (sudo asks there).

    Args:
        app: The running app (`suspend` restores the terminal for the prompt).
        plan: The confirmed plan.
        log: Progress-line sink on the UI thread.

    Returns:
        False when the install could not run or failed (the command is logged).
    """
    from .. import deps as deps_mod

    cmds = deps_mod.dep_commands(plan.packages)
    if not cmds:
        return True
    if shutil.which("sudo") is None:
        for c in cmds:
            log("run this in a terminal: " + " ".join(c))
        return False
    log("installing system packages: " + " ".join(plan.packages))
    try:
        with app.suspend():
            for c in cmds:
                if subprocess.run(c).returncode != 0:
                    return False
        return True
    except Exception:
        for c in cmds:
            log("run this in a terminal: " + " ".join(c))
        return False


def _refresh(app: "LlamaCtl") -> None:
    """Re-read the llama.cpp build after an install changed where it lives."""
    app.detect_build()


class EnginesScreen(Screen[None]):
    """Engine list with installable recipes and per-key actions (SPEC 22.12).

    Rows are `engines.KNOWN` order: llama.cpp first. Detection, installed
    versions and newest-available are collected in workers; i/u/r/x act on the
    highlighted row.
    """

    BINDINGS = [
        Binding("s", "select", "Use this session"),
        Binding("i", "install", "Install"),
        Binding("u", "update", "Update"),
        Binding("r", "rollback", "Roll back"),
        Binding("x", "uninstall", "Uninstall"),
        Binding("escape", "close", "Close"),
    ]
    CSS = """
    EnginesScreen #e_table { height: 1fr; }
    EnginesScreen #e_card { height: 8; border: round $line; padding: 0 1;
        border-title-color: $muted; }
    EnginesScreen #e_log { height: 10; border: round $line;
        border-title-color: $muted; display: none; }
    EnginesScreen #e_log.open { display: block; }
    EnginesScreen #e_hint { color: $text-muted; padding: 0 1; }
    """

    def __init__(self) -> None:
        super().__init__()
        self._names: list[str] = []            # row key -> engine name
        self._installed: dict[str, list[installer.InstalledVersion]] = {}

    def compose(self) -> ComposeResult:
        """Header, the engine table, a hidden progress log and the hint line."""
        yield Header()
        with Vertical():
            yield DataTable(id="e_table", cursor_type="row")
            yield Static(id="e_card")
            yield RichLog(id="e_log", markup=False)
            yield Static("s use this session   i install   u update   r roll back   "
                         "x uninstall   Esc close", id="e_hint")
        yield Footer()

    def on_mount(self) -> None:
        """Draw the table skeleton and collect detection + versions in a worker."""
        table = self.query_one("#e_table", DataTable)
        table.add_columns("ENGINE", "STATE", "SOURCE", "INSTALLED", "NEWEST",
                          "INSTALLABLE")
        self.app.run_bg(self._collect, label="Checking engines",
                        done=self._fill)
        self.app.run_bg(self._newest, label="Checking for engine updates",
                        done=self._newest_filled, quiet=True)

    # -- data (workers) -------------------------------------------------------

    def _collect(self) -> tuple[list, dict, dict]:
        """Statuses, installed versions and sources, off the UI thread."""
        a = self.app
        statuses = {s.name: s for s in engines.detect_all(a.cfg)}
        versions = {n: installer.installed_versions(n)
                    for n in engines.KNOWN if n in RECIPES}
        sources = {n: installer.engine_source(n, a.cfg) for n in engines.KNOWN}
        return statuses, versions, sources

    def _newest(self) -> dict[str, str]:
        """Newest available per recipe (network), off the UI thread."""
        return {n: installer.newest_version(None, r, "", "",
                                            installer.default_backend(r, self.app.host,
                                                                      subprocess.run))
                for n, r in RECIPES.items()}

    def _fill(self, result: tuple) -> None:
        """Populate the table."""
        statuses, self._installed, sources = result
        self._statuses = statuses
        table = self.query_one("#e_table", DataTable)
        table.clear()
        self._names = []
        for name, label in engines.KNOWN.items():
            st = statuses.get(name)
            if st is None:
                state = "not configured"
            elif not st.enabled:
                state = "disabled"
            elif st.info is not None:
                state = st.info.version or "found"
            elif st.problems:
                state = st.problems[0]
            else:
                state = "not found"
            vers = self._installed.get(name, [])
            installed = ", ".join(
                f"{v.version}{'*' if v.current else ''}{' p' if v.pinned else ''}"
                for v in vers) or "-"
            self._names.append(name)
            if name == self.app.engine:
                state = "in use" if state in ("found", "not configured") else f"{state} · in use"
            table.add_row(label, state, sources.get(name, ""), installed, "",
                          "yes" if name in RECIPES else "-", key=name)
        self._show_card(self._names[table.cursor_row]
                        if self._names else "")

    def _newest_filled(self, newest: dict[str, str]) -> None:
        """Fill the NEWEST column when the check returns."""
        table = self.query_one("#e_table", DataTable)
        for row, name in enumerate(self._names):
            if name in newest:
                table.update_cell_at((row, 4), newest[name] or "-")

    # -- guide card ------------------------------------------------------------

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """Show the highlighted engine's guide card."""
        self._show_card(self._names[event.cursor_row]
                        if 0 <= event.cursor_row < len(self._names) else "")

    def _show_card(self, name: str) -> None:
        """Render `name`'s card: the hardware verdict tag then the fact lines."""
        w = self.query_one("#e_card", Static)
        label = engines.KNOWN.get(name, name)
        card = CARDS.get(name)
        if card is None:
            w.border_title = "about"
            w.update(f"[b]{label}[/]\n[$muted]no guide entry yet[/]")
            return
        rec, why = card.verdict(self.app.host)
        tag = ("[b $success]● recommended[/]" if rec
               else "[b $warning]○ not recommended[/]")
        w.border_title = f"about {label}"
        w.update("\n".join([
            f"{tag}  [$muted]{why}[/]",
            card.blurb,
            f"[$accent]good   [/]{'; '.join(card.strengths)}",
            f"[$accent]watch  [/]{'; '.join(card.weaknesses)}",
            f"[$accent]use    [/]{card.use}",
            f"[$accent]models [/]{card.models}",
        ]))

    # -- actions --------------------------------------------------------------

    def _engine_name(self) -> str:
        """The highlighted row's engine name."""
        table = self.query_one("#e_table", DataTable)
        row = table.cursor_row
        return self._names[row] if 0 <= row < len(self._names) else ""

    def _log(self, line: str) -> None:
        """Append a progress line and reveal the log pane (UI thread)."""
        w = self.query_one("#e_log", RichLog)
        w.add_class("open")
        w.write(line)

    def action_select(self) -> None:
        """Scope the TUI session to the highlighted engine (persisted)."""
        name = self._engine_name()
        if not name:
            return
        st = getattr(self, "_statuses", {}).get(name)
        if st is not None and st.info is None:
            return self.app.say(f"{engines.KNOWN.get(name, name)} is not usable "
                                f"({st.problems[0] if st.problems else 'not found'})")
        self.app.set_engine(name)
        self._reload()

    def action_install(self) -> None:
        """Install the highlighted recipe."""
        name = self._engine_name()
        recipe = RECIPES.get(name)
        if name in engines.ATTACHED:
            return self.app.say(f"{engines.KNOWN[name]} is installed and run by you "
                                f"(ollama.com/download); llamactl attaches when it answers")
        if recipe is None:
            return self.app.say(f"{name} has no install recipe")
        install_flow(self.app, recipe, log=self._log,
                     done=lambda ok: self._reload())

    def action_update(self) -> None:
        """Install the newest version with the current install's method/backend."""
        name = self._engine_name()
        recipe = RECIPES.get(name)
        manifest = installer.current_manifest(name) if recipe else None
        if recipe is None or manifest is None:
            return self.app.say(f"no llamactl install of {name} to update")
        install_flow(self.app, recipe, log=self._log,
                     done=lambda ok: self._reload(),
                     plan_kw={"backend": manifest.get("backend", ""),
                              "from_source": manifest.get("method") == "source"})

    def action_rollback(self) -> None:
        """Point ``current`` at the newest non-current installed version."""
        name = self._engine_name()
        versions = self._installed.get(name, [])
        previous = [v for v in versions if not v.current]
        if not previous:
            return self.app.say(f"{name} has no other installed version")
        target = previous[-1]

        def confirmed(ok: bool) -> None:
            if not ok:
                return

            def work() -> None:
                installer.use_version(name, target.version, _serving(self.app))

            self.app.run_bg(work, label=f"Rolling back {name}",
                            done=lambda _: self._reload())

        self.app.push_screen(
            ConfirmScreen(f"Roll {name} back to {target.version}?"), confirmed)

    def action_uninstall(self) -> None:
        """Remove the highlighted engine's llamactl installs."""
        name = self._engine_name()

        def plan() -> installer.UninstallPlan:
            return installer.plan_uninstall(name, self.app.cfg)

        def planned(p: installer.UninstallPlan) -> None:
            def confirmed(ok: bool) -> None:
                if not ok:
                    return

                def work() -> None:
                    installer.uninstall(p, self.app.cfg,
                                        serving=_serving(self.app))

                self.app.run_bg(work, label=f"Removing {name}",
                                done=lambda _: self._reload())

            self.app.push_screen(ConfirmScreen("\n".join(p.lines())), confirmed)

        self.app.run_bg(plan, label=f"Planning {name} removal", done=planned)

    def _reload(self) -> None:
        """Re-collect rows after an action changed the installs."""
        _refresh(self.app)
        self.app.run_bg(self._collect, label="Checking engines", done=self._fill,
                        quiet=True)

    def action_close(self) -> None:
        """Close the screen."""
        self.dismiss(None)
