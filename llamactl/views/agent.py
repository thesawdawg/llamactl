"""AgentView: chat with llamactl-agent, with tool calls as collapsible cards."""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout

from rich.text import Text
from textual import on
from textual.binding import Binding
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Collapsible, Input, Select, Static

from .. import actions, hf
from ..agent import prompt, session as store
from ..agent.changes import Hands
from ..agent.loop import AgentLoop, Event, LoopResult
from ..agent.toolbox import Env, build_registry
from ..agent.tools import Tool, ToolError
from ..agent.web import Web
from ..screens.agent_approval import AgentApproval
from ..screens.agent_notice import AgentNotice
from ..screens.confirm import ConfirmScreen
from ..widgets.buttonbar import ButtonBar
from .base import BaseView

NEW_CHAT = ""                      # the Select value of an unsaved conversation
CARD_CHARS = 1500                  # tool output shown in a card; the model got all of it
TICK = 1.0                         # seconds between status line refreshes while it works


class AgentView(BaseView):
    """The agent tab: sessions, transcript, input and Stop / Continue.

    The model call and the tools run in a worker; every event is marshalled back to the UI
    thread. Changing tools wait for the user in `AgentApproval`; irreversible ones ask twice.
    """

    BINDINGS = [Binding("escape", "stop_run", "Stop", show=False)]
    SCOPED_CSS = False
    DEFAULT_CSS = """
    AgentView { height: 1fr; padding: 0 1; }
    #ag_head { height: auto; color: $text-muted; }
    #ag_bar { height: auto; margin: 1 0 0 0; }
    #ag_sessions { width: 1fr; max-width: 60; }
    #ag_bar Button { margin-left: 1; }
    #ag_log { height: 1fr; margin: 1 0; padding: 0 1; border: round $panel; }
    #ag_log .ag_user { margin: 1 0 0 0; color: $accent; text-style: bold; }
    #ag_log .ag_bot { margin: 1 0 0 0; max-width: 100; }
    #ag_log .ag_note { margin: 1 0 0 0; color: $text-muted; text-style: italic; }
    #ag_log .ag_err { margin: 1 0 0 0; color: $error; }
    #ag_log Collapsible { margin: 1 0 0 2; max-width: 100; padding: 0; border: none; }
    #ag_status { height: auto; color: $text-muted; }
    #ag_input_row { height: auto; }
    #ag_input { width: 1fr; }
    #ag_buttons { margin-top: 1; }
    """

    def __init__(self) -> None:
        super().__init__()
        self.session = store.Session()
        self.cancel = threading.Event()
        self.running = False
        self.limited = False                    # the last run stopped at the step cap
        self._t0 = 0.0
        self._phase = ""
        self._cards: dict[str, Static] = {}     # call id -> the card's output widget
        self._worker = None

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("", id="ag_head", markup=False)
            with Horizontal(id="ag_bar"):
                yield Select([("New chat", NEW_CHAT)], allow_blank=False, id="ag_sessions",
                             compact=True, value=NEW_CHAT)
                yield Button("New", id="ag_new", compact=True)
                yield Button("Delete chat", id="ag_delete", compact=True)
            yield VerticalScroll(id="ag_log")
            yield Static("", id="ag_status", markup=False)
            with Horizontal(id="ag_input_row"):
                yield Input(placeholder="Ask about llamactl, an engine, a model or an error...",
                            id="ag_input")
            with ButtonBar(id="ag_buttons"):
                yield Button("Send", id="ag_send", variant="primary")
                yield Button("Stop", id="ag_stop", variant="warning")
                yield Button("Continue", id="ag_continue")

    def on_mount(self) -> None:
        """Start the status ticker and draw the empty state."""
        self.set_interval(TICK, self._tick)
        self._draw()

    # -- state ---------------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        """The agent has a model configured."""
        return bool(self.app.cfg.agent.model.strip())

    def _draw(self) -> None:
        """Header, buttons and input for the current state."""
        a = self.app.cfg.agent
        self.query_one("#ag_head", Static).update(
            f"llamactl-agent  model: {a.model}  (asks before it changes anything)"
            if a.model else "llamactl-agent is off. Choose an Agent model in Settings.")
        self.query_one("#ag_input", Input).disabled = not self.enabled or self.running
        self.query_one("#ag_send").display = not self.running
        self.query_one("#ag_stop").display = self.running
        self.query_one("#ag_continue").display = self.limited and not self.running
        self.query_one("#ag_send", Button).disabled = not self.enabled
        self.query_one("#ag_buttons", ButtonBar).reflow()

    def _tick(self) -> None:
        """Refresh the working line while a run is in flight."""
        if self.running:
            self.query_one("#ag_status", Static).update(
                f"{self._phase or 'thinking'}  ({time.monotonic() - self._t0:.0f} s)")

    def on_activate(self) -> None:
        """Count the visit, show the disclaimer, then focus the input."""
        a = self.app.cfg.agent
        a.opened += 1
        try:
            self.app.cfg.save()
        except OSError:
            pass                                  # the counter is a joke, never an error
        self._sessions()
        self._draw()
        self.app.push_screen(AgentNotice(a.opened), lambda _: self.focus_primary())

    def ask_about(self, failure: str) -> None:
        """Put a question about the last failure in the input, ready to send.

        Args:
            failure: The error text; empty when nothing has failed.
        """
        inp = self.query_one("#ag_input", Input)
        if failure and not self.running and not inp.value:
            inp.value = f"This failed: {failure}. What is wrong, and how do I fix it?"

    def on_config_changed(self) -> None:
        """The agent model may have changed."""
        self._draw()

    def focus_primary(self) -> None:
        """Focus the input."""
        inp = self.query_one("#ag_input", Input)
        if not inp.disabled:
            inp.focus()

    # -- sessions ------------------------------------------------------------------------

    def _sessions(self) -> None:
        """Rebuild the session list, keeping the open one selected."""
        options = [("New chat", NEW_CHAT)] + [(t, i) for i, t in store.listing()]
        select = self.query_one("#ag_sessions", Select)
        saved = self.session.id if any(i == self.session.id for _, i in options) else NEW_CHAT
        with self.prevent(Select.Changed):
            select.set_options(options)
            select.value = saved

    def _new(self) -> None:
        """Start an empty conversation."""
        if self.running:
            return self.say("Stop the agent before changing conversations.")
        self.session, self.limited = store.Session(), False
        self._render_all()
        self._sessions()
        self._draw()
        self.focus_primary()

    @on(Button.Pressed, "#ag_new")
    def _new_pressed(self) -> None:
        self._new()

    @on(Select.Changed, "#ag_sessions")
    def _open(self, event: Select.Changed) -> None:
        """Open the picked saved conversation."""
        if self.running:
            return
        if event.value in (NEW_CHAT, Select.NULL):
            return self._new() if self.session.messages else None
        loaded = store.load(str(event.value))
        if loaded is not None:
            self.session, self.limited = loaded, False
            self._render_all()
            self._draw()

    @on(Button.Pressed, "#ag_delete")
    def _delete(self) -> None:
        """Delete the open conversation after a confirmation."""
        if not self.session.messages:
            return self.say("Nothing to delete.")

        def done(yes: bool | None) -> None:
            if yes:
                store.delete(self.session.id)
                self._new()
        self.app.push_screen(ConfirmScreen(f"Delete this conversation?\n{self.session.title}"),
                             done)

    # -- transcript ----------------------------------------------------------------------

    @property
    def log(self) -> VerticalScroll:
        """The transcript pane."""
        return self.query_one("#ag_log", VerticalScroll)

    def _add(self, widget: Static | Collapsible) -> None:
        """Append a block and keep the end in view."""
        self.log.mount(widget)
        self.log.scroll_end(animate=False)

    def _line(self, text: str, kind: str) -> None:
        self._add(Static(Text(text), classes=f"ag_{kind}"))

    def _card(self, call_id: str, title: str, body: str) -> None:
        """A collapsed tool card; its output widget is remembered for the result."""
        out = Static(Text(body[:CARD_CHARS]), markup=False)
        self._cards[call_id] = out
        self._add(Collapsible(out, title=title, collapsed=True))

    def _render_all(self) -> None:
        """Draw the saved transcript from the stored messages."""
        self.log.remove_children()
        self._cards.clear()
        results = {m.get("tool_call_id"): str(m.get("content", ""))
                   for m in self.session.messages if m.get("role") == "tool"}
        for m in self.session.messages:
            role, text = m.get("role"), str(m.get("content") or "")
            if role == "user":
                self._line("You: " + text, "user")
            elif role == "assistant":
                if text:
                    self._line(text, "bot")
                for c in m.get("tool_calls") or []:
                    fn = c.get("function", {})
                    self._card(str(c.get("id")), f"{fn.get('name')}({fn.get('arguments', '')})",
                               results.get(c.get("id"), ""))

    # -- running -------------------------------------------------------------------------

    @on(Input.Submitted, "#ag_input")
    @on(Button.Pressed, "#ag_send")
    def _send(self) -> None:
        """Send the typed question."""
        inp = self.query_one("#ag_input", Input)
        text = inp.value.strip()
        if not text or self.running or not self.enabled:
            return
        inp.value = ""
        s = self.session
        if not s.messages:
            s.messages = prompt.opening(self._env(), screen=self.app.last_view,
                                        last_error=self.app._last_failure)
        s.messages.append({"role": "user", "content": text})
        s.retitle()
        self._line("You: " + text, "user")
        self._start()

    @on(Button.Pressed, "#ag_continue")
    def _continue(self) -> None:
        """Go on after the step cap."""
        if not self.running:
            self._start()

    def action_stop_run(self) -> None:
        """Esc cancels a run in flight."""
        if self.running:
            self._stop()

    @on(Button.Pressed, "#ag_stop")
    def _stop(self) -> None:
        """Cancel the run; results arriving later are dropped."""
        self.cancel.set()
        if self._worker is not None:
            self._worker.cancel()
        self.running = False
        self.query_one("#ag_status", Static).update("stopped")
        self._draw()
        self.focus_primary()

    def _env(self) -> Env:
        """The tools' view of the running app."""
        app, cfg = self.app, self.app.cfg
        return Env(cfg=lambda: app.cfg, host=lambda: app.host, build=lambda: app.build,
                   support=app.support,
                   web=Web(cfg.agent.github_token, cfg.agent.searxng_url, hf.load_token()),
                   info_of=app.infos.get, models=lambda: app.models,
                   alias_of=app.alias_of, calibration=lambda: app.calibration)

    def _start(self) -> None:
        """Run the loop in a worker on a copy of the transcript."""
        self.running, self.limited = True, False
        self.cancel = cancel = threading.Event()
        self._t0, self._phase = time.monotonic(), "thinking"
        self._draw()
        app, messages = self.app, list(self.session.messages)
        env = self._env()

        def work() -> tuple[LoopResult, list[dict]]:
            chat = actions.agent_chat(app.cfg, app.gateway)
            registry = build_registry(env, Hands(app, cancel))
            loop = AgentLoop(chat, registry, cancel=cancel,
                             approve=lambda t, a: self._ask(t, a, cancel, final=False),
                             confirm=lambda t, a: self._ask(t, a, cancel, final=True),
                             on_event=lambda e: app.ui(self._event, e))
            return loop.run(messages), messages

        self._worker = app.run_bg(work, label="Asking llamactl-agent", group="agent",
                                  exclusive=True, quiet=True, done=self._finished,
                                  failed=self._failed)

    def _ask(self, tool: Tool, args: dict, cancel: threading.Event, *, final: bool) -> bool:
        """Block the worker until the user answers an approval prompt.

        Args:
            tool: The changing tool.
            args: Its validated arguments.
            cancel: The run's stop flag; a stopped run counts as a no.
            final: The second, type-the-word confirmation of an irreversible change.

        Returns:
            True only when the user approved.
        """
        try:
            detail = tool.preview(args) if tool.preview is not None else ""
        except ToolError as e:
            detail = f"(could not preview: {e})"
        word = (tool.target(args) if tool.target is not None else tool.name) if final else None
        answer: Future[bool] = Future()
        self.app.ui(lambda: self.app.push_screen(
            AgentApproval(tool.describe(args), detail, word), answer.set_result))
        while not cancel.is_set():
            try:
                return bool(answer.result(timeout=0.2))
            except FutureTimeout:
                continue
        return False

    def _event(self, e: Event) -> None:
        """Show one loop event as it happens (UI thread)."""
        if not self.running:
            return
        if e.kind == "assistant":
            self._line(e.text, "bot")
            self._phase = "thinking"
        elif e.kind == "call":
            self._phase = f"running {e.tool}"
            self._card(e.id, e.text, "running...")
        elif e.kind in ("result", "denied"):
            self._phase = "thinking"
            if (out := self._cards.get(e.id)) is not None:
                out.update(Text(e.text[:CARD_CHARS]))
        elif e.kind == "mode":
            self._line(e.text, "note")
        elif e.kind == "limit":
            self._phase = "paused"

    def _finished(self, outcome: tuple[LoopResult, list[dict]]) -> None:
        """The run ended: keep the transcript, save it, show what is left to do."""
        result, messages = outcome
        self.running = False
        self.session.messages = messages
        self.limited = result.state == "limit"
        if result.state == "failed":
            self._line(f"The agent stopped: {result.error}", "err")
        elif result.state == "limit":
            self._line("Step limit reached. Press Continue to let it keep going.", "note")
        try:
            store.save(self.session)
        except OSError as e:
            self.app.fail(f"cannot save the conversation: {e}")
        self.query_one("#ag_status", Static).update("")
        self._sessions()
        self._draw()
        self.focus_primary()

    def _failed(self, error: Exception) -> None:
        """The worker raised (gateway down, model not loaded): say so in the transcript."""
        self.running = False
        self._line(str(error), "err")
        try:
            store.save(self.session)                  # keep the question that was asked
        except OSError:
            pass
        self.query_one("#ag_status", Static).update("")
        self._draw()
        self.focus_primary()
