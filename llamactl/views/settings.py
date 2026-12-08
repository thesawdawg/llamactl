"""SettingsView: llama.cpp folder, model folders, gateway, headroom, default intent, intent
levels, HF token."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.widget import Widget
from textual.validation import Function, Integer, Number
from textual.widgets import Button, Input, Label, Select, Static, Switch
from rich.text import Text

from .. import cfgedit, hf, intents, network
from ..gateway import chat_sections
from ..hardware import GiB, is_android
from ..intents import INTENTS
from ..theme import DEFAULT_THEME, THEMES
from ..screens.prompt import PromptScreen
from ..widgets.buttonbar import ButtonBar
from ..widgets.folders import FolderList
from ..widgets.llamadirs import LlamaDirSelect
from .base import BaseView
from .hf import TOKEN_HINT

LISTEN_OPTIONS = [("This machine (127.0.0.1)", network.LOCAL),
                  ("Local network (0.0.0.0)", network.LAN), ("Custom address", network.CUSTOM)]
TEXT_INPUTS = ("bin_dir", "gauge_interval", "headroom_pct", "gw_host", "gw_port", "gw_models_max",
               "gw_sleep_idle", "wsl_ram", "gw_metrics_exclude", "agent_download_gb")
CHAT_SELECTS = ("guide_model", "agent_model")     # selects listing the chat presets
KV_OPTIONS = [("KV never q8", intents.KV_NEVER), ("KV q8 if needed", intents.KV_IF_NEEDED),
              ("KV prefer q8", intents.KV_PREFER)]
SPILL_OPTIONS = [("GPU only", intents.SPILL_AVOID), ("may spill", intents.SPILL_ALLOW)]
LEVEL_INPUTS = (*intents.CTX_FIELDS, "slots")      # levels typed into an Input
RESTART_FIELDS = (("host", "host"), ("port", "port"), ("api_key", "API key"),
                  ("models_max", "models-max"))     # gateway settings that are command line options


class SettingsView(BaseView):
    """Form for the app's settings; saving applies them and reloads a running gateway."""

    BINDINGS = [Binding("ctrl+s", "save", "Save")]
    # The -narrow rules key off a class of the screen (an ancestor), so this CSS has to
    # stay unscoped.
    SCOPED_CSS = False
    DEFAULT_CSS = """
    SettingsView { height: 1fr; }
    #set_scroll { padding: 0 1; }
    #set_scroll .section { text-style: bold; margin-top: 1; color: $accent; width: 1fr; }
    #set_scroll .row { height: auto; }
    #set_scroll .lbl { width: 28; padding: 0 1 0 0; }
    #set_scroll .row Input { width: 1fr; max-width: 50; }
    #set_scroll .row Select { width: 1fr; max-width: 50; }
    #set_scroll .hint { color: $text-muted; text-style: italic; padding: 0 1; width: auto; }
    #set_scroll .row Button { margin-left: 1; }
    #set_scroll .row Input.lvl { width: 9; max-width: 9; margin-right: 1; }
    #set_scroll .row Select.lvl { width: 18; max-width: 18; margin-right: 1; }
    #set_scroll .lvl_head { color: $text-muted; width: 9; margin-right: 1; }
    #wsl_row { display: none; }
    #gw_urls { height: auto; margin-left: 28; padding: 0 1; }
    #set_buttons { margin: 0 1; }
    #set_msg { height: auto; padding: 0 1; }
    .-narrow #set_scroll .row { layout: vertical; }
    .-narrow #set_scroll .lbl { width: 1fr; padding: 0; }
    .-narrow #set_scroll .row Button { margin-left: 0; }
    .-narrow #gw_urls { margin-left: 0; }
    """

    def compose(self) -> ComposeResult:
        """The settings form: label, control and hint per row."""
        cfg = self.app.cfg
        self._saved_android = cfg.android_optimizations
        g = cfg.gateway
        intent_keys = [i.key for i in INTENTS]

        def row(label: str, widget: Widget, hint: str = "") -> Horizontal:
            """A label on the left, the control on the right, an optional hint after it."""
            kids: list[Widget] = [Label(label, classes="lbl"), widget]
            if hint:
                kids.append(Label(hint, classes="hint"))
            return Horizontal(*kids, classes="row")

        with VerticalScroll(id="set_scroll"):
            yield Label("Appearance", classes="section")
            yield row("Colour theme", Select(
                [("Signal  high contrast", "signal"), ("Soft  warmer, lower glare", "soft")],
                allow_blank=False, id="theme", compact=True,
                value=cfg.theme if cfg.theme in THEMES else DEFAULT_THEME),
                "easier on the eyes for long reading; applies when saved")
            yield Label("llama.cpp", classes="section")
            yield row("Bin dir", Input(cfg.bin_dir, id="bin_dir", compact=True, validators=[
                Function(self._bin_ok, "needs llama-server inside")]), "folder holding llama-server")
            yield row("Detected builds", LlamaDirSelect("bin_dir", lambda: self.app.cfg.bin_dir,
                                                        id="bin_found"),
                      "fills the folder above")
            yield Label("Agent", classes="section")
            yield Static("llamactl-agent (tab 7) answers questions about llamactl and fixes "
                         "problems. It uses a model the gateway serves.", classes="hint",
                         markup=False)
            yield row("Agent model", Select(
                self._chat_options(cfg.agent.model), allow_blank=False, id="agent_model",
                compact=True, value=cfg.agent.model),
                "chat preset the agent talks to (Off disables it)")
            yield row("SearXNG address", Input(cfg.agent.searxng_url, id="agent_searxng",
                                               compact=True, placeholder="empty = DuckDuckGo"),
                      "your own search instance, optional")
            yield row("GitHub token", Input(cfg.agent.github_token, id="agent_github",
                                            password=True, compact=True),
                      "optional; raises GitHub's rate limit")
            yield row("Large download (GB)", Input(
                f"{cfg.agent.large_download_gb:g}", id="agent_download_gb", compact=True,
                validators=[Number(minimum=0.1)]), "downloads above this ask twice")
            yield Label("Model folders (scanned recursively for .gguf; Delete removes the "
                        "highlighted one)", classes="section")
            yield FolderList(cfg.model_dirs)
            yield Label("Serving", classes="section")
            yield Static("Defaults seed future plans. Existing model presets keep their saved "
                         "settings; review a plan to update them.", classes="hint", markup=False)
            yield row("Default intent", Select(
                [(i.label, i.key) for i in INTENTS], allow_blank=False, id="default_intent",
                compact=True, value=cfg.default_intent if cfg.default_intent in intent_keys
                else "chat"), "used when you do not pick one")
            yield row("Tuning guide model", Select(
                self._chat_options(cfg.guide.model), allow_blank=False, id="guide_model",
                compact=True, value=cfg.guide.model),
                "chat preset the tune asks for starting settings")
            yield from self._level_rows()
            yield Label("Gateway", classes="section")
            yield Static("Connection, capacity and idle changes apply after stopping and "
                         "starting the gateway. Model slots are configured per preset.",
                         classes="hint", markup=False)
            mode = network.bind_mode(g.host)
            yield row("Listen on", Select(
                LISTEN_OPTIONS, allow_blank=False, id="gw_listen", compact=True, value=mode),
                "who can connect")
            yield row("Custom address", Input(
                g.host, id="gw_host", compact=True, disabled=mode != network.CUSTOM,
                validators=[Function(lambda v: bool(v.strip()) and " " not in v.strip(),
                                     "a host name or address")]), "only for Custom")
            yield row("Port", Input(str(g.port), id="gw_port", compact=True,
                                    validators=[Integer(minimum=1, maximum=65535)]))
            yield Horizontal(
                Label("API key", classes="lbl"),
                Input(g.api_key, id="gw_api_key", password=True, compact=True),
                Button("Generate", id="gw_gen_key", compact=True),
                Label("Bearer token; empty = none", classes="hint"), classes="row")
            yield Static("", id="gw_urls")
            yield row("Models loaded at once", Input(str(g.models_max), id="gw_models_max",
                                                     compact=True,
                                                     validators=[Integer(minimum=1)]),
                      "more resident models share VRAM/RAM; does not add request slots")
            yield row("Unload after idle seconds", Input(str(g.sleep_idle), id="gw_sleep_idle",
                                                         compact=True,
                                                         validators=[Integer(minimum=0)]),
                      "0 = never; unloading frees memory, next use pays loading time")
            yield row("Start gateway on launch", Switch(g.autostart, id="gw_autostart"))
            yield Label("Metrics", classes="section")
            yield Static("Recorded per gateway request; `llamactl stats` reports it. "
                         "Changes apply live, without restarting the gateway.",
                         classes="hint", markup=False)
            yield row("Record request metrics", Switch(g.metrics, id="gw_metrics"),
                      "endpoint, model, timings and token counts per request")
            yield row("Attribute users", Switch(g.metrics_users, id="gw_metrics_users"),
                      "off = count requests without user or peer identity")
            yield row("Exclude routes", Input(g.metrics_exclude, id="gw_metrics_exclude",
                                              compact=True, validators=[Function(
                                                  self._exclude_ok,
                                                  "endpoint names or /path-prefixes")]),
                      "endpoints (health, models, ...) or /path-prefixes, comma-separated")
            yield Label("Planning and display", classes="section")
            if is_android():
                yield row("Android optimizations", Switch(cfg.android_optimizations,
                                                          id="android_optimize"),
                          "4K chat/speed defaults, mobile thread tuning and shared RAM checks. "
                          "Turn on and save to enable. Restart the gateway for RAM checks.")
            yield row("VRAM headroom (%)", Input(str(cfg.headroom_pct), id="headroom_pct",
                                                 compact=True, validators=[
                Integer(minimum=0, maximum=50)]),
                      "future plans/tunes; lower = more space, less reserve (min 512 MiB)")
            yield row("Gauge interval (s)", Input(str(cfg.gauge_interval), id="gauge_interval",
                                                  compact=True, validators=[Number(minimum=1)]),
                      "applies on the next start")
            yield Horizontal(
                Label("Windows RAM (GiB)", classes="lbl"),
                Input(str(cfg.wsl_windows_ram // GiB) if cfg.wsl_windows_ram else "",
                      id="wsl_ram", compact=True, validators=[Function(
                          lambda v: v.strip() == "" or v.strip().isdigit(),
                          "a whole number of GiB")]),
                Label("GiB Windows has; advice only, does not resize WSL; 0/empty = unknown",
                      classes="hint"),
                classes="row", id="wsl_row")
            yield Label("Hugging Face", classes="section")
            yield row("Access token", Button("Set token", id="set_token", compact=True))
        with ButtonBar(id="set_buttons", classes="-docked"):
            yield Button("Save (Ctrl+S)", id="save", variant="primary")
            yield Button("Edit default profile", id="edit_default")
            yield Button("Run setup again", id="run_setup")
        yield Static("", id="set_msg")

    def _level_rows(self) -> ComposeResult:
        """The "Intent levels" section: context sizes, slots and policies per intent."""
        yield Label("Intent levels", classes="section")
        yield Static("What each intent plans for on this machine, per slot: tokens, 32k or "
                     "'trained'. Bigger GPUs afford larger targets; affects future plans only.",
                     classes="hint", markup=False)
        yield Horizontal(Label("", classes="lbl"),
                         *(Label(h, classes="lvl_head") for h in ("min", "target", "max", "slots")),
                         classes="row")
        current = cfgedit.levels(self.app.cfg)
        ctx_ok = Function(self._ctx_ok, "tokens, 32k or trained")
        for intent in intents.editable():
            lv = current[intent.key]
            boxes: list[Widget] = [
                Input(intents.format_ctx(lv[f]), id=f"lvl_{intent.key}_{f}", classes="lvl",
                      compact=True, validators=[ctx_ok]) for f in intents.CTX_FIELDS]
            boxes.append(Input(str(lv["slots"]), id=f"lvl_{intent.key}_slots", classes="lvl",
                               compact=True, validators=[Integer(minimum=1, maximum=64)]))
            boxes.append(Select(KV_OPTIONS, allow_blank=False, compact=True, classes="lvl",
                                id=f"lvl_{intent.key}_kv_quant", value=lv["kv_quant"]))
            boxes.append(Select(SPILL_OPTIONS, allow_blank=False, compact=True, classes="lvl",
                                id=f"lvl_{intent.key}_spill", value=lv["spill"]))
            yield Horizontal(Label(intent.label, classes="lbl"), *boxes, classes="row")
        yield Horizontal(Label("", classes="lbl"),
                         Button("Reset to built-in levels", id="lvl_reset", compact=True),
                         classes="row")

    @staticmethod
    def _ctx_ok(value: str) -> bool:
        """True when the text is a context size `intents.parse_ctx` accepts."""
        try:
            intents.parse_ctx(value)
        except ValueError:
            return False
        return True

    def _form_levels(self) -> dict[str, dict[str, Any]]:
        """The intent levels the form describes, keeping only those that differ from built-in.

        Returns:
            {intent key: {level field: value}} for ``Config.intent_levels``.

        Raises:
            ValueError: When a box does not parse or an intent's sizes are out of order.
        """
        out: dict[str, dict[str, Any]] = {}
        for base in intents.editable():
            levels: dict[str, Any] = {}
            for name in intents.LEVEL_FIELDS:
                widget_id = f"#lvl_{base.key}_{name}"
                if name in LEVEL_INPUTS:
                    text = self.query_one(widget_id, Input).value
                    value: Any = int(text) if name == "slots" else intents.parse_ctx(text)
                else:
                    value = str(self.query_one(widget_id, Select).value)
                if value != getattr(base, name):
                    levels[name] = value
            intents.with_levels(base.key, levels)
            if levels:
                out[base.key] = levels
        return out

    def _show_levels(self, levels: dict[str, dict[str, Any]]) -> None:
        """Fill the level boxes from saved overrides (built-in values where none).

        Args:
            levels: Overrides as in ``Config.intent_levels``.
        """
        for base in intents.editable():
            intent = intents.with_levels(base.key, levels.get(base.key, {}))
            for name in intents.LEVEL_FIELDS:
                value = getattr(intent, name)
                if name in LEVEL_INPUTS:
                    self.query_one(f"#lvl_{base.key}_{name}", Input).value = (
                        str(value) if name == "slots" else intents.format_ctx(value))
                else:
                    self.query_one(f"#lvl_{base.key}_{name}", Select).value = value

    @on(Button.Pressed, "#lvl_reset")
    def _reset_levels(self) -> None:
        """Put the built-in levels in the form; saving makes them the host's levels again."""
        self._show_levels({})
        self._msg("Built-in intent levels restored in the form. Save to apply them.")

    def on_mount(self) -> None:
        """Show whether a token is set and where clients would connect; detect WSL for the
        Windows-RAM row off the UI thread."""
        self._token_state()
        self._refresh_urls()
        self.app.run_bg(network.wsl_mode, label="Checking WSL", group="wsl", exclusive=True,
                        done=self._wsl_known, quiet=True)

    def _chat_options(self, current: str) -> list[tuple[str | Text, str]]:
        """The choices of a chat-model select: off, each chat preset's served name, `current`.

        Args:
            current: The configured name, kept as a choice even when no preset serves it
                (e.g. an engine-prefixed route set with ``llamactl config``).

        Returns:
            (label, served name) options; "" is off.
        """
        options: list[tuple[str | Text, str]] = [("Off", "")]
        for name, preset in chat_sections(self.app.cfg, self.app.infos.get):
            options.append((Text(name) + Text(f"  {preset} preset", style="dim"), name))
        if current and current not in {value for _, value in options}:
            options.append((Text(current) + Text("  not a local preset", style="yellow"),
                            current))
        return options

    def _refresh_guide(self) -> None:
        """Rebuild the chat-model choices from the current presets, keeping each selection."""
        for sid in CHAT_SELECTS:
            try:
                select = self.query_one(f"#{sid}", Select)
            except NoMatches:
                return                                  # not composed yet
            current = str(select.value)
            select.set_options(self._chat_options(current))
            select.value = current

    def on_activate(self) -> None:
        """Presets and installs may have changed since the form was built: refresh the guide
        choices and the detected llama.cpp builds."""
        self._refresh_guide()
        self.query_one("#bin_found", LlamaDirSelect).detect()
        super().on_activate()

    def on_config_changed(self) -> None:
        """Reflect a saved Android choice made outside this form, including setup."""
        value = self.app.cfg.android_optimizations
        if value != getattr(self, "_saved_android", value):
            self._saved_android = value
            try:
                self.query_one("#android_optimize", Switch).value = value
            except NoMatches:
                pass

    def on_scan_done(self) -> None:
        """Every model header is read: decision and embedding models drop out of the guide."""
        self._refresh_guide()

    def on_presets_changed(self, paths: Iterable[str]) -> None:
        """A preset was added, renamed or removed: refresh the guide choices.

        Args:
            paths: Models whose presets changed (unused: every choice is rebuilt).
        """
        self._refresh_guide()

    def _wsl_known(self, mode: str | None) -> None:
        """WSL detection finished: the Windows-RAM row only makes sense under WSL."""
        self.query_one("#wsl_row").display = mode is not None

    def focus_primary(self) -> None:
        """Focus the first field."""
        self.query_one("#bin_dir", Input).focus()

    def _form_host(self) -> str:
        """The listen address the form currently describes."""
        mode = str(self.query_one("#gw_listen", Select).value)
        return network.host_for(mode, self.query_one("#gw_host", Input).value)

    def _refresh_urls(self) -> None:
        """Show where clients would connect, whether that needs a key, and what WSL needs."""
        host = self._form_host()
        port_text = self.query_one("#gw_port", Input).value.strip()
        port = int(port_text) if port_text.isdigit() and 0 < int(port_text) < 65536 \
            else self.app.cfg.gateway.port
        key = self.query_one("#gw_api_key", Input).value
        t = Text("Clients connect to  " + "  ".join(
            f"{u}/v1" for u in network.client_urls(host, port)))
        if warning := network.key_warning(host, key):
            t.append(f"\n! {warning}", style="yellow")
        for note in network.exposure_notes(host):
            t.append(f"\n{note}", style="dim")
        self.query_one("#gw_urls", Static).update(t)

    @on(Select.Changed, "#gw_listen")
    def _listen_changed(self) -> None:
        """Another bind mode: the Custom address is editable only for Custom."""
        mode = str(self.query_one("#gw_listen", Select).value)
        box = self.query_one("#gw_host", Input)
        if mode == network.CUSTOM:
            box.disabled = False
        else:
            box.disabled = True
            box.value = network.host_for(mode)
        self._refresh_urls()

    @on(Input.Changed, "#gw_host, #gw_port, #gw_api_key")
    def _network_input_changed(self) -> None:
        """The address, port or key was edited: redraw the URL line."""
        self._refresh_urls()

    @on(Button.Pressed, "#gw_gen_key")
    def _generate_key(self) -> None:
        """Fill the API key with a new random one, shown (not hidden) and copied once."""
        key = network.new_api_key()
        box = self.query_one("#gw_api_key", Input)
        box.password = False
        box.value = key
        self.app.copy_to_clipboard(key)
        self._msg("Generated an API key and copied it. Save to apply it; clients send it as "
                  "a Bearer token.")

    @staticmethod
    def _bin_ok(value: str) -> bool:
        """True when the dir contains a llama-server executable."""
        return (Path(value).expanduser() / "llama-server").exists()

    @staticmethod
    def _exclude_ok(value: str) -> bool:
        """True when every entry is an endpoint name or a ``/path-prefix``."""
        try:
            cfgedit._exclude(value)
        except ValueError:
            return False
        return True

    def _token_state(self) -> None:
        """Label the token button with whether a token exists."""
        self.query_one("#set_token", Button).label = (
            "Change token (set)" if hf.load_token() else "Set token (none yet)")

    def _msg(self, text: str) -> None:
        """Show a message under the form and in the status bar."""
        self.query_one("#set_msg", Static).update(text)
        self.say(text)

    @on(Button.Pressed, "#set_token")
    def _set_token(self) -> None:
        """Ask for the Hugging Face token."""
        def done(res: str | None) -> None:
            if res is not None:
                hf.save_token(res)
                self._token_state()

        self.app.push_screen(PromptScreen("Hugging Face access token", TOKEN_HINT,
                                          hf.load_token() or "", password=True), done)

    @on(Button.Pressed, "#run_setup")
    def _run_setup(self) -> None:
        """Open the guided first-run setup again."""
        self.app.show_onboarding()

    @on(Button.Pressed, "#edit_default")
    def _edit_default(self) -> None:
        """Open the default profile editor (Models view)."""
        self.app.views["models"].action_edit_default()          # type: ignore[attr-defined]

    def _fields_valid(self) -> bool:
        """True when every text field validates."""
        return all(self.query_one(f"#{i}", Input).is_valid for i in TEXT_INPUTS) and \
            all(box.is_valid for box in self.query("Input.lvl").results(Input))

    def action_save(self) -> None:
        """Validate, apply, write the config, then rescan and reload the gateway presets."""
        if not self._fields_valid():
            return self._msg("Fix the invalid fields first.")
        try:
            levels = self._form_levels()
        except ValueError as e:
            return self._msg(f"Intent levels: {e}")
        a = self.app
        cfg, g = a.cfg, a.cfg.gateway
        android_before = cfg.android_optimizations
        before = (cfg.bin_dir, list(cfg.model_dirs), cfg.headroom_pct, g.host, g.port, g.api_key,
                  g.models_max)
        cfg.bin_dir = self.query_one("#bin_dir", Input).value.strip()
        cfg.model_dirs = self.query_one(FolderList).dirs()
        cfg.gauge_interval = float(self.query_one("#gauge_interval", Input).value)
        cfg.headroom_pct = int(self.query_one("#headroom_pct", Input).value)
        if is_android():
            cfg.android_optimizations = self.query_one("#android_optimize", Switch).value
        cfg.default_intent = str(self.query_one("#default_intent", Select).value)
        cfg.guide.model = str(self.query_one("#guide_model", Select).value)
        cfg.agent.model = str(self.query_one("#agent_model", Select).value)
        cfg.agent.searxng_url = self.query_one("#agent_searxng", Input).value.strip()
        cfg.agent.github_token = self.query_one("#agent_github", Input).value.strip()
        cfg.agent.large_download_gb = float(self.query_one("#agent_download_gb", Input).value)
        cfg.theme = str(self.query_one("#theme", Select).value)
        cfg.intent_levels = levels
        cfg.apply_levels()
        g.host = self._form_host()
        g.port = int(self.query_one("#gw_port", Input).value)
        g.api_key = self.query_one("#gw_api_key", Input).value
        g.models_max = int(self.query_one("#gw_models_max", Input).value)
        g.sleep_idle = int(self.query_one("#gw_sleep_idle", Input).value)
        g.autostart = self.query_one("#gw_autostart", Switch).value
        g.metrics = self.query_one("#gw_metrics", Switch).value
        g.metrics_users = self.query_one("#gw_metrics_users", Switch).value
        g.metrics_exclude = self.query_one("#gw_metrics_exclude", Input).value.strip()
        if self.query_one("#wsl_row").display:
            wsl_raw = self.query_one("#wsl_ram", Input).value.strip()
            gib = int(wsl_raw) if wsl_raw.isdigit() else 0
            cfg.wsl_windows_ram = gib * GiB if gib else 0   # 0/empty = unknown, do not re-ask
        try:
            cfg.save()
        except OSError as e:
            return a.fail(f"cannot save the config: {e}")
        if cfg.bin_dir != before[0]:
            a.detect_build()
            a.poll_host()
        if cfg.model_dirs != before[1]:
            a.rescan()
        a.apply_theme()
        a.config_changed()
        a.presets_changed(save=False)               # rewrite the preset file, reload a running gateway
        after = (g.host, g.port, g.api_key, g.models_max)
        changed = [label for (_, label), old, new in zip(RESTART_FIELDS, before[3:], after)
                   if old != new]
        if android_before != cfg.android_optimizations:
            changed.append("Android memory admission policy")
        if changed and a.gateway.running:
            self._msg(f"Settings saved. The gateway keeps its old {', '.join(changed)} until it "
                      "is restarted: stop it (d) and start it (u) in Home or Serving.")
        else:
            self._msg("Settings saved.")

    @on(Button.Pressed, "#save")
    def _save_button(self) -> None:
        """The Save button."""
        self.action_save()
