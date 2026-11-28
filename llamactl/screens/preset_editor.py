"""PresetEditor: full-screen editor for one preset (or the default profile) with live impact."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import Screen
from textual.widgets import Button, Collapsible, Footer, Header, Label, Select, Static

from .. import actions, schema
from ..adapters import Choice, drafts_for, loras_for, projectors_for, resolve_loras
from ..calibration import Calibration
from ..command import build_command, command_string, effective_profile, extra_setting_overrides, fit_conflict
from ..config import Config, Profile
from ..fmt import human
from ..gguf import ModelInfo, tensor_table
from ..goals import TuningGoals
from ..guidance import context_guidance, launch_guidance
from ..hardware import Host
from ..intents import Intent
from ..placement import cpu_bytes, parse_overrides
from ..planner import (estimate_budget, expert_ram_bytes, gpu_limit, placeholder_info,
                      verdict, verdict_label)
from ..planner import Budget
from ..schema import Group
from ..widgets import layout
from ..widgets.budget import BudgetPanel
from ..widgets.buttonbar import ButtonBar
from ..widgets.field import SettingField
from ..optimal import Recommendation
from .help import GuideScreen, HelpPanel
from .optimal import OptimalScreen

Options = Callable[[list[str], ModelInfo | None, Host], list[tuple[Text, str]]]
"""Lists a picker's (label, value) options from the model dirs, the model and the host; runs
in a worker thread."""


@dataclass(frozen=True)
class Picker:
    """A drop-down under one setting field that fills it.

    Attributes:
        key: The setting it fills.
        id: The Select's widget id.
        prompt: Shown while it has options.
        empty: Shown (disabled) when it has none.
        options: Lists the options.
        combine: The new field value from (current value, picked value, model info); raises
            ValueError to refuse the pick. None replaces the value with the picked one.
        needs_model: Shown only when a model is edited (not for the default profile).
    """

    key: str
    id: str
    prompt: str
    empty: str
    options: Options
    combine: Callable[[str, str, ModelInfo | None], str] | None = None
    needs_model: bool = True


def choice_label(choice: Choice, mark: str) -> Text:
    """A file option: file name, then size and folder dimmed, then its tags.

    Args:
        choice: The local file.
        mark: Tag for a choice that belongs to the model.

    Returns:
        The option label.
    """
    folder = str(choice.path.parent).replace(str(Path.home()), "~", 1)
    label = Text(choice.path.name)
    label.append(f"  {human(choice.size)} \u00b7 {folder}", style="dim")
    if choice.match and mark:
        label.append(f"  \u2605 {mark}", style="green")
    if choice.note:
        label.append(f"  {choice.note}", style="yellow")
    return label


def files(find: Callable[[list[str], ModelInfo], list[Choice]], mark: str = "") -> Options:
    """Options of local files found for the model.

    Args:
        find: Lists the files that fit a model (`adapters.*_for`).
        mark: Tag for a file that belongs to the model.

    Returns:
        The options function.
    """
    def options(dirs: list[str], info: ModelInfo | None, host: Host) -> list[tuple[Text, str]]:
        return [(choice_label(c, mark), str(c.path)) for c in find(dirs, info)] if info else []
    return options


def devices(dirs: list[str], info: ModelInfo | None, host: Host) -> list[tuple[Text, str]]:
    """Options of the host's offload devices, then "none" (CPU only); empty without a GPU.

    Args:
        dirs: Unused (the `Options` signature).
        info: Unused.
        host: Host snapshot.

    Returns:
        (label, device id) options.
    """
    if not host.gpus:
        return []
    out = [(Text(d.id) + Text(f"  {d.name} \u00b7 {human(d.total)}", style="dim"), d.id)
           for d in host.gpus]
    return out + [(Text("none") + Text("  CPU only", style="dim"), "none")]


def add_lora(current: str, picked: str, info: ModelInfo | None) -> str:
    """Append a picked adapter to the LoRA list, validated against the base.

    Args:
        current: The field's adapter list.
        picked: The picked adapter path.
        info: The base model.

    Returns:
        The validated list with explicit scales.

    Raises:
        ValueError: The adapter is unreadable, repeated or made for another architecture.
    """
    return resolve_loras(",".join(filter(None, (current, picked))),
                         info.architecture if info else "")


def add_device(current: str, picked: str, info: ModelInfo | None) -> str:
    """Append a picked device to the device list; "none" replaces it (CPU only).

    Args:
        current: The field's comma-separated device ids.
        picked: The picked device id or "none".
        info: Unused.

    Returns:
        The new list.

    Raises:
        ValueError: The device is already listed.
    """
    if picked == "none":
        return "none"
    listed = [d.strip() for d in current.split(",") if d.strip() and d.strip() != "none"]
    if picked in listed:
        raise ValueError(f"{picked} is already listed")
    return ",".join([*listed, picked])


PICKERS: dict[str, Picker] = {p.key: p for p in (
    Picker("device", "pick_device", "Add a device (the order sets the split)",
           "No GPU detected: everything runs on the CPU", devices, add_device,
           needs_model=False),
    Picker("draft_model", "local_draft", "Choose a local draft model",
           "No smaller local model shares this vocabulary", files(drafts_for, "same family")),
    Picker("lora_scaled", "local_lora", "Add a local LoRA adapter",
           "No local LoRA adapter is made for this architecture", files(loras_for), add_lora),
    Picker("mmproj", "local_mmproj", "Choose a local projector",
           "No local projector fits this model", files(projectors_for, "same model")),
)}
"""Pickers by the setting they fill; each shows under its field when that field shows."""


GROUP_TITLES = {Group.MEMORY: "Memory & offload", Group.SAMPLING: "Sampling",
                Group.SERVER: "Server & API", Group.GENERAL: "Extra"}
DEBOUNCE = 0.15


class PresetEditor(Screen[Profile | None]):
    """Edit a preset's Profile: typed fields, live impacts, budget and command preview.

    Args:
        cfg: Global config (bin_dir for the preview command).
        prof: Profile to edit.
        host: Host snapshot.
        info: Parsed model metadata, or None for the default profile.
        title: Screen title.
        intent: The preset's intent: what "Apply plan" plans for. None uses the configured
            default intent that fits the model.
        apply_plan: Fill the fields from the plan once the editor opens (a preset that does not
            exist yet starts this way).
        calibration: Measured data correcting the estimates, or None.
        goals: Unsaved workspace goals used by Apply plan.
        save_label: Optional label for returning a draft to the tuning setup.

    Returns (via dismiss): the edited Profile on save, None on cancel. The caller stores it as
    a preset with ``source="edited"``; without a model (the default profile) there is no plan.
    """

    BINDINGS = [
        Binding("ctrl+s", "save", "Save"),
        Binding("escape", "cancel", "Cancel"),
        Binding("f2", "apply_plan", "Apply plan"),
        Binding("f1", "help", "Help"),
        Binding("R", "apply_plan", "Apply plan", show=False),
        Binding("ctrl+r", "reset_field", "Reset field"),
        Binding("question_mark", "help", "Help", show=False),
    ]
    HORIZONTAL_BREAKPOINTS = layout.HORIZONTAL_BREAKPOINTS
    VERTICAL_BREAKPOINTS = layout.VERTICAL_BREAKPOINTS
    CSS = """
    #editor { height: 1fr; }
    #fields { width: 3fr; padding: 0 1; }
    #side { width: 2fr; padding: 0 1; }
    #side > Static, #ot_preview, #ed_status {
        width: 100%; height: auto; text-wrap: wrap; text-overflow: fold;
    }
    #preview { border: round $primary; padding: 0 1; height: auto; }
    #preview:focus-within { border: round $accent; }
    #ed_status { height: auto; padding: 0 1; color: $text-muted; }
    PresetEditor.-narrow #editor { layout: vertical; }
    PresetEditor.-narrow #fields { width: 1fr; }
    PresetEditor.-narrow #side { width: 1fr; height: auto; max-height: 45%; }
    """

    def __init__(self, cfg: Config, prof: Profile, host: Host,
                 info: ModelInfo | None, title: str, *, intent: Intent | None = None,
                 apply_plan: bool = False, calibration: Calibration | None = None,
                 goals: TuningGoals | None = None, save_label: str | None = None,
                 engine: str = "llamacpp") -> None:
        super().__init__()
        self.cfg = cfg
        self.host = host
        self.info = info
        self.title_text = title
        self.intent = intent
        self.engine = engine
        self._apply_plan_on_open = apply_plan
        self.calibration = calibration
        self.goals = goals
        self.save_label = save_label
        self._original = prof
        self._draft = prof
        self.fields: dict[str, SettingField] = {}
        self.tensors: list[tuple[str, int]] | None = None   # tensor table, read in a worker
        self._tensor_err = ""                               # why that read failed

    def _moe(self) -> bool:
        """True when the edited model is a MoE model."""
        return self.info is not None and self.info.expert_count > 0

    def _disabled_reason(self, s: schema.Setting) -> str:
        """Why a field is disabled for this model/host, or ''."""
        if self.info is None and s.key == "lora_scaled":
            return "select a base model to attach a LoRA"
        if self.info is not None:
            if self.info.is_decision and s.group == Group.SAMPLING:
                return "native decision probabilities use the model's head calibration, not text sampling"
            if s.key in ("n_cpu_moe", "override_tensor") and self.info.expert_count == 0:
                return "not a MoE model"
        if s.key == "tensor_split" and len(self.host.gpus) < 2:
            return "only one GPU"
        return ""

    def compose(self) -> ComposeResult:
        """Grouped setting fields on the left; budget, command and buttons on the right."""
        yield Header()
        with Horizontal(id="editor"):
            with VerticalScroll(id="fields"):
                for group in Group:
                    with Collapsible(title=GROUP_TITLES[group],
                                     collapsed=(group != Group.MEMORY)):
                        for s in (s for s in schema.for_group(group)
                                  if not s.engines or self.engine in s.engines):
                            f = SettingField(s, getattr(self._draft, s.key), self.info,
                                             self.host, self._disabled_reason(s))
                            self.fields[s.key] = f
                            yield f
                            if (picker := self._picker(s.key)):
                                yield Select([], prompt="Looking...",
                                             id=picker.id, classes="picker", disabled=True)
                            if s.key == "override_tensor" and self._moe():
                                h = (self.info or placeholder_info(0)).n_layer // 2
                                with ButtonBar(id="ot_examples"):
                                    yield Button(f"experts of layers {h}+ to CPU",
                                                 id="ot_layers", compact=True)
                                    yield Button("only down-projection experts to CPU",
                                                 id="ot_down", compact=True)
                                    yield Button("MoE guide", id="moe_guide", compact=True)
                                yield Static("", id="ot_preview", classes="hint")
            with VerticalScroll(id="side"):
                yield Static("", id="editor_scope", markup=False)
                yield BudgetPanel()
                yield Static("Standalone command preview. Gateway connections use Settings.",
                             markup=False)
                yield Static("", id="preview")
        with ButtonBar(id="buttons", classes="-docked"):
            yield Button(self.save_label or ("Review changes" if self.info is not None else "Save"),
                         id="save", variant="primary")
            yield Button("Apply plan", id="plan")
            yield Button("Optimal settings", id="optimal")
            yield Button("Cancel", id="cancel")
        yield Label("", id="ed_status")
        yield Footer()

    def on_mount(self) -> None:
        """Compute the first preview, read the tensor table of a MoE model for the -ot preview
        (and apply the plan when asked)."""
        self.sub_title = self.title_text
        self._recompute()
        self._find_choices()
        if self._moe():
            path = self.info.path
            self.app.run_bg(lambda: tensor_table(path), label="Reading the tensor list",
                            group="tensors", exclusive=True, done=self._tensors_read,
                            failed=self._tensors_failed, quiet=True)
        if self._apply_plan_on_open:
            self.action_apply_plan()

    def _picker(self, key: str) -> Picker | None:
        """The picker shown under the field of `key`, if any.

        Args:
            key: A setting key.

        Returns:
            Its picker, or None when it has none or needs a model and none is edited.
        """
        picker = PICKERS.get(key)
        return picker if picker and (self.info or not picker.needs_model) else None

    @work
    async def _find_choices(self) -> None:
        """Fill every picker shown, scanning the model folders off the UI thread."""
        dirs, info, host = list(self.cfg.model_dirs), self.info, self.host
        shown = [p for key in self.fields if (p := self._picker(key))]
        found = await asyncio.to_thread(lambda: [p.options(dirs, info, host) for p in shown])
        for picker, options in zip(shown, found):
            select = self.query_one(f"#{picker.id}", Select)
            select.prompt = picker.prompt if options else picker.empty
            select.set_options(options)
            select.disabled = not options

    @on(Select.Changed, ".picker")
    def _picked(self, event: Select.Changed) -> None:
        """Put the picked value in its field (`Picker.combine` decides how).

        Args:
            event: Selection from one of the pickers.
        """
        if event.value is Select.NULL:
            return
        picker = next(p for p in PICKERS.values() if p.id == event.select.id)
        field = self.fields[picker.key]
        try:
            field.set_value(picker.combine(str(field.value or ""), str(event.value), self.info)
                            if picker.combine else str(event.value))
        except ValueError as error:
            self._say(str(error))
        event.select.clear()
        self._recompute()

    def _tensors_read(self, tensors: list[tuple[str, int]]) -> None:
        """The tensor table arrived: the -ot preview and simulated CPU bytes can fill in."""
        self.tensors = tensors
        self._recompute()

    def _tensors_failed(self, e: Exception) -> None:
        """The table could not be read: the preview explains why it stays empty."""
        self._tensor_err = str(e)
        self._recompute()

    def _rebuild_draft(self) -> None:
        """Rebuild the draft profile; invalid fields keep the previous value."""
        updates = {}
        for key, f in self.fields.items():
            try:
                updates[key] = f.value
            except ValueError:
                updates[key] = getattr(self._draft, key)
        self._draft = self._draft.merged(**updates)

    @property
    def all_valid(self) -> bool:
        """True when every field parses."""
        return all(f.valid for f in self.fields.values())

    def _recompute(self) -> None:
        """Refresh draft, impacts, budget panel and command preview."""
        self._rebuild_draft()
        try:
            effective = effective_profile(self._draft)
        except ValueError as error:
            self.fields["extra_args"].show_warning(str(error))
            self.query_one("#save", Button).disabled = True
            self.query_one("#preview", Static).update(str(error))
            return
        text = launch_guidance(effective, self.info)
        if self.info is not None:
            intent = self.intent or actions.choose_intent(
                None, self.cfg.default_intent, self.info)
            goals = actions.tuning_goals(self.cfg, str(self.info.path), intent.key, self.goals,
                                         host=self.host)
            text += "\n" + context_guidance(self.info, intent, goals)
            old = estimate_budget(self.info, self._original, self.host, self.calibration)
            new = estimate_budget(self.info, self._draft, self.host, self.calibration)
            text += f"\nEstimated memory change: {(new.total() - old.total()) / 1e9:+.2f} GB."
        else:
            text += "\nApplication defaults seed future plans; saved model presets are unchanged."
        self.query_one("#editor_scope", Static).update(text)
        for key, f in self.fields.items():
            s = schema.by_key[key]
            if s.impact and f.valid and not f.input.disabled:
                f.set_impact(s.impact(self._draft, self.info, self.host))
        if (f := self.fields.get("fit")) is not None:
            f.show_warning(
                "Auto-fit is ignored while experts are placed by hand; llamactl turns it off."
                if fit_conflict(self._draft) else "")
        try:
            overrides = extra_setting_overrides(self._draft)
            extra_warning = ("Overrides visible settings: " + ", ".join(
                f"{label}={value}" for label, value in overrides.items()) +
                ". Memory estimates use visible fields; overrides can change allocation."
                if overrides else "")
        except ValueError as error:
            self.fields["extra_args"].show_warning(str(error))
            self.query_one("#save", Button).disabled = True
            self.query_one("#preview", Static).update("Fix invalid extra arguments first.")
            return
        self.fields["extra_args"].show_warning(extra_warning)
        info = self.info or placeholder_info(0)
        budget = estimate_budget(info, self._draft, self.host, self.calibration)
        v = verdict(budget, self.host, self.cfg.headroom_pct)
        expert_ram = expert_ram_bytes(info, self._draft)
        if self.tensors is not None and not self._draft.cpu_only:
            try:
                overrides = parse_overrides(self._draft.override_tensor)
            except ValueError:
                overrides = []
            expert_ram = cpu_bytes(self.tensors, overrides, self._draft.n_cpu_moe)[1]
        self.query_one(BudgetPanel).update_budget(
            budget, self.host, self.cfg.headroom_pct,
            expert_ram=expert_ram,
            verdict_text=verdict_label(v, self._draft, info))
        self._ot_preview(budget)
        model = str(self.info.path) if self.info else "<model>"
        argv = build_command(self.cfg, model, self._draft, self._draft.port or 0)
        if not self._draft.port:
            argv[argv.index("--port") + 1] = "<auto>"
        self.query_one("#preview", Static).update(command_string(argv))
        self.query_one("#save", Button).disabled = not self.all_valid

    def _ot_preview(self, budget: Budget) -> None:
        """One line under the -ot field: which tensors the patterns move to the CPU."""
        try:
            w = self.query_one("#ot_preview", Static)
        except NoMatches:
            return
        text = ""
        if self._draft.cpu_only:
            w.update("CPU-only: all weights stay in RAM; tensor placement overrides are ignored.")
            return
        if self._draft.override_tensor.strip():
            if self._tensor_err:
                text = f"cannot read the tensor list: {self._tensor_err}"
            elif self.tensors is None:
                text = "loading tensor list..."
            else:
                try:
                    overrides = parse_overrides(self._draft.override_tensor)
                except ValueError:
                    overrides = []
                if overrides:
                    matched, cpu = cpu_bytes(self.tensors, overrides,
                                             self._draft.n_cpu_moe)
                    text = (f"matches {matched} tensors, {human(cpu)} moves to CPU; "
                            f"GPU part now {human(budget.total() - cpu)} of "
                            f"{human(gpu_limit(self.host, self.cfg.headroom_pct))} usable")
        w.update(text)

    @on(SettingField.Changed)
    def _changed(self) -> None:
        """A field changed: recompute after a short delay."""
        if t := getattr(self, "_deb", None):
            t.stop()
        self._deb = self.set_timer(DEBOUNCE, self._recompute)

    def _focused_field(self) -> SettingField | None:
        """The field containing the currently focused widget."""
        w = self.app.focused
        while w is not None:
            if isinstance(w, SettingField):
                return w
            w = w.parent
        return None

    def _say(self, text: str) -> None:
        """Show a line under the buttons."""
        self.query_one("#ed_status", Label).update(text)

    def action_save(self) -> None:
        """Close with the edited profile when every field is valid."""
        self._recompute()
        if self.all_valid and not self.query_one("#save", Button).disabled:
            if self._draft.lora_scaled and self.info and self.engine == "llamacpp":
                try:
                    resolve_loras(self._draft.lora_scaled, self.info.architecture)
                except (ValueError, OSError) as error:
                    self._say(str(error))
                    return
            self.dismiss(self._draft)

    def action_cancel(self) -> None:
        """Close without a result."""
        self.dismiss(None)

    def action_apply_plan(self) -> None:
        """Refill the fields the planner changes from `actions.plan_for` for the intent."""
        if self.info is None:
            return self._say("No model - plans need parsed model metadata.")
        intent = self.intent or actions.choose_intent(None, self.cfg.default_intent, self.info)
        rec = actions.plan_for(self.cfg, self.info, self.host, intent, self.calibration,
                               goals=self.goals)
        applied = [k for k in rec.reasons if k in self.fields]
        for key in applied:
            f = self.fields[key]
            f.set_value(getattr(rec.profile, key))
            f.show_reason(rec.reasons[key])
        self._draft = self._draft.merged(**{k: getattr(rec.profile, k) for k in applied})
        self._recompute()
        warn = f" Warning: {'; '.join(rec.warnings)}." if rec.warnings else ""
        v = verdict_label(rec.verdict, rec.profile, self.info or placeholder_info(0))
        self._say(f"Plan applied ({intent.label}): {v}.{warn} "
                  "Review, then F1 for help or Ctrl+S to save.")

    def action_reset_field(self) -> None:
        """Reset the focused field to its default."""
        f = self._focused_field()
        if f:
            f.set_value(f.setting.default)
            self._recompute()

    def action_help(self) -> None:
        """Show the help text of the focused field."""
        f = self._focused_field()
        if f:
            self.app.push_screen(HelpPanel(f.setting))

    @on(SettingField.HelpRequested)
    def _help_requested(self, event: SettingField.HelpRequested) -> None:
        """The '?' button opens the same panel as F1."""
        self.app.push_screen(HelpPanel(event.field.setting))

    @on(Button.Pressed, "#save")
    def _save_btn(self) -> None:
        """The Save button."""
        self.action_save()

    @on(Button.Pressed, "#plan")
    def _plan_btn(self) -> None:
        """The Apply plan button."""
        self.action_apply_plan()

    @on(Button.Pressed, "#optimal")
    def _optimal_btn(self) -> None:
        """Open the walkthrough of the recommended settings."""
        if self.info is None:
            return self._say("No model - optimal settings need parsed model metadata.")
        intent = self.intent or actions.choose_intent(None, self.cfg.default_intent, self.info)
        host = self.cfg.planning_host(self.host)
        if host.android_optimized:
            goals = actions.tuning_goals(self.cfg, str(self.info.path), intent.key, self.goals,
                                         host=host)
            intent = goals.resolve_intent(intent)
        self.app.push_screen(
            OptimalScreen(self.info, host, intent, self._draft, self.cfg.headroom_pct,
                          self.calibration), self._optimal_applied)

    def _optimal_applied(self, rec: "Recommendation | None") -> None:
        """Fill the fields the recommendation changes; the user still reviews and saves."""
        if rec is None:
            return
        for key, value in rec.changes.items():
            if key in self.fields:
                self.fields[key].set_value(value)
                self.fields[key].show_reason(rec.reasons.get(key, ""))
        self._draft = self._draft.merged(**{k: v for k, v in rec.changes.items()
                                            if k in self.fields})
        self._recompute()
        self._say(f"Optimal settings applied: {rec.ctx_per_slot:,} ctx, about "
                  f"{rec.speed.tps:.1f} tok/s ({rec.speed.source}). Review, then Ctrl+S to save.")

    @on(Button.Pressed, "#ot_layers")
    def _ot_layers_btn(self) -> None:
        """Fill -ot with the experts of the second half of the layers."""
        n = (self.info or placeholder_info(0)).n_layer
        self.fields["override_tensor"].set_value(
            "blk\\.(" + "|".join(str(i) for i in range(n // 2, n))
            + ")\\.ffn_.*_exps\\.=CPU")
        self._recompute()

    @on(Button.Pressed, "#ot_down")
    def _ot_down_btn(self) -> None:
        """Fill -ot with only the down-projection experts."""
        self.fields["override_tensor"].set_value("ffn_down_exps=CPU")
        self._recompute()

    @on(Button.Pressed, "#moe_guide")
    def _guide_btn(self) -> None:
        """Open the MoE guide."""
        self.app.push_screen(GuideScreen())

    @on(Button.Pressed, "#cancel")
    def _cancel_btn(self) -> None:
        """The Cancel button."""
        self.action_cancel()
