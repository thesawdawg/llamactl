"""Read-only projections of local GGUF discovery and the shared planner."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
import hmac
import json
from pathlib import Path
from secrets import token_bytes
from threading import Lock
from typing import TypedDict

from .. import actions, hardware, intents, library, planner, schema, stack, tuner
from ..goals import TuningGoals
from ..calibration import Calibration
from ..config import Config, ModelEntry, Preset, Profile
from ..gguf import GGUFError, ModelInfo, read_model_info
from ..support import SupportChecker
from .reports import EDITABLE, FieldSpec, field_specs, field_text
from .stacks import StackWorkspace
from .tuning import Benchmark, TuneJobError

_EDITABLE = EDITABLE


class CatalogRow(TypedDict):
    alias: str
    file: str


class IntentChoice(TypedDict):
    key: str
    label: str


class PresetSummary(TypedDict):
    name: str
    source: str
    context: int
    revision: str
    settings: dict[str, str]


class PlanSummary(TypedDict):
    intent: str
    fit: str
    ctx_per_slot: int
    memory_bytes: int
    reasons: dict[str, str]
    warnings: tuple[str, ...]


class ModelDetail(CatalogRow):
    name: str
    architecture: str
    bytes: int
    training_context: int
    moe_layers: int
    active: str
    intents: list[IntentChoice]
    presets: list[PresetSummary]
    plan: PlanSummary
    fields: list[FieldSpec]
    goals: dict[str, object]
    context_ceiling: int


class WorkspaceError(Exception):
    """A safe workspace error that can be returned to the browser."""

    def __init__(self, message: str, *, missing: bool = False) -> None:
        super().__init__(message)
        self.missing = missing


def _local_runner(cfg: Config) -> tuner.ServerRunner:
    """Use only the configured local llama.cpp binary, without refreshing upstream data."""
    if not (Path(cfg.bin_dir) / "llama-server").is_file():
        raise TuneJobError("Configure a local llama.cpp binary in the CLI or TUI before tuning.")
    return tuner.ServerRunner(cfg)


def _file_revision(path: Path) -> tuple[int, int, int, int, int]:
    """Detect replacement or modification of the selected primary model file."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class ModelWorkspace:
    """Scan configured directories and plan only models selected by exact catalog alias."""

    def __init__(self, load: Callable[[], Config] = Config.load,
                 detect: Callable[[str], hardware.Host] = hardware.detect,
                 runner: Callable[[Config], tuner.Runner] = _local_runner) -> None:
        self._load = load
        self._detect = detect
        self._runner = runner
        self._revision_key = token_bytes(32)
        self.config_write_lock = Lock()
        self.stacks = StackWorkspace(load, detect, self._scan, write_lock=self.config_write_lock)

    @staticmethod
    def _scan(cfg: Config) -> dict[Path, str]:
        """Resolve aliases with the same collision rules as CLI/TUI."""
        return library.aliases_for(library.discover_models(cfg.model_dirs), cfg)

    def catalog(self) -> list[CatalogRow]:
        """Return searchable names without exposing absolute model or config paths."""
        return [{"alias": alias, "file": path.name} for path, alias in
                sorted(self._scan(self._load()).items(), key=lambda item: item[1].casefold())]

    def plan(self, alias: str, key: str | None) -> ModelDetail:
        """Return saved preset summaries alongside an estimated, unsaved plan.

        Raises:
            WorkspaceError: When a selection is missing, ambiguous, or cannot be planned.
        """
        cfg = self._load()
        path = self._model_path(cfg, alias)
        try:
            info = read_model_info(path)
        except (GGUFError, OSError):
            raise WorkspaceError("Model metadata could not be read.") from None
        entry = cfg.models.get(str(path))
        try:
            intent = actions.choose_intent(key, cfg.default_intent, info)
        except LookupError:
            raise WorkspaceError("Intent unavailable for this model.") from None
        host = self._detect(cfg.bin_dir)
        calculated = actions.plan_for(cfg, info, host, intent, Calibration.load())
        goals = actions.default_goals(cfg, info, host, intent.key)
        result: PlanSummary = {
            "intent": intent.key,
            "fit": planner.verdict_label(calculated.verdict, calculated.profile, info, calculated.support),
            "ctx_per_slot": calculated.ctx_per_slot,
            "memory_bytes": calculated.budget.total(),
            "reasons": calculated.reasons,
            "warnings": calculated.warnings,
        }
        return {"alias": alias, "file": path.name, "name": info.name,
                "architecture": info.architecture, "bytes": info.size,
                "moe_layers": info.n_layer if any(info.expert_bytes) else 0,
                "training_context": info.ctx_train, "active": entry.active if entry else "",
                "intents": [{"key": option.key, "label": option.label}
                            for option in intents.applicable(info)],
                "presets": self.preset_rows(entry), "plan": result, "fields": field_specs(),
                "goals": goals.to_dict(),
                "context_ceiling": planner.ctx_ceiling(goals.resolve_intent(intent), info)}

    def _model_path(self, cfg: Config, alias: str) -> Path:
        """Resolve only exact, unique catalog aliases to file paths."""
        matches = [path for path, name in self._scan(cfg).items() if name == alias]
        if not matches:
            raise WorkspaceError("Model not found. Refresh the library and try again.", missing=True)
        if len(matches) != 1:
            raise WorkspaceError("This alias matches multiple models. Fix the duplicate alias first.")
        return matches[0]

    def _revision(self, entry: ModelEntry, name: str, preset: Preset) -> str:
        """Key the revision hash so private preset fields can't be guessed from it."""
        raw = json.dumps([entry.alias, entry.active, name, preset.to_dict()], sort_keys=True)
        return hmac.digest(self._revision_key, raw.encode(), "sha256").hex()

    def preset_rows(self, entry: ModelEntry | None) -> list[PresetSummary]:
        """Expose only editable values and a revision, not the full launch profile."""
        if entry is None:
            return []
        return [{"name": name, "source": preset.source, "context": preset.profile.ctx_size,
                 "settings": {key: field_text(getattr(preset.profile, key)) for key in _EDITABLE},
                 "revision": self._revision(entry, name, preset)}
                for name, preset in entry.presets.items()]

    def update_preset(self, alias: str, name: str, action: str, revision: str,
                      fields: Mapping[str, str]) -> list[PresetSummary]:
        """Edit or activate an existing preset without changing running processes."""
        with self.config_write_lock:
            cfg = self._load()
            path = str(self._model_path(cfg, alias))
            entry = cfg.models.get(path)
            preset = entry.presets.get(name) if entry else None
            if entry is None or preset is None:
                raise WorkspaceError("Preset not found.", missing=True)
            if not revision.isascii() or not hmac.compare_digest(revision, self._revision(entry, name, preset)):
                raise WorkspaceError("Preset changed. Reload the model and review before saving.")
            if preset.intent != name:
                raise WorkspaceError("This preset has a legacy name. Edit it in the CLI or TUI.")
            if action == "activate" and not fields:
                actions.save_preset(cfg, path, preset, activate=True)
            elif action == "edit" and fields and fields.keys() <= set(_EDITABLE):
                try:
                    profile = preset.profile.merged(**{
                        key: schema.validate(schema.by_key[key], raw) for key, raw in fields.items()})
                except ValueError as error:
                    raise WorkspaceError(str(error)) from None
                if profile != preset.profile:
                    edited = replace(preset, profile=profile, source="edited", measured=None)
                    actions.save_preset(cfg, path, edited)
            else:
                raise WorkspaceError("Invalid preset action or settings.")
            return self.preset_rows(cfg.models[path])

    def prepare_tune(self, alias: str, key: str, goals: TuningGoals | None = None) -> Benchmark:
        """Build the local benchmark and a guarded, next-load-only acceptance callback.

        Args:
            alias: Catalog alias of the model.
            key: Purpose (preset) to tune.
            goals: Goals edited in the browser; None uses the saved or default goals.
                Accepting the candidate saves them with the preset.

        Returns:
            The benchmark.
        """
        return self._prepare_tune(self._load(), alias, key, goals=goals)

    def prepare_stack_tune(self, name: str, role: str, revision: str) -> Benchmark:
        """Benchmark one saved stack member against the other member's memory budget.

        Raises:
            TuneJobError: The saved selection is stale or cannot be tuned in the browser.
        """
        cfg = self._load()
        selection = cfg.stacks.get(name)
        if (selection is None or not revision.isascii()
                or not hmac.compare_digest(revision, self.stacks.saved_revision(cfg, name))):
            raise TuneJobError("The saved stack changed. Refresh it before tuning.")
        members = selection.members(cfg)
        if role not in ("text", "decision") or (role == "decision" and len(members) != 2):
            raise TuneJobError("Choose a member of the saved stack.")
        index = 0 if role == "text" else 1
        path, key = members[index]
        catalog = {str(file): alias for file, alias in self._scan(cfg).items()}
        if any(path not in catalog or cfg.preset(path, preset) is None for path, preset in members):
            raise TuneJobError("A saved stack member file or preset is missing.")
        partner: tuple[ModelInfo, intents.Intent, Profile] | None = None
        partner_file: Path | None = None
        partner_revision: tuple[int, int, int, int, int] | None = None
        if len(members) == 2:
            other_path, other_key = members[1 - index]
            other = cfg.models[other_path]
            preset = other.presets[other_key]
            if other.engine not in ("", "llamacpp") or preset.profile.extra_args.strip():
                raise TuneJobError("Browser tuning cannot estimate a partner using another engine or extra arguments.")
            partner_file = Path(other_path)
            try:
                partner_revision = _file_revision(partner_file)
                info = read_model_info(partner_file)
                intent = actions.choose_intent(preset.intent, cfg.default_intent, info)
            except (GGUFError, OSError, LookupError):
                raise TuneJobError("The saved partner's metadata or purpose could not be read.") from None
            partner = (info, intent, preset.profile)

        def still_current(current: Config) -> bool:
            """Hold acceptance to the same saved stack and partner file."""
            if (cfg.headroom_pct != current.headroom_pct
                    or not hmac.compare_digest(revision, self.stacks.saved_revision(current, name))):
                return False
            if partner_file is None:
                return True
            try:
                return (partner_file in self._scan(current)
                        and _file_revision(partner_file) == partner_revision)
            except OSError:
                return False

        return self._prepare_tune(cfg, catalog[path], key, partner=partner, still_current=still_current)

    def _prepare_tune(self, cfg: Config, alias: str, key: str, *,
                      partner: tuple[ModelInfo, intents.Intent, Profile] | None = None,
                      still_current: Callable[[Config], bool] | None = None,
                      goals: TuningGoals | None = None) -> Benchmark:
        """Build the benchmark with an optional partner reservation and acceptance guard."""
        try:
            path = self._model_path(cfg, alias)
            revision = _file_revision(path)
            info = read_model_info(path)
            intent = actions.choose_intent(key, cfg.default_intent, info)
        except (WorkspaceError, GGUFError, LookupError, OSError):
            raise TuneJobError("The selected model or purpose is not available for tuning.") from None
        model = str(path)
        entry = cfg.models.get(model)
        old = cfg.preset(model, key)
        if (entry and entry.engine not in ("", "llamacpp")) or (old and old.intent != key):
            raise TuneJobError("Browser tuning supports standard llama.cpp presets only.")
        original = self._revision(entry, key, old) if entry is not None and old is not None else None
        runner = self._runner(cfg)
        if isinstance(runner, tuner.ServerRunner):
            support = SupportChecker(cfg.bin_dir, writable=False).check(info.architecture, runner.build())
            if support.blocks:
                raise TuneJobError("This llama.cpp build does not support the model architecture.")
        host, calibration = self._detect(cfg.bin_dir), Calibration.load()
        if partner is not None:
            other_info, other_intent, other_profile = partner
            footprint = tuner.profile_plan(other_intent, other_info, host, other_profile, calibration)
            host = stack.reserved_host(host, footprint, cfg.headroom_pct)
        profile, _ = actions.tuning_profile(cfg, info, host, intent, calibration)
        if profile.extra_args.strip():
            raise TuneJobError("Use the CLI or TUI to tune presets with extra launch arguments.")
        goals = goals or actions.default_goals(cfg, info, host, key, profile=profile)
        policy = tuner.TuningPolicy(not tuner.TuningPolicy.pins_cache(profile), True, True, info.is_decision)

        def search(progress: Callable[[tuner.TrialEvent], None], cancel: Callable[[], bool]) -> tuner.TuneResult:
            """Measure without writing the preset or calibration history."""
            return actions.search_tune(cfg, info, host, intent, runner, calibration,
                                       progress=progress, cancel=cancel, goals=goals,
                                       base=profile, policy=policy)

        def accept(result: tuner.TuneResult) -> None:
            """Recheck the target against current disk state before making one core save."""
            with self.config_write_lock:
                current = self._load()
                try:
                    current_path = self._model_path(current, alias)
                    same_file = current_path == path and _file_revision(path) == revision
                except (OSError, WorkspaceError):
                    same_file = False
                current_entry = current.models.get(model)
                current_preset = current.preset(model, key)
                latest = (self._revision(current_entry, key, current_preset)
                          if current_entry is not None and current_preset is not None else None)
                if (not same_file or original != latest or current.bin_dir != cfg.bin_dir
                        or (current_entry and current_entry.engine not in ("", "llamacpp"))):
                    raise TuneJobError("Model, engine, or preset changed. Keep it and run tuning again.")
                if still_current is not None and not still_current(current):
                    raise TuneJobError("The saved stack or partner changed. Keep the preset and tune again.")
                actions.apply_tune(current, info, result, calibration, goals=goals, record=False)

        return Benchmark(search, accept)
