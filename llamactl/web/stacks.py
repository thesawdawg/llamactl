"""Browser stack planning and explicitly reviewed, inactive stack saves."""

from _thread import LockType
from collections import Counter
from collections.abc import Callable, Mapping
import hmac
from pathlib import Path
from secrets import token_bytes
from threading import Lock
from typing import TypedDict

from .. import actions, intents, planner, stack
from ..calibration import Calibration
from ..config import Config
from ..gguf import GGUFError, ModelInfo, read_model_info
from ..hardware import Host


class StackError(ValueError):
    """A safe error message for an unavailable stack selection."""


class StackCatalog(TypedDict):
    """Model aliases eligible for each role."""

    generative: list[str]
    decision: list[str]


class MemberSummary(TypedDict):
    """Placement estimate for a member while its partner is resident."""

    alias: str
    intent: str
    fit: str
    context: int
    memory_bytes: int


class ChoiceSummary(TypedDict):
    """Public projection of one viable stack."""

    members: list[MemberSummary]
    combined_bytes: int


class StackSummary(TypedDict):
    """Recommended or selected stack with optional alternative fits."""

    choice: ChoiceSummary | None
    alternatives: list[ChoiceSummary]
    notes: tuple[str, ...]
    review: str | None


class SavedStack(TypedDict):
    """Names for a saved stack without exposing filesystem paths."""

    name: str
    model: str | None
    partner: str | None
    active: bool
    revision: str


_INTENT = intents.by_key[stack.LLM_INTENT]


def _choice(choice: stack.StackChoice, aliases: Mapping[str, str]) -> ChoiceSummary:
    """Expose estimates and aliases without paths or profile arguments."""
    return {"combined_bytes": choice.combined, "members": [
        {"alias": aliases[m.model], "intent": m.intent.label, "context": m.plan.ctx_per_slot,
         "fit": planner.verdict_label(m.plan.verdict, m.plan.profile, m.info, m.plan.support),
         "memory_bytes": m.plan.budget.total()} for m in choice.members()
    ]}


class StackWorkspace:
    """Estimate co-residency and save a reviewed selection without launching it."""

    def __init__(self, load: Callable[[], Config], detect: Callable[[str], Host],
                 scan: Callable[[Config], dict[Path, str]],
                 calibration: Callable[[], Calibration | None] = Calibration.load,
                 *, write_lock: LockType | None = None) -> None:
        """Accept the same local discovery and hardware providers as Models."""
        self._load, self._detect, self._scan, self._calibration = load, detect, scan, calibration
        self._write_lock = write_lock if write_lock is not None else Lock()
        self._review_key = token_bytes(32)

    def _library(self, cfg: Config) -> tuple[dict[str, ModelInfo], dict[str, str]]:
        """Read metadata for models with unique browser-selectable aliases."""
        scanned = self._scan(cfg)
        counts = Counter(scanned.values())
        infos, aliases = {}, {}
        for path, alias in scanned.items():
            if counts[alias] != 1:
                continue
            try:
                infos[str(path)] = read_model_info(path)
            except (GGUFError, OSError):
                continue
            aliases[str(path)] = alias
        return infos, aliases

    def catalog(self) -> StackCatalog:
        """List role-compatible aliases, sorted for display."""
        models, aliases = self._library(self._load())
        llms, decisions = stack.candidates(models, _INTENT)
        return {"generative": sorted((aliases[p] for p, _ in llms), key=str.casefold),
                "decision": sorted((aliases[p] for p, _ in decisions), key=str.casefold)}

    def plan(self, model: str, mode: str, partner: str | None) -> StackSummary:
        """Estimate an exact pair, a solo plan, or rank partners for a chosen LLM.

        Args:
            model: Exact catalog alias for the generative model.
            mode: ``auto``, ``pair``, or ``solo``.
            partner: Exact decision model alias, required only with ``pair``.

        Returns:
            Best viable choice or an explanation of why no choice can be proposed.

        Raises:
            StackError: An invalid mode or unavailable model was selected.
        """
        summary, _ = self._estimate(self._load(), model, mode, partner)
        return summary

    def _estimate(self, cfg: Config, model: str, mode: str, partner: str | None
                  ) -> tuple[StackSummary, stack.StackChoice | None]:
        """Resolve the selection, retaining its internal plans for a possible save."""
        if mode not in ("auto", "pair", "solo") or ((mode == "pair") != bool(partner)):
            raise StackError("Choose a valid stack mode and partner.")
        models, aliases = self._library(cfg)
        llms, decisions = stack.candidates(models, _INTENT)
        llm = next((entry for entry in llms if aliases[entry[0]] == model), None)
        decision = next((entry for entry in decisions if aliases[entry[0]] == partner), None)
        if llm is None or (mode == "pair" and decision is None):
            raise StackError("Selected model is not available for this role. Refresh the catalog.")
        host, calibration = self._detect(cfg.bin_dir), self._calibration()
        if mode == "auto":
            report = stack.recommend(models, cfg, host, calibration, llm=llm[0])
        else:
            choice = stack.evaluate(_INTENT, llm, decision, cfg, host, calibration)
            note = (choice.note if choice else
                    "No co-resident plan fits this pair. Try a smaller partner or estimate the LLM alone."
                    if decision else "No solo plan fits this model on the detected host.")
            report = stack.StackReport(choice, notes=(note,) if note else ())
        selected = _choice(report.choice, aliases) if report.choice else None
        review = None
        if report.choice:
            # Bind the review to the actual files, estimated settings and presets that would be kept.
            members = tuple((m.model, m.info.file_mtime, m.info.size, m.intent.key, m.plan.profile,
                             cfg.preset(m.model, m.intent.key)) for m in report.choice.members())
            review = hmac.digest(self._review_key, repr((model, mode, partner, selected, members)).encode(),
                                 "sha256").hex()
        return ({"choice": selected, "alternatives": [_choice(c, aliases) for c in report.considered[1:6]],
                 "notes": report.notes, "review": review}, report.choice)

    def saved(self) -> list[SavedStack]:
        """List saved names, present aliases, and configured activation state."""
        cfg = self._load()
        aliases = {str(path): alias for path, alias in self._scan(cfg).items()}
        return [{"name": name, "model": aliases.get(selection.llm),
                 "partner": (aliases.get(selection.decision) if selection.decision else ""),
                 "active": name == cfg.active_stack, "revision": self.saved_revision(cfg, name)}
                for name, selection in sorted(cfg.stacks.items(), key=lambda row: row[0].casefold())]

    def saved_revision(self, cfg: Config, name: str) -> str:
        """Bind a saved target to its current membership, presets, and active stack."""
        stack_selection = cfg.stacks.get(name)
        members = stack_selection.members(cfg) if stack_selection else ()
        entries = tuple((cfg.models[path].alias if path in cfg.models else "", cfg.preset(path, preset))
                        for path, preset in members)
        value = repr((name, cfg.active_stack, members, entries)).encode()
        return hmac.digest(self._review_key, value, "sha256").hex()

    def members_available(self, cfg: Config, name: str) -> bool:
        """Check that each saved member still has a discoverable file and preset."""
        selection = cfg.stacks.get(name)
        if selection is None:
            return False
        known = {str(path) for path in self._scan(cfg)}
        return all(path in known and cfg.preset(path, preset) is not None
                   for path, preset in selection.members(cfg))

    def save(self, name: str, model: str, mode: str, partner: str | None, review: str) -> None:
        """Save an unchanged, still-viable estimate as a new inactive named stack.

        Raises:
            StackError: Name or selection is invalid or the review has changed.
            OSError: Local configuration could not be saved.
        """
        name = name.strip()
        if not name or len(name) > 80 or not name.isprintable():
            raise StackError("Enter a stack name of 1–80 printable characters.")
        with self._write_lock:
            cfg = self._load()
            if any(existing.casefold() == name.casefold() for existing in cfg.stacks):
                raise StackError("A stack with that name already exists. Choose a new name.")
            summary, choice = self._estimate(cfg, model, mode, partner)
            expected = summary["review"]
            if choice is None or expected is None or not review.isascii() or not hmac.compare_digest(review, expected):
                raise StackError("The estimate or member presets changed. Review a fresh estimate before saving.")
            actions.save_stack(cfg, choice, name)
