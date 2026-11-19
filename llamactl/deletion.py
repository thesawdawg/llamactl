"""Reviewed GGUF deletion, with exact shard selection and rollback before unlinking."""
from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping
from uuid import uuid4

from .actions import ActionError
from .command import extra_args_items, model_arguments
from .config import Config, Profile
from .engines import KNOWN
from .gateway import FAILED, UNLOADED, Gateway, GatewayError
from .gguf import SHARD_RE
from .sessions import SessionStore

if TYPE_CHECKING:
    from .engines.base import Engine
    from .hub import HubModel


@dataclass(frozen=True)
class ModelFile:
    """A file identity captured for the deletion review.

    Attributes:
        path: Absolute filename; a symlink denotes the link itself.
        identity: Device, inode, mode, byte length and modification time.
        symlink: Whether only a link will be removed.
    """

    path: Path
    identity: tuple[int, int, int, int, int]
    symlink: bool

    @classmethod
    def inspect(cls, path: Path) -> ModelFile:
        """Capture the identity of one regular file or symbolic link.

        Args:
            path: Filename to review.

        Returns:
            Identity used to detect file replacement before deletion.

        Raises:
            OSError: The file is inaccessible.
            ActionError: The path is neither a regular file nor a symlink.
        """
        info = path.lstat()
        if not (stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)):
            raise ActionError(f"not a model file: {path}")
        return cls(path, (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns),
                   stat.S_ISLNK(info.st_mode))


@dataclass(frozen=True)
class DeletionPlan:
    """Exact files presented for confirmation, without including sidecars or directories.

    Attributes:
        model: Selected GGUF path.
        files: Selected file and any matching split shards.
    """

    model: Path
    files: tuple[ModelFile, ...]

    @property
    def size(self) -> int:
        """Return logical bytes removed; symlink targets are excluded.

        Returns:
            Sum of regular-file lengths, not guaranteed reclaimed disk space.
        """
        return sum(item.identity[3] for item in self.files if not item.symlink)

    def matches(self, path: str | Path) -> bool:
        """Check whether a configured model or dependency uses the reviewed files.

        Args:
            path: Model or dependency filename.

        Returns:
            True for the same name, or a resolved reference to a reviewed regular file.
        """
        candidate = Path(path).expanduser().absolute()
        return any(candidate == item.path or
                   (not item.symlink and candidate.resolve() == item.path.resolve())
                   for item in self.files)


class ModelDeletion:
    """Prepare and execute one confirmed removal while checking known model users.

    Args:
        cfg: Model directories and presets.
        gateway: Router whose definitions must be withdrawn before unlinking.
        store: Standalone sessions known to llamactl.
    """

    def __init__(self, cfg: Config, gateway: Gateway, store: SessionStore) -> None:
        self.cfg, self.gateway, self.store = cfg, gateway, store

    def prepare(self, model: str | Path) -> DeletionPlan:
        """Review the selected GGUF and exact sibling shard names inside model folders.

        Args:
            model: Selected library filename.

        Returns:
            Immutable manifest for the confirmation screen.

        Raises:
            ActionError: Invalid location, file type, or a model currently in use.
            OSError: A reviewed file is inaccessible.
        """
        path = Path(model).expanduser().absolute()
        roots = [Path(root).expanduser().resolve() for root in self.cfg.model_dirs]
        if path.suffix.lower() != ".gguf" or not any(path.parent.resolve().is_relative_to(root)
                                                   for root in roots):
            raise ActionError("only GGUF files inside configured model folders can be deleted")
        paths = [path]
        match = SHARD_RE.fullmatch(path.name)
        if match:
            names = {f"{match['prefix']}-{index:05d}-of-{match['total']}.gguf"
                     for index in range(1, int(match['total']) + 1)}
            paths = sorted(item for item in path.parent.iterdir() if item.name in names)
            if path not in paths:
                raise ActionError("the selected model file is missing; rescan the library")
        plan = DeletionPlan(path, tuple(ModelFile.inspect(item) for item in paths))
        self.check_unused(plan)
        return plan

    @staticmethod
    def _dependencies(profile: Profile) -> list[str]:
        """Collect typed and free-form draft/projector/model file references.

        Args:
            profile: Saved launch settings.

        Returns:
            Referenced filenames. Malformed extra arguments cannot launch a server.
        """
        paths = [path for path in (profile.draft_model, profile.mmproj) if path]
        paths.extend(model_arguments(["--lora-scaled", profile.lora_scaled]))
        try:
            pairs = extra_args_items(profile.extra_args)
        except ValueError:
            return paths
        return paths + model_arguments([("-" if key in ("m", "md") else "--") + key + "=" + value
                                        for key, value in pairs])

    def check_unused(self, plan: DeletionPlan) -> None:
        """Refuse references from other presets and known running model instances.

        Args:
            plan: Reviewed model files.

        Raises:
            ActionError: A dependency or known server still uses the model.
            GatewayError: A running gateway cannot be checked.
        """
        names = {plan.model.stem}
        for path, entry in self.cfg.models.items():
            if plan.matches(path):
                names.update((entry.alias, Path(path).stem))
                continue
            for key, preset in entry.presets.items():
                for dependency in self._dependencies(preset.profile):
                    if dependency and plan.matches(dependency):
                        raise ActionError(f"{entry.alias}@{key} references this file; remove that dependency first")
        for dependency in self._dependencies(self.cfg.default_profile):
            if dependency and plan.matches(dependency):
                raise ActionError("application defaults reference this file; remove that dependency first")
        for session in self.store.sessions:
            if not session.alive:
                continue
            if (any(plan.matches(path) for path in session.model_files) or
                    session.name.split("@", 1)[0] in names):
                raise ActionError(f"stop standalone session {session.name} in Serving before deleting")
        if self.gateway.running:
            for model in self.gateway.models():
                if model.state in (UNLOADED, FAILED):
                    continue
                uses_file = any(plan.matches(path) for path in model_arguments(model.args))
                if uses_file or model.name.split("@", 1)[0] in names:
                    raise ActionError(f"unload {model.name} in Serving before deleting its files")

    def execute(self, plan: DeletionPlan) -> int:
        """Stage reviewed files, withdraw router definitions, then permanently unlink them.

        Renames happen in the original directory. Any failure before unlinking restores
        every filename and refreshes router definitions. A later unlink failure reports
        partial progress and restores all files that have not yet been removed.

        Args:
            plan: Exact manifest accepted by the user.

        Returns:
            Number of model files or links deleted. Configuration cleanup is the caller's step.

        Raises:
            ActionError: Files changed, a user appeared, or deletion/synchronization failed.
        """
        self.check_unused(plan)
        for item in plan.files:
            if ModelFile.inspect(item.path) != item:
                raise ActionError("model files changed after review; open Delete model again")
        staged: list[tuple[Path, Path]] = []
        removed = 0
        try:
            for item in plan.files:
                if ModelFile.inspect(item.path) != item:
                    raise ActionError("model files changed after review; open Delete model again")
                temporary = item.path.with_name(f".llamactl-delete-{uuid4().hex}-{item.path.name}.pending")
                item.path.rename(temporary)
                staged.append((item.path, temporary))
            # Rendering skips the now-absent paths. Reload withdraws every unloaded
            # definition, preventing new on-demand loads before the permanent unlink.
            self.gateway.reload()
            self.check_unused(plan)
            for _, temporary in staged:
                temporary.unlink()
                removed += 1
        except Exception as error:
            problems: list[str] = []
            for original, temporary in reversed(staged):
                if os.path.lexists(temporary):
                    try:
                        if os.path.lexists(original):
                            raise FileExistsError(f"{original} was recreated; original file retained at {temporary}")
                        temporary.rename(original)
                    except OSError as restore_error:
                        problems.append(str(restore_error))
            if staged:
                try:
                    self.gateway.reload()
                except Exception as restore_error:
                    problems.append(f"router refresh: {restore_error}")
            detail = (f"{removed}/{len(plan.files)} files already deleted. " if removed else "No files deleted. ")
            if problems:
                detail += "Recovery needs attention: " + "; ".join(problems) + ". "
            raise ActionError(detail + str(error)) from error
        return removed


@dataclass(frozen=True)
class StoreDeletionPlan:
    """One attached-store model removal, for the same confirmation review.

    Attributes:
        engine: Engine key (``ollama``).
        ref: Engine-native model name (``gpt-oss:20b``).
        served: Public served name clients call.
        size: Bytes the store reports for the model.
    """

    engine: str
    ref: str
    served: str
    size: int


STORE_COMMANDS: dict[str, str] = {
    "ollama": "ollama rm {ref}",
    "lmstudio": "lms rm {ref}",
}
"""The manual command named for an attached store without a deletion API here."""


class StoreDeletion:
    """Attached-store deletion through the engine's own API (SPEC 22.6).

    `prepare` builds the review the confirmation screen shows and touches nothing;
    `execute` runs only after the user confirms. Stores without a `delete` engine
    hook refuse in `prepare`, naming the engine's own command to run by hand.

    Args:
        cfg: Config (engine blocks hold the daemon URL; `models` cleanup is the
            caller's step).
        engines: Detected engines by name.
    """

    def __init__(self, cfg: Config, engines: Mapping[str, "Engine"]) -> None:
        self.cfg, self.engines = cfg, dict(engines)

    def _engine(self, name: str) -> "Engine":
        """The detected engine for `name`.

        Raises:
            ActionError: It is not detected or has no deletion API — the message
                names the store's own command to run instead.
        """
        engine = self.engines.get(name)
        if engine is not None and callable(getattr(engine, "delete", None)):
            return engine
        label = KNOWN.get(name, name)
        template = STORE_COMMANDS.get(name)
        hint = (f"delete it inside {label} with `{template.format(ref='<model>')}`"
                if template else f"delete it inside {label}'s own UI")
        raise ActionError(f"{label} cannot be deleted through llamactl; {hint}")

    def prepare(self, model: "HubModel") -> StoreDeletionPlan:
        """The review manifest for an attached-store hub entry.

        Args:
            model: Hub entry whose chosen engine holds the model (no local files).

        Returns:
            The plan `execute` runs after confirmation.

        Raises:
            ActionError: The model is file-backed (use `ModelDeletion`) or its store
                has no deletion API here — the message names the engine's command.
        """
        if model.paths:
            raise ActionError("file-backed models are deleted through the file review")
        engine = self._engine(model.engine)
        return StoreDeletionPlan(engine.name, model.engine_model.ref,
                                 model.served, model.size)

    def execute(self, plan: StoreDeletionPlan) -> None:
        """Delete `plan.ref` through the store's API after confirmation.

        Args:
            plan: The accepted manifest.

        Raises:
            ActionError: The engine is gone or refuses; the API error is its message.
        """
        engine = self._engine(plan.engine)
        try:
            engine.delete(self.cfg, plan.ref)
        except GatewayError as exc:
            raise ActionError(str(exc)) from exc
