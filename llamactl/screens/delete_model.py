"""Permanent model-file deletion review, distinct from deleting a preset."""
from __future__ import annotations

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static

from ..deletion import DeletionPlan, StoreDeletionPlan
from ..engines import KNOWN
from ..fmt import human
from ..widgets.buttonbar import ButtonBar


class DeleteModelScreen(ModalScreen[bool]):
    """List the exact files and require an explicit destructive action.

    Args:
        alias: Display name of the selected model.
        plan: Reviewed file identities and sizes, or an attached-store manifest.
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]
    CSS = """
    DeleteModelScreen { align: center middle; }
    DeleteModelScreen #delete_box { width: 94%; height: 85%; border: round $error;
        background: $surface; padding: 1 2; }
    DeleteModelScreen #delete_files { height: 1fr; }
    DeleteModelScreen Static, DeleteModelScreen Label { height: auto; margin-bottom: 1; }
    """

    def __init__(self, alias: str, plan: DeletionPlan | StoreDeletionPlan) -> None:
        super().__init__()
        self.alias, self.plan = alias, plan

    def _store_lines(self, plan: StoreDeletionPlan) -> ComposeResult:
        """The review body of an attached-store deletion (no local files)."""
        yield Static(f"Permanently remove {plan.ref} from the "
                     f"{KNOWN.get(plan.engine, plan.engine)} store through its API "
                     f"({human(plan.size)} reported). This cannot be undone.", markup=False)
        yield Static("The model's saved presets will also be removed. No local files "
                     "are touched.", markup=False)

    def compose(self) -> ComposeResult:
        """Show a scrollable manifest and separate delete/cancel buttons.

        Returns:
            Composed review widgets.
        """
        store = isinstance(self.plan, StoreDeletionPlan)
        with Vertical(id="delete_box"):
            yield Label(f"Delete model: {self.alias}", markup=False)
            with VerticalScroll(id="delete_files"):
                if store:
                    yield from self._store_lines(self.plan)
                else:
                    yield Static(f"Permanently delete {len(self.plan.files)} file(s); "
                                 f"{human(self.plan.size)} logical file size. This cannot be undone. "
                                 "Disk space recovered can differ for sparse or hard-linked files.", markup=False)
                    yield Static("\n".join(str(item.path) + (" [link only; target retained]" if item.symlink else "")
                                           for item in self.plan.files), markup=False)
                    yield Static("The model's saved presets will also be removed. Other quantizations, "
                                 "projectors, draft models and download folders are retained. "
                                 "A symbolic link is removed without deleting its target.", markup=False)
            with ButtonBar():
                yield Button("Delete model permanently" if store else
                             "Delete model files permanently", id="delete_confirm", variant="error")
                yield Button("Cancel", id="delete_cancel")

    def on_mount(self) -> None:
        """Default focus to cancellation.

        Returns:
            None.
        """
        self.query_one("#delete_cancel", Button).focus()

    @on(Button.Pressed, "#delete_confirm")
    def confirm(self) -> None:
        """Return explicit authorization for this exact manifest.

        Returns:
            None.
        """
        self.dismiss(True)

    @on(Button.Pressed, "#delete_cancel")
    def action_cancel(self) -> None:
        """Close without changing any model files.

        Returns:
            None.
        """
        self.dismiss(False)
