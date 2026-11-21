"""LlamaDirSelect: detected llama-server folders; a pick fills a folder input."""
from __future__ import annotations

import shutil
from collections.abc import Callable

from rich.text import Text
from textual.widgets import Input, Select

from .. import onboarding as ob


class LlamaDirSelect(Select[str]):
    """The llama-server folders `onboarding.llama_dirs` finds, offered for a folder input.

    The input stays the source of truth (any folder can still be typed); picking here only
    writes the folder into it, which runs the input's own validation, and clears the pick.

    Args:
        target: Id of the Input to fill.
        bin_dir: Returns the folder currently configured or typed (read when detecting).
        which: ``shutil.which`` compatible lookup (tests inject a fake).
        **kwargs: Passed to `Select` (id, classes).
    """

    def __init__(self, target: str, bin_dir: Callable[[], str],
                 which: ob.Which = shutil.which, **kwargs) -> None:
        super().__init__([], prompt="Looking for llama.cpp builds...", compact=True,
                         disabled=True, **kwargs)
        self.target = target
        self.bin_dir = bin_dir
        self.which = which
        self.found: list[ob.LlamaLocation] = []      # the last detection's folders

    def on_mount(self) -> None:
        """Detect the folders off the UI thread."""
        self.detect()

    def detect(self) -> None:
        """Look for llama-server folders (again after an install)."""
        bin_dir, which = self.bin_dir(), self.which
        self.app.run_bg(lambda: ob.llama_dirs(bin_dir, which),  # type: ignore[attr-defined]
                        label="Looking for llama.cpp builds", group=f"llama_dirs_{self.id}",
                        exclusive=True, quiet=True, done=self._found)

    def _found(self, found: list[ob.LlamaLocation]) -> None:
        """Offer each folder with where it came from."""
        if not self.is_attached:
            return
        self.found = found
        self.prompt = (f"Choose one of {len(found)} detected llama-server folder(s)" if found
                       else "No llama-server found on this machine")
        self.set_options([(Text(loc.bin_dir) + Text(f"  {ob.WHERE[loc.source]}", style="dim"),
                           loc.bin_dir) for loc in found])
        self.disabled = not found

    def _on_select_changed(self, event: Select.Changed) -> None:
        """Write the picked folder into the target input and reset the pick.

        Args:
            event: This select's change.
        """
        if event.select is not self or event.value is Select.NULL:
            return
        event.stop()
        self.screen.query_one(f"#{self.target}", Input).value = str(event.value)
        self.clear()
