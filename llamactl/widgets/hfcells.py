"""Table cells shared by Discover's repo/file lists and the What's new modal."""
from __future__ import annotations

from rich.text import Text

from ..discover import BEST_MARK, FileFit
from ..fmt import FITS_STYLE
from ..support import SupportChecker


def fit_cell(x: FileFit, ready: bool) -> Text:
    """The Fits cell: the weights-only verdict, plus the best-fit marker.

    Args:
        x: The judged file.
        ready: The host has been detected (else the verdict is not meaningful yet).

    Returns:
        The styled cell.
    """
    if not ready:
        return Text("detecting...", style="dim")
    t = Text(x.label, style=FITS_STYLE.get(x.verdict, ""))
    if x.best:
        t.append(f"  ★ {BEST_MARK}", style="bold green")
    return t


def arch_cell(support: SupportChecker, build: str, arch: str) -> tuple[str | Text, str]:
    """The Arch cell of a repo row and why the architecture blocks serving.

    Args:
        support: The app's architecture support checker.
        build: The llama.cpp build identity.
        arch: The repo's ``gguf.architecture`` ("" when the Hub has none).

    Returns:
        The cell (red with the label when blocked) and the blocking reason ("" when not blocked).
    """
    s = support.check(arch, build) if arch else None
    if s is not None and s.blocks:
        return Text(f"{arch} ⚠ {s.label()}", style="red"), s.reason()
    return arch, ""
