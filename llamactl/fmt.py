"""Shared number/formatting helpers."""
from __future__ import annotations


def human(n: float) -> str:
    """Bytes as decimal GB (as shown on Hugging Face)."""
    return f"{n / 1e9:.2f} GB"


def params_str(n: int | None) -> str:
    """Parameter count like '8.2B'."""
    return "" if not n else f"{n / 1e9:.1f}B" if n >= 1e9 else f"{n / 1e6:.0f}M"


def tokens_str(n: int) -> str:
    """A token count like '512', '4.2k' or '1.3M'."""
    return (f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.1f}k" if n >= 1e4
            else f"{n / 1e3:.0f}k" if n >= 1e3 else str(n))


# Rich style for Fits/verdict cells: GPU green, partial/CPU yellow, NO red.
FITS_STYLE = {"GPU": "green", "GPU+CPU": "yellow", "GPU+experts": "cyan", "CPU": "yellow",
              "NO": "red", "update llama.cpp": "red", "unsupported": "red",
              "not a text model": "red"}


def duration_str(seconds: float) -> str:
    """A rough duration for progress lines, e.g. ``40 s``, ``12 min`` or ``1 h 05 min``.

    Args:
        seconds: Duration in seconds.

    Returns:
        The text; seconds under a minute, whole minutes under an hour, else hours and minutes.
    """
    if seconds < 60:
        return f"{seconds:.0f} s"
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min"
