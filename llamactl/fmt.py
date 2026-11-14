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
