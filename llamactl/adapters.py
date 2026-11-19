"""Resolve per-preset llama.cpp LoRA attachments."""
from __future__ import annotations

import math
from pathlib import Path

from .command import check_ini_value
from .gguf import artifact_identity


def resolve_loras(value: str, architecture: str = "") -> str:
    """Validate local adapters and format the llama.cpp scaled list.

    Args:
        value: Comma-separated GGUF paths, optionally suffixed with a scale.
        architecture: Base architecture when known.

    Returns:
        Absolute paths with explicit scales, in user order.

    Raises:
        ValueError: An entry is unreadable, incompatible or unrepresentable.
    """
    result: list[str] = []
    seen: set[Path] = set()
    for entry in value.split(","):
        name, separator, scale = entry.strip().partition(":")
        try:
            number = float(scale) if separator else 1.0
            if not math.isfinite(number):
                raise ValueError
        except ValueError:
            raise ValueError(f"Invalid LoRA scale in {entry!r}") from None
        try:
            path = Path(name).expanduser().resolve()
            stat = path.stat()
        except (OSError, RuntimeError) as error:
            raise ValueError(f"Cannot open LoRA adapter {name!r}: {error}") from None
        check_ini_value("LoRA path", str(path))
        if any(char in str(path) for char in ",:"):
            raise ValueError("LoRA paths cannot contain commas or colons")
        if not path.is_file():
            raise ValueError(f"Missing LoRA adapter file: {path}")
        kind, subtype, arch = artifact_identity(path, stat.st_size, stat.st_mtime_ns)
        if (kind, subtype) != ("adapter", "lora"):
            raise ValueError(f"{path.name} must be a GGUF LoRA adapter")
        if architecture and arch and arch != architecture:
            raise ValueError(f"{path.name} uses {arch}, base uses {architecture}")
        if path in seen:
            raise ValueError(f"Repeated LoRA adapter: {path}")
        seen.add(path)
        result.append(f"{path}:{number!r}")
    return ",".join(result)
