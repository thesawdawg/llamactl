"""Resolve per-preset attachments: llama.cpp LoRA adapters and multimodal projectors."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .command import check_ini_value
from .gguf import ModelInfo, artifact_identity, projector_identity
from .library import discover_models


@dataclass(frozen=True)
class Projector:
    """A local mmproj GGUF that can pair with a model.

    Attributes:
        path: The projector file.
        same_name: Its ``general.name`` matches the model's, i.e. it was shipped with it.
    """

    path: Path
    same_name: bool

    @property
    def label(self) -> str:
        """The picker label: the path, marked when the names match."""
        return f"{self.path}  \u2605 same model name" if self.same_name else str(self.path)


def projectors_for(dirs: list[str], info: ModelInfo) -> list[Projector]:
    """Local projectors whose output width fits `info`, those named like it first.

    llama.cpp refuses a projector whose output width differs from the text model's embedding
    width, so those are left out. A projector that declares no width is kept: only loading
    it can tell.

    Args:
        dirs: Model directories to scan.
        info: The model the projector would feed.

    Returns:
        Compatible projectors, same-name ones first, then by path.
    """
    found: list[Projector] = []
    for path in discover_models(dirs, kind="mmproj"):
        try:
            stat = path.stat()
        except OSError:
            continue  # deleted since the scan
        name, widths = projector_identity(path, stat.st_size, stat.st_mtime_ns)
        if widths and info.n_embd and info.n_embd not in widths:
            continue
        found.append(Projector(path, bool(name) and name.casefold() == info.name.casefold()))
    return sorted(found, key=lambda p: (not p.same_name, p.path))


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
