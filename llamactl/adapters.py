"""Per-preset attachments: llama.cpp LoRA adapters, multimodal projectors and draft models.

The ``*_for`` functions list the local files a picker offers for one model, leaving out
those llama.cpp would refuse to pair with it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .command import check_ini_value
from .gguf import ModelInfo, artifact_identity, model_identity, projector_identity
from .library import Artifact, discover_models
from .support import DRAFT_ONLY_ARCHS


MAX_DRAFT_RATIO = 0.5
"""Largest draft offered, as a share of the target's size: a bigger draft costs about as much
per token as the target and cannot speed it up."""


@dataclass(frozen=True)
class Choice:
    """A local file a picker offers for one of a model's attachments.

    Attributes:
        path: The file.
        size: Its size in bytes.
        match: It belongs to the model: a projector with the model's name, a draft of the
            same family. Matches are listed first.
        note: A short tag shown after it ("" for none), e.g. "draft-only".
    """

    path: Path
    size: int
    match: bool = False
    note: str = ""


def _scan(dirs: list[str], kind: Artifact) -> list[tuple[Path, int, int]]:
    """Discovered files of `kind` with their size and mtime (files gone meanwhile dropped).

    Args:
        dirs: Model directories to scan.
        kind: The artifact kind to list.

    Returns:
        (path, size, mtime_ns) per file.
    """
    out: list[tuple[Path, int, int]] = []
    for path in discover_models(dirs, kind=kind):
        try:
            stat = path.stat()
        except OSError:
            continue
        out.append((path, stat.st_size, stat.st_mtime_ns))
    return out


def _ordered(found: list[Choice]) -> list[Choice]:
    """Matches first, then smallest first."""
    return sorted(found, key=lambda c: (not c.match, c.size, c.path))


def loras_for(dirs: list[str], info: ModelInfo) -> list[Choice]:
    """Local LoRA adapters made for `info`'s architecture (one that declares none is kept).

    Args:
        dirs: Model directories to scan.
        info: The base model.

    Returns:
        The adapters, smallest first.
    """
    found = []
    for path, size, mtime in _scan(dirs, "lora"):
        arch = artifact_identity(path, size, mtime)[2]
        if not arch or not info.architecture or arch == info.architecture:
            found.append(Choice(path, size))
    return _ordered(found)


def projectors_for(dirs: list[str], info: ModelInfo) -> list[Choice]:
    """Local projectors whose output width fits `info`, those named like it first.

    llama.cpp refuses a projector whose output width differs from the text model's embedding
    width, so those are left out. A projector that declares no width is kept: only loading
    it can tell.

    Args:
        dirs: Model directories to scan.
        info: The model the projector would feed.

    Returns:
        Compatible projectors, same-name ones first, then smallest first.
    """
    found = []
    for path, size, mtime in _scan(dirs, "mmproj"):
        name, widths = projector_identity(path, size, mtime)
        if widths and info.n_embd and info.n_embd not in widths:
            continue
        found.append(Choice(path, size, bool(name) and name.casefold() == info.name.casefold()))
    return _ordered(found)


def drafts_for(dirs: list[str], info: ModelInfo) -> list[Choice]:
    """Local models that can draft for `info` in speculative decoding.

    A draft must share the target's vocabulary (`Vocab.matches`), generate text and be at
    most `MAX_DRAFT_RATIO` of its size. Draft-only architectures (EAGLE3, DFlash) are offered
    when their vocabulary matches or they carry none.

    Args:
        dirs: Model directories to scan.
        info: The target model.

    Returns:
        Same-family drafts first, then smallest first; empty when the target's own
        vocabulary cannot be read.
    """
    try:
        stat = info.path.stat()
    except OSError:
        return []
    target = model_identity(info.path, stat.st_size, stat.st_mtime_ns)
    if target is None or target.vocab is None:
        return []
    found = []
    for path, size, mtime in _scan(dirs, "model"):
        if path.resolve() == info.path.resolve() or size > info.size * MAX_DRAFT_RATIO:
            continue
        me = model_identity(path, size, mtime)
        if me is None:
            continue
        same = bool(me.family) and me.family.casefold() == target.family.casefold()
        if me.architecture in DRAFT_ONLY_ARCHS:
            if me.vocab is None or me.vocab.matches(target.vocab):
                found.append(Choice(path, size, same, "draft-only"))
        elif me.generates and me.vocab is not None and me.vocab.matches(target.vocab):
            found.append(Choice(path, size, same))
    return _ordered(found)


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
