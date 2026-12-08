"""Saved agent conversations: one JSON file per session under the state directory."""
from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import config

TITLE_CHARS = 60


@dataclass
class Session:
    """One conversation.

    Attributes:
        id: File stem (sortable timestamp plus a random suffix).
        title: First user message, shortened.
        messages: The OpenAI-shaped transcript, system message first.
        updated: Unix time of the last save.
    """

    id: str = field(default_factory=lambda: f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}")
    title: str = "New chat"
    messages: list[dict] = field(default_factory=list)
    updated: float = 0.0

    def retitle(self) -> None:
        """Name the session after its first user message."""
        first = next((str(m.get("content", "")) for m in self.messages if m.get("role") == "user"), "")
        if first:
            line = " ".join(first.split())
            self.title = line[:TITLE_CHARS] + ("…" if len(line) > TITLE_CHARS else "")


def session_dir() -> Path:
    """Where sessions live (read at call time, so a redirected state directory is honoured)."""
    return config.CONFIG_DIR / "agent"


def _path(session_id: str, root: Path | None) -> Path:
    return (root or session_dir()) / f"{session_id}.json"


def save(session: Session, root: Path | None = None) -> None:
    """Write a session (atomically, so a crash never leaves half a file).

    Args:
        session: The session; ``updated`` is stamped.
        root: Directory to use (tests); the state directory by default.

    Raises:
        OSError: When the file cannot be written.
    """
    session.updated = time.time()
    path = _path(session.id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"id": session.id, "title": session.title,
                               "updated": session.updated, "messages": session.messages}))
    tmp.replace(path)


def load(session_id: str, root: Path | None = None) -> Session | None:
    """Read one session.

    Args:
        session_id: The id from `listing`.
        root: Directory to use (tests).

    Returns:
        The session, or None when it is missing or unreadable.
    """
    try:
        data = json.loads(_path(session_id, root).read_text())
        return Session(str(data["id"]), str(data.get("title", "")),
                       [m for m in data.get("messages", []) if isinstance(m, dict)],
                       float(data.get("updated", 0)))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def listing(root: Path | None = None) -> list[tuple[str, str]]:
    """Saved sessions, newest first.

    Args:
        root: Directory to use (tests).

    Returns:
        (id, title) pairs.
    """
    out: list[tuple[float, str, str]] = []
    for p in (root or session_dir()).glob("*.json"):
        s = load(p.stem, root)
        if s is not None:
            out.append((s.updated, s.id, s.title))
    return [(i, t) for _, i, t in sorted(out, reverse=True)]


def delete(session_id: str, root: Path | None = None) -> None:
    """Remove a saved session (a missing one is fine).

    Args:
        session_id: The id.
        root: Directory to use (tests).
    """
    _path(session_id, root).unlink(missing_ok=True)
