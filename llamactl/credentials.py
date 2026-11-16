"""Engine credentials in ``secrets.json`` (SPEC 22.3): mode 0600, written atomically.

Keys live here and nowhere else: never in ``config.json``, logs, ``requests.jsonl``,
``--json`` output or reports. The file is ``{"<engine>": {"api_key": "..."}}``.
"""
from __future__ import annotations

import json
from typing import Any

from .config import CONFIG_DIR, write_private_json

SECRETS_FILE = CONFIG_DIR / "secrets.json"


def load() -> dict[str, dict[str, str]]:
    """Every stored credential.

    Returns:
        The secrets file's content; ``{}`` when it is missing, unreadable or not a dict.
    """
    try:
        raw: Any = json.loads(SECRETS_FILE.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): {str(sk): str(sv) for sk, sv in v.items() if isinstance(sv, str)}
            for k, v in raw.items() if isinstance(v, dict)}


def get_key(engine: str) -> str:
    """An engine's stored API key.

    Args:
        engine: Engine name (a key of `engines.KNOWN`).

    Returns:
        The key, or "" when there is none.
    """
    return str(load().get(engine, {}).get("api_key", ""))


def set_key(engine: str, key: str) -> None:
    """Store an engine's API key atomically with owner-only permissions.

    Args:
        engine: Engine name.
        key: The key; not validated here.

    Raises:
        OSError: When the file cannot be written.
    """
    data = load()
    data.setdefault(engine, {})["api_key"] = key
    write_private_json(SECRETS_FILE, data)


def clear_key(engine: str) -> bool:
    """Remove an engine's API key.

    Args:
        engine: Engine name.

    Returns:
        True when a key was removed, False when there was none.
    """
    data = load()
    entry = data.get(engine)
    if not entry or "api_key" not in entry:
        return False
    del entry["api_key"]
    if not entry:
        del data[engine]
    write_private_json(SECRETS_FILE, data)
    return True
