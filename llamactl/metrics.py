"""Request usage captured at the public gateway: who asked, and how many tokens flowed.

The detached supervisor in `gateway_supervisor` records one JSON line per forwarded
request in ``requests.jsonl`` in the state directory: the caller (upstream user headers
like Open-WebUI's ``X-OpenWebUI-User-*``, the OpenAI ``user`` field or the peer address),
the endpoint and resolved model, timings, and the token counts llama.cpp reports in its
``usage`` / ``timings`` response objects. ``llamactl stats`` aggregates the file and the
Home card shows today's line. Nothing here imports Textual or touches prompts: only
request metadata is ever written down.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping
from urllib.parse import unquote

from .config import CONFIG_DIR

REQUESTS_FILE = CONFIG_DIR / "requests.jsonl"
MAX_BYTES = 8 * 1024 * 1024       # requests.jsonl rotates to requests.jsonl.1 past this
SNIFF_LIMIT = 4 * 1024 * 1024     # a response body larger than this is never parsed

# Open-WebUI headers sent when its ENABLE_FORWARD_USER_INFO_HEADERS is on. Names are
# configurable upstream; these are the defaults.
OWI_USER_ID = "x-openwebui-user-id"
OWI_USER_NAME = "x-openwebui-user-name"
OWI_CHAT_ID = "x-openwebui-chat-id"
# Generic identity headers reverse proxies / other frontends may set.
GENERIC_USER_HEADERS = ("x-forwarded-user", "x-remote-user", "remote-user", "x-user")

_EVENT_SEP = re.compile(rb"\r?\n\r?\n")

# Endpoint names `classify` returns; also accepted in `gateway.metrics_exclude`.
ENDPOINTS = ("chat", "completion", "embeddings", "rerank", "models", "health", "other")


@dataclass
class RequestRecord:
    """One forwarded gateway request and what it did.

    Attributes:
        ts: Unix time the request arrived.
        ms: Wall time of the whole exchange in milliseconds.
        ttfb_ms: Time to the first response byte (0 when none arrived).
        method: HTTP verb.
        path: Request path without the query.
        endpoint: `classify(path)`: chat, completion, embeddings, rerank, models, health
            or other.
        model: Resolved served name (``alias`` / ``alias@preset`` / ``<engine>/<alias>``);
            "" when the request named no model.
        engine: The engine that served the request ("llamacpp" for the router path);
            "" on records written before engines existed.
        stream: The client asked for a streaming response.
        status: HTTP status sent back (upstream's while forwarding succeeded).
        user: Who asked: a display name, an upstream id, "local" for a loopback peer or
            the peer's address.
        user_id: Upstream user id (e.g. Open-WebUI's), "" when unknown.
        chat_id: Upstream conversation id (Open-WebUI), "" when absent.
        client: Peer IP address.
        prompt_tokens: Input tokens llama.cpp reported (0 when none).
        completion_tokens: Generated tokens llama.cpp reported.
        total_tokens: Prompt + completion (or the server's own total).
        cached_tokens: Prompt tokens served from the server's cache.
        prompt_tps: Server-reported input tokens/second (0 when unreported).
        gen_tps: Server-reported generation tokens/second.
    """

    ts: float = 0.0
    ms: int = 0
    ttfb_ms: int = 0
    method: str = ""
    path: str = ""
    endpoint: str = ""
    model: str = ""
    engine: str = ""
    stream: bool = False
    status: int = 0
    user: str = ""
    user_id: str = ""
    chat_id: str = ""
    client: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    prompt_tps: float = 0.0
    gen_tps: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the JSONL line's object."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "RequestRecord":
        """Build a record from a parsed line, ignoring unknown keys.

        Args:
            data: Decoded JSON.

        Returns:
            The record.

        Raises:
            TypeError: When `data` is not a JSON object.
        """
        if not isinstance(data, dict):
            raise TypeError("not a record")
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def is_loopback(peer: str) -> bool:
    """True when `peer` is a loopback address."""
    return peer.startswith("127.") or peer in ("::1", "localhost") or \
        peer.startswith("::ffff:127.")


def identify(headers: Mapping[str, str], data: Mapping[str, Any], peer: str) -> dict[str, str]:
    """Who made a request, in the record's ``user``/``user_id``/``chat_id``/``client`` fields.

    Open-WebUI's forwarded user headers win, then generic proxy identity headers, then the
    OpenAI ``user`` body field; a request with no identity is "local" from a loopback peer
    and the peer address otherwise.

    Args:
        headers: Request headers (names matched case-insensitively).
        data: Parsed request body.
        peer: The client's IP address.

    Returns:
        ``user``, ``user_id``, ``chat_id`` and ``client`` values.
    """
    low = {k.lower(): str(v) for k, v in headers.items()}
    user_id = low.get(OWI_USER_ID, "")
    name = unquote(low.get(OWI_USER_NAME, "")).strip()
    generic = next((low[h] for h in GENERIC_USER_HEADERS if low.get(h)), "")
    body_user = str(data.get("user") or "")
    user = name or user_id or generic or body_user or ("local" if is_loopback(peer) else peer)
    return {"user": user, "user_id": user_id, "chat_id": low.get(OWI_CHAT_ID, ""),
            "client": peer}


def classify(path: str) -> str:
    """The endpoint family of a request path (query already stripped by callers is fine).

    Args:
        path: Request path, optionally with a query string.

    Returns:
        "chat", "completion", "embeddings", "rerank", "models", "health" or "other".
    """
    p = path.lower().split("?", 1)[0].rstrip("/")
    if p.endswith("/chat/completions"):
        return "chat"
    if p.endswith("/completions") or p.endswith("/completion"):
        return "completion"
    if "embed" in p:
        return "embeddings"
    if "rerank" in p:
        return "rerank"
    if p.startswith(("/models", "/v1/models")):
        return "models"
    if p.endswith("/health") or p.endswith("/healthz"):
        return "health"
    return "other"


def excluded(path: str, spec: str) -> bool:
    """Whether `spec` keeps `path` out of the metrics file.

    Comma-separated entries: an endpoint name (one of `ENDPOINTS`) matches
    `classify(path)`; an entry starting with ``/`` is a case-insensitive path prefix, so
    ``/health`` also covers ``/healthz`` and ``/health/live``.

    Args:
        path: Request path.
        spec: The exclusion list (``gateway.metrics_exclude``).

    Returns:
        True when the request should not be recorded.
    """
    ep = classify(path)
    p = path.lower().split("?", 1)[0]
    for item in spec.split(","):
        item = item.strip().lower()
        if not item:
            continue
        if item.startswith("/"):
            if p.startswith(item):
                return True
        elif item == ep:
            return True
    return False


def new_record(method: str, path: str, headers: Mapping[str, str],
               data: Mapping[str, Any], peer: str, now: float | None = None) -> RequestRecord:
    """Start a record for a forwarded request, before its response is known.

    Args:
        method: HTTP verb.
        path: Request path (no query).
        headers: Request headers.
        data: Parsed request body ({} for bodyless requests).
        peer: Client IP address.
        now: Unix time (default: wall clock).

    Returns:
        The record; `model`, `status` and the token fields are filled in later.
    """
    model = data.get("model")
    return RequestRecord(ts=time.time() if now is None else now, method=method, path=path,
                         endpoint=classify(path),
                         model=model if isinstance(model, str) else "",
                         stream=bool(data.get("stream")),
                         **identify(headers, data, peer))


class UsageSniffer:
    """Collects ``usage`` and ``timings`` from a response as it streams through.

    SSE bodies are parsed event by event (the last non-null ``usage`` / ``timings`` of a
    ``data:`` payload wins; llama.cpp puts ``timings`` on the final chunk even when the
    client did not ask for ``usage``). Any other body is buffered up to `limit` bytes and
    parsed as one JSON document at the end. Malformed or oversized input yields nothing.

    Args:
        content_type: The upstream response's Content-Type.
        limit: Most bytes held at once.
    """

    def __init__(self, content_type: str = "", limit: int = SNIFF_LIMIT) -> None:
        self._sse = "text/event-stream" in content_type.lower()
        self._limit = limit
        self._buf = bytearray()
        self._usage: dict[str, Any] = {}
        self._timings: dict[str, Any] = {}
        self._cached = 0

    def feed(self, chunk: bytes) -> None:
        """Offer one forwarded chunk; complete SSE events are consumed as they arrive.

        Args:
            chunk: Response bytes (also already written to the client).
        """
        if len(self._buf) >= self._limit:
            return
        self._buf += chunk[:self._limit - len(self._buf)]
        if self._sse:
            self._drain()

    def finish(self) -> dict[str, Any]:
        """The record's token and speed fields from what was seen.

        Returns:
            ``prompt_tokens``, ``completion_tokens``, ``total_tokens``, ``cached_tokens``,
            ``prompt_tps`` and ``gen_tps`` (all 0 when the response reported none).
        """
        if self._sse:
            self._drain(final=True)
        elif self._buf:
            self._consume(bytes(self._buf))
        u, t = self._usage, self._timings
        prompt = _int(u.get("prompt_tokens")) or _int(t.get("prompt_n"))
        completion = _int(u.get("completion_tokens")) or _int(t.get("predicted_n"))
        details = u.get("prompt_tokens_details")
        cached = _int(details.get("cached_tokens") if isinstance(details, dict) else 0)
        return {"prompt_tokens": prompt, "completion_tokens": completion,
                "total_tokens": _int(u.get("total_tokens")) or prompt + completion,
                "cached_tokens": cached or self._cached,
                "prompt_tps": _float(t.get("prompt_per_second")),
                "gen_tps": _float(t.get("predicted_per_second"))}

    def _drain(self, final: bool = False) -> None:
        """Consume every complete ``\\n\\n``-separated event still in the buffer."""
        while (m := _EVENT_SEP.search(bytes(self._buf))) is not None:
            event = bytes(self._buf[:m.start()])
            del self._buf[:m.end()]
            self._event(event)
        if final and self._buf:
            self._event(bytes(self._buf))
            self._buf.clear()

    def _event(self, raw: bytes) -> None:
        """One SSE event: join its ``data:`` lines and read the JSON payload."""
        payload = b"\n".join(line[5:].lstrip() for line in raw.split(b"\n")
                             if line.startswith(b"data:"))
        if payload and payload != b"[DONE]":
            self._consume(payload)

    def _consume(self, raw: bytes) -> None:
        """Read one JSON payload for ``usage``, ``timings`` and ``tokens_cached``."""
        try:
            d = json.loads(raw)
        except ValueError:
            return
        if not isinstance(d, dict):
            return
        if isinstance(d.get("usage"), dict):
            self._usage = d["usage"]
        if isinstance(d.get("timings"), dict):
            self._timings = d["timings"]
        self._cached = _int(d.get("tokens_cached")) or self._cached


def _int(v: Any) -> int:
    """`v` as an int; 0 for anything that is not a real number."""
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


def _float(v: Any) -> float:
    """`v` as a float; 0.0 for anything that is not a real number."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


class MetricsLog:
    """Appends request records to the JSONL file; the only writer is the supervisor.

    Handler threads share one lock; past `max_bytes` the file is rotated to
    ``<name>.1`` (the previous ``.1`` is dropped). Write failures are swallowed:
    metrics must never break a request.

    Args:
        path: The JSONL file (default `REQUESTS_FILE`, resolved at construction).
        max_bytes: Rotate beyond this size.
    """

    def __init__(self, path: Path | None = None, max_bytes: int = MAX_BYTES) -> None:
        self.path = path if path is not None else REQUESTS_FILE
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

    def rotated(self) -> Path:
        """The previous generation's file."""
        return self.path.with_name(self.path.name + ".1")

    def append(self, record: RequestRecord) -> None:
        """Write one record as a JSON line, creating the file owner-only.

        Args:
            record: The completed request record.
        """
        line = json.dumps(record.to_dict(), separators=(",", ":")) + "\n"
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self.path.is_file() and self.path.stat().st_size > self.max_bytes:
                    self.path.replace(self.rotated())
                descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(descriptor, "a", encoding="utf-8") as fh:
                    fh.write(line)
            except OSError:
                pass


def _parse_line(raw: bytes | str) -> RequestRecord | None:
    """One JSONL line as a record; None for anything corrupt."""
    try:
        return RequestRecord.from_dict(json.loads(raw))
    except (ValueError, TypeError):
        return None


def read(path: Path, since: float = 0.0) -> Iterator[RequestRecord]:
    """Every stored record at or after `since`, oldest first.

    The rotated file is read first, so up to two generations are covered.

    Args:
        path: The JSONL file.
        since: Earliest timestamp to yield (0 = everything).

    Yields:
        Records, in file order.
    """
    for file in (path.with_name(path.name + ".1"), path):
        try:
            with file.open(encoding="utf-8") as fh:
                for line in fh:
                    rec = _parse_line(line)
                    if rec is not None and rec.ts >= since:
                        yield rec
        except OSError:
            continue


def read_recent(path: Path, cutoff: float, block: int = 65536) -> Iterator[RequestRecord]:
    """Records at or after `cutoff`, read back from the file's end, oldest first.

    Records are appended in time order, so the scan stops at the first line older than
    `cutoff` instead of reading the whole file.

    Args:
        path: The JSONL file (only the current generation).
        cutoff: Earliest timestamp to yield.
        block: Bytes read per step.

    Yields:
        The recent records, oldest first.
    """
    out: list[RequestRecord] = []
    try:
        with path.open("rb") as fh:
            pos, buf, done = fh.seek(0, 2), b"", False
            while pos > 0 and not done:
                step = min(block, pos)
                pos -= step
                fh.seek(pos)
                buf = fh.read(step) + buf
                lines = buf.split(b"\n")
                buf = lines.pop(0)      # maybe-incomplete first line, re-read with the next block
                for raw in reversed(lines):
                    rec = _parse_line(raw)
                    if rec is None:
                        continue
                    if rec.ts < cutoff:
                        done = True
                        break
                    out.append(rec)
            if not done:
                rec = _parse_line(buf)  # the file's first line
                if rec is not None and rec.ts >= cutoff:
                    out.append(rec)
    except OSError:
        return iter(())
    return iter(reversed(out))


def _group_key(rec: RequestRecord, by: str) -> str:
    """The aggregation key of a record for `aggregate`'s ``by``."""
    if by == "day":
        return time.strftime("%Y-%m-%d", time.localtime(rec.ts))
    if by == "model":
        return rec.model or "(no model)"
    if by == "endpoint":
        return rec.endpoint or "other"
    if by == "engine":
        return rec.engine or "llamacpp"
    return rec.user or "(unknown)"


def _empty() -> dict[str, Any]:
    """A zeroed aggregation accumulator."""
    return {"requests": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "cached_tokens": 0, "total_tokens": 0, "ms": 0, "_gen_sum": 0.0, "_gen_n": 0}


def _add(acc: dict[str, Any], rec: RequestRecord) -> None:
    """Fold one record into an accumulator."""
    acc["requests"] += 1
    acc["errors"] += 1 if rec.status >= 400 else 0
    acc["prompt_tokens"] += rec.prompt_tokens
    acc["completion_tokens"] += rec.completion_tokens
    acc["cached_tokens"] += rec.cached_tokens
    acc["total_tokens"] += rec.total_tokens
    acc["ms"] += rec.ms
    if rec.gen_tps > 0:
        acc["_gen_sum"] += rec.gen_tps
        acc["_gen_n"] += 1


def _row(key: str, acc: dict[str, Any]) -> dict[str, Any]:
    """A finished aggregation row: the accumulator minus its private fields."""
    return {"key": key, "requests": acc["requests"], "errors": acc["errors"],
            "prompt_tokens": acc["prompt_tokens"], "completion_tokens": acc["completion_tokens"],
            "cached_tokens": acc["cached_tokens"], "total_tokens": acc["total_tokens"],
            "avg_ms": round(acc["ms"] / acc["requests"]) if acc["requests"] else 0,
            "gen_tps": round(acc["_gen_sum"] / acc["_gen_n"], 1) if acc["_gen_n"] else None}


def aggregate(records: Iterable[RequestRecord], by: str = "user") -> dict[str, Any]:
    """Roll records up per key: counts, token sums and average generation speed.

    Args:
        records: The records (iterable consumed once).
        by: "user", "model", "day", "endpoint" or "engine".

    Returns:
        ``groups`` (rows sorted by total tokens, then key) and ``totals`` (one row plus
        the distinct-user count).
    """
    groups: dict[str, dict[str, Any]] = {}
    total = _empty()
    users: set[str] = set()
    for rec in records:
        key = _group_key(rec, by)
        _add(groups.setdefault(key, _empty()), rec)
        _add(total, rec)
        users.add(rec.user)
    rows = [_row(key, acc) for key, acc in groups.items()]
    rows.sort(key=lambda r: (-r["total_tokens"], r["key"]))
    totals = _row("(total)", total)
    totals["users"] = len(users)
    return {"groups": rows, "totals": totals}


def today_summary(path: Path, now: float | None = None) -> dict[str, int]:
    """Requests, tokens and distinct users since local midnight.

    Args:
        path: The JSONL file.
        now: Unix time (default: wall clock).

    Returns:
        ``requests``, ``total_tokens`` and ``users``; empty when nothing was served today.
    """
    now = time.time() if now is None else now
    cutoff = time.mktime((*time.localtime(now)[:3], 0, 0, 0, 0, 0, -1))
    acc, users = _empty(), set()
    count = 0
    for rec in read_recent(path, cutoff):
        count += 1
        _add(acc, rec)
        users.add(rec.user)
    if not count:
        return {}
    return {"requests": acc["requests"], "total_tokens": acc["total_tokens"],
            "users": len(users)}
