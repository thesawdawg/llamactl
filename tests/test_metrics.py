"""Request metrics: who asked, what the response reported, the JSONL store."""
from __future__ import annotations

import json
import time
from pathlib import Path

from llamactl.metrics import (MetricsLog, RequestRecord, UsageSniffer, aggregate,
                              classify, excluded, identify, new_record, read, read_recent,
                              today_summary)


def rec(**kw) -> RequestRecord:
    """A record with the given fields and a fresh timestamp by default."""
    return RequestRecord(**{"ts": time.time(), **kw})


# --------------------------------------------------------------------------- identify

def test_openwebui_headers_win_and_names_are_unquoted() -> None:
    headers = {"X-OpenWebUI-User-Name": "Sawyer%20D", "X-OpenWebUI-User-Id": "u-1",
               "X-OpenWebUI-Chat-Id": "chat-9", "X-Forwarded-User": "other"}
    out = identify(headers, {"user": "body-user"}, "10.0.0.5")
    assert out == {"user": "Sawyer D", "user_id": "u-1", "chat_id": "chat-9",
                   "client": "10.0.0.5"}


def test_identity_falls_back_to_generic_header_body_user_then_peer() -> None:
    assert identify({"X-Remote-User": "alice"}, {}, "10.0.0.5")["user"] == "alice"
    assert identify({}, {"user": "cli-user"}, "10.0.0.5")["user"] == "cli-user"
    assert identify({}, {}, "127.0.0.1")["user"] == "local"
    assert identify({}, {}, "192.168.1.20")["user"] == "192.168.1.20"


def test_new_record_takes_model_and_stream_from_the_body() -> None:
    r = new_record("POST", "/v1/chat/completions", {}, {"model": "qwen3-8b", "stream": True},
                   "127.0.0.1", now=1.5)
    assert (r.endpoint, r.model, r.stream, r.user, r.ts) == \
        ("chat", "qwen3-8b", True, "local", 1.5)


def test_classify_covers_the_gateway_paths() -> None:
    assert classify("/v1/chat/completions") == "chat"
    assert classify("/v1/completions") == "completion" and classify("/completion") == "completion"
    assert classify("/v1/embeddings") == "embeddings"
    assert classify("/v1/reranking") == "rerank"
    assert classify("/models/load") == "models" and classify("/v1/models") == "models"
    assert classify("/health") == "health"
    assert classify("/tokenize") == "other"


def test_excluded_matches_endpoints_and_path_prefixes() -> None:
    assert excluded("/health", "health") and excluded("/healthz", "health")
    assert excluded("/v1/chat/completions", "chat")
    assert excluded("/v1/chat/completions", "/v1/chat")
    assert excluded("/api/ping", "/api")
    assert not excluded("/v1/chat/completions", "health, models")
    assert not excluded("/v1/chat/completions", "")
    assert excluded("/Health", "/health")            # case-insensitive prefix
    assert excluded("/props", "other")               # introspection as endpoint name


# --------------------------------------------------------------------------- UsageSniffer

def test_sniffer_reads_usage_and_timings_from_a_json_body() -> None:
    body = json.dumps({"usage": {"prompt_tokens": 64, "completion_tokens": 32,
                                 "total_tokens": 96,
                                 "prompt_tokens_details": {"cached_tokens": 40}},
                       "timings": {"prompt_per_second": 800.0, "predicted_per_second": 41.5}})
    sniff = UsageSniffer("application/json")
    sniff.feed(body.encode()[:20])
    sniff.feed(body.encode()[20:])
    assert sniff.finish() == {"prompt_tokens": 64, "completion_tokens": 32,
                              "total_tokens": 96, "cached_tokens": 40,
                              "prompt_tps": 800.0, "gen_tps": 41.5}


def test_sniffer_reads_sse_events_split_across_chunks() -> None:
    events = (b'data: {"usage": null}\n\n',
              b'data: {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5,'
              b' "total_tokens": 15}}\n\nda',
              b'ta: [DONE]\n\n')
    sniff = UsageSniffer("text/event-stream")
    for chunk in events:
        sniff.feed(chunk)
    out = sniff.finish()
    assert (out["prompt_tokens"], out["completion_tokens"], out["total_tokens"]) == (10, 5, 15)


def test_sniffer_stream_without_usage_keeps_token_counts_from_timings() -> None:
    """llama.cpp puts `timings` on the last chunk even when no usage is sent."""
    sniff = UsageSniffer("text/event-stream")
    sniff.feed(b'data: {"choices": []}\n\n')
    sniff.feed(b'data: {"timings": {"prompt_n": 12, "predicted_n": 7,'
               b' "predicted_per_second": 38.0}}\n\ndata: [DONE]\n\n')
    out = sniff.finish()
    assert (out["prompt_tokens"], out["completion_tokens"], out["gen_tps"]) == (12, 7, 38.0)


def test_sniffer_ignores_junk() -> None:
    sniff = UsageSniffer("application/octet-stream")
    sniff.feed(b"\x00\x01 not json")
    assert sniff.finish()["total_tokens"] == 0


# --------------------------------------------------------------------------- MetricsLog / reading

def test_append_read_and_rotate(tmp_path: Path) -> None:
    path = tmp_path / "requests.jsonl"
    log = MetricsLog(path)
    log.append(rec(user="a", total_tokens=5))
    log.append(rec(user="b", total_tokens=9))
    assert path.stat().st_mode & 0o777 == 0o600
    assert [r.user for r in read(path)] == ["a", "b"]
    MetricsLog(path, max_bytes=10).append(rec(user="c", total_tokens=7))
    assert log.rotated().exists()
    assert [r.user for r in read(path)] == ["a", "b", "c"]


def test_read_recent_returns_only_the_tail(tmp_path: Path) -> None:
    path = tmp_path / "requests.jsonl"
    old = RequestRecord(ts=1000.0, user="past")
    log = MetricsLog(path)
    log.append(old)
    log.append(rec(user="now-1"))
    log.append(rec(user="now-2"))
    assert [r.user for r in read_recent(path, time.time() - 60)] == ["now-1", "now-2"]
    assert [r.user for r in read(path)] == ["past", "now-1", "now-2"]


def test_today_summary_counts_since_midnight(tmp_path: Path) -> None:
    path = tmp_path / "requests.jsonl"
    log = MetricsLog(path)
    yesterday = time.time() - 2 * 86400
    log.append(RequestRecord(ts=yesterday, user="past", total_tokens=100))
    log.append(rec(user="a", total_tokens=10))
    log.append(rec(user="b", total_tokens=20))
    assert today_summary(path) == {"requests": 2, "total_tokens": 30, "users": 2}


# --------------------------------------------------------------------------- aggregate

def test_aggregate_groups_tokens_by_user_and_counts_errors() -> None:
    records = [rec(user="a", total_tokens=100, prompt_tokens=60, completion_tokens=40,
                   gen_tps=40.0, status=200),
               rec(user="a", total_tokens=50, status=500),
               rec(user="b", model="m1", total_tokens=200, gen_tps=80.0, status=200)]
    out = aggregate(records, "user")
    a = next(g for g in out["groups"] if g["key"] == "a")
    assert (a["requests"], a["errors"], a["total_tokens"], a["gen_tps"]) == (2, 1, 150, 40.0)
    b = next(g for g in out["groups"] if g["key"] == "b")
    assert (b["requests"], b["gen_tps"]) == (1, 80.0)
    assert out["groups"][0]["key"] == "b"          # sorted by total tokens
    assert (out["totals"]["requests"], out["totals"]["users"]) == (3, 2)


def test_aggregate_by_day_and_endpoint() -> None:
    day = time.strftime("%Y-%m-%d")
    records = [rec(user="a", endpoint="chat", total_tokens=3),
             rec(user="b", endpoint="models", status=200)]
    by_day = aggregate(records, "day")
    assert [g["key"] for g in by_day["groups"]] == [day]
    by_ep = aggregate(records, "endpoint")
    assert {g["key"] for g in by_ep["groups"]} == {"chat", "models"}
