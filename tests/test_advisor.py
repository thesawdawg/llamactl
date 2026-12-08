"""Tuning guide: reply parsing, the lookup loop, proposal validation, doc search."""
from __future__ import annotations

from llamactl import advisor
from llamactl.config import Config, Profile
from llamactl.goals import TuningGoals


def _scripted(*replies: str):
    """A `call` returning each reply in order and recording its messages."""
    seen: list[list[dict]] = []

    def call(messages: list[dict]) -> str:
        seen.append([dict(m) for m in messages])
        return replies[len(seen) - 1] if len(seen) <= len(replies) else "{}"

    return call, seen


def test_json_object_tolerates_fences_and_prose() -> None:
    assert advisor._json_object('{"a": 1}') == {"a": 1}
    assert advisor._json_object('```json\n{"a": 2}\n```') == {"a": 2}
    assert advisor._json_object('sure! {"a": 3} done') == {"a": 3}
    assert advisor._json_object("no json here") is None
    assert advisor._json_object("[1, 2]") is None


def test_advise_runs_lookups_then_commits() -> None:
    call, seen = _scripted(
        '{"action": "lookup", "tool": "search_docs", "query": "moe experts"}',
        '{"action": "recommend", "notes": "n", "profile": {"ctx_size": 8192}}')
    tools = {"search_docs": lambda q: f"doc answer for {q}"}
    messages = [{"role": "user", "content": "go"}]
    out = advisor.advise(messages, call, tools)
    assert out.proposal == {"action": "recommend", "notes": "n",
                            "profile": {"ctx_size": 8192}}
    assert out.tool_log == ("search_docs: moe experts",) and out.attempts == 2
    # the tool answer was fed back before the second reply
    assert "doc answer for moe experts" in seen[1][-1]["content"]


def test_advise_nudges_malformed_and_caps_tools() -> None:
    call, _ = _scripted("not json", '{"action": "recommend"}')
    out = advisor.advise([{"role": "user", "content": "go"}], call, {})
    assert out.proposal == {"action": "recommend"} and out.attempts == 2

    call2, _ = _scripted(*['{"tool": "x", "query": "q"}'] * 8,
                         '{"action": "recommend"}')
    out2 = advisor.advise([{"role": "user", "content": "go"}], call2, {"x": lambda q: "a"})
    assert len(out2.tool_log) == advisor.MAX_ROUNDS and out2.proposal


def test_advise_streams_each_transcript_message() -> None:
    call, _ = _scripted(
        '{"action": "lookup", "tool": "search_docs", "query": "kv"}',
        '{"action": "recommend"}')
    sent: list[dict] = []
    messages = [{"role": "user", "content": "go"}]
    advisor.advise(messages, call, {"search_docs": lambda q: "answer"},
                   on_message=sent.append)
    roles = [m["role"] for m in sent]
    assert roles == ["assistant", "user", "assistant"]
    assert "kv" in sent[0]["content"] and "answer" in sent[1]["content"]
    # the emitted messages are the same objects appended to the conversation
    assert sent == messages[1:]


def test_message_line_names_the_sender() -> None:
    assert advisor.message_line({"role": "assistant", "content": "x"}) == "guide: x"
    assert advisor.message_line({"role": "user", "content": "y"}) == "llamactl: y"


def test_advise_gives_up_on_persistent_garbage() -> None:
    call, _ = _scripted(*["junk"] * 12)
    out = advisor.advise([{"role": "user", "content": "go"}], call, {})
    assert out.proposal is None and "recommendation" in out.error


def test_validate_splits_good_changes_from_rejections() -> None:
    cfg = Config()
    data = {
        "notes": "try this",
        "profile": {"ctx_size": 8192, "bogus_key": 1, "threads": "eight"},
        "goals": {"min_effective_tps": 15, "benchmark": "quick", "bench": "x"},
        "config": {"gateway.models_max": "3", "headroom_pct": "15", "nope": "1"},
    }
    p = advisor.validate(data, cfg)
    assert p.profile == {"ctx_size": 8192}
    assert p.goals == {"min_effective_tps": 15.0, "benchmark": "quick"}
    assert p.config == {"gateway.models_max": "3", "headroom_pct": "15"}
    rejected = "\n".join(p.rejected)
    assert "bogus_key" in rejected and "eight" in rejected and "nope" in rejected
    assert p.changes == 5 and p.notes == "try this"


def test_validate_goals_rejects_bad_benchmark_and_negative() -> None:
    p = advisor.validate({"goals": {"benchmark": "huge", "min_gen_tps": -5}}, Config())
    assert not p.goals and len(p.rejected) == 2


def test_search_docs_ranks_by_query_terms() -> None:
    docs = (("a.md", "cats sleep all day\n\nexperts in RAM are slow"),
            ("b.md", "nothing relevant here"))
    out = advisor.search_docs("RAM experts", docs)
    assert "a.md" in out and "RAM" in out and "b.md" not in out
    assert "nothing" in advisor.search_docs("zzz nnn", docs)


def test_proposal_lines_cover_every_group() -> None:
    p = advisor.validate({"notes": "n", "profile": {"ctx_size": 4096},
                          "goals": {"benchmark": "quick"},
                          "config": {"gateway.models_max": "2"}}, Config(),
                         tool_log=("search_docs: x",), attempts=3)
    text = "\n".join(advisor.proposal_lines(p, Profile(ctx_size=8192), TuningGoals()))
    assert "n" in text and "ctx_size: 8192 -> 4096" in text
    assert "benchmark" in text and "gateway.models_max=2" in text and "search_docs" in text


def test_docs_search_covers_the_shipped_site() -> None:
    """Hyphenated names and config keys find their sections in the packaged docs."""
    docs = advisor.llamactl_docs()
    assert any(name == "site/agent.md" for name, _ in docs)
    assert "Agent stack" in advisor.search_docs("agent-stack", docs)
    assert "gateway.models_max" in advisor.search_docs("gateway.models_max", docs)
    assert "agent.large_download_gb" in advisor.search_docs("large download threshold", docs)
    assert "inkling-loop" in advisor.search_docs("unsupported architecture inkling-loop", docs)
