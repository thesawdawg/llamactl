"""llamactl-agent: the tool registry, the loop, the web clients, sessions and the tab."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from textual.widgets import Input, Static

from fakes import FakeGateway, wait_for
from llamactl.agent import session as store
from llamactl.agent.loop import AgentLoop, ToolsRejected
from llamactl.agent.tools import Param, Registry, Risk, Tool, ToolError, mask
from llamactl.agent.web import Web, public_url
from llamactl.screens.agent_notice import AgentNotice
from test_ui_models import ready
from test_ui_shell import SIZE, make_app


def say(text: str) -> dict:
    """An assistant message with only text."""
    return {"content": text}


def call(name: str, **args: object) -> dict:
    """An assistant message that calls one tool natively."""
    return {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": name, "arguments": json.dumps(args)}}]}


def scripted(*replies: dict):
    """A chat function that returns the replies in order."""
    queue = list(replies)
    seen: list[tuple[list[dict], list[dict] | None]] = []

    def chat(messages: list[dict], tools: list[dict] | None) -> dict:
        seen.append((json.loads(json.dumps(messages)), tools))
        return queue.pop(0)
    chat.seen = seen                                   # type: ignore[attr-defined]
    return chat


def registry(*extra: Tool) -> Registry:
    """A registry with one read tool, `echo`."""
    return Registry(secrets=["topsecret-key"]).add(
        Tool("echo", "Repeat the text.", lambda a: "said " + a["text"], (Param("text"),)),
        *extra)


def user(text: str = "hi") -> list[dict]:
    return [{"role": "system", "content": "sys"}, {"role": "user", "content": text}]


def test_mask_hides_known_and_token_shaped_secrets() -> None:
    out = mask("key topsecret-key and hf_abcdefghijklmnopqrstuv", ["topsecret-key"])
    assert "topsecret-key" not in out and "hf_abcdefghijklmnopqrstuv" not in out
    assert "to…key" in out


def test_tool_check_rejects_bad_arguments() -> None:
    t = Tool("t", "d", lambda a: "", (Param("n", "integer"), Param("k", choices=("a",),
                                                                 required=False)))
    assert t.check({"n": "3"}) == {"n": 3}
    for bad in ({}, {"n": 1, "x": 2}, {"n": "x"}, {"n": 1, "k": "b"}, "n"):
        with pytest.raises(ToolError):
            t.check(bad)


def test_loop_runs_a_tool_then_answers_and_masks_and_fences() -> None:
    web = Tool("page", "p", lambda a: "page text topsecret-key", untrusted=True)
    msgs = user()
    events: list[str] = []
    loop = AgentLoop(scripted(call("echo", text="a"), call("page"), say("done")),
                     registry(web), on_event=lambda e: events.append(e.kind))
    result = loop.run(msgs)
    assert (result.state, result.text) == ("done", "done")
    tool_msgs = [m["content"] for m in msgs if m["role"] == "tool"]
    assert tool_msgs[0] == "said a"
    assert "<untrusted>" in tool_msgs[1] and "topsecret-key" not in tool_msgs[1]
    assert events == ["call", "result", "call", "result", "assistant"]


def test_changing_tools_never_run_without_approval() -> None:
    ran: list[int] = []
    wipe = Tool("wipe", "d", lambda a: ran.append(1) or "wiped", risk=Risk.CHANGE)
    msgs = user()
    loop = AgentLoop(scripted(call("wipe"), say("ok")), registry(wipe))
    assert loop.run(msgs).state == "done" and not ran
    assert "not run" in next(m["content"] for m in msgs if m["role"] == "tool")
    allowed = AgentLoop(scripted(call("wipe"), say("ok")), registry(wipe),
                        approve=lambda tool, args: True)
    allowed.run(user())
    assert ran == [1]


def test_step_cap_pauses_and_continue_resumes() -> None:
    msgs = user()
    loop = AgentLoop(scripted(*[call("echo", text="x")] * 2, say("end")), registry(),
                     max_steps=2)
    assert loop.run(msgs).state == "limit"
    assert loop.run(msgs).state == "done"


def test_cancel_and_malformed_replies() -> None:
    stop = threading.Event()
    stop.set()
    assert AgentLoop(scripted(), registry(), cancel=stop).run(user()).state == "cancelled"
    broken = AgentLoop(scripted(say(""), say(""), say("")), registry()).run(user())
    assert broken.state == "failed"


def test_json_fallback_when_tools_are_rejected() -> None:
    sent: list[bool] = []

    def chat(messages: list[dict], tools: list[dict] | None) -> dict:
        sent.append(tools is not None)
        if tools is not None:
            raise ToolsRejected("tools not supported")
        if len(sent) == 2:
            return say('{"action": "tool", "tool": "echo", "args": {"text": "j"}}')
        return say('{"action": "answer", "text": "fine"}')
    msgs = user()
    result = AgentLoop(chat, registry()).run(msgs)
    assert (result.state, result.text) == ("done", "fine")
    assert sent[0] is True and not any(sent[1:])
    assert any(m.get("tool_calls") for m in msgs)       # stored natively


def fake_get(routes: dict[str, object]):
    """An httpx.get stand-in answering by URL substring."""
    def get(url: str, **kw: object) -> httpx.Response:
        for key, body in routes.items():
            if key in url:
                if isinstance(body, str):
                    return httpx.Response(200, text=body, headers={"content-type": "text/html"})
                return httpx.Response(200, json=body)
        return httpx.Response(404)
    return get


def test_web_clients_parse_and_refuse_private_hosts() -> None:
    web = Web(get=fake_get({
        "/releases": [{"tag_name": "b9000", "published_at": "2026-11-01", "html_url": "u",
                       "body": "adds inkling-loop"}],
        "pypi.org": {"info": {"name": "llamactl", "version": "1.2", "summary": "s"},
                     "releases": {}},
        "duckduckgo": '<a class="result__a" href="//d/?uddg=https%3A%2F%2Fx.org%2Fa">Hit</a>'
                      '<a class="result__snippet">snip</a>'}),
        resolve=lambda host: ["10.0.0.1"] if host == "lan" else ["93.184.216.34"])
    assert "b9000" in web.github_releases() and "adds inkling-loop" in web.github_releases()
    assert "llamactl 1.2" in web.pypi_info()
    assert "https://x.org/a" in web.search("q")
    with pytest.raises(ToolError):
        web.fetch("http://lan/admin")
    with pytest.raises(ToolError):
        public_url("file:///etc/passwd")
    with pytest.raises(ToolError):
        web.github_releases("not a repo")


def test_session_round_trip_and_title(tmp_path: Path) -> None:
    s = store.Session(messages=user("why does inkling-loop fail to load on my build"))
    s.retitle()
    store.save(s, tmp_path)
    assert store.listing(tmp_path) == [(s.id, s.title)]
    assert store.load(s.id, tmp_path).messages == s.messages        # type: ignore[union-attr]
    store.delete(s.id, tmp_path)
    assert store.listing(tmp_path) == []


async def test_agent_tab_shows_the_disclaimer_and_answers(ui_env: SimpleNamespace) -> None:
    ui_env.add_model()
    ui_env.cfg.agent.model = "alpha"
    gw = FakeGateway(ui_env.cfg, running=True)
    gw.set_state("alpha", "loaded")
    gw.chat_replies = [call("check_architecture", arch="qwen3"), say("Your build runs qwen3.")]
    app = make_app(ui_env, gateway=gw)
    async with app.run_test(size=SIZE) as pilot:
        await ready(pilot, app)
        await pilot.press("7")
        assert await wait_for(pilot, lambda: isinstance(app.screen, AgentNotice))
        assert app.cfg.agent.opened == 1
        await pilot.press("enter")
        assert await wait_for(pilot, lambda: not isinstance(app.screen, AgentNotice))
        view = app.views["agent"]
        view.query_one("#ag_input", Input).value = "does my build run qwen3?"
        await pilot.press("enter")
        assert await wait_for(pilot, lambda: not view.running and view.session.messages
                              and view.session.messages[-1].get("content") ==
                              "Your build runs qwen3.")
        roles = [m["role"] for m in view.session.messages]
        assert roles == ["system", "user", "assistant", "tool", "assistant"]
        assert store.listing()                                  # saved
