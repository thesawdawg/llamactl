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


def test_irreparable_calls_need_both_answers_and_big_downloads_escalate() -> None:
    ran: list[int] = []
    wipe = Tool("wipe", "d", lambda a: ran.append(1) or "wiped", risk=Risk.IRREPARABLE)
    fetch = Tool("grab", "d", lambda a: "got", (Param("gb", "integer"),), Risk.CHANGE,
                 escalate=lambda a: a["gb"] > 20)
    assert fetch.risk_for({"gb": 5}) is Risk.CHANGE and fetch.risk_for({"gb": 50}) is Risk.IRREPARABLE
    for approve, confirm, runs in ((True, None, 0), (True, False, 0), (False, True, 0),
                                   (True, True, 1)):
        ran.clear()
        loop = AgentLoop(scripted(call("wipe"), say("ok")), registry(wipe),
                         approve=lambda t, a, v=approve: v,
                         confirm=None if confirm is None else (lambda t, a, v=confirm: v))
        loop.run(user())
        assert len(ran) == runs, (approve, confirm)
    big = AgentLoop(scripted(call("grab", gb=50), say("ok")), registry(fetch),
                    approve=lambda t, a: True)
    msgs = user()
    big.run(msgs)
    assert "not available" in next(m["content"] for m in msgs if m["role"] == "tool")


def test_every_changing_tool_is_marked_and_destructive_ones_are_irreparable() -> None:
    from llamactl.agent.changes import change_tools
    from llamactl.config import Config
    tools = {t.name: t for t in change_tools(SimpleNamespace(), SimpleNamespace(
        app=SimpleNamespace(cfg=Config())))}
    assert all(t.risk is not Risk.READ for t in tools.values())
    for name in ("delete_model", "delete_preset", "engine_uninstall", "update_llamactl"):
        assert tools[name].risk is Risk.IRREPARABLE and tools[name].target is not None
    assert tools["download_model"].escalate is not None


def test_download_plan_counts_all_shards_and_free_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    from llamactl import hf
    from llamactl.agent.changes import plan_download
    from llamactl.config import Config
    monkeypatch.setattr(hf, "gguf_sizes", lambda repo, token: {
        "m-00001-of-00002.gguf": 10, "m-00002-of-00002.gguf": 5, "other.gguf": 99})
    cfg = Config(model_dirs=["/nonexistent/models"])
    plan = plan_download(cfg, None, "o/m", "m-00001-of-00002.gguf",
                         usage=lambda p: SimpleNamespace(free=100, total=200))
    assert plan.total == 15 and len(plan.files) == 2 and plan.left_pct == 42.5
    with pytest.raises(ToolError):
        plan_download(cfg, None, "o/m", "nope.gguf",
                      usage=lambda p: SimpleNamespace(free=1, total=1))


async def test_agent_changes_a_setting_only_after_approval(ui_env: SimpleNamespace) -> None:
    from llamactl.screens.agent_approval import AgentApproval
    ui_env.add_model()
    ui_env.cfg.agent.model = "alpha"
    gw = FakeGateway(ui_env.cfg, running=True)
    gw.set_state("alpha", "loaded")
    app = make_app(ui_env, gateway=gw)
    before = app.cfg.headroom_pct
    async with app.run_test(size=SIZE) as pilot:
        await ready(pilot, app)
        await pilot.press("7")
        await pilot.press("enter")                              # the disclaimer
        view = app.views["agent"]
        for answer, expected in (("no", before), ("yes", 25)):
            gw.chat_replies = [call("config_set", key="headroom_pct", value="25"), say("done")]
            view.query_one("#ag_input", Input).value = "set headroom to 25"
            await pilot.press("enter")
            assert await wait_for(pilot, lambda: isinstance(app.screen, AgentApproval))
            assert "headroom_pct" in app.screen.detail
            assert app.cfg.headroom_pct == before               # nothing yet
            await pilot.click("#aa_yes" if answer == "yes" else "#aa_no")
            assert await wait_for(pilot, lambda: not view.running)
            assert app.cfg.headroom_pct == expected


async def test_irreversible_confirmation_needs_the_word() -> None:
    from textual.app import App
    from textual.widgets import Button
    from llamactl.screens.agent_approval import AgentApproval

    class Host(App[None]):
        def on_mount(self) -> None:
            self.push_screen(AgentApproval("delete_preset(x)", "", "chat"))
    app = Host()
    async with app.run_test() as pilot:
        yes = app.screen.query_one("#aa_yes", Button)
        assert yes.disabled
        app.screen.query_one("#aa_word", Input).value = "chat"
        await pilot.pause(0.05)
        assert not yes.disabled
