"""The agent's conversation: model call, tool dispatch, step cap, approval and cancel.

The transcript is always kept in the OpenAI native shape (assistant ``tool_calls`` and
``tool`` messages). A model that cannot take native tool calls is driven through a strict
JSON action format instead: `flatten` rewrites the transcript for it on every send, and its
JSON replies are stored back as native calls, so a saved session reads the same either way.

Pure: the model, the approval prompt, the clock and the cancel flag arrive as arguments.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from .. import advisor
from .tools import Registry, Risk, Tool, ToolError, parse_arguments

MAX_STEPS = 12             # tool calls per request before the loop asks to continue
MAX_BAD = 3                # consecutive unusable replies before giving up
JSON_HINT = ("tool", "action", "args")

Chat = Callable[[list[dict], list[dict] | None], dict]
"""Sends a conversation (and the tool specs, or None) and returns the assistant message."""

Approve = Callable[[Tool, dict[str, Any]], bool]
"""Asks the user to allow a changing tool; True lets it run."""

Confirm = Callable[[Tool, dict[str, Any]], bool]
"""The second question for an irreparable tool (the user types the target's name)."""


class ToolsRejected(Exception):
    """The model or engine refused a request that carried tool specs (no native tool calls)."""


@dataclass
class Event:
    """Something the UI shows as it happens.

    Attributes:
        kind: "assistant" (a reply with text), "call" (a tool is starting), "result" (its
            output), "denied" (the user said no, or approval is unavailable), "mode" (the
            loop switched to the JSON format), "limit" (the step cap was reached).
        text: The reply, the result or the note.
        tool: Tool name for call / result / denied.
        args: Its validated arguments.
        id: The call id that ties a call to its result.
    """

    kind: str
    text: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    id: str = ""


@dataclass
class LoopResult:
    """How a run ended.

    Attributes:
        state: "done" (final answer), "limit" (step cap, may continue), "cancelled" or
            "failed".
        text: The final answer, or the last reply when it did not finish.
        error: Why it failed ("" otherwise).
    """

    state: str
    text: str = ""
    error: str = ""


def json_instructions(registry: Registry) -> str:
    """The reply format for a model without native tool calls.

    Args:
        registry: The tools it may call.

    Returns:
        A block appended to the system prompt.
    """
    lines = [f"- {t.name}({', '.join(p.name + ('' if p.required else '?') for p in t.params)})"
             f": {t.doc}" for t in registry.tools.values()]
    return ("\n\nTOOLS. Reply with exactly one JSON object per turn and nothing else.\n"
            'To call a tool: {"action": "tool", "tool": "<name>", "args": {...}}\n'
            'To answer the user: {"action": "answer", "text": "<your answer>"}\n'
            "Tool results come back as the next user message. Available tools:\n"
            + "\n".join(lines))


def flatten(messages: list[dict], registry: Registry) -> list[dict]:
    """Rewrite a native transcript as plain chat for the JSON format.

    Args:
        messages: The stored transcript.
        registry: The tools (listed in the system message).

    Returns:
        Messages with only system / user / assistant roles.
    """
    out: list[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            out.append({"role": "system", "content": str(m.get("content", ""))
                        + json_instructions(registry)})
        elif role == "assistant" and m.get("tool_calls"):
            call = m["tool_calls"][0]["function"]
            out.append({"role": "assistant", "content": json.dumps(
                {"action": "tool", "tool": call["name"],
                 "args": parse_arguments(call.get("arguments"))})})
        elif role == "tool":
            out.append({"role": "user", "content": f"Result of {m.get('name', 'the tool')}:\n"
                                                   f"{m.get('content', '')}"})
        else:
            out.append({"role": str(role), "content": str(m.get("content") or "")})
    return out


def parse_json_reply(text: str) -> tuple[str, Any, str] | None:
    """Read a JSON-format reply.

    Args:
        text: The assistant's text.

    Returns:
        ``("tool", args, name)`` for a call, ``("answer", None, answer text)`` for an answer,
        or None when the text holds no usable object.
    """
    data = advisor._json_object(text)
    if not isinstance(data, dict):
        return None
    action, tool = str(data.get("action") or ""), str(data.get("tool") or "")
    if action == "answer" or (not tool and "text" in data):
        return "answer", None, str(data.get("text") or data.get("answer") or "")
    if tool and action in ("", "tool", "lookup"):
        return "tool", data.get("args") if "args" in data else {}, tool
    return None


class AgentLoop:
    """Drives one conversation until the model answers, the cap is hit, or it is cancelled.

    Args:
        chat: Model call; raises `ToolsRejected` when the server will not take tool specs.
        registry: The tools.
        max_steps: Tool calls allowed per `run`.
        approve: Asks the user before a changing tool; without it only READ tools run.
        confirm: The second confirmation an irreparable tool needs on top of `approve`;
            without it irreparable tools never run.
        on_event: Receives every `Event` (called on the running thread).
        cancel: Set to stop before the next model or tool call.
        native: Start with native tool calls (False forces the JSON format).
    """

    def __init__(self, chat: Chat, registry: Registry, *, max_steps: int = MAX_STEPS,
                 approve: Approve | None = None, confirm: Confirm | None = None,
                 on_event: Callable[[Event], None] | None = None,
                 cancel: threading.Event | None = None, native: bool = True) -> None:
        self.chat, self.registry, self.max_steps = chat, registry, max_steps
        self.approve, self.confirm, self.on_event = approve, confirm, on_event
        self.cancel = cancel or threading.Event()
        self.native = native
        self._n = 0                               # call ids

    def _emit(self, kind: str, **kw: Any) -> None:
        if self.on_event is not None:
            self.on_event(Event(kind, **kw))

    def _send(self, messages: list[dict]) -> dict:
        """One model call in the current format, switching to JSON when tools are rejected."""
        try:
            if self.native:
                return self.chat(messages, self.registry.specs())
            return self.chat(flatten(messages, self.registry), None)
        except ToolsRejected:
            if not self.native:
                raise
            self.native = False
            self._emit("mode", text="This model does not take native tool calls; using the "
                                    "JSON action format.")
            return self.chat(flatten(messages, self.registry), None)

    def run(self, messages: list[dict]) -> LoopResult:
        """Continue the conversation until it ends or pauses.

        Args:
            messages: The transcript, ending with a user or tool message; the assistant's
                replies and tool messages are appended in place.

        Returns:
            How it ended. ``limit`` means the step cap was reached: call `run` again to go on.
        """
        used = bad = 0
        last = ""
        while True:
            if self.cancel.is_set():
                return LoopResult("cancelled", last)
            if used >= self.max_steps:
                self._emit("limit", text=f"{used} tool calls used")
                return LoopResult("limit", last)
            try:
                reply = self._send(messages)
            except Exception as e:                       # the model call failing ends the run
                return LoopResult("failed", last, str(e))
            if self.cancel.is_set():
                return LoopResult("cancelled", last)
            calls = self._calls_of(reply)
            text = str(reply.get("content") or "").strip()
            if calls is None and text:
                parsed = parse_json_reply(text)
                if parsed and parsed[0] == "tool":
                    calls = [(f"call_{self._next()}", parsed[2], parsed[1])]
                elif parsed and parsed[0] == "answer":
                    text = parsed[2]
                elif any(f'"{h}"' in text for h in JSON_HINT) and "{" in text and not self.native:
                    calls = []                            # looks like a broken call
            if calls:
                last = text or last
                messages.append({"role": "assistant", "content": text or None, "tool_calls": [
                    {"id": cid, "type": "function",
                     "function": {"name": name, "arguments": json.dumps(args)
                                  if not isinstance(args, str) else args}}
                    for cid, name, args in calls[:1]]})
                if text:
                    self._emit("assistant", text=text)
                cid, name, raw = calls[0]
                if len(calls) > 1:
                    # one call per turn keeps the transcript and approvals simple; the model
                    # asks for the rest after seeing the first result
                    messages[-1]["tool_calls"] = messages[-1]["tool_calls"][:1]
                messages.append({"role": "tool", "tool_call_id": cid, "name": name,
                                 "content": self._run_call(cid, name, raw)})
                used += 1
                bad = 0
                continue
            if calls == [] or not text:
                bad += 1
                if bad >= MAX_BAD:
                    return LoopResult("failed", last, "the model gave no usable reply")
                messages.append({"role": "assistant", "content": text or "(no reply)"})
                messages.append({"role": "user", "content": (
                    "Reply with a tool call or an answer, in the format described." if text
                    else "Your reply was empty. Call a tool or answer the question.")})
                continue
            messages.append({"role": "assistant", "content": text})
            self._emit("assistant", text=text)
            return LoopResult("done", text)

    def _next(self) -> int:
        self._n += 1
        return self._n

    def _calls_of(self, reply: dict) -> list[tuple[str, str, Any]] | None:
        """Native tool calls of a reply as (id, name, raw arguments); None when it has none."""
        raw = reply.get("tool_calls")
        if not isinstance(raw, list) or not raw:
            return None
        out = []
        for c in raw:
            fn = c.get("function") if isinstance(c, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                out.append((str(c.get("id") or f"call_{self._next()}"), str(fn["name"]),
                            fn.get("arguments")))
        return out or None

    def _refusal(self, tool: Tool, args: dict[str, Any], risk: Risk) -> str:
        """Why a changing call may not run ("" when the user allowed it).

        Both questions are asked in the loop, not by the tools, so a tool cannot skip them and
        the model cannot talk its way past them.

        Args:
            tool: The tool.
            args: Validated arguments.
            risk: The call's level (CHANGE or IRREPARABLE).

        Returns:
            The reason, or an empty string.
        """
        if self.approve is None:
            return "changes are not available in this session"
        if not self.approve(tool, args):
            return "the user declined this change"
        if risk is Risk.IRREPARABLE:
            if self.confirm is None:
                return "irreparable changes are not available in this session"
            if not self.confirm(tool, args):
                return "the user did not confirm this irreversible change"
        return ""

    def _run_call(self, cid: str, name: str, raw: Any) -> str:
        """Validate, approve and run one call; the text becomes the tool message."""
        tool = self.registry.tools.get(name)
        if tool is None:
            return f"error: there is no tool {name!r}; tools: {', '.join(self.registry.tools)}"
        try:
            args = tool.check(parse_arguments(raw))
        except ToolError as e:
            return f"error: {e}"
        self._emit("call", tool=name, args=args, id=cid, text=tool.describe(args))
        risk = tool.risk_for(args)
        if risk is not Risk.READ:
            note = self._refusal(tool, args, risk)
            if note:
                self._emit("denied", tool=name, args=args, id=cid, text=note)
                return f"not run: {note}. Do not retry it; explain what you would have done."
        try:
            out = self.registry.execute(tool, args)
        except ToolError as e:
            out = f"error: {e}"
        except Exception as e:                              # a tool must never kill the loop
            out = f"error: {type(e).__name__}: {e}"
        self._emit("result", tool=name, args=args, id=cid, text=out)
        return out
