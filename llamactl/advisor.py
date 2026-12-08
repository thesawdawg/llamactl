"""LLM-guided tuning: a gateway-served model proposes the starting profile and goals.

The guide is a chat-completions conversation with a model already loaded in the gateway.
It receives the model's metadata, the host's hardware, the reviewed profile and goals,
the planner's estimate and the model's recent trial history; it may spend a few turns
calling lookup tools (llamactl docs, ``llama-server --help``) and ends with one JSON
object proposing changes to the profile, the tuning goals and/or llamactl settings.

Every proposal is validated here — profile fields against ``schema``, goals against
``TuningGoals``, config keys against ``cfgedit.KEYS`` — and nothing is applied without
the user's approval: the CLI and the TUI show the proposal first. When the guide is
not configured, unreachable or answers badly, tuning simply proceeds with the
deterministic search.

This module is pure: chat calls and tool lookups arrive as callables so tests never
touch a server, the disk or the network.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from . import cfgedit, intents, planner, schema
from .config import Config, Profile
from .gguf import ModelInfo
from .goals import TuningGoals
from .hardware import Host

MAX_ROUNDS = 6                # tool lookups before the guide must commit to an answer
MAX_ATTEMPTS = 10             # total replies, including malformed ones that get nudged
TRIALS_IN_PROMPT = 6          # recent trials of this model shown to the guide
TOOL_RESULT_CHARS = 4000      # a lookup answer is truncated to this many characters

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
GOALS_KINDS = {"min_effective_tps": float, "min_prompt_tps": float, "min_gen_tps": float,
               "max_context": int, "benchmark": str, "max_latency_ms": float}

Tool = Callable[[str], str]
Call = Callable[[list[dict]], str]

SYSTEM_PROMPT = """\
You are the tuning guide inside llamactl, a llama.cpp manager. A tune launches real
servers and measures them; your job is to propose a good STARTING POINT for one tune —
launch settings, goal values and optionally llamactl settings. A deterministic search
then measures and refines whatever you propose, so favour safe, memory-fitting choices
over cleverness.

Reply with exactly one JSON object per turn, no prose around it. Two kinds of turn:

1. Look something up (only when the answer changes what you recommend):
   {"action": "lookup", "tool": "search_docs", "query": "..."}
   {"action": "lookup", "tool": "llamacpp_help", "query": "..."}
2. Commit to a recommendation:
   {"action": "recommend",
    "notes": "short rationale for the user, plain text",
    "profile": {"<setting>": <value>, ...},
    "goals": {"<goal>": <value>, ...},
    "config": {"<key>": "<value>", ...}}

Rules:
- Only use keys from the "editable" lists; anything else is rejected.
- The profile must keep the model inside the usable memory shown — the estimates in
  "plan" tell you how it currently fits; do not propose a larger footprint than the
  hardware can hold unless you also change placement to compensate.
- "profile" changes apply to this tune only. "goals" changes relax or tighten what the
  tune must measure. "config" changes update llamactl settings; prefer profile/goals.
- Omit groups you have no changes for. An empty {"action": "recommend"} means the
  reviewed settings are already good.
- Everything you propose is shown to the user and applied only after approval."""


def _json_object(text: str) -> dict | None:
    """The first JSON object in a reply, tolerating fences and surrounding prose.

    Args:
        text: Raw assistant message.

    Returns:
        The decoded object, or None when none parses.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text.strip(), flags=re.S).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except ValueError:
        pass
    start = text.find("{")
    while start >= 0:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            depth += (ch == "{") - (ch == "}")
            if depth == 0:
                try:
                    data = json.loads(text[start:i + 1])
                    return data if isinstance(data, dict) else None
                except ValueError:
                    break
        start = text.find("{", start + 1)
    return None


def _trial_row(trial: Any) -> dict:
    """One trial record reduced to what the guide needs to see."""
    profile = trial.profile if isinstance(trial.profile, dict) else {}
    keep = ("ctx_size", "parallel", "gpu_layers", "n_cpu_moe", "fit", "cache_type_k",
            "cache_type_v", "flash_attn", "threads", "ubatch_size", "batch_size")
    m = trial.measurement
    return {
        "intent": trial.intent,
        "profile": {k: profile[k] for k in keep if profile.get(k) not in (None, "")},
        "ok": m.ok, "error": (m.error or "")[:120],
        "prompt_tps": round(m.prompt_tps, 1), "gen_tps": round(m.gen_tps, 1),
        "effective_tps": round(m.effective_tps, 1),
        "vram_used_gb": round(m.vram_used / 1e9, 2), "ram_used_gb": round(m.ram_used / 1e9, 2),
        "benchmark": m.benchmark_level,
    }


def build_messages(cfg: Config, info: ModelInfo, host: Host, intent: intents.Intent,
                   profile: Profile, goals: TuningGoals, plan: planner.Plan,
                   trials: tuple) -> list[dict]:
    """The opening conversation: system rules plus one user message of context.

    Args:
        cfg: Config (for editable config keys and their current values).
        info: Model metadata of the model being tuned.
        host: Hardware snapshot the tune will run on.
        intent: What the model is being tuned for.
        profile: Reviewed starting profile (what the guide may improve).
        goals: Current tuning goals.
        plan: The planner's estimate for `profile`.
        trials: `Calibration` trials; the most recent for this model are shown.

    Returns:
        [{"role": "system", ...}, {"role": "user", ...}].
    """
    tiers, target, floor = planner.ctx_bounds(intent, info)
    recent = [t for t in trials if t.model == str(info.path)][-TRIALS_IN_PROMPT:]
    context = {
        "model": {
            "path": str(info.path), "architecture": info.architecture,
            "size_gb": round(info.size / 1e9, 2), "layers": info.n_layer,
            "ctx_train": info.ctx_train, "experts": info.expert_count,
            "expert_ramable_gb": round(sum(info.expert_bytes) / 1e9, 2),
        },
        "hardware": {
            "devices": [{"name": g.name, "backend": g.backend,
                         "total_gb": round(g.total / 1e9, 2),
                         "free_gb": round(g.free / 1e9, 2),
                         "reserved_gb": round(g.reserved / 1e9, 2)} for g in host.gpus],
            "unified": host.unified,
            "ram_total_gb": round(host.ram_total / 1e9, 2),
            "ram_free_gb": round(host.ram_free / 1e9, 2),
            "cpu": {"name": host.cpu_name, "cores": host.cpu_cores,
                    "threads": host.cpu_threads},
            "headroom_pct": cfg.headroom_pct,
        },
        "intent": {"key": intent.key, "slots": intent.slots, "ctx_tiers": list(tiers),
                   "ctx_target": target, "ctx_floor": floor,
                   "ctx_ceiling": planner.ctx_ceiling(intent, info)},
        "reviewed_profile": profile.to_dict(),
        "goals": goals.to_dict(),
        "plan": {"verdict": plan.verdict, "ctx_per_slot": plan.ctx_per_slot,
                 "needs_gb": round(plan.budget.total() / 1e9, 2),
                 "warnings": list(plan.warnings)},
        "recent_trials_for_this_model": [_trial_row(t) for t in recent],
        "editable": {
            "profile_keys": sorted(schema.by_key),
            "goals_keys": sorted(GOALS_KINDS),
            "config_keys": sorted(set(cfgedit.names()) - {"bin_dir", "model_dirs"}),
        },
        "current_config": {k: v for k, v in cfgedit.show(cfg).items() if k != "urls"},
    }
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(context, indent=1)}]


@dataclass
class GuideOutcome:
    """What the conversation produced.

    Attributes:
        proposal: The model's last JSON object, or None when it never committed.
        tool_log: "tool: query" entries of the lookups it made, in order.
        attempts: Replies consumed.
        error: Why there is no proposal ("" on success).
    """
    proposal: dict | None
    tool_log: tuple[str, ...] = ()
    attempts: int = 0
    error: str = ""


def advise(messages: list[dict], call: Call, tools: dict[str, Tool], *,
           max_rounds: int = MAX_ROUNDS, max_attempts: int = MAX_ATTEMPTS,
           on_message: Callable[[dict], None] | None = None) -> GuideOutcome:
    """Run the lookup loop until the guide commits, the budget ends or it stalls.

    Each reply must be one JSON object: ``{"action": "lookup", "tool", "query"}`` is
    executed and its answer fed back; anything holding ``profile``/``goals``/``config``/
    ``notes`` or an explicit ``"action": "recommend"`` ends the conversation. Malformed
    replies and unknown tools are answered with a nudge and cost an attempt.

    Args:
        messages: Opening conversation from `build_messages`; mutated in place.
        call: Sends the conversation and returns the assistant's reply text.
        tools: Lookup name to implementation.
        max_rounds: Most tool lookups to honour; later ones are told the budget is out.
        max_attempts: Most replies before giving up.
        on_message: Receives every message appended during the loop (guide replies,
            tool answers, nudges) so a caller can show the live transcript; it runs
            on the caller's thread, so a UI must marshal to its own.

    Returns:
        The outcome; check ``proposal``/``error``.
    """
    log: list[str] = []

    def say(role: str, content: str) -> None:
        msg = {"role": role, "content": content}
        messages.append(msg)
        if on_message is not None:
            on_message(msg)

    for attempt in range(1, max_attempts + 1):
        text = call(messages)
        data = _json_object(text) or {}
        say("assistant", text)
        tool = str(data.get("tool") or "")
        if str(data.get("action") or "") == "lookup" or (tool and "action" not in data):
            if tool not in tools:
                say("user", f"Unknown tool {tool!r}; tools: {', '.join(tools)}. "
                            "Reply with one JSON object.")
            elif len(log) >= max_rounds:
                say("user", "The lookup budget is spent; commit to a recommendation now.")
            else:
                query = str(data.get("query") or "")[:200]
                try:
                    result = tools[tool](query) or "no matching documentation"
                except Exception as e:                            # a tool must never kill the tune
                    result = f"lookup failed: {e}"
                log.append(f"{tool}: {query}")
                say("user", f"{tool}({query!r}) answered:\n{result[:TOOL_RESULT_CHARS]}")
            continue
        if data or not text.strip():
            return GuideOutcome(data or None, tuple(log), attempt,
                                "" if data else "the guide sent an empty reply")
        say("user", "Reply with exactly one JSON object, nothing else.")
    return GuideOutcome(None, tuple(log), max_attempts,
                        "the guide did not produce a recommendation")


def message_line(message: dict) -> str:
    """One transcript line for a conversation message: who sent it, then the text.

    Args:
        message: A ``{"role", "content"}`` entry; "assistant" is the guide, "user"
            entries during the loop are tool answers and nudges fed back to it.

    Returns:
        ``"guide: ..."`` or ``"llamactl: ..."``.
    """
    who = "guide" if message.get("role") == "assistant" else "llamactl"
    return f"{who}: {message.get('content', '')}"


@dataclass
class GuideProposal:
    """A validated recommendation, ready to show and apply.

    Attributes:
        notes: The guide's rationale for the user.
        profile: Profile field to typed value (valid for `Profile.merged`).
        goals: Goal field to typed value (valid for `replace(goals, ...)`).
        config: `cfgedit` key to raw value text (valid for `cfgedit.apply`).
        rejected: "where: reason" entries for proposals dropped by validation.
        tool_log: Lookups the guide made.
        attempts: Replies the conversation took.
    """
    notes: str = ""
    profile: dict[str, Any] = field(default_factory=dict)
    goals: dict[str, Any] = field(default_factory=dict)
    config: dict[str, str] = field(default_factory=dict)
    rejected: tuple[str, ...] = ()
    tool_log: tuple[str, ...] = ()
    attempts: int = 0

    @property
    def changes(self) -> int:
        """How many approved suggestions the proposal carries."""
        return len(self.profile) + len(self.goals) + len(self.config)


def proposal_lines(proposal: GuideProposal, base: Profile,
                   goals: TuningGoals) -> list[str]:
    """Human-readable lines of a proposal for the CLI and the TUI modal.

    Args:
        proposal: A validated proposal.
        base: The profile it would change (for old values).
        goals: The goals it would change.

    Returns:
        Notes, one "where: old -> new" line per change, rejections, lookups.
    """
    lines: list[str] = []
    if proposal.notes:
        lines.append(proposal.notes)
    for key, value in proposal.profile.items():
        lines.append(f"profile {key}: {getattr(base, key, '?')} -> {value}")
    for key, value in proposal.goals.items():
        lines.append(f"goal {key}: {getattr(goals, key, '?')} -> {value}")
    for key, value in sorted(proposal.config.items()):
        lines.append(f"config {key}={value}")
    lines.extend(f"rejected: {item}" for item in proposal.rejected)
    if proposal.tool_log:
        lines.append("the guide consulted: " + "; ".join(proposal.tool_log))
    return lines


def _goals_value(key: str, value: Any) -> Any:
    """Coerce one proposed goal value to its field's type.

    Mirrors `TuningGoals.__post_init__`: floors are finite nonnegative numbers and
    ``benchmark`` is one of the suite names, so a bad suggestion is rejected here
    rather than dropping the whole proposal at apply time.

    Raises:
        ValueError: When the value cannot be coerced or is out of range.
    """
    want = GOALS_KINDS[key]
    if want is str:
        text = str(value).strip().lower()
        if text not in ("quick", "normal", "full"):
            raise ValueError("benchmark must be quick, normal or full")
        return text
    n = float(value)
    if not math.isfinite(n) or n < 0:
        raise ValueError("must be a finite nonnegative number")
    return int(n) if want is int else n


def validate(data: dict, cfg: Config, *, tool_log: tuple[str, ...] = (),
             attempts: int = 0) -> GuideProposal:
    """Split a raw recommendation into valid changes and rejected entries.

    Profile keys are checked against ``schema`` and coerced; goal keys against
    ``TuningGoals``' fields; config keys against ``cfgedit.KEYS`` (parsed but not
    applied — the caller applies after user approval). Unknown keys and bad values are
    rejected with reasons instead of failing the whole proposal.

    Args:
        data: The guide's final JSON object.
        cfg: Config, for the current values behind config proposals.
        tool_log: Lookups the conversation used.
        attempts: Replies the conversation took.

    Returns:
        The validated proposal.
    """
    out = GuideProposal(notes=str(data.get("notes") or "").strip(),
                        tool_log=tool_log, attempts=attempts)
    rejected: list[str] = []
    for key, value in (data.get("profile") or {}).items():
        setting = schema.by_key.get(key)
        if setting is None:
            rejected.append(f"profile.{key}={value!r}: unknown setting")
            continue
        try:
            out.profile[key] = schema.validate(setting, str(value))
        except (ValueError, TypeError) as e:
            rejected.append(f"profile.{key}={value!r}: {e}")
    for key, value in (data.get("goals") or {}).items():
        if key not in GOALS_KINDS:
            rejected.append(f"goals.{key}={value!r}: unknown goal")
            continue
        try:
            out.goals[key] = _goals_value(key, value)
        except (ValueError, TypeError, OverflowError) as e:
            rejected.append(f"goals.{key}={value!r}: {e}")
    for key, value in (data.get("config") or {}).items():
        entry = cfgedit.KEYS.get(key) if key not in ("bin_dir", "model_dirs") else None
        if entry is None:
            rejected.append(f"config.{key}={value!r}: unknown setting")
            continue
        try:
            entry.parse(str(value))
            out.config[key] = str(value)
        except ValueError as e:
            rejected.append(f"config.{key}={value!r}: {e}")
    out.rejected = tuple(rejected)
    return out


_HEADING = re.compile(r"^(#{1,4})\s+(.*)$", re.M)
_SHOWN = 1800                                       # characters of a section shown per hit
_HITS = 4


class _Text(HTMLParser):
    """Turn a docs HTML page into markdown-ish text with `##` headings."""

    SKIP = {"script", "style", "svg", "nav", "head"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self.SKIP:
            self._skip += 1
        elif tag in ("h1", "h2", "h3", "h4"):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in ("p", "li", "tr", "pre", "div", "section", "table"):
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in ("h1", "h2", "h3", "h4"):
            self.out.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.out.append(data)


def html_text(html: str) -> str:
    """Plain text of a docs page, headings kept as markdown `#` lines.

    Args:
        html: The page source.

    Returns:
        Readable text with collapsed whitespace.
    """
    parser = _Text()
    parser.feed(html)
    text = "".join(parser.out)
    lines = [ln.strip(" |") if ln.lstrip().startswith("|") else ln.strip()
             for ln in re.sub(r"[ \t]+", " ", text).splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _sections(name: str, text: str) -> list[tuple[str, str, str]]:
    """Split a document at its headings.

    Args:
        name: Document name.
        text: Markdown-ish text.

    Returns:
        (document, heading, body) triples; text before the first heading has heading "".
    """
    marks = list(_HEADING.finditer(text))
    if not marks:
        return [(name, "", text.strip())]
    out = [(name, "", text[:marks[0].start()].strip())] if marks[0].start() else []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append((name, m.group(2).strip(), text[m.end():end].strip()))
    return out


def _stem(word: str) -> str:
    """Crude plural/-ing folding so "presets" finds "preset" and "tuning" finds "tune"."""
    for tail in ("ing", "es", "s"):
        if word.endswith(tail) and len(word) - len(tail) >= 3:
            return word[:-len(tail)]
    return word


def _window(body: str, keys: list[str]) -> str:
    """The part of a long section around its best-matching line.

    Args:
        body: Section text.
        keys: Lower-case search words.

    Returns:
        The whole body when short, else about `_SHOWN` characters starting a few lines
        before the line that matches most words (so a table row keeps its header).
    """
    if len(body) <= _SHOWN:
        return body
    lines = body.splitlines()
    best = max(range(len(lines)), key=lambda i: sum(k in lines[i].lower() for k in keys))
    start = max(0, best - 3)
    out, size = [], 0
    for line in lines[start:]:
        if size + len(line) > _SHOWN:
            break
        out.append(line)
        size += len(line) + 1
    lead = "" if start == 0 else "..."
    return lead + "\n".join(out)


def search_docs(query: str, docs: tuple[tuple[str, str], ...]) -> str:
    """Rank doc sections for a query and return the best ones with their headings.

    Headings count far more than body text, sections that cover more of the query's words
    beat one word repeated, hyphens and underscores split words ("agent-stack" finds
    "agent" and "stack"), and plurals fold.

    Args:
        query: Free-text search.
        docs: (name, text) pairs to search.

    Returns:
        Up to four sections as "[document > heading] text", or an explanation.
    """
    terms = {_stem(t) for t in re.split(r"[^a-z0-9]+", query.lower()) if len(t) >= 3}
    exact = [w for w in query.lower().split() if len(w) >= 4 and re.search(r"[._/=-]", w)]
    scored: list[tuple[float, str, str, str]] = []
    for name, text in docs:
        for doc, heading, body in _sections(name, text):
            low, head = body.lower(), heading.lower()
            covered = [t for t in terms if t in low or t in head or t in doc.lower()]
            if not covered and not any(w in low for w in exact):
                continue
            score = sum(min(low.count(t), 5) + 6 * head.count(t) for t in covered)
            score += sum(12 * min(low.count(w), 3) for w in exact)   # `gateway.models_max` as written
            scored.append((score * (1 + len(covered) / max(len(terms), 1)), doc, heading, body))
    scored.sort(key=lambda s: -s[0])
    if not scored:
        names = ", ".join(name for name, _ in docs) or "none shipped"
        return f"nothing in the docs matches {query!r}; try fewer or different words (docs: {names})"
    keys = list(terms) + exact
    return "\n\n".join(f"[{doc}{' > ' + head if head else ''}] {_window(body, keys)}"
                       for _, doc, head, body in scored[:_HITS])


def llamactl_docs() -> tuple[tuple[str, str], ...]:
    """Every user-facing document: the README and the docs site, which ship in the package.

    Design notes (SPEC, TODO, plans) are left out; they describe intent, not behaviour.

    Returns:
        (name, text) pairs; the site pages are always present, the README only in a
        source checkout.
    """
    docs: list[tuple[str, str]] = []
    readme = PACKAGE_ROOT / "README.md"
    if readme.exists():
        docs.append(("README.md", readme.read_text(errors="replace")))
    site = Path(__file__).resolve().parent / "site"
    for page in ("agent.md", "reference.html", "guide.html", "index.html"):
        path = site / page
        if path.exists():
            text = path.read_text(errors="replace")
            docs.append((f"site/{page}", html_text(text) if page.endswith(".html") else text))
    return tuple(docs)


def llamacpp_help(bin_dir: str, query: str,
                run: Callable[..., Any]) -> str:
    """Matching lines of ``llama-server --help`` — the flag reference the binary ships.

    Args:
        bin_dir: Directory holding llama-server.
        query: Free-text search; matching flag lines (and their descriptions) win.
        run: ``subprocess.run``-compatible launcher.

    Returns:
        Up to ~60 matching lines, or an explanation.
    """
    try:
        proc = run([str(Path(bin_dir) / "llama-server"), "--help"],
                   capture_output=True, text=True, timeout=30)
        text = "\n".join(str(getattr(proc, a, "") or "") for a in ("stdout", "stderr"))
    except Exception as e:
        return f"llama-server --help failed: {e}"
    terms = {t.lower() for t in re.findall(r"[a-z0-9_-]{3,}", query)}
    lines = [ln for ln in text.splitlines()
             if terms and any(t in ln.lower() for t in terms)]
    return "\n".join(lines[:60]) or f"llama-server --help has nothing matching {query!r}"
