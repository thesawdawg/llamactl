# llamactl-agent: implementation plan

Design: [SPEC section 26](../SPEC.md). Checklist: [todo.md](todo.md). This file says how the
design is built, phase by phase; each phase ends with a committed, tested, hand-checkable
state. Never `git push`; Conventional Commits; no co-author trailer.

## Goal

A focused assistant in the TUI that works only on llamactl. It runs llamactl commands through
typed tools, searches the web and GitHub / PyPI / Hugging Face, and resolves problems such as
"the engine does not support the inkling-loop architecture" by diagnosing, proposing the exact
fix and running it once approved.

## Decisions already made

| Topic | Decision |
|---|---|
| Autonomy | Read-only tools run freely; every changing tool waits for Approve |
| Irreparable | Second confirmation: model/folder deletes, preset/stack/session deletes, engine uninstall or replace (incl. `llamactl update`), bulk config overwrite, large downloads |
| Large download | Setting `agent.large_download_gb` (default 20), also when under 10% disk would stay free |
| Placement | Full-screen tab, `Ctrl+A` from anywhere, "Ask agent" buttons on errors |
| Model | Settings select of chat presets (`agent.model`); empty = off |
| Protocol | Native OpenAI tool calls, JSON action fallback with retry |
| Context | Screen, last error, config, host, engines, logs, tune and download history, bundled docs; secrets masked |
| Execution | Typed tools wrapping CLI code paths, table marks each read-only / changing / irreparable |
| Web | stdlib HTTP only: GitHub API, PyPI JSON, Hugging Face API, keyless DuckDuckGo HTML or a SearXNG URL; fetched text is untrusted |
| Find models | Search by request first, tag each result with the host fit verdict, drop nothing |
| Bounds | 12 tool calls per request then Continue; Stop / Esc; on-topic system prompt |
| Sessions | Saved and reopenable; tool calls are collapsible cards |
| Disclaimer | Modal on every open with an open counter (`agent.opened`) |

## Building blocks that already exist

- `advisor.advise` is a JSON lookup loop over a `Call` and a tool table; the agent loop
  generalises it (tools with arguments, approvals, streaming events) instead of copying it.
- `actions.py` holds the validated change paths the UI uses (config edits, downloads, engine
  install, load / unload, tune); tools call these, never shell strings.
- `hf.py` and `whatsnew.py` already search Hugging Face and judge fit; `support.py` knows which
  architectures a build runs; `cfgedit.KEYS` is the config key whitelist.
- `app.run_bg`, `ReaderScreen`, `ButtonBar` and the `Select`-of-chat-presets in Settings
  (`_guide_options`) are reused for the UI.

## New modules

| Module | Role |
|---|---|
| `llamactl/agent/__init__.py` | Package docstring |
| `agent/tools.py` | `Tool` dataclass (name, doc, params, `risk`, `run`) and the registry; `Risk` = READ, CHANGE, IRREPARABLE |
| `agent/loop.py` | Pure conversation loop: model call, tool dispatch, step cap, approval hook, events |
| `agent/protocol.py` | Native tool-call parsing and the JSON fallback, retry on malformed output |
| `agent/context.py` | Opening context from app state, secrets masked |
| `agent/web.py` | GitHub, PyPI, Hugging Face and web search / fetch clients over one HTTP helper |
| `agent/session.py` | Saved sessions (JSON under the state dir), list / open / clear |
| `llamactl/views/agent.py` | The tab: transcript, tool cards, input, Stop, pending approval |
| `screens/agent_notice.py` | The disclaimer modal |
| `screens/agent_approval.py` | Approve / Deny modal and the second-confirmation step |

Everything below the view is pure (callables for the model, tools, HTTP and clock) so tests
use fakes and never touch a server, the network or the disk.

## Phase A: tab, model, read-only tools, web

1. Config: `agent: AgentSettings(model, searxng_url, large_download_gb, opened)` with
   `from_dict` / `to_dict` and defaults; Settings section **Agent** with the model select
   (chat presets, "Off"), SearXNG URL and the download threshold field.
2. `agent/tools.py` and the READ tools: hw, ls, plan, ps, stats, engines, config get, logs,
   docs search, architecture support check (`support.py`). Secrets masked in every result.
3. `agent/web.py`: one `http_get` helper (timeout, size cap, user agent, no cookies), then
   GitHub (releases, issues, PRs, code search; optional token from the config), PyPI, Hugging
   Face (model card, `config.json` architectures, files) and web search / page fetch to text.
   Results are wrapped as untrusted data in the prompt.
4. `agent/protocol.py` and `agent/loop.py`: native tool calls when the preset supports them,
   JSON fallback otherwise; step cap with a "continue" event; cancel flag; events for the UI.
5. `agent/context.py` and the system prompt: on topic, what each tool is for, how to diagnose
   an unsupported architecture (arch from the file or card, `support.py`, release search).
6. Find models: a tool that searches Hugging Face by the request and tags each result with
   the existing fit verdict for the host.
7. `agent/session.py`: save after every turn; open, list and clear.
8. The tab (`views/agent.py`): transcript in the soft reader style, collapsible tool cards,
   input, Stop / Esc, Continue, session menu. Nav entry. Disclaimer modal with counter.
9. Docs: README section, SPEC kept in step, TODO ticked.

Tests (few, essential): loop with a scripted model (tool dispatch, step cap, malformed JSON
retry, cancel), secret masking, the tool table marks every tool with a risk, web clients with
a fake `http_get`, session round trip, Settings save of the agent keys, the tab shows a
transcript and a card.

## Phase B: changing tools

1. `Risk.CHANGE` tools over the existing actions: download (with size and free disk first),
   engine install / update / switch, config and preset edits (before / after diff via
   `cfgedit`), load, unload, stop, tune (result opens in the reader).
2. Approval: the loop pauses on a CHANGE tool and emits an approval event with the exact
   command; `screens/agent_approval.py` shows it with Approve / Deny, and the result (or the
   denial) goes back to the model. Nothing runs without that event being answered.
3. `Risk.IRREPARABLE` tools: model and folder deletes (`deletion.py`), preset / stack /
   session deletes, engine remove and `llamactl update`, bulk config overwrite, downloads
   over `agent.large_download_gb` or leaving under 10% disk. A second step (second button or
   typing the name) is required, enforced in the loop and not in the prompt.
4. Verify-after-fix: after an approved fix the prompt tells the model to re-check the
   failing step and report.

Tests: no CHANGE or IRREPARABLE tool runs without an approval answer (including when the
model asks twice, or sends a malformed approval), denial is reported back, the second
confirmation cannot be skipped by approving once, threshold logic for downloads.

## Phase C: entry points

1. "Ask agent" button on failed download, failed load, unsupported-architecture warning and
   tune failure; it opens the tab with the error as the first message.
2. `Ctrl+A` binding after checking `app.py` bindings and inputs for conflicts.
3. Owner check: reproduce "engine does not support inkling-loop" and let the agent fix it.

## Risks and how the plan handles them

- Weak local models and tool calls: JSON fallback, retry on malformed replies, Settings hint.
- Prompt injection through web text: marked untrusted; changes need approval regardless.
- Runaway loops: step cap, Stop, per-call timeouts, output truncation.
- A wrong "fix" being run: exact command shown, diff shown, irreparable steps double-confirmed.
- Disclaimer fatigue is intended and funny; the counter is the joke.
