# llamactl-agent: checklist

Plan: [plan.md](plan.md). Design: [SPEC section 26](../SPEC.md). Tick items in the commit that
completes them. Mirrors Phase 53 in [../TODO.md](../TODO.md).

## Phase A: tab, model, read-only tools, web

- [ ] Config `agent` block (model, searxng_url, large_download_gb, opened) and Settings section
- [ ] Tool registry with risk levels; READ tools (hw, ls, plan, ps, stats, engines, config get, logs, docs, arch support)
- [ ] Secrets masked in every tool result and in the opening context
- [ ] `http_get` helper; GitHub, PyPI and Hugging Face tools; web search (DuckDuckGo / SearXNG) and page fetch
- [ ] Fetched text wrapped as untrusted data
- [ ] Loop: native tool calls with JSON fallback, retry on malformed output, step cap with Continue, cancel
- [ ] Opening context and on-topic system prompt (diagnose unsupported architectures)
- [ ] Find models: request first, fit verdict tags, download proposal text
- [ ] Saved, reopenable sessions
- [ ] Agent tab: transcript, collapsible tool cards, Stop / Esc, Continue, session menu, nav entry
- [ ] Disclaimer modal on every open with the counter
- [ ] README and SPEC updated
- [ ] Owner: ask it about your engines and a model; check cards, masking and the disclaimer

## Phase B: changing tools

- [ ] Approval flow showing the exact command; Approve / Deny reach the model
- [ ] download (size and free disk shown), engine install / update / switch
- [ ] config and preset edits with a before / after diff
- [ ] load, unload, stop, tune (result in the reader)
- [ ] Irreparable tools with a second confirmation: model / folder delete, preset / stack / session delete, engine remove and update, bulk config overwrite
- [ ] Large download rule: over `agent.large_download_gb` or under 10% disk free afterwards
- [ ] Verify-after-fix step in the prompt
- [ ] Owner: approve and deny a change; try a delete and confirm the second step

## Phase C: entry points

- [ ] Ask agent button on failed download, load, unsupported architecture and tune failure
- [ ] `Ctrl+A` jumps to the agent tab (no binding or input conflicts)
- [ ] Owner: reproduce the inkling-loop unsupported-architecture error and let the agent fix it
