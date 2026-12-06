# Local web view implementation plan

[Spec §27](SPEC.md#27-local-web-view) is the approved scope. This document expands the six existing DAVE milestones into implementation steps and acceptance checks; task status and evidence stay on the board. The CLI/TUI defaults stay unchanged.

## Approved launch decisions

1. **Scope:** Ship Overview, Models/Tuning, Serving, and basic Setup/Settings first. Discover/downloads, engine management, and stacks are follow-ups.
   *Revised 2026-12-06:* Stacks, Discover (search and one managed download), Usage, Hardware and read-only Engines join the first release; engine installs and credential editing stay follow-ups.
2. **Visual direction:** Use the dark Signal palette with the Ops Deck layout. *Revised 2026-12-06:* use the Signal concept's left sidebar, collapsing to a top bar on narrow screens. Lead with gateway and loaded-model status, with hardware and throughput charts below.
3. **Access:** Keep the admin UI loopback-only, even if the inference gateway serves LAN clients. Remote administration is out of scope.

The management agent is not required for launch. Decide whether to bring it to the browser after the core workflows are in use.

## 1. Define web-view scope and visual direction

- Use the approved launch/follow-up split in §27 to map the CLI/TUI workflows to browser screens. Keep chat and remote/multi-host administration out of launch.
- Sketch the dark-only overview, model workspace, and serving view using Signal and Ops Deck as references. Show a narrow layout, keyboard focus, empty state, and stale/offline state. Agree on the metrics actually available and worth charting.
- **Exit:** Record the owner-approved launch scope and produce sketches and a metric inventory that make the implementation ready to start.
- **Design handoff:** [Wireframes](web-view-wireframes.svg) and [launch metric inventory](web-view-metrics.md).

## 2. Build the local web app foundation

- Start with tests for explicit `llamactl web` dispatch, a separate loopback listener, and the packaged page shell. Starting the web view must not start inference, and no-argument startup must still open the TUI.
- Package local HTML/CSS/JS without new runtime dependencies or external assets. Establish typed request/response contracts and reuse core functions rather than parsing CLI output.
- In the read-only foundation, validate Host and Origin, serve only allowlisted assets, and reject writes. Before exposing the first mutating route, implement and test per-session mutation tokens and keep responses free of credentials. Keep gateway networking settings separate from the admin listener.
- **Exit:** An installed build serves the shell from scratch state; invalid management requests are refused; CLI and TUI entry points are unchanged.

## 3. Build a live hardware and serving dashboard

- Compose an overview snapshot from `hardware`, `serving`, and `metrics`. Include timestamps, units, and availability; start with bounded polling and bounded in-browser chart history.
- Show device memory occupancy and headroom, loaded models, gateway/session status, supported usage trends, and a bounded log tail. Add text summaries and endpoint copy without exposing credentials.
- **Exit:** Fake-data tests distinguish zero, missing, stale and offline data. A browser walkthrough confirms refresh preserves focus and in-progress edits, including at narrow widths and with reduced motion.

## 4. Build the model library, planner and tuning workspace

- Reuse library and planner functions for search, fit verdicts, intent selection and explained plans. Reuse preset validation and distinguish saved, running and pending-next-load settings.
- Add guided tuning as one managed local llama.cpp job with progress, cancellation and per-workload results. Compare the starting profile (saved preset if available) against the candidate. Require explicit acceptance to create or replace the preset; leave advanced tuning and other engines to the CLI/TUI.
- **Exit:** With a fake runner, verify accepted, cancelled, rejected and failed tuning flows. Only acceptance changes the saved preset, and running settings follow existing next-load behavior.

## 5. Add serving controls and remaining management workflows

- Connect gateway and standalone lifecycle actions and model load/unload to existing operations. Show the affected target before disruptive actions, report errors, and refresh from authoritative state after each action.
- Add first-run setup and basic local settings; verify existing state is reused. Show recent gateway HTTP statuses and timings in Serving; keep raw process logs in the CLI/TUI. Keep Discover/downloads, engine management, and stacks sequenced as follow-ups.
- **Exit:** From scratch state with a fake engine, complete setup, start the gateway, load a model, inspect logs and copy its endpoint, then unload and stop it. Cancelled confirmations and rejected requests make no changes.

## 6. Verify, package and document the web view

- Run `.venv/bin/pytest -q` from a `llamactl` checkout. Isolate web tests with scratch `LLAMACTL_HOME` and fake engines; do not use the real config, models, or llama.cpp install.
- Verify wheel and sdist assets and smoke-test the installed command. Check keyboard navigation, visible focus, dark native controls, reduced motion, narrow layouts, and recovery after a refresh failure.
- Document launch, local administration versus inference access, and the CLI/TUI alternatives for deferred workflows. Review the implementation against §27 and record check results and any gaps on DAVE before owner sign-off.
- **Exit:** A clean package install can run the web view; launch criteria and regression checks pass; known limitations are documented.
