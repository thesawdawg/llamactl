# Changelog

All notable changes are documented here. Versions follow [Semantic Versioning](https://semver.org/).
This history covers every existing commit from the initial import through `bb79f6c`;
there are no earlier tagged releases. Commit entries retain their original subjects.

## [Unreleased]

## [0.3.0] - 2026-12-08

### Added

- Intent levels are editable per host: context min / target / max per slot, slots, KV cache
  and spill policy for each intent, in Settings ("Intent levels") or with
  `llamactl config intent.<intent>.<level>=VALUE` (`default` resets). Saved in
  `intent_levels`; only values that differ from the built-in table are stored.
- Headless hosts: `llamactl apply MANIFEST` serves the models a TOML manifest lists (aliases,
  intents, vision projectors, fixed settings), with `--pull` to download missing files from
  Hugging Face and `--prune` to serve nothing else; `llamactl up --foreground` runs the
  gateway as the main process (log on stdout, clean stop on SIGTERM, stale state dropped).
- `bin_dir` and `model_dirs` are settable with `llamactl config`.
- `deploy/docker`: a CUDA worker image, compose file and fleet deployment guide.

### Changed

- The gateway answers `/health` without the API key, as llama-server does, so health checks
  need no secret. Every other path still requires it.
- `llamactl config` reports only the settings whose value actually changed.

### Added

- feat: make intent levels editable per host (`6fcf75d`).
- feat: add apply manifests and a foreground gateway for headless hosts (`c71d489`).

### Fixed

- fix: keep the docker wheels folder in git (`545c3c0`).
- fix: avoid nested f-string quotes that break Python 3.11 (`83777e1`).

## [0.2.0] - 2026-12-08

llamactl is now a server-only manager: you choose what a model is for, it plans and
measures the settings, and everything is served from one OpenAI-compatible endpoint.
Design: `docs/SPEC.md`.

### Added

- Six intents (chat, agent, context, speed, api, embed) and a planner that estimates context,
  KV cache type, offload, threads and parallel slots for the detected hardware, with a reason
  for each setting (`dab39cf`, `0bc3a1b`, `e6e0bdc`, `9d892cb`).
- Backend-agnostic hardware detection through `llama-server --list-devices`, with an
  `nvidia-smi` fallback (`bf38263`).
- Measured tuning: launch a model with candidate settings, record memory and tokens per
  second, keep the best result, cancel a running trial, and use the trials to calibrate later
  estimates (`d8b00b4`, `1f3cffc`, `21322cc`).
- A gateway: one `llama-server` in router mode serves every model, named `alias` or
  `alias@intent`, with models loaded on demand and optional API key and idle sleep
  (`66bda9f`, `534a7ec`). Standalone servers stay available.
- Per-model presets and aliases in config version 3, with migration from 0.1.x (`ea9b0dc`,
  `7950799`).
- A headless CLI: `hw`, `ls`, `plan`, `tune`, `serve`, `up`, `down`, `ps`, `load`, `unload`,
  `stop` and `logs`, with `--json` where data is printed (`a624804`, `a99540f`).
- A TUI with five views: Home, Models, Serving, Discover and Settings, plus intent picker,
  plan, tune and preset editor screens (`64339d3`, `4cef172`, `cc75287`, `f16b6d6`).
- Guided first-run setup, repeatable from Settings (`29c5536`).
- Discover marks the largest quant whose weights fit the GPU and opens the intent picker
  after a download (`aab416e`).
- New settings: `fit`, `fit_target`, `device`, `cache_reuse`, `sleep_idle`, `embedding`,
  `pooling` and `threads_batch`; embedding models are recognised from the GGUF pooling type
  (`e42459d`, `24f7eba`).
- `LLAMACTL_HOME` and `XDG_CONFIG_HOME` choose the state directory (`ef69d94`).
- Network access: Settings has a "Listen on" choice (This machine, Local network, Custom
  address) with a line of client URLs, a no-API-key warning and a Generate button; the setup has
  a "Reachable from other machines" option; `up` and `serve` take `--lan` or `--host ADDR` for
  one start; `llamactl config` shows and changes the gateway and planning settings and can
  make an API key (`--new-api-key`). Servers listening on `0.0.0.0` are shown with every LAN
  address instead of `0.0.0.0`, and WSL2 networking notes are printed for an exposed bind.

### Changed

- Serving goes through the gateway by default; `llamactl serve --standalone` runs a separate
  server.
- A 0.1.x `config.json` is upgraded to version 3 on the first save: each model profile becomes
  a `custom` preset, and the old file is copied to `config.v2.bak.json` once.
- Hardware detection moved from `hostinfo` to `hardware`.
- The UI no longer blocks on workers that finish while the app closes (`a28d781`, `cd0d8c2`,
  `c19a191`).
- Tests are faster and no longer fill the temporary volume with copies of model files
  (`7953e92`, `227d8b4`).

### Removed

- The built-in chat screen and the `llama-cli` launch mode (`242d81a`). Connect a frontend to
  the gateway instead.
- Launch modes in the settings registry, and `seen.json`.
- The recommender (`recommend.py`) and its prompts, replaced by the planner (`bbe6d1c`).

### Added and fixed since the redesign

- The Models view keeps the selected intent when its table refills; a late highlight of the
  first row could briefly make actions apply to that row's intent instead.

- A4 "Signal" TUI redesign begins (dark ink, green = live, violet = data): the
  sidebar and header become a top bar with numbered verbose tabs (`1 home` …
  `6 settings`, clickable), a live gateway pill and compact VRAM/RAM gauges;
  every button is a flat chip, selections are quiet raised rows, and Home is
  rebuilt as a hero (gateway state, URL, stack consequence), four KPI tiles
  (models up, requests, tokens, users today), a NOW SERVING table that also
  lists models blocked by an active stack preset, NEXT STEPS, TRY IT (the
  curl card, now named after the picked model), plus right-column HARDWARE,
  STACK PRESET and ACTIVITY (recent gateway requests) cards. Card key hints
  live in the border (`h details`, `a open`, `c copies`, `⏎ do it`). On narrow
  terminals the wordmark and gauges drop and the columns stack; the page
  scrolls instead of clipping.
- A "?" button beside the complicated preset fields (KV cache types, offload, tensor
  overrides, fit, batching, threads, slots, cache reuse, draft model, mmproj and more)
  opens the existing help panel, which now carries a "what this affects" section for
  those settings: what each level does, performance trade-offs and incompatible
  combinations (e.g. quantised V cache needing flash attention, micro batch above
  batch size, -ot taking precedence over --n-cpu-moe). F1 still opens the panel for
  any focused field.
- `llamactl stack --max-latency-ms MS` overrides the System One member's latency
  limit for the tune and persists it into the saved preset goals (defaults: 500 ms
  decision / 2000 ms decision-context); the tune note shows the effective limit.
- Stack presets and a selection-first stack flow: `llamactl stack` on a TTY now
  lists the LLM candidates then the System One candidates (`c` compares the
  viable pairs; a pair that cannot stay resident explains each member's solo
  verdict). A picked pair can be saved under `stacks` as a named preset
  (`--save NAME`), listed with `--presets`, and run with `--use NAME` — while a
  preset runs, the gateway's preset file lists only the stack's models, so the
  API serves nothing else until `--off`. The TUI stack screen mirrors the flow:
  saved presets and model pickers first, a compare list, then Tune & save /
  Save estimates / Save preset / Run. An existing `stack` config entry migrates
  into `stacks` as "default".
- Add an optional tuning guide (`advisor.py`): `guide.model` names a gateway-served
  model that is asked once, before a measured tune, to propose starting profile,
  goal and llamactl settings. It receives the model metadata, hardware digest,
  draft and the model's past tuning trials, and can look up llamactl docs and
  `llama-server --help` while deciding; proposals are validated per key through
  the existing schema/goals/config validators and only pre-fill the reviewed
  draft (global config changes always ask). `llamactl tune --guide|--no-guide`
  prints what was sent and streams the transcript; the tune screen's "Ask tuning
  guide" button opens an in-setup panel showing the sent context, the live
  transcript and the proposal; Settings gains "Tuning guide model". A missing
  gateway or model degrades to a note, never an error.
- Bound tuning benchmark time on slow prompt paths: a workload's cached-prefix
  prime is capped at ~60 s of prompt processing at the previously measured speed
  (the 25k harness no longer primes tens of thousands of tokens on a MoE model
  with experts in RAM), and near-floor retesting is skipped when one extra turn
  would exceed ~30 s. Tune setup and `llamactl tune`/`stack` note the quick suite
  when a MoE model's prompt work will run from RAM.
- Add the agent stack: `llamactl stack` picks an LLM and a System One (decision) model
  that stay loaded together, planned and tuned with each member's memory reserved from
  the other (`Device.reserved`). Saving activates both presets, stores `stack` in the
  config and raises `gateway.models_max`; `--model`/`--decision`/`--intent`/
  `--decision-intent` force members and intents, `--run`/`--yes` tune without or with
  saving. In the TUI the Home gateway card shows the stack and `a` opens the
  recommendation screen — "Tune & save" chains a tune screen per member (the tune
  screen reserves the partner's memory through setup, preflight and search), "Save
  estimates" stores both plans without benchmarking.
- Record per-request gateway usage to `requests.jsonl`: caller identity from Open-WebUI
  `X-OpenWebUI-User-*` headers, generic proxy user headers, the OpenAI `user` field or
  the peer address, plus endpoint, resolved model, status, TTFT/duration and llama.cpp's
  `usage`/`timings` token counts. New `llamactl stats [--since DAYS] [--by
  user|model|day|endpoint]` reports it; Home's gateway card shows today's totals.
  `gateway.metrics` turns recording off, `gateway.metrics_users` off keeps counts
  without identity, and `gateway.metrics_exclude` skips endpoint names or
  `/path-prefixes` (default `health`); all three apply live without a restart and are
  settable via `llamactl config` or the Settings view. New Usage view (key `4` —
  Discover and Settings move to `5`/`6`): summary cards, a requests-per-day chart and
  a breakdown table grouped by user, model, endpoint or day over a chosen period.
- Simplify Home's hardware card and add a Details modal with Resources, Memory estimates
  and Runtime tabs, readable calibration evidence, wrapped text and optional WSL copy action.
- Refine memory calibration with comparable model/architecture/backend fallbacks, hardware
  and build matching, separate CPU/workload groups, model-balanced evidence, and logged KV
  and working-buffer corrections. Show usable tuning measurements and provenance in the
  hardware panel, budgets and CLI; retain labelled legacy history.
- Fix decision tuning stopping after warmup when repeated text merges tokenizer boundaries;
  expand input until its measured token count fills the workload and retain benchmark errors
  in the trial log.
- Add native Decision / System One and Decision context profiles with editable request-latency
  limits, `/v1/systemone` benchmarks, probability validation, latency reports and whole-request
  batch sizing for Clef. Keep CPU-only mode, reviewed settings and explicit acceptance.
- Wrap preset editor help, warnings, budget details and command previews within their
  containers; let tensor-placement example buttons reflow on narrow forms.
- Add CPU-only tuning and saved execution profiles, off by default on GPU hosts. Use RAM-only
  planning, explicit offload isolation, CPU-labelled results and matching CLI `--cpu-only`.
- Add confirmed model-file deletion from Models and the model workspace, with exact shard
  manifests, symlink handling, known-server/dependency checks and recovery before unlinking.

- Require a tuning setup review before launch, with editable goals, all model parameters and
  controls to keep cache, placement or threads fixed. Benchmark the reviewed profile first,
  preserve slot count and unrelated edits, and compare fresh baseline/candidate results.
  CLI adds draft `--set` overrides and requires `--run` or `--yes` for headless benchmarks.

- Explain speed metrics, resolved per-request context goals, benchmark coverage and setting
  scope across the TUI and CLI. Advanced planning honors unsaved workspace goals. Discovery
  qualifies its largest weights-only fit. Running and saved allocations remain distinct.
- Retain GGUF cache-layout metadata; estimate hybrid/recurrent, windowed, shared and explicit
  MLA caches. Record logged KV bytes and warn about architecture estimate discrepancies.
- Guided model workspace: selecting a model opens its controls without loading it. Per-preset
  tuning goals and Quick, Normal and Full benchmarks compare a candidate with the saved preset
  before acceptance; saving applies on the next load and leaves running settings intact. CLI
  `tune` accepts goal and benchmark overrides and requires `--yes` to save noninteractively.
- Responsive TUI layout: button bars wrap instead of clipping, screens scroll and stack on
  narrow terminals, and controls stay reachable down to small sizes.
- Per-model resource usage (`ps` and the Serving view): CPU, RAM and VRAM per gateway model
  and server, with `~` marking VRAM not measured per process.
- `tune` tries the model fully on the GPU when the weights fit, then fills toward the largest
  context that keeps the headroom free, and benchmarks with a realistic ~2k-token prompt.

## [0.1.3] - 2026-10-07

### Fixed

- Prepare a new PyPI release because the 0.1.0, 0.1.1 and 0.1.2 wheel
  filenames were previously used and deleted; PyPI permanently rejects reuse.

### Documentation

- docs: explain PyPI filename reuse failures (`9e9de3d`).

## [0.1.2] - 2026-10-06

### Added

- feat(release): generate notes from commit messages (`d1a66e0`).

## [0.1.1] - 2026-10-06

### Fixed

- Release as 0.1.1 because PyPI rejected the previously used and deleted
  `llama_tui-0.1.0` wheel filename. Preserve the original 0.1.0 tag.

### Build and release

- Add a local Semantic Version bump and annotated-tag helper; never push automatically.


## [0.1.0] - 2026-10-03

Initial development release. The date records the existing source history, not a
claim that a PyPI publication has occurred. This release provides a Textual UI for
model discovery, GGUF metadata and caching, host-aware memory recommendations,
profile editing, Hugging Face downloads, server sessions, logs and chat integration.

### Build and release

- Use `llama-tui` as the PyPI distribution name because `llamactl` is taken;
  preserve the `llamactl` command, Python module and configuration paths.

- Complete PyPI description, classifiers, project links and explicit distribution contents.
- Add a uv lockfile, multi-version CI, tag/version/changelog validation and an isolated
  build-to-publish workflow using PyPI Trusted Publishing.
- Document installation, release setup and Semantic Versioning policy.
- Add release-validator regression tests.

### Added

- feat(schema): add settings registry with hints, help and impact lines ([`18f2e98`](https://github.com/thesawdawg/llamactl/commit/18f2e98c192083e9b88ef8693a0d868f52a580eb)).
- feat(config): schema-driven Profile, version 2, command builder module ([`b9b62af`](https://github.com/thesawdawg/llamactl/commit/b9b62af1c0aba41f8120ceaf7a699f8b7af99dd0)).
- feat(gguf): GGUF header reader with mtime-keyed disk cache ([`e0bd3fb`](https://github.com/thesawdawg/llamactl/commit/e0bd3fb8c817f2d2b129bdc40d5b4b4f0471e3ab)).
- feat(recommend): memory budget and profile recommender ([`86eaf8e`](https://github.com/thesawdawg/llamactl/commit/86eaf8e7fc1c0d367fe0a21931f7c71c42a61a36)).
- feat(ui): profile editor with typed fields, live impact and help ([`7e5def5`](https://github.com/thesawdawg/llamactl/commit/7e5def50125bc7767cbba14dc673810f88410f64)).
- feat(ui): models view with metadata, budget and progressive scan ([`11bed9d`](https://github.com/thesawdawg/llamactl/commit/11bed9d7b34ff34df9ae01a2257927353bddf510)).
- feat(ui): sessions view with live states, slots, log and confirm ([`a29a7e1`](https://github.com/thesawdawg/llamactl/commit/a29a7e1975eb445666fc63012030c51d028fd080)).
- feat(ui): recommendation screen and post-download hand-off ([`45e2279`](https://github.com/thesawdawg/llamactl/commit/45e22792acdea85122bc62eb3f50a8fd71dcea0f)).
- feat(ui): hugging face view inside the shell ([`951a474`](https://github.com/thesawdawg/llamactl/commit/951a47496256d984ca94808853447a87e531586d)).
- feat(ui): settings view with validation ([`6c3427f`](https://github.com/thesawdawg/llamactl/commit/6c3427ffeb8a9ec5b2ae29b130fcf1d4519ccb1b)).
- feat(ui): loading banner with log progress while a model loads ([`bb79f6c`](https://github.com/thesawdawg/llamactl/commit/bb79f6cd83961e51793a0e4f98b4d2efd6714030)).

### Fixed

- fix(recommend): ctx is a shared KV pool, not per-slot; drop dead version read ([`be0fe41`](https://github.com/thesawdawg/llamactl/commit/be0fe411221cc9096da307db9b62b07a0f23d8ff)).
- fix(ui): F-key bindings so editor actions work while typing ([`10701e7`](https://github.com/thesawdawg/llamactl/commit/10701e754f7bc5673c5808ecfcf6e3dc6a9017b3)).
- fix(ui): focus active view, button overflow, profile summary ([`a30a7f6`](https://github.com/thesawdawg/llamactl/commit/a30a7f6871d28d27141891c99878c47135bfb28f)).
- fix(ui): hide idle HF progress bar, verdict honours headroom ([`de879dd`](https://github.com/thesawdawg/llamactl/commit/de879dd862012a3f0d3c0bd1d472a17fa15f8244)).
- fix(sessions): bind-based port check and launch off the UI thread ([`a06c664`](https://github.com/thesawdawg/llamactl/commit/a06c6646bac749f14ff1b1aa90716239731c84e5)).

### Changed

- refactor(ui): sidebar shell with views and resource gauges ([`417a3db`](https://github.com/thesawdawg/llamactl/commit/417a3db8d7804e387bdb983abeb72c80eaf457f6)).

### Tests

- test: pytest suite for schema, command, gguf, recommend, config ([`a954700`](https://github.com/thesawdawg/llamactl/commit/a9547005b2046ffc0c20d19c643eb8a57e2d4d24)).
- test: pilot tests for the profile editor ([`ab1c116`](https://github.com/thesawdawg/llamactl/commit/ab1c116c48e609559639e8d3081396547f739792)).
- test: shell and models view pilot tests ([`34ecef6`](https://github.com/thesawdawg/llamactl/commit/34ecef6b00959a86218a5e801d6769ab29746091)).
- test: sessions view, confirm screen and focus tests ([`2f657b9`](https://github.com/thesawdawg/llamactl/commit/2f657b9727d31fc833562f1bc7e00299473724c5)).
- test: recommend, prompt, settings and hf view tests ([`0fdc965`](https://github.com/thesawdawg/llamactl/commit/0fdc9651c68a42e71c61d9908a3ec62a5d8c776b)).

### Documentation

- docs: README ([`e197da5`](https://github.com/thesawdawg/llamactl/commit/e197da53d892d7439c41c4020d5bf0ae1a165057)).

### Maintenance

- chore: initial import of llamactl TUI and redesign spec ([`cb1089e`](https://github.com/thesawdawg/llamactl/commit/cb1089e36e23655c937d1de54df2b674b87e1463)).

[Unreleased]: https://github.com/thesawdawg/llamactl/compare/v0.3.0...HEAD
[0.1.0]: https://github.com/thesawdawg/llamactl/releases/tag/v0.1.0
[0.1.1]: https://github.com/thesawdawg/llamactl/compare/v0.1.0...v0.1.1
[0.1.2]: https://github.com/thesawdawg/llamactl/compare/v0.1.1...v0.1.2
[0.1.3]: https://github.com/thesawdawg/llamactl/compare/v0.1.2...v0.1.3
[0.2.0]: https://github.com/thesawdawg/llamactl/compare/v0.1.3...v0.2.0
[0.3.0]: https://github.com/thesawdawg/llamactl/compare/v0.2.0...v0.3.0
