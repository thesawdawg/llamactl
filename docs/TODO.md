# llamactl v2 progress

Tracks [SPEC.md](SPEC.md) section 11. Tick an item in the same commit that completes it.

## Phase 18 - Preset tuning goals and workloads

- [x] Persist per-preset context ceiling, effective TPS floor (20 default), optional input/output floors and benchmark level
- [x] Measure effective output TPS and Quick/Normal/Full workloads with token-aware occupancy
- [x] Measure practical turns: cached prefix + ~2k delta above the turn size, discarded warmup, server-side turn timing, near-floor median-of-3 retests, post-stop VRAM settle
- [x] Search increasing context; bound the search on a failure, then bisect against the largest proven pass (~5%); placement at each probe corrected with measured VRAM; verify all workload constraints

## Phase 19 - Deferred preset application

- [x] Preserve effective running gateway definitions across unrelated reloads and app restarts
- [x] Promote accepted saved settings after unload for the next explicit or on-demand load

## Phase 20 - Guided model workspace

- [x] Model selection opens controls; explicit serving and advanced settings
- [x] Editable per-preset goals, saved/proposed comparison and per-workload results
- [x] Explicit candidate acceptance; keeping current never changes configuration
- [x] Consistent saved/estimated/running summaries and pending-next-load indication

## Phase 21 - Integration and validation

- [x] Shared planning/tuning goals and CLI integration
- [x] Regression tests for goals, workloads, backoff, acceptance and deferred reloads
- [x] README/help updates and full test suite

## Phase 0 - Plan

- [x] Agree direction with the owner (tuning, serving, presets, scope)
- [x] Write `docs/SPEC.md` (v2) and archive v1
- [x] Create this todo list

## Phase 1 - Foundations

- [x] Remove `screens/chat.py`, the `cli` launch mode and their bindings/tests
- [x] `hardware.py`: `Device`, `Host`, `--list-devices` parser, nvidia-smi fallback, refresh; delete `hostinfo.py`
- [x] Termux: detect Android RAM and CPU, account for shared GPU memory, and default to the packaged `llama-server`
- [x] Termux: report backend probe failures and full Hexagon IDs, and opt in to mobile planning, thread tuning, and live shared RAM admission
- [x] Schema: drop `modes`; add fit, fit_target, device, cache_reuse, sleep_idle, embedding, pooling, threads_batch; `preset_key`, `router_owned`
- [x] GGUF: detect pooling type (embedding models)
- [x] Config v3: `Preset`, per-model presets/alias/active, gateway settings, v2 migration with backup
- [x] `library.py`: discovery + alias/substring model resolution

## Phase 2 - Planner

- [x] `intents.py`: six intents as data, `applies` rules
- [x] `planner.py`: budget, `plan`, `plan_all`, warnings, multi-GPU split, unified memory
- [x] Calibration factor applied to estimates (read path)
- [x] Delete `recommend.py`; port its tests

## Phase 3 - Gateway

- [x] `command.py`: preset key/value rendering from the registry
- [x] `gateway.render_presets` (alias and alias@preset sections)
- [x] `Gateway` process control + router API client, state in `gateway.json`
- [x] Explain missing router subprocess support and offer a confirmed standalone launch
- [x] `sessions.launch_server` takes a preset
- [x] Manual: real router accepts the generated INI

## Phase 4 - Tuner

- [x] `Measurement`, `Runner` protocol, `ServerRunner`
- [x] Search (step down / step up / threads trial) and scoring
- [x] `calibration.py` store, stale detection
- [x] Manual: tune a local model end to end

## Phase 5 - CLI

- [x] `cli.py` dispatcher; no args opens the TUI
- [x] `--termux` launches the TUI with Android hardware handling for the session
- [x] `hw`, `ls`, `plan` (with `--json`)
- [x] `tune`, `serve`, `up`, `down`, `ps`, `load`, `unload`, `stop`, `logs`

## Phase 6 - TUI

- [x] Shell with five views; host polling through `hardware`
- [x] Home view
- [x] Models view with per-intent detail
- [x] IntentPicker, PlanScreen, PresetEditor
- [x] TuneScreen
- [x] Serving view (gateway + standalone + attached)
- [x] Settings view: gateway and default intent

## Phase 7 - Onboarding and Discover

- [x] Onboarding flow
- [x] Show Android detection and save an explicit optimization choice in setup
- [x] Discover: fit-aware file lists, post-download intent picker

## Phase 8 - Release prep

- [x] README rewrite, CHANGELOG, AGENTS.md
- [x] Version 0.2.0 (no tag, no publish)

## Phase 9 - Network access

- [x] `network.py`: bind modes, LAN addresses, client URLs, API key, WSL mode and notes
- [x] Client URLs everywhere an endpoint is shown (Home, Serving, onboarding, `up`, `serve`, `ps`, curl)
- [x] Exposed-without-key warning when starting the gateway or a standalone server
- [x] Settings: "Listen on" select, URL line, Generate key; PresetEditor host choices
- [x] Onboarding: "Reachable from other machines" option
- [x] CLI: `--lan` / `--host` on `up` and `serve`; `llamactl config`
- [x] README, CHANGELOG (0.2.0) and AGENTS.md updated
- [x] Manual: gateway on `0.0.0.0` answers on the LAN address

## Phase 10 - Resource usage

- [x] `usage.py`: /proc and `ps` process probing, `nvidia-smi` per-process memory, VRAM
  fallback order process -> tuned -> estimate, `~` markers, sleeping models never estimated
- [x] `ps` (text and `--json`) shows CPU/RAM/VRAM per gateway model and server
- [x] Serving view CPU/RAM/VRAM columns, CPU deltas between polls

## Phase 11 - Tuner: largest full-GPU context

- [x] All-GPU trial when the plan split a model whose weights fit VRAM whole
- [x] Headroom guard: a loaded GPU trial only counts when it keeps the headroom free
  (Windows/WSL driver sysmem fallback), and it stops the fill
- [x] Context fill probes the largest full-GPU context from the measured bytes-per-token
  slope, in 4096 steps up to `ctx_max`
- [x] Scoring: context beyond the target wins unless it costs more than 5% speed
- [x] Realistic benchmark prompt (~2k tokens), `--trials` default 6

## Phase 12 - MoE safety (SPEC 12.2)

- [x] `command.py`: force `-fit off` in argv and INI when `n_cpu_moe > 0` or `override_tensor` is set
- [x] Tuner headroom guard for every `gpu_layers == "all"` trial, not only verdict `GPU`
- [x] Spill check: `gen_tps` below a third of the family's best fails `fits` (`spilled to system RAM?`)
- [x] UI: PresetEditor Auto-fit conflict warning; preview shows the forced `-fit off`
- [x] UI: TuneScreen outcome names guarded trials (spilled / headroom) with numbers
- [ ] Manual: CPU MoE layers 5 with Auto-fit on shows the warning and `-fit off` in the preview

## Phase 13 - MoE placement in the planner (SPEC 12.3)

- [x] `gguf.py`: tensor table across shards, sizes from offsets and alignment; `expert_bytes`, `dense_bytes`, `expert_used`; cache gate
- [x] Planner: GPU part from `dense_bytes`; `_moe_layers` from `expert_bytes`; RAM check and swap warning; `Plan.expert_ram`, `Plan.layer_gain`; fallback to the average
- [x] UI: BudgetPanel splits GPU part and experts in RAM (never red for a valid MoE plan)
- [x] UI: Models meta MoE line and `GPU+experts` verdict cell
- [x] UI: PlanScreen "Expert placement" block; `plan` text and `--json` fields
- [ ] Manual: Qwen3.6-35B-A3B plan loads first time with headroom free; numbers readable

## Phase 14 - MoE search in the tuner (SPEC 12.4)

- [x] `down` raises `n_cpu_moe` from the overflow; falls through at `n_layer`
- [x] `moe_fill` predicts the lowest fitting `n_cpu_moe` from measured slack
- [x] Scoring drops trials >30% slower on prompt; threads trial sets `threads_batch`; +3 trials for MoE
- [x] UI: TuneScreen `CPU MoE` column, plain change labels, summary explains the winner
- [x] UI: Home next step for estimated MoE presets with experts in RAM; Models `pp / tg` for MoE
- [ ] Manual: tune Qwen3.6-35B-A3B (agent); `CPU MoE` drops over trials, summary explains the pick

## Phase 15 - Manual placement and host hints (SPEC 12.5)

- [x] Schema `override_tensor` (`-ot`) emitted before `--n-cpu-moe`; tune refuses presets that set it
- [x] Config `wsl_windows_ram`; start-up modal when WSL is detected and it was never asked; onboarding Hardware field; Settings field
- [x] `hardware.wsl_advice` (suggested `memory=`, gain, threshold)
- [x] UI: PresetEditor `-ot` examples, validation and tensor match preview
- [x] UI: WSL advice with Copy snippet on Home and onboarding; `llamactl hw` prints it
- [x] UI: Help page "Running MoE models on limited VRAM"
- [ ] Manual: first start under WSL asks for Windows RAM once; 32 GiB gives `memory=28GB`

## Phase 16 - Architecture support (SPEC 13.2)

- [x] `support.py`: build check on `libllama.so` (tail match), learned unknown-architecture failures per build, upstream `llama-arch.cpp` list cached 24 h
- [x] `not_llm` table (`clip`, draft-only, audio/TTS) shown as `not a text model`
- [x] Planner `VERDICT_UNSUPPORTED`; gateway INI leaves unsupported models out; `serve`/`up`/`load`/`tune` refuse with the reason
- [x] UI: Models verdict `update llama.cpp` / `unsupported`, detail with rebuild commands and Copy; Tune and Serve disabled with the reason
- [x] UI: Home next step "N models need a newer llama.cpp"; Discover marks repos and confirms before download; `ls`/`plan`/`tune` print the reason
- [x] UI: Help page "When a model will not load", including that the check is not all-inclusive (vLLM-only models, new variants, templates, missing mmproj, broken files)
- [ ] Manual: clef and Ripple show `update llama.cpp` and cannot be served; after rebuilding llama.cpp both plan normally

## Phase 17 - Memory by architecture family (SPEC 13.3)

- [x] `kv_per_token` by family: hybrid recurrent, sliding window, explicit MLA metadata (formula checked upstream), shared KV, labelled fallback for unknown layouts
- [x] Tune records logged KV size and estimated bytes per architecture; PlanScreen warns when the estimate was >20% off
- [x] UI: PlanScreen and Models detail explain the KV figure; focused hybrid/window/MLA regression checks
- [ ] Manual: `llamactl plan ornith-1.5-9b-q8_0` fits much larger contexts on the GPU; a tune's logged KV size matches the estimate

## Phase 22 - Performance and configuration commentary (SPEC 15)

- [x] Label generation/effective/input TPS, retain measurement coverage, and show effective TPS in live trials
- [x] Resolve inherited context ceilings; show GGUF provenance, capped goals and a Use GGUF limit action
- [x] Preserve draft goals through Advanced and explain review effects, config scope and application timing
- [x] Explain benchmark coverage and correct stale search/MoE guidance across model, plan, tune, Home, Serving, Discover, setup, Settings and CLI surfaces
- [x] Show cache-layout assumptions, memory deltas and extra-argument overrides in the editor
- [x] Wrap editor labels, help, warnings and previews within their containers
- [x] Update documentation and run focused calculation/guidance checks only, per owner request
- [ ] Owner: full test suite and manual UI/hardware validation

## Update command

- [x] `update.py`: `repo_status` (fetch, HEAD, branch, upstream, ahead/behind, dirty), `llamactl_source` (uv receipt or package checkout), `llama_source` (CMakeCache), built-commit match, per-part plans and `apply_steps` with injectable `run`/`stream`
- [x] `update` subcommand (`--check`, `--yes`, `--only`), [y/N] asks, non-TTY reports only, llama.cpp refused while serving, EXIT_FAILURE on a failed step
- [x] Docs: AGENTS.md exception and command list, SPEC section 8, README table
- [ ] Manual: `llamactl update --check` reports llama.cpp "pulled but not rebuilt"; update rebuilds it and clef/Ripple plan normally


## Phase 23 - Reviewed tuning setup and baseline (SPEC 16)

- [x] Show the matching source preset and full editable model parameters before confirming launch
- [x] Edit goals and select fixed cache/placement/thread groups; preserve slots and unrelated settings
- [x] Use reviewed settings for preflight and a first baseline trial; compare fresh measurements
- [x] Expose CLI draft overrides and launch confirmation; reject conflicting free-form overrides
- [x] Add focused core/CLI and one UI-flow regression check; update user documentation
- [ ] Owner validation: review/edit/confirm, fixed groups, baseline comparisons and explicit acceptance on real models


## Phase 24 - CPU-only tuning and model deletion (SPEC 17)

- [x] Add CPU-only setup/editor control and CLI switch; default off on GPU hosts
- [x] Preserve CPU isolation through planner, search, runner, saved profiles and launch formats
- [x] Use RAM-only budgets/preflight and skip GPU measurements for CPU benchmarks
- [x] Add a distinct model-file deletion action and exact shard/link review before confirmation
- [x] Check dependencies/known servers, stage files, withdraw definitions and recover preparation failures
- [x] Clean config/cache/views after deletion; retain unrelated files and benchmark history
- [x] Add focused CPU, deletion, CLI and UI-flow regression coverage and documentation
- [ ] Owner: real CPU model benchmarks and full user test suite, including deletion on the target filesystem

## Phase 25 - Native decision / System One profiles (SPEC 18)

- [x] Recognize native GGUF decision heads and offer short-state and larger-context purposes
- [x] Persist editable latency goals and preserve saved presets and explicit acceptance
- [x] Benchmark native typed choices, validate probabilities and measure request-latency medians
- [x] Size whole-request batches; expose fixed/adjustable batch permissions and CPU-only compatibility
- [x] Show latency metrics and decision-specific explanations across TUI and CLI
- [x] Add focused core/runner/CLI checks and document workload/quality limits
- [x] Handle non-additive tokenization when building decision input; include benchmark failures in logs
- [ ] Owner: real Clef-Flash CPU/GPU runs, UI suite, representative schemas and accuracy/calibration checks

## Phase 26 - Comparable empirical memory calibration (SPEC 19)

- [x] Prefer comparable model, architecture and balanced backend evidence
- [x] Match hardware/build and model revision; separate CPU/GPU and workload groups
- [x] Retain raw history and labelled legacy fallback with usable measurement/model counts
- [x] Parse execution-pool KV/working buffers and apply component/residual corrections once
- [x] Show Memory calibration provenance in hardware, budgets and CLI
- [x] Add focused matching, balancing, component, history and presentation checks
- [ ] Owner: full suite, real tuning results and hardware-panel validation

## Phase 27 - Hardware summary and details (SPEC 20)

- [x] Replace dense Home explanations with a compact resource/calibration summary
- [x] Add toggleable Details modal with Resources, Memory estimates and Runtime tabs
- [x] Organize evidence counts, correction, identity, selection rules and limits
- [x] Retain full build/path, WSL advice and copy action with wrapping and scrolling
- [x] Run focused summary and narrow-modal interaction checks only
- [ ] Owner: full suite and manual terminal/hardware validation

## Phase 28 - Request usage metrics (SPEC 7.1)

- [x] `metrics.py`: request records, caller identity from upstream headers/body/peer,
  SSE+JSON usage sniffer, JSONL store with rotation, tail reading and rollups
- [x] Supervisor records every forwarded request (never `/__llamactl/` control),
  resolves the leased model name, and keeps status/TTFT/duration even on failures
- [x] `llamactl stats [--since DAYS] [--by user|model|day|endpoint] [--json]`,
  read-only; Home gateway card shows today's requests and tokens
- [x] `gateway.metrics` / `gateway.metrics_users` / `gateway.metrics_exclude`
  settings (config file, `llamactl config`, Settings view) applied live; default
  `health` exclusion keeps llamactl's own probes out of the log
- [x] Usage view (key `4`): period/group selects, summary cards, per-day bar chart
  and a breakdown table — the TUI counterpart of `llamactl stats`
- [x] Focused sniffer/identity/store/rollup checks plus an end-to-end supervisor test
- [ ] Owner: real Open-WebUI traffic with ENABLE_FORWARD_USER_INFO_HEADERS, streaming
  clients without include_usage, and `stats` output review

## Phase 29 - Agent stack (SPEC 21)

- [x] `Device.reserved`: a partner's estimated footprint shrinks `vram_free`,
  `gpu_limit` or free RAM without changing the hardware calibration identity
- [x] `stack.py`: pair evaluation with symmetric reservation, verdict/context/size
  ranking, forced members, LLM-only fallback and the hardware-based
  `decision` vs `decision-context` recommendation
- [x] `llamactl stack [--model] [--decision] [--intent] [--decision-intent]
  [--trials] [--benchmark] [--run|--yes|--force]`: read-only recommendation; tune
  both members on reserved hosts, then save presets, activate, store `stack` and
  raise `gateway.models_max`
- [x] TUI: Home gateway card stack line and `a` stack screen (recommendation,
  per-member tune chain, save-estimates); the tune screen accepts a partner plan
  and reserves its memory through setup, preflight and search
- [x] Focused reservation/ranking/recommendation/apply checks
- [ ] Owner: a real pair tune on this host, gateway residency check (`models_max`,
  both loaded), and the Home `a` flow end to end

## Phase 30 - Tuning guide (SPEC 6.4)

- [x] `guide.model` config (CLI `guide.model=` key, Settings "Tuning guide model",
  config display) naming a gateway-served model consulted before a tune
- [x] `advisor.py`: context prompt (model metadata, hardware digest, draft profile
  and goals, `tuning.json` history, searchable settings schema), strict-JSON
  multi-round loop with `search_docs` / `llamacpp_help` tools, per-key validation
  of profile/goal/config proposals through the existing validators
- [x] `llamactl tune --guide|--no-guide`: proposes starting settings, applies
  approved profile/goal changes to the reviewed draft, and asks explicitly before
  any global config change
- [x] TUI: tune screen "Ask tuning guide" button -> proposal modal applying to the
  draft and goals, config keys only with explicit approval
- [x] Focused checks: reply parsing, the lookup loop, proposal validation, doc
  search, proposal rendering
- [ ] Owner: tune a model with a served guide and judge the proposals' quality;
  adjust the prompt/tooling if suggestions are generic or wrong

## Phase 31 - Stack presets and selection-first flow

- [x] `stack.candidates`/`stack.evaluate`: role split for the pickers and a
  one-pair co-residency check for a user-picked combination
- [x] `Config.stacks` + `active_stack`: named stack presets and the enforced
  one; a pre-presets `stack` migrates into `stacks` as "default"
- [x] `actions.save_stack`/`run_stack`/`stop_stack`: save a picked pair (its
  members get estimated presets when missing), activate it and lift the
  restriction
- [x] Gateway restriction: `_saved_presets` renders only the active stack's
  models (with a `;` marker) so the router has no route to other models; the
  supervisor's config-mtime refresh keeps the filter
- [x] CLI: `llamactl stack` on a TTY picks LLM then System One model with a
  `c` compare view and solo-verdict explanations; `--save NAME`, `--use NAME`,
  `--off`, `--presets`
- [x] TUI: the stack screen starts with selection (saved presets, LLM list,
  System One list, compare list) and gains Save preset / Run; the Home card
  marks the active preset
- [x] Focused checks: candidates/evaluate, preset lifecycle, INI restriction,
  config round trip
- [ ] Owner: walk the TTY pick/compare, save a preset, run it and confirm the
  API answers only the stack's models

## Phase 32 - Engine core (SPEC 22.2, 22.3)

- [x] `engines/base.py`: `EngineInfo`, `EngineModel`, `Residency`, `Upstream`, `Engine`
  protocol, `CAPS`; `engines/__init__.py` registry with cached `detect_all`
- [x] `engines/llamacpp.py`: the router gateway wrapped as an engine, no behaviour change
- [x] Config: additive `engines` block (generic entries kept verbatim until phase 44) and
  `gateway.evict`
- [x] `secrets.json` (0600, atomic, private-write helper); keys never in config, logs,
  metrics, `--json` or reports
- [x] CLI: `llamactl engines [--json]`, `engines enable|disable NAME`,
  `engines key NAME [--clear]` (getpass, stdin when not a TTY)
- [x] Focused checks: registry/detect with fakes, config round trip with `engines`, secrets
  file mode and redaction

## Phase 33 - Model hub (SPEC 22.6)

- [x] `hub.py` with `HubModel` (plus `paths` for duplicates) built from every detected
  engine's `models()`; `Services.hub()`; existing GGUF callers of `library` keep working
- [x] `"<engine>:<ref>"` model keys with derived unique aliases and `ModelEntry.engine`;
  `Preset.settings` for non-llama.cpp engines validated by `Engine.settings()`
- [x] Duplicates by `realpath`, then size + SHA-256 of the first 4 MiB ("same file content")
- [x] Engine choice per model (`serve --engine`); other engines' presets kept
- [x] Fit with its source (planner verdict for llama.cpp-family, optional `Engine.fit`,
  size against VRAM/RAM) and a one-line reason
- [x] `ls --kind --engine`; `--json` gains `kind`, `engines`, `engine`, `caps`, `fit`,
  `fit_reason`, `served`; text `ls` gains a kind column
- [x] Focused checks: duplicate detection, engine choice persistence, fit source selection

## Phase 34 - Supervisor routing (SPEC 22.4)

- [x] Route table from config, rebuilt on the config-mtime refresh; `<engine>/<alias>`
  served names, llama.cpp names unchanged
- [x] Request model from JSON or `multipart/form-data` (`email.parser`, bytes forwarded
  unchanged); other bodies go to the default route instead of 400
- [x] Path-to-capability map; 400 naming the endpoints a model does serve
- [x] Merged `GET /v1/models` with `llamactl: {engine, kind, caps}`; router `GET /models`
  unchanged
- [x] Managed upstream start on first lease, health wait, idle stop after
  `gateway.sleep_idle`; per-upstream queue for single-request engines
- [x] Upstream auth header from `secrets.json`; never echoed
- [x] `RequestRecord.engine`, per-engine usage sniffers, `stats --by engine`
- [x] Active stack restriction applies to every engine
- [x] Focused checks: routing by name, multipart model read, capability refusal, merged
  models, auth header replacement, idle stop with a fake clock

## Phase 35 - Shared memory budget (SPEC 22.5)

- [x] `budget.resident()` across engines with `measured|reported|estimated` sources
- [x] Admission need from plan, measured residency or estimate; LRU eviction of idle models
  outside the active stack per `gateway.evict` (`owned` default, `any`, `never`)
- [x] 503 sentence naming what holds the memory and the setting that would free it
- [x] Residency and source in `ps` and the Serving view
- [x] Focused checks: eviction order and policy, no eviction of stack members, 503 text
- [ ] Owner: Ollama model loaded, then a llama.cpp load that needs its memory; confirm the
  eviction or the explanation matches `gateway.evict`

## Phase 36 - Ollama (SPEC 22.8)

- [x] Verify `/api/tags`, `/api/show`, `/api/ps` fields and `keep_alive` load/unload against
  the installed version; record payloads as fixtures
- [x] `engines/ollama.py`: detect, models, load/unload, residency, usage sniffer
- [x] Ollama store in the hub; deletion through `DELETE /api/delete` after confirmation
- [x] AutoTrust decision models: check against `/v1/systemone` semantics; `decision` kind
  only if they match
- [ ] Owner: list, serve and unload an Ollama model through the gateway; `stats` shows it

## Phase 37 - ik_llama.cpp (SPEC 22.8)

- [x] Verify the `--version` identifying string and router-mode support — version output
  is format-identical to mainline (detection is by configured/installed location) and ik
  has no router mode, so each model gets one managed upstream
- [x] Dialect overlay in `schema.py` (`Setting.engines`) so llama.cpp presets never emit
  ik flags and ik launches never emit flags ik lacks (`-fit`, `--load-mode`,
  `--cache-reuse`, `--sleep-idle-seconds`, `--no-op-offload`)
- [x] One managed upstream per model (`engines/ik_llamacpp.py`), served as
  `ik_llamacpp/<alias>`; `serve --engine`, `load`/`unload` of engine-qualified names
- [x] Models view engine picker (first engine that can serve the same file as llama.cpp)
- [x] Planner and tuner reuse for ik models (`ServerRunner(engine=...)` on ik's bin_dir
  and dialect); source builds throttled by free RAM (`installer._build_jobs`)
- [ ] Owner: install ik_llama.cpp from source on the throttled build, serve a GGUF
  through it, then tune a MoE model on ik_llama.cpp and compare with llama.cpp

## Phase 38 - Images (SPEC 22.7, 22.8)

- [x] `Intent.kind`; `image` intent
- [x] `engines/sdcpp.py`: one process per image model, component flags, `offload_to_cpu`
  default when VRAM is short, `extra_args`
- [ ] Verify diffusion GGUF/safetensors kind detection against real files; hub source
- [ ] Hub bundles: image entry with component paths, editable in the Models view
- [ ] Media measurement: load time, peak VRAM/RAM, one 512x512 request, stored as residency
- [ ] Owner: generate an image through `/v1/images/generations` on the gateway from Open WebUI

## Phase 39 - Audio (SPEC 22.7, 22.8)

- [x] `speech` and `transcribe` intents
- [x] `engines/whisper.py`: argv with `--inference-path /v1/audio/transcriptions`,
  `--convert` when ffmpeg is present, per-upstream queue (`max_concurrent=1`)
- [ ] Verify whisper `ggml-*.bin` and audio.cpp GGUF kind detection; hub sources
- [x] `engines/audiocpp.py`: render the server JSON config from scanned audio models
  (config keys and `family` names verified against the server README)
- [ ] Multipart model-name rewrite: `routing.rewrite_model` only handles JSON bodies;
  `multipart/form-data` `model` form fields still pass through unchanged
- [ ] Media measurement for a 10 s utterance and a 30 s clip
- [ ] Owner: transcribe a WebM recording and synthesise speech through the gateway

## Phase 40 - Strata (SPEC 22.8)

- [x] Verify `strata launch` foreground/background behaviour, `--status`/`--stop` output,
  pack locations and the RAM table (`--no-tui` daemonizes; `launch --stop` stops;
  install is the backend-neutral control tarball)
- [x] `engines/strata.py`: launch with `--access local` and a llamactl port, settings
  (context, parallel, vision, family/pack), caps chat/responses/messages
- [x] RAM-rule fit in the hub with the RAM needed for packs that do not fit
- [ ] Owner (needs 32 GB+ RAM for Flash-Next; Qwen3.6-35B-A3B on the reference machine):
  `engines install strata`, point `engines.strata.models_dir` at packs, serve
  through the gateway

## Phase 41 - LM Studio / llmster (SPEC 22.8)

- [ ] Verify `lms ls`/`lms ps` machine-readable output and load/unload behaviour
- [ ] `engines/lmstudio.py`: detect daemon, models, load/unload, residency, token from secrets
- [ ] Owner: serve an LM Studio model through the gateway

## Phase 42 - TabbyAPI / ExLlamaV3 (SPEC 22.8)

- [ ] Verify launch command, `config.yml` keys and admin load/unload paths
- [ ] Verify EXL3 directory detection; hub source
- [ ] `engines/tabby.py`: render config, launch from the user's checkout, admin key,
  EXL3 directory models
- [ ] Owner: serve an EXL3 model on the 4060 Ti through the gateway

## Phase 43 - KoboldCpp (SPEC 22.8)

- [x] Verify flag names for text, image, whisper and TTS models against `--help`
  (argparse in `koboldcpp.py` source; health = `/ping`, no `/health`)
- [x] `engines/koboldcpp.py`: one process per preset, caps from the attached models
- [ ] Owner: `engines install koboldcpp` and one preset serving text + an image
  model through the gateway (CUDA build needs the `linux-x64` asset)

## Phase 44 - Generic adapter and Lemonade (SPEC 22.8)

- [x] `engines/generic.py`: argv templates with `{model}`/`{port}`/`{host}` validated,
  health path, caps, `models_dir`, `env`; no shell strings
- [x] Focused checks: template validation and argv rendering
- [ ] `engines/lemonade.py` (attached): verify HTTP list/status endpoints, then models and
  routing — deferred: Lemonade is AMD ROCm-oriented and the reference host is CUDA
- [ ] Owner: define a real `engines.<name>.command` block (e.g. hipfire) and serve
  a model through the gateway

## Phase 45 - connect (SPEC 22.10)

- [ ] `llamactl connect opencode|claude-code|codex|open-webui` printing the config
- [ ] `--write` with diff, backup and confirmation; `--check` prompt + tool-call probe
- [ ] Refusal naming models that serve `messages`/`responses` when the chosen one does not
- [ ] Owner: connect OpenCode and Claude Code to the gateway and run one task each

## Phase 46 - bakeoff (SPEC 22.10)

- [ ] `llamactl bakeoff MODEL [--engines]`: Quick workloads per engine, fresh process,
  greedy; decode, prefill, TTFT, peak VRAM table
- [ ] Results stored as residency/calibration evidence, never as presets
- [ ] Models view leaderboard
- [ ] Owner: bake off one GGUF on llama.cpp vs ik_llama.cpp and judge the report

## Phase 47 - Game mode, household stacks, box card (SPEC 22.10)

- [ ] `llamactl pause` / `resume` and `p` on Home: unload owned models, stop managed
  upstreams, restore the same set
- [ ] Stack roles `voice` and `creative` with media residency in the reservation
- [ ] Home "what this box can run" card from hub fit verdicts and detected engines
- [ ] Capability badges in `ls` and Home
- [ ] Owner: pause before a game and resume after; run a voice stack end to end

## Phase 48 - Engine installs (SPEC 22.12; lands after 36)

- [x] `config.data_dir()`; `engines/recipes.py` with the llama.cpp and ik_llama.cpp recipes
- [x] `installer.py`: release resolution, backend choice, checksum, safe extraction,
  source builds with prerequisite check, smoke check, atomic `current`, prune to two
- [x] Detection order adds llamactl's own install; `engines` shows the source
- [x] CLI `engines install|versions|use|uninstall`; config location set or offered
- [x] `llamactl update` third part for llamactl-installed engines
- [x] TUI Engines screen with streamed log; onboarding "Install llama.cpp"
- [x] `deps.py` system-check: capability needs per backend resolved to the best
  apt package set (CUDA toolkit generation vs host GCC, compat g++ + host-compiler
  flag); plan shows packages, confirmed installs run `sudo apt-get` (CLI inline,
  TUI suspended shell); `scripts/deps-docker-check.sh` verifies on clean images
- [x] Disk-space gate: plan shows `disk_need` vs free (3x download for releases,
  recipe `space` MiB per backend for source builds); execute refuses when short
- [x] Engines screen guide cards (`engines/cards.py`): blurb, strengths,
  weaknesses, use-cases, example models + a recommended/not-recommended tag
  decided by host VRAM/RAM/GPU vendor; shown for the highlighted row
- [x] Focused checks per 22.12
- [ ] Owner: `engines install llamacpp` (CUDA release) into a scratch `LLAMACTL_HOME` and serve
  a model through it; `--from-source` ik_llama.cpp build; roll back; uninstall
- [x] sd.cpp, whisper.cpp and audio.cpp recipes (verified asset names/CMake targets
  against the upstream repos; sd.cpp Linux has no CUDA release — vulkan or
  `--from-source`)
- [ ] Later phases add their recipes: TabbyAPI venv (42), Lemonade (44)
- [x] Strata (40) and KoboldCpp (43) recipes

## Phase 49 - Engine-first TUI

- [x] `tui_engine` config field: the session engine, persisted on explicit pick
- [x] `EnginePickerScreen` at launch when >= 2 usable engines and no saved pick;
  a saved pick that went unusable asks again (config file kept)
- [x] `app.engine` scopes serving, tuning, planning and preset editing; Engines
  screen `s` switches it, refused while any model/session is loaded
- [x] Models view filters to models the session engine can serve; llama.cpp-only
  actions (plan/profile edit) refuse with a reason on other engines; tuning is
  offered for the llama.cpp family only
- [ ] Owner: launch with two engines installed, pick one, confirm restart skips
  the picker and switching is refused while a model is loaded

## Phase 50 - Tuning search review (SPEC 23)

- [x] Spill check compares only against trials with at least as much context
- [x] Winners never fall below the intent's minimum context; bisection stops there and reports unmet goals
- [x] A speed-floor failure skips lower probes that would repeat the same placement and workload
- [x] Winner follows the intent: `speed` takes the fastest at the target; others take extra context only within ~5% speed
- [x] Speed variants after the context search (all-GPU, MoE back to GPU, threads); old search removed, SPEC 6.2/12.4 updated
- [x] Nothing passes: report the closest trial and the relaxed goals it meets; CLI and TUI offer to save both
- [x] Default goals follow the planned placement (20 effective TPS on GPU; 10 TPS generation floor when offloaded or CPU-only)
- [x] Pre-flight refuses only for memory held by others; an oversized baseline is a note
- [x] Default budget 10 (MoE +3), remaining-time estimate in progress, no extra launch when the baseline reaches the ceiling
- [x] Result names the occupancy speed was verified at when the winning context is larger
- [x] Stretch tiers: larger contexts accepted at relaxed floors, probed after the normal search, fallback kept; editable in the TUI and web view
- [x] Stretch tiers search between tiers when a tier's context fails; at most three; `tune --stretch`
- [ ] Later: per-device multi-GPU headroom (needs per-device measured VRAM)
- [ ] Owner: tune a MoE model for agent (CPU MoE drops, default goals pass), an 8B for speed
  (fastest at the target wins), `--min-effective-tps 200` (stops at the minimum, offers the
  closest), and a preset with an oversized context (pre-flight note, not a refusal)

## Phase 51 - Base model attachments

- [x] Discover local GGUF LoRAs separately from base models, including small adapters
- [x] Inspect, attach, scale, combine and clear LoRAs per llama.cpp preset in the CLI and TUI
- [x] Render attachments for standalone and gateway loads and track file dependencies
- [x] Validate Qwen3.8-27B pi-LoRA at scale 1 and base-only inference on llama.cpp b12490 (CPU, scratch config)
- [x] Preset editor: pick a local mmproj that fits the model's width, same-name ones first
- [x] Preset editor: pick a local draft model sharing the vocabulary; LoRA list filtered by architecture
- [x] Settings: tuning guide model picked from the chat presets' served names
- [x] Preset editor: add detected devices to Devices; Settings / setup: pick a detected llama-server folder
- [x] Tune result and guide transcript open in a full-width reader modal (`ReaderScreen`)
- [x] Soft colour theme chosen in Settings (`Config.theme`); reader column capped at 96 cells
- [ ] Owner: pick a draft for a model with a smaller same-family sibling, load it, compare speed
- [ ] Owner: pick a projector for a vision model, save, load it and send an image
- [ ] Add control-vector discovery, scaled references and layer-range validation
- [ ] Account for attachment memory in fit estimates using measured overhead

## Phase 52 - Discover: What's new (SPEC 25)

- [x] `hf.latest` feeds (updated, uploaded, trending) sharing the search request code
- [x] Per-engine sources; only enabled engines' repos are fetched (GGUF text first)
- [x] Fit check from file sizes, weights only, projectors skipped; repos with no fitting file hidden
- [x] "What's new?" modal with Updated / Uploaded / Trending tabs; a pick opens the repo in Discover
- [ ] Sources for sd.cpp (text-to-image), whisper.cpp and audio.cpp repos
- [ ] Owner: open What's new on each tab, pick a model, download its best fit

## Phase 53 - llamactl-agent (SPEC 26)

Tracked in [agent/todo.md](agent/todo.md) (plan: [agent/plan.md](agent/plan.md)); phases A (tab, model, read-only tools, web), B (changing tools) and C (entry points).

## Phase 54 - Local web view (SPEC 27)

- [x] Approve launch scope, status-first dark visual direction, and loopback-only administration
- [x] Complete [sketches](web-view-wireframes.svg) and identify the [available dashboard metrics](web-view-metrics.md)
- [x] Build the local web app foundation
- [x] Build the live dashboard with serving status, memory charts, and gateway request activity
- [x] Build the local GGUF model and tuning workspace
- [x] Build gateway and standalone controls, structured diagnostics, and basic setup/settings
- [x] Restyle every page on the Signal design system with a shared sidebar shell and script module
- [x] Add Usage, Hardware and read-only Engines reports over the CLI's report data
- [x] Show fit per purpose in the library and widen typed preset editing
- [x] Add Discover: Hugging Face search and feeds, per-file fit, one managed download
- [ ] Verify, package, and document the web view

See the [web view plan](web-view-plan.md) for milestone acceptance checks.
