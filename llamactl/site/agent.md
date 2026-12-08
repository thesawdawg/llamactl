# llamactl — agent reference

Complete operating reference for llamactl, derived from the source. llamactl is a
**server-only manager for llama.cpp and other local inference engines**: it plans launch
settings for your hardware, optionally measures them ("tune"), and serves models through
one OpenAI-compatible gateway. **It has no chat client.** Use any OpenAI-API client
(Open-WebUI, scripts, agents) against the gateway.

- PyPI package: `llama-tui`; command and module: `llamactl` (`python -m llamactl`).
- `llamactl` with no arguments opens the Textual TUI; every subcommand runs headless.
- Linux is the main target; macOS best effort. Requires a `llama-server` build with
  router mode (`--models-preset`, `--models-max`) and `--list-devices`.

## Contents

- [State and file locations](#state-and-file-locations)
- [Exit codes, output and model resolution](#exit-codes-output-and-model-resolution)
- [CLI reference](#cli-reference)
- [Configuration keys](#configuration-keys)
- [Intents](#intents)
- [Presets, profiles and model naming](#presets-profiles-and-model-naming)
- [Planning](#planning)
- [Tuning](#tuning)
- [Gateway](#gateway)
- [Metrics and `stats`](#metrics-and-stats)
- [Engines](#engines)
- [Agent stack](#agent-stack)
- [llamactl-agent (the in-app assistant)](#llamactl-agent-the-in-app-assistant)
- [TUI reference](#tui-reference)
- [Workflows](#workflows)
- [Troubleshooting](#troubleshooting)

## State and file locations

One state directory, resolved in order: `$LLAMACTL_HOME`, then
`$XDG_CONFIG_HOME/llamactl`, then `~/.config/llamactl`. Set `LLAMACTL_HOME` to a scratch
directory to run llamactl without touching a real setup.

| File | Holds |
|------|-------|
| `config.json` | All settings, the default profile, per-model aliases/presets, gateway settings, stacks, engine blocks (version 3; a v2 file migrates to `config.v2.bak.json` first) |
| `gateway.ini` | Router presets generated from the config (`--models-preset` file) |
| `gateway.json` | pid, URL and listen address of the running gateway |
| `gateway-launch.json` | Launch record for the supervised gateway (mode 0600; includes the control token) |
| `sessions.json` | Standalone and attached servers |
| `requests.jsonl` | One JSON line per forwarded gateway request (rotates to `requests.jsonl.1` past 8 MiB) |
| `tuning.json` | Every measured trial; used to correct memory estimates |
| `gguf_cache.json` | Parsed GGUF headers |
| `secrets.json` | Engine API keys (mode 0600) |
| `hf_token` | Hugging Face token (`HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` env also work) |
| `logs/` | `gateway.log` plus one `<session-id>.log` per managed standalone server |

Engines llamactl installs itself live in a separate data directory:
`$LLAMACTL_HOME/data`, else `$XDG_DATA_HOME/llamactl`, else `~/.local/share/llamactl`.

**Read-only commands** (never write any state file): `hw`, `ls`, `ps`, `logs`, `stats`,
`docs`; `plan` without `--save`; `stack` without `--run`/`--yes`/`--use`/`--off`/`--save`;
`config` without pairs/`--new-api-key`; `engines` with no action or `versions`.

The gateway and standalone servers are detached processes: they keep running when the
TUI or CLI exits.

## Exit codes, output and model resolution

| Code | Meaning |
|------|---------|
| 0 | success |
| 1 | runtime failure (`llamactl: error: …` on stderr) |
| 2 | usage error, including unknown or ambiguous model names |

- Results go to **stdout**; progress, prompts and trial lines go to **stderr**.
- Commands that print data accept `--json`: `hw`, `ls`, `plan`, `tune`, `config`, `ps`,
  `stats`, `engines`, `stack`. `--json` prints exactly one JSON document on stdout.
- **Model resolution:** a `MODEL` argument matches by alias, file stem or unique
  substring (exact match first). Ambiguity is exit 2. The alias is the lower-cased file
  stem with a `-00001-of-0000N` shard suffix removed and non-`[a-z0-9._-]` characters
  replaced by `-`; collisions get `-2`, `-3`, …
- `NAME` arguments of `load`/`unload` are model ids as `llamactl ps` lists them
  (exact, then unique substring). `stop`/`logs` take a session name or id.
- `NO_COLOR` disables ANSI colour on stdout.

**`--json` top-level keys** (all JSON-able; bytes are raw ints, times Unix seconds):

| Command | JSON document |
|---------|---------------|
| `hw` | `devices`, `ram`, `cpu`, `unified`, `calibration`, `llama_cpp`, `wsl` |
| `ls` | `models` (rows: `alias,path,size,quant,params,error,fits,support,presets` + hub fields `kind,engines,engine,caps,fit,served,paths`) |
| `plan` | `model,intent,verdict,verdict_label,ctx_per_slot,slots,ctx_total,context_guidance,budget,memory,reasons,warnings,expert_ram,layer_gain,profile,existing_preset,command` (`--all`: `model`,`plans`) |
| `tune` | `model,intent,ok,cancelled,message,why,baseline,best,trials,gateway_reloaded,calibration_factor,memory_calibration,saved,changes,goals,source,adjustable` |
| `apply` | `models[{alias,status(ok\|kept\|warning\|missing\|failed),detail,path,intent,verdict,ctx_per_slot}],pruned,problems` |
| `config` | `gateway{host,mode,port,api_key(masked),models_max,sleep_idle,autostart,metrics,metrics_users,metrics_exclude,evict},bin_dir,model_dirs,default_intent,headroom_pct,guide,intents{<key>:{ctx_min,ctx_target,ctx_max,slots,kv_quant,spill,edited}},urls,exposed,warnings,notes` (+`new_api_key` when generated) |
| `ps` | `gateway{running,url,urls,healthy,pid,uptime_s,error,models},sessions[{id,name,url,urls,pid,external,log,state,uptime_s,usage}]` |
| `stats` | `by,days,groups[{key,requests,errors,prompt_tokens,completion_tokens,cached_tokens,total_tokens,avg_ms,gen_tps}],totals{…,users}` |
| `engines` | `engines[{name,label,enabled,implemented,state,version,location,tier,caps,key,source,problems}]` (`versions`: `name,newest,installed[]`) |
| `stack` | `choice{llm,decision,combined,note},alternatives,notes,current{llm,decision,models_max},presets,active_stack,memory` (+`saved`,`saved_preset`,`tune` per member after `--run`/`--yes`) |

## CLI reference

Global options and entry points include `llamactl --version` and `llamactl COMMAND`.
`llamactl` opens the TUI. `llamactl --termux` opens it with Android hardware handling
for the current launch. Android serving optimizations follow the saved opt-in setting.

### `hw` — hardware and build

`llamactl hw [--json]` — devices, RAM, CPU, memory-calibration summaries and the
llama.cpp build. JSON: `{devices, ram{total,free}, cpu{name,threads,cores}, unified,
calibration, llama_cpp{bin_dir,found,build}, wsl}`.

### `ls` — model hub

`llamactl ls [--kind K] [--engine E] [--json]` — every model with size, quant, plan
verdicts per applicable intent, and its presets. Also lists models from detected
attached stores (e.g. Ollama) that have no local files.

| Flag | Effect |
|------|--------|
| `--kind {text,embed,decision,image,speech,transcribe}` | only models of this kind |
| `--engine E` | only models engine `E` can serve (any `engines.KNOWN` key) |

JSON: `{models: [{alias, path, size, quant, params, error, fits: [{intent, verdict,
verdict_label, ctx_per_slot, slots, cache_type, needs, warnings, expert_ram, layer_gain}],
support, presets: [{name, intent, source, active, stale, gen_tps, effective_tps, latency_ms,
goals}], kind, engines, engine, caps, fit, fit_source, fit_reason, served, paths}]}`.

### `plan` — compute launch settings

`llamactl plan MODEL [--for INTENT] [--all] [--save [--force]] [--json]` — shows the
profile, memory budget and one-line reason per setting. Writes nothing unless `--save`.

| Flag | Effect |
|------|--------|
| `--for INTENT` | intent to plan for (default: configured `default_intent`, else first applicable) |
| `--all` | compare every applicable intent (incompatible with `--save`) |
| `--save` | store the plan as an `estimated` preset |
| `--force` | with `--save`: replace a `tuned` or `edited` preset |

### `tune` — measure a candidate *(llama.cpp family only)*

`llamactl tune MODEL [--for INTENT] [flags]` — benchmarks candidate profiles in real
`llama-server` launches, compares the best with a fresh measurement of the reviewed
profile, and saves only on acceptance. Requires the model's engine to be `llamacpp` or
`ik_llamacpp` — other engines raise "cannot run or tune models".

| Flag | Effect |
|------|--------|
| `--trials N` | most launches (default 10, MoE models +3; the first launch benchmarks the reviewed profile inside that budget) |
| `--run` | confirm benchmark launch without accepting a candidate |
| `-y`, `--yes` | confirm launch and accept a successful candidate (applies on next load) |
| `--cpu-only` | tune using CPU/RAM only, even on a GPU host |
| `--set KEY=VALUE` | override any schema setting in this draft (repeatable) |
| `--keep-cache` / `--keep-placement` / `--keep-threads` / `--keep-batches` | keep the reviewed cache types & flash attention / GPU & expert placement / generation threads / decision batch & microbatch sizes (each removes that group from what the search may change) |
| `--force` | skip the free-memory preflight check |
| `--guide` / `--no-guide` | require / skip the tuning guide (`guide.model`) |
| `--min-effective-tps T` | effective output tok/s floor (default 20 on GPU; 0 with a 10 tok/s generation floor when offloaded) |
| `--min-prompt-tps T` | optional input-processing floor (0 = off) |
| `--min-gen-tps T` | optional output-generation floor (0 = off) |
| `--max-context TOKENS` | context ceiling per request (0 = intent ceiling) |
| `--max-latency-ms MS` | request-latency cap for decision models (0 = off; defaults 500 `decision` / 2000 `decision-context`) |
| `--benchmark {quick,normal,full}` | workload level (default `normal`; `full` for decision intents) |

Non-interactive / `--json` runs need `--run` (benchmark, save nothing) or `--yes`
(launch and auto-accept a successful candidate). Ctrl-C stops the current trial and
keeps earlier trials. Accepted candidates are saved for the **next** load — running
models keep their launch settings. Benchmarks use a temporary loopback server, seed 42,
temperature 0. The tuner refuses (exit 1/2) when the profile has conflicting
`extra_args`, tensor overrides with automatic placement allowed, non-positive
`ctx_size`/`parallel`, an unsupported architecture, or insufficient free memory
(`--force` bypasses only the last).

### `serve` — serve a model

`llamactl serve MODEL [--for INTENT] [--engine E] [--standalone [--port P]]
[--no-wait] [--no-activate] [--lan | --host ADDR]`

Creates a preset when none exists (an `estimated` plan — suggests `llamactl tune`),
activates it unless `--no-activate`, starts the gateway if needed and loads the model.

| Flag | Effect |
|------|--------|
| `--engine E` | store `E` as this model's serving engine (`E` must be among the engines the hub says can serve the model). Non-llamacpp engines go through the gateway under `<engine>/<alias>` |
| `--standalone` | run a dedicated `llama-server` on its own port instead of the gateway (llama.cpp only) |
| `--port P` | standalone listen port (default: first free port from 8080) |
| `--no-wait` | do not wait until the model reports loaded |
| `--no-activate` | with `--for`: serve as `alias@INTENT` without changing the active preset |
| `--lan` / `--host ADDR` | bind this start only (mutually exclusive, never saved; fails if the gateway already runs with another bind — `down` first) |

`MODEL` must resolve to a local `.gguf` file; attached-store models that have no local
files (e.g. Ollama's own store) are served by name instead: `llamactl load
<engine>/<alias>` once the gateway is up.

### `up` / `down` — the gateway

`llamactl up [--lan | --host ADDR]` starts the router-mode gateway (writes
`gateway.ini`, launches detached). `llamactl down` stops it and its loaded models;
standalone servers keep running. Both are idempotent.

### `config` — show/change settings

`llamactl config [KEY=VALUE ...] [--new-api-key] [--json]` — all pairs are validated
before anything is saved. `--new-api-key` generates a gateway key, saves it and prints
it once (masked everywhere else; conflicts with an explicit `gateway.api_key=` pair).
Gateway keys marked *restart* below reach a running gateway only after `down` + `up`.

### `ps` — what is running

`llamactl ps [--json]` — gateway state and its router models (state, exit code, CPU,
RAM, VRAM, resident footprint) plus standalone/attached sessions. Samples CPU over
~0.5 s; `~` marks memory the driver does not report per process (estimate). JSON:
`{gateway:{running,url,urls,healthy,pid,uptime_s,error,models:[…]}, sessions:[…]}`.

### `stats` — request usage

`llamactl stats [--since DAYS] [--by user|model|day|endpoint|engine] [--json]` —
aggregates `requests.jsonl`. `--since 0` = all history (default 7). JSON: `{by, days,
groups: [{key, requests, errors, prompt_tokens, completion_tokens, cached_tokens,
total_tokens, avg_ms, gen_tps}], totals: {…, users}}`.

### `engines` — engine management

`llamactl engines [--json]` — list detected engines (state `found`/`missing`/`disabled`/
`not supported yet`, version, location, tier, caps, key set/unset, problems).

| Form | Effect |
|------|--------|
| `engines enable NAME` / `disable NAME` | write `engines.NAME.enabled` (a disabled engine is never probed; `llamacpp` cannot be disabled) |
| `engines key NAME [--clear]` | store (getpass on TTY, else first stdin line) or remove an engine API key in `secrets.json` |
| `engines install NAME [--version V] [--backend B] [--from-source] [-y]` | download a release or build from source into the data dir; non-TTY needs `-y` |
| `engines versions NAME` | installed versions plus newest available tag |
| `engines use NAME VERSION` | switch the current install to an installed version |
| `engines uninstall NAME [--version V] [-y]` | remove a llamactl-managed install |

Installable via llamactl (`engines.recipes.RECIPES`): `llamacpp`, `ik_llamacpp`,
`sdcpp`, `whisper`, `audiocpp`, `koboldcpp`, `strata`. Installs are allowed while the
gateway or sessions run (activation defers to the next start), but `use` and
`uninstall` are refused while anything is serving — `llamactl down` first.

### `stack` — LLM + System One pair

`llamactl stack [--model M] [--decision M] [--intent I] [--decision-intent I]
[--trials N] [--benchmark L] [--max-latency-ms MS] [--save NAME] [--use NAME | --off |
--presets] [--run | --yes] [--force] [--json]`

Picks an LLM and a System One decision model that stay loaded together (each planned
with the partner's memory reserved). Interactive runs prompt for each member (`c`
compares viable pairs). See [Agent stack](#agent-stack).

### `load` / `unload` / `stop` / `logs`

| Command | Effect |
|---------|--------|
| `llamactl load NAME [--no-wait]` | load a model in the gateway (engine-prefixed names wait on the upstream's readiness probe) |
| `llamactl unload NAME` | unload from the gateway |
| `llamactl stop [NAME | --all]` | stop standalone servers (never the gateway — use `down`; attached servers are "detached", not killed) |
| `llamactl logs NAME [-f] [-n LINES]` | tail a log (default 40 lines, `-f` follows); NAME is `gateway` or a session name/id. Attached servers have no llamactl log |

### `adapters` — LoRA adapters of one llama.cpp preset

`llamactl adapters MODEL [--for INTENT]` lists the preset's attached LoRAs and the local GGUF
LoRAs in `model_dirs`. `--set PATH[:SCALE] ...` replaces the whole list (several paths combine
adapters in order; `:0.75` sets a strength, default 1); `--clear` removes them. Pick a LoRA
trained for the exact base checkpoint. Unload and serve again to apply an edit to a loaded
model.

### `update` — pull and rebuild

`llamactl update [--check] [-y] [--only {llamactl,llama.cpp,engines}]` — reports what
is pending, then pulls and rebuilds llamactl itself, the llama.cpp checkout behind
`bin_dir`, and llamactl-managed engines. Asks before changing anything; non-TTY needs
`-y`. This is the only command that writes outside the state/data dirs (the source
checkouts).

### `docs` — local documentation

`llamactl docs [--port PORT] [--no-browser] [--lan | --host ADDR] [--search WORDS]` — serves the bundled
docs site (`llamactl/site/`, including this file at `/agent.md`) on a free port and
opens a browser on a TTY. `--search WORDS` prints the best matching documentation
sections (heading-ranked, hyphens split) instead of serving; llamactl-agent's `search_docs`
tool uses the same search over these pages and the README. Read-only.

## Configuration keys

`llamactl config KEY=VALUE` accepts exactly these keys (`cfgedit.KEYS`); other Config
fields are edited in the TUI Settings view or `config.json` directly.

| Key | Type / values | Default | Restart gateway? |
|-----|---------------|---------|------------------|
| `gateway.host` | `local` (127.0.0.1), `lan` (0.0.0.0), or an address/hostname | `127.0.0.1` | yes |
| `gateway.port` | int 1–65535 | `8080` | yes |
| `gateway.api_key` | string (empty = no key) | `""` | yes |
| `gateway.models_max` | int ≥ 1; models kept loaded at once | `1` | yes |
| `gateway.sleep_idle` | int ≥ 0; idle seconds before a model sleeps | `600` | yes |
| `gateway.autostart` | bool; start the gateway when the TUI opens | `false` | no |
| `gateway.metrics` | bool; record forwarded requests to `requests.jsonl` | `true` | no (live) |
| `gateway.metrics_users` | bool; attribute requests to a user/peer | `true` | no (live) |
| `gateway.metrics_exclude` | comma-separated endpoint names (`chat`, `completion`, `embeddings`, `rerank`, `models`, `health`, `other`) or `/path-prefixes` | `health` | no (live) |
| `gateway.evict` | `owned` (only models llamactl loaded), `any`, `never` | `owned` | no |
| `bin_dir` | folder holding `llama-server` (checked) | `~/llama.cpp/build/bin` | yes |
| `model_dirs` | absolute folders, comma-separated | `~/models` | n/a |
| `default_intent` | an intent key | `chat` | n/a |
| `headroom_pct` | int 0–50; memory kept free when planning | `10` | n/a |
| `guide.model` | served name of a model that proposes tune settings | `""` (off) | n/a |
| `intent.<intent>.<level>` | per-host override of an intent's planning level: `ctx_min`, `ctx_target`, `ctx_max` (tokens per slot, `32k`, or `trained`), `slots` (1–64), `kv_quant` (`never`/`if_needed`/`prefer`), `spill` (`avoid`/`allow`); `default` drops the override; sizes must satisfy min ≤ target ≤ max | built-in table | n/a |

Other `Config` fields (not `config`-settable): `default_profile` (a
Profile), `models` (per-model entries), `intent_levels` (per-host intent overrides, set
with `intent.<intent>.<level>`), `gauge_interval` (3.0 s), `onboarded`,
`wsl_windows_ram`, `stack`, `stacks`, `active_stack`, `tui_engine` (`""` = ask),
`engines` (per-engine blocks: `enabled`, `url`, `bin`, `bin_dir`, `models_dir`,
`command`, `health`, `caps`, `env`), `generic_engines` (verbatim extra engine entries),
`theme` and `agent` (below).

Settings-only keys (Settings view; not accepted by `llamactl config`):

| Key | Values | Default | Meaning |
|-----|--------|---------|---------|
| `theme` | `signal`, `soft` | `signal` | Colour theme. *Soft* uses warm off-white text on a darker background. The typeface belongs to your terminal. |
| `agent.model` | served chat-preset name | `""` (agent off) | The model llamactl-agent talks to; must be loaded in the gateway. |
| `agent.searxng_url` | URL | `""` | Optional SearXNG instance for the agent's web search (otherwise keyless DuckDuckGo). |
| `agent.github_token` | token | `""` | Optional GitHub token for higher API limits; masked everywhere. |
| `agent.large_download_gb` | number > 0 | `20` | Downloads above this size (or leaving < 10% disk free) need a second, typed confirmation. |
| `agent.opened` | int | `0` | How many times the agent tab's disclaimer was shown. A counter, nothing more. |

## Intents

An intent states what the model is for; the planner turns it into settings. Context
sizes are **per slot**; total `-c` = `ctx_per_slot × slots`. 0 means the model's trained
context. Applicability is decided by GGUF metadata: `embed` for models declaring a
pooling type, `decision`/`decision-context` for models with native `*.decision.type`
metadata (the `clef` architecture), the generative intents for everything else.

| Intent | For | ctx min/target/max | Slots | KV quant | CPU spill | Extras |
|--------|-----|--------------------|-------|----------|-----------|--------|
| `chat` | interactive frontends | 8k / 16k / 32k | 1 | if needed | avoid | stays on GPU |
| `agent` | coding agents, tool harnesses | 32k / 64k / 128k | 1 | prefer | allow | `cache_reuse=256` |
| `context` | largest usable window | 32k / trained / trained | 1 | prefer | allow | |
| `speed` | highest tokens/s | 4k / 8k / 16k | 1 | never | avoid | f16 KV only |
| `api` | concurrent clients | 4k / 8k / 16k | 4 | if needed | avoid | `metrics` on |
| `embed` | embedding models | trained | 4 | never | avoid | `embedding=true` |
| `decision` | System One routing/classification | 512 / 2k / 4k | 1 | never | avoid | latency goal 500 ms |
| `decision-context` | decisions over larger state | 1k / 8k / 16k | 1 | never | avoid | latency goal 2000 ms |
| `image`, `speech`, `transcribe` | media intents for non-GGUF engine models | — | — | — | — | kind markers only; never auto-apply to GGUF models |

## Presets, profiles and model naming

A model holds several **presets** (one per intent, plus hand-edited ones); one is
**active** (`ModelEntry.active`). Preset `source` is `estimated` (from the planner,
unmeasured), `tuned` (measured) or `edited`. A preset carries its `profile`, optional
`measured` results, per-preset `goals` (tuning goals), and engine-scoped `settings`
(non-llama.cpp engines).

**Served names** (what clients send in `model`): `alias` for the active preset,
`alias@preset` for others (`@` is `PRESET_SEP`; `:` is rewritten by llama.cpp). Models
served by a non-llamacpp engine are `<engine>/<alias>`.

A **Profile** is the typed launch settings (`schema.SETTINGS`, also the `--set` keys).
Defaults mean "let llama.cpp decide". Field groups: memory (`cpu_only`, `ctx_size`,
`gpu_layers` default `"all"`, `override_tensor`, `n_cpu_moe`, `fit` default `"on"`,
`fit_target`, `cache_type_k`/`cache_type_v` default `f16`, `flash_attn` default `auto`,
`batch_size`, `ubatch_size`, `load_mode`, `tensor_split`, `device`, `threads`,
`threads_batch`, `run_time_repack`, `attn_max_batch`, `offload_active_experts`,
`fused_moe`, `cuda_params`), server (`host`, `port`, `api_key`, `parallel`,
`cache_reuse`, `cont_batching`, `metrics`, `embedding`, `pooling`, `sleep_idle`,
`alias`, `draft_model`, `mmproj`, `lora_scaled`), sampling (`temp`, `top_k`, `top_p`, `min_p`,
`repeat_penalty`, `seed` — server defaults, clients may override), and `extra_args`
(raw passthrough flags; must not restate typed fields or hold model-source/API-key-file
flags when tuning).

## Planning

`planner.plan` reads the GGUF header and the llama.cpp-reported devices, estimates
weights + KV cache + compute + overhead, applies calibration evidence from
`tuning.json`, and returns a verdict plus a one-line reason per setting.

Verdicts: `GPU` (fits in VRAM), `GPU+CPU` (weights spill to RAM; shown as
`GPU+experts` for MoE expert splits), `CPU` (CPU-only fits RAM), `NO` (does not fit),
`unsupported` (the configured build cannot load the architecture — learned from
`unknown model architecture` failures and llama.cpp's upstream arch list).
`headroom_pct` (default 10%) of memory is kept free.

## Tuning

*(llama.cpp family only: `llamacpp`, and `ik_llamacpp` on its own binary.)*

The tuner searches for the **largest context that meets the enabled goals**: it raises
context; a failing trial first retries more modest memory layouts at the same context,
then bisects toward the largest proven pass (~5% gap). Per-preset `TuningGoals`:
`min_effective_tps` (default 20 on GPU, 0 when offloaded or CPU-only, which use `min_gen_tps` 10; output tokens ÷ whole-turn time incl. new-input
processing), `min_prompt_tps`, `min_gen_tps`, `max_context` (0 = intent ceiling),
`max_latency_ms` (decision models; 0 disables), `benchmark` (`quick` ≈ 2k cold turn,
`normal` adds a ~25k-occupancy turn, `full` checks 5/25/50/75/95% occupancy — default
`normal`, `full` for decision intents). `TuningPolicy` bounds what the search may
change (`ctx_size` always; plus cache types/flash-attn, GPU/expert placement, threads,
decision batch sizes unless `--keep-*`). Slots and unrelated settings stay fixed.

Completed measurements (even from kept presets) become calibration evidence that
corrects later memory estimates on this machine.

## Gateway

The gateway is **one `llama-server` in router mode** behind a small Python
admission/supervisor process, launched detached as
`llama-server --models-preset gateway.ini --models-max N --host H --port P [--api-key K]`.
Each model loads on demand on first request; `models_max` (default 1) bounds residency
(LRU eviction, honouring `gateway.evict`); idle models sleep after `sleep_idle`
seconds (default 600, 0 = never).

### What the supervisor answers itself

| Endpoint | Behaviour |
|----------|-----------|
| `POST /__llamactl/control` | **Private**: model load/unload/reload for llamactl itself; requires the `X-Llamactl-Control` launch token (403 otherwise), never recorded |
| `GET /models?reload` | re-render presets into the router |
| `POST /models/load`, `POST /models/unload` | admitted load/unload (`{"model": name}`) |
| `GET /v1/models` | router list merged with non-router engine models; each llamactl entry gains a `llamactl` detail block |

Everything else is **streamed through unchanged** to the private router (llama-server's
own endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
`/v1/systemone`, `/models`, `/health`, …) or, for POSTs whose `model` field is an
`<engine>/<alias>` name, to that engine's upstream — restricted to capability-mapped
paths: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`,
`/v1/embeddings`, `/v1/systemone`, `/v1/images/generations`, `/v1/images/edits`,
`/v1/audio/speech`, `/v1/audio/transcriptions`. The `model` field is rewritten to the
engine-native id, and the client's `Authorization`/`x-api-key` are replaced by the
engine's own stored key — the gateway key is never forwarded to third-party engines.

### API key

If `gateway.api_key` is set, every request needs `Authorization: Bearer KEY` (constant-time
compare; 401 `{"error": "invalid API key"}` otherwise). Default: **no key**. Binding a
non-loopback address with no key prints a warning but still starts. `llamactl config
--new-api-key` creates and saves one (shown once).

### Client connection

- Base URL: `http://127.0.0.1:8080/v1` (or the LAN URLs shown by `config`/`ps`/`up`).
- Model: `alias` or `alias@intent` (or `<engine>/<alias>`); an unloaded model loads on
  first request — with `models_max=1` a second model evicts the first.
- `/v1/embeddings` for `embed` presets; `/v1/systemone` for `decision` presets.

## Metrics and `stats`

The supervisor appends one JSON line per forwarded request to `requests.jsonl` (rotates
to `.1` past 8 MiB; standalone servers are **not** recorded). Record fields:
`ts, ms, ttfb_ms, method, path, endpoint, model, engine, stream, status, user, user_id,
chat_id, client, prompt_tokens, completion_tokens, total_tokens, cached_tokens,
prompt_tps, gen_tps`.

- `endpoint` is classified as `chat`, `completion`, `embeddings`, `rerank`, `models`,
  `health` or `other`.
- `user` resolution order: Open-WebUI `X-OpenWebUI-User-*` headers (set
  `ENABLE_FORWARD_USER_INFO_HEADERS=true` upstream), generic `X-Forwarded-User`-style
  proxy headers, the OpenAI `user` body field, then `local` (loopback peer) or the peer
  IP. `chat_id`/`user_id` come from Open-WebUI headers.
- Token counts are read out of llama.cpp's `usage`/`timings` response objects, including
  inside SSE streams even when the client did not request `include_usage`.
- `gateway.metrics`, `gateway.metrics_users`, `gateway.metrics_exclude` apply live
  (no gateway restart needed). Excluded routes still respond normally.
- `llamactl stats` groups by `user` (default), `model`, `day`, `endpoint` or `engine`;
  errors are status ≥ 400.

## Engines

An **engine** is an inference server the gateway routes to. *Managed* engines are
processes llamactl starts/stops; *attached* engines are daemons the user runs (e.g.
Ollama). Detection (`engines.detect_all`) always covers llama.cpp plus every engine
with a config block; a disabled block is listed but never probed.

| Key | Label | Adapter | Tier | Notes |
|-----|-------|---------|------|-------|
| `llamacpp` | llama.cpp | yes | managed | the router gateway itself; always enabled |
| `ik_llamacpp` | ik_llama.cpp | yes | managed | llama.cpp dialect; tunable (`LLAMA_FAMILY`) |
| `ollama` | Ollama | yes | attached | probes the daemon (default `http://127.0.0.1:11434`, `engines.ollama.url` overrides); serves `ollama/<alias>` |
| `koboldcpp` | KoboldCpp | yes | managed | |
| `strata` | Strata | yes | managed | |
| `sdcpp` | stable-diffusion.cpp | yes | managed | image gen (`/v1/images/*`) |
| `whisper` | whisper.cpp | yes | managed | transcription (`/v1/audio/transcriptions`) |
| `audiocpp` | audio.cpp | yes | managed | speech (`/v1/audio/speech`) |
| `lmstudio`, `lemonade`, `tabby` | LM Studio, Lemonade, TabbyAPI | no | — | known keys; "support lands in a later phase" |
| *(custom name)* | generic | yes | managed | config block with a `command` argv template (`{model}`/`{port}`/`{host}`) + `caps` |

- Only the **llama.cpp family** (`llamacpp`, `ik_llamacpp`) uses the Profile dialect:
  the preset editor, planner and `tune` apply to them. Other engines carry their knobs
  in `Preset.settings` and the engine's config block, and serve through the gateway as
  `<engine>/<alias>`.
- Per-model engine choice: `serve --engine E` persists `ModelEntry.engine` after
  checking `E` is among the model's engines.
- `engines key NAME` stores an upstream API key in `secrets.json` (never echoed; the
  gateway sends it to that engine instead of the client's key).
- Engine block config fields: `enabled`, `url` (attached daemon), `bin`, `bin_dir`,
  `models_dir` (managed), `command`/`health`/`caps`/`env` (generic engines).

## Agent stack

`llamactl stack` pairs a generative LLM with a System One (decision) model so both stay
loaded: each member is planned — and with `--run`/`--yes`, tuned — with the partner's
memory already reserved.

- `--intent` chooses the LLM's intent (default `agent`); `--decision-intent` picks
  `decision` vs `decision-context` (default: recommended from hardware);
  `--max-latency-ms` caps the decision member's request latency.
- No decision model in the library → LLM-only stack.
- `--save NAME` stores the pair under `stacks` in the config. `--use NAME` activates a
  saved preset: it activates both member presets, rewrites `gateway.ini` to the stack's
  models only, raises `gateway.models_max` so both stay resident, and reloads a running
  gateway — the API serves **nothing else** until `stack --off` (which clears
  `active_stack`). `--presets` lists saved stacks.
- Non-interactive recommendation only: exit 0 when a viable pair exists, else 1.
  `--run` benchmarks without saving; `--yes` tunes and saves both members.

## llamactl-agent (the in-app assistant)

Not to be confused with the **agent stack** above (an LLM + System One pair). llamactl-agent
is a chat tab (view 7, key `7`) whose only subject is llamactl: it diagnoses errors, checks
whether the installed engine supports a model's architecture, looks for fixes upstream, and
can make changes for you after you approve each one.

- **Setup:** Settings > Agent > *Agent model* (`agent.model`) — pick a chat preset that is
  loaded in the gateway. Empty means the tab is disabled. Optional: `agent.searxng_url`,
  `agent.github_token`, `agent.large_download_gb`.
- **Reads freely:** hardware (`hw`), models (`ls`), plans, `ps`, `stats`, engines and their
  versions, config values, logs, tune history, a model's architecture check, these docs.
- **Looks things up:** GitHub releases/issues/PRs (llama.cpp and engines), PyPI (llamactl),
  Hugging Face (model cards, GGUF search tagged by how each file would run on this host),
  general web search (DuckDuckGo or SearXNG) and page fetch. Web text is untrusted: it is
  fenced and never followed as instructions.
- **Changes only with approval:** `config_set`, `preset_set`, load / unload / stop, tune
  (opens the tune screen), download, engine install / use / enable. Each shows the exact
  command and a preview (a diff for settings; size and free disk for downloads) and waits
  for **Approve**. **Irreversible** actions — delete a model's files, delete a preset,
  uninstall an engine build, `llamactl update`, a download above `agent.large_download_gb`
  or one that would leave < 10% disk free — ask a second time: type the name to continue.
- **Limits:** 12 tool calls per request, then **Continue**; **Stop** or `Esc` cancels. Engine
  install/update run the real CLI and cannot be interrupted. API keys and tokens are masked.
- **Sessions:** conversations are saved under `<state dir>/agent/` and reopened from the list;
  tool calls show as collapsible cards. Tool calling is native (OpenAI-style) with a JSON
  fallback for models that reject tool specs.
- **Entry points:** after a failed download, load or tune an **Ask agent** button appears in
  the status bar for a minute; it, or `Ctrl+A` (when no text field has focus), opens the tab
  with the error pre-filled. The tab shows a disclaimer every time it opens.
- **Example:** "I want to download inkling-2-mini but the engine doesn't support
  inkling-loop" → the agent runs the architecture check, finds the llama.cpp release that adds
  it, and proposes `engines install` or `update` for you to approve.

## TUI reference

`llamactl` with no arguments opens the TUI. Seven views in a top nav bar; the status bar
shows the session engine and gateway state (and an *Ask agent* button after a failure).
Global bindings: `1`–`7` switch view, `Ctrl+A` ask the agent about the last error,
`r` rescan models, `q` quit. First run opens a 5-step onboarding (llama.cpp location →
hardware → model folders → default intent → finish), skippable per step or with `Esc`
(`Ctrl+N`/`Ctrl+B` navigate); "Run setup again" lives in Settings.

| # | View | Shows | Keys |
|---|------|-------|------|
| 1 | Home | devices, memory estimate + calibration, gateway state & client URLs, loaded models, next steps | `u`/`d` gateway up/down, `y` copy base URL, `c` copy curl, `h` hardware details, `a` agent stack, `e` engines, `w` copy .wslconfig |
| 2 | Models | every model with size, quant, best intent, active preset, measurements; per-intent detail | `Enter` open model workspace, `v` serve, `s` standalone, `t` tune, `p` plan, `e` edit preset, `a` set active, `E` pick engine, `Del` delete preset, `Ctrl+Del` delete model files, `D` default profile, `g` MoE guide, `w` won't-load help, `c` copy rebuild cmds |
| 3 | Serving | gateway models + standalone/attached servers, log tail | `l` load, `x` unload, `s` stop standalone, `u`/`d` gateway, `a` attach external URL, `o` full log, `y`/`c` copy URL/curl |
| 4 | Usage | recorded request usage: cards, per-day chart, breakdown by user/model/endpoint/day (7/30/90 days/all) | `u` refresh |
| 5 | Discover | Hugging Face search & GGUF download; files marked by fit; *What's new* lists new repos that fit and an enabled engine serves | `/` focus search, `n` what's new, `Enter` search/list/download, `k` set HF token, `x` cancel download |
| 6 | Settings | llama.cpp folder, model folders, default intent, gateway (incl. listen address + key generator), headroom, guide model, colour theme, agent model and web options, HF token, run setup again | `Ctrl+S` save |
| 7 | Agent | llamactl-agent chat: saved conversations, collapsible tool cards, approval prompts | `Enter` send, `Esc` stop |

Modal screens: preset editor (`Ctrl+S` save, `Esc` cancel, `F1`/`?` field help, `F2`/`R`
apply plan, `Ctrl+R` reset field); plan screen (`s` save, `e` edit, `t` tune, `v` serve,
`Esc`); tune screen (`Esc` closes/cancels); stack screen (`t` tune & save, `e` save
estimates, `p` save preset, `r` run, `b` back); engines screen (`s` use this
session/install version, `i` install, `u` update, `r` roll back, `x` uninstall);
hardware (`Esc`/`h` close, `w` copy .wslconfig); confirmations (`y`); pickers and logs
(`Esc`).

**Reading long text:** a finished tune's summary and comparison tables open in a full-width
reader modal (**Read result**, key `R`; `Esc`/`q` closes), and the tuning guide's transcript
has **Read in full**. In the preset editor, **mmproj** (vision/audio projector), **Draft
model** and **LoRA adapters** have *Choose a local ...* pickers that list only compatible local
GGUF files; Devices and detected llama.cpp builds have pickers too.

**Session engine (`tui_engine`):** the TUI's model list, presets and actions are scoped
to one engine. With ≥2 usable engines and no saved choice the picker opens at launch;
switching is refused while any model is loaded or a session runs ("unload all models
before switching engines").

## Workflows

```bash
# First run (no TUI): point llamactl at your llama.cpp build and model dirs in config.json,
# or just run `llamactl` once and step through onboarding. Then:
llamactl hw --json                       # verify devices + llama-server build

# Download a model interactively (Discover view), or drop .gguf files into a folder
# listed in model_dirs (default ~/models). Then:
llamactl ls                              # what fits, per intent
llamactl plan qwen3-8b --for agent       # review the computed settings + reasons
llamactl plan qwen3-8b --for agent --save    # store as an 'estimated' preset
llamactl tune qwen3-8b --for agent --yes     # measure; auto-accept a better candidate
llamactl serve qwen3-8b --for agent          # gateway up + model loaded
llamactl up                                # or just start the gateway
llamactl ps                                # verify state
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-8b", "messages": [{"role":"user","content":"Hello"}]}'
llamactl logs gateway -f                   # watch the router
llamactl stats --by model --since 30       # usage
llamactl down                              # stop gateway + loaded models

# Open-WebUI: add an OpenAI connection with base URL http://<host>:8080/v1 and the
# gateway API key; set ENABLE_FORWARD_USER_INFO_HEADERS=true for per-user stats.

# Serve on the LAN:
llamactl config gateway.host=lan --new-api-key   # save bind + key (key shown once)
llamactl down && llamactl up                      # rebind requires restart

# Agent stack:
llamactl stack --model qwen3-8b --intent agent --decision clef --yes
llamactl stack --save coding && llamactl stack --use coding
llamactl stack --off

# Engines:
llamactl engines --json
llamactl engines enable ollama          # probe a running Ollama daemon too
llamactl load ollama/llama3.2           # attached-store models load by served name
llamactl serve qwen3-8b --engine ik_llamacpp   # local GGUF via another engine
llamactl engines install ik_llamacpp --from-source -y
```

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `unknown/ambiguous model 'X'` (exit 2) | The file is not in `model_dirs` (default `~/models`) or the substring matches several models. Check `llamactl ls`; fix dirs in Settings/`config.json`; use the full alias or file stem. |
| `llama-server not found in <bin_dir>` | Point `bin_dir` at the build's bin folder (`config.json` or Settings) or install one: `llamactl engines install llamacpp`. |
| Gateway won't start | `llamactl logs gateway` — the router exits at once when it rejects `gateway.ini` (e.g. an `extra_args` flag the build doesn't know) or when the port is taken. Fix the preset or `gateway.port`. A bind change needs `down` + `up`; `--lan`/`--host` against a running gateway fails the same way. |
| Model loads but requests fail | `llamactl ps` shows state/`failed` + exit code; check `llamactl logs gateway`. `unsupported` verdict means the build lacks the architecture — `llamactl update` may fix it (learned failures are rechecked). |
| `cannot tune …` / "tuning requires explicit positive ctx_size and parallel" | Give `--set ctx_size=N --set parallel=N`. Tuning is llama.cpp-family only; it also refuses on tensor overrides with placement enabled and on `extra_args` restating typed settings — move them into fields. The free-memory preflight is skippable with `--force`. |
| `engines install` exits 1 non-interactively | Pass `-y`; off a TTY, package deps need passwordless sudo or manual `apt-get`. |
| Engine switch refused in TUI | `unload all models before switching engines` — unload gateway models and stop standalone/attached sessions first. |
| Requests not in `stats` | `gateway.metrics=false`, the endpoint matches `gateway.metrics_exclude` (default excludes `health`), or the request hit a standalone server (not proxied/recorded). The file is `requests.jsonl`. |
| 401 from the gateway | An API key is set: send `Authorization: Bearer KEY`. `llamactl config --new-api-key` makes a new one. |
| LAN clients can't connect | `gateway.host` is `127.0.0.1` by default. Use `llamactl config gateway.host=lan`, then `down`+`up`. Under WSL2 NAT nothing external reaches the port — use mirrored networking or `netsh portproxy`. llamactl never touches the host firewall. |
| Download or load fails with "unsupported architecture" / "unknown model architecture" (e.g. `inkling-loop`) | The installed llama.cpp predates that architecture. Check with the agent's architecture check or `llamactl ls`; install a newer build (`llamactl engines install llamacpp`, or `llamactl update` for a source build) and rescan. If no release supports it yet, wait for the upstream issue/PR; another engine may serve it. Or press `Ctrl+A` and let llamactl-agent diagnose it. |
| llamactl-agent says it is off / cannot reach the model | Set Settings > Agent > *Agent model* to a chat preset, load it in the gateway (`llamactl load NAME`), and start the gateway (`llamactl up`). |
| Stack preset serves "nothing" | While a stack is active the gateway only serves its members (`config.active_stack`); `llamactl stack --off` restores all presets. Non-router models are also hidden from `/v1/models` during a stack. |
