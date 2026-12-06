# llamactl v2: goal-first serving

Status: approved direction (2026-11-09), implementation in phases (section 11).
Progress is tracked in [TODO.md](TODO.md). The previous design is archived at
[archive/SPEC-v1.md](archive/SPEC-v1.md).

Target: Python >= 3.11, Textual >= 8.2, Linux first (macOS best effort). No new runtime
dependencies (`textual`, `httpx` only). Verified against llama.cpp `0.5.0-dev` commit `5fc4f3c`.

## 1. Vision

v1 is a flag editor with a recommender attached: you pick a model, look at ~30 settings, and
launch one server per model on its own port.

v2 turns that around. You say **what you want the model for**; llamactl works out the settings
for **this machine**, proves them by **measuring**, and serves everything behind **one stable
endpoint** that other frontends and agent harnesses connect to.

```
  what you have            what you want          what llamactl does
  -------------            -------------          ------------------
  hardware (any backend)   intent: chat / agent   plan  -> estimate settings, explain why
  GGUF models              / context / speed      tune  -> launch, measure VRAM + tok/s, keep the best
                           / api / embed          serve -> one gateway endpoint, models load on demand
```

Decisions taken with the owner:

| Topic | Decision |
|---|---|
| Tuning | Instant estimate, plus an on-demand measured tune that also calibrates later estimates |
| Serving | One gateway endpoint (llama-server router mode) first; standalone per-model servers stay available |
| Profiles | Intent presets; a model can hold several; any preset can still be hand-edited |
| Hardware | Backend-agnostic detection through llama.cpp's own `--list-devices` |
| Surfaces | TUI, headless CLI, and a local browser management view (section 27) over the same core |
| Onboarding | Guided first run |
| Chat | **Removed.** llamactl is a server-only tool. No chat screen, no `llama-cli` mode |
| Engines (2026-11-16) | llama.cpp stays the planned engine; other homelab engines, images and audio join behind the same gateway (section 22) |
| Credentials (2026-11-16) | llamactl may store API keys for other engines (owner-only file) |
| Model hub (2026-11-16) | llamactl lists every model on the machine, whatever engine or store holds it |
| Engine installs (2026-11-16) | llamactl installs, updates, pins and removes engines in its own data directory: prebuilt release assets by default, source builds for the llama.cpp family on request, a venv per Python engine (22.12). Models are not part of it |

Non-goals: model chat UI, a hard-coded "best models" list, remote/multi-host management,
vendor install scripts, `sudo` or system package managers, downloading models for non-GGUF
engines, and engines that only pay off on data-centre hardware.

## 2. Architecture

The core is plain Python with no Textual imports. The TUI and the CLI are thin layers over it.

```
llamactl/
  hardware.py     Device/Host detection (replaces hostinfo.py)
  gguf.py         GGUF header reader (kept; gains pooling/embedding detection)
  schema.py       Settings registry (kept; server-only, new flags)
  config.py       Config v3: presets per model, gateway settings, migration from v2
  command.py      argv builder + preset-INI key/value builder from the same registry
  intents.py      Intent definitions
  planner.py      Budget model + plan(intent, model, host) (replaces recommend.py)
  calibration.py  Measured results store + estimate correction factors
  tuner.py        Measured search over candidate plans
  gateway.py      Router-mode process, gateway.ini generation, router API client
  metrics.py      Request usage records: caller identity, token sniffing, JSONL store
  sessions.py     Standalone and attached servers (kept, slimmed)
  library.py      Model discovery + name resolution shared by TUI and CLI
  cli.py          argparse entry point; no args -> TUI
  app.py, views/, screens/, widgets/   TUI
```

Removed: `hostinfo.py`, `recommend.py`, `screens/chat.py`, the `cli` launch mode.

Rules: nothing slower than ~50 ms on the UI thread; every subprocess and HTTP call is injectable
so tests never start llama.cpp; code and tests never touch `~/.config/llamactl` or `~/llama.cpp`
(tests redirect all paths through the `isolated` fixture).

## 3. Hardware (`hardware.py`)

```python
@dataclass(frozen=True)
class Device:
    id: str          # "CUDA0", "Vulkan1", "Metal" ... as printed by llama.cpp
    backend: str     # id with trailing digits stripped, lower-cased: "cuda", "vulkan", "metal"
    name: str
    total: int       # bytes
    free: int        # bytes

@dataclass
class Host:
    gpus: list[Device]; ram_total: int; ram_free: int
    cpu_name: str; cpu_threads: int; cpu_cores: int
    unified: bool    # GPU memory is system RAM (Apple Silicon / integrated)
    # vram_total, vram_free, summary() as in v1
```

- `list_devices(bin_dir) -> list[Device]` runs `llama-server --list-devices` and parses lines of the
  form `  CUDA0: NVIDIA GeForce RTX 4060 Ti (16379 MiB, 15223 MiB free)`. This is the source of
  truth for what llama.cpp can actually offload to, whatever the vendor.
- Fallback when the binary is missing or prints no devices: `nvidia-smi` as in v1; otherwise no GPU.
- `detect(bin_dir, runner=subprocess.run) -> Host`. The device list (ids, names, totals) is cached
  per process; free memory is refreshed by `refresh(host)`: `nvidia-smi` when every device is CUDA
  (cheap), otherwise `--list-devices` again, no more than once every 15 s.
- Linux and Android read RAM and CPU data from `/proc`. Android can fall back to libc page
  counts for RAM and the Android SoC property for the CPU name. macOS uses `sysctl` and
  `vm_stat`. Metal and Android Vulkan/OpenCL devices share the system RAM pool.
- On Android, the default llama.cpp folder comes from `llama-server` on `PATH` when available.
  An explicitly configured folder takes precedence.
- Report device-list failures separately from an empty successful list. Keep full Hexagon
  IDs, including virtual session suffixes, and report allowed Android CPUs and performance
  tier when visible.
- Android mobile planning requires explicit opt-in through `android.optimize` or TUI Settings.
  Enable 4K defaults for new chat and speed presets, a smaller default microbatch, and
  independent decode and batch thread trials within process affinity. With opt-in, count
  matching Vulkan and OpenCL aliases once when choosing a device, and check live shared RAM
  with headroom during planning and admission. Existing presets and gateway settings change
  only through their save workflows. A running gateway adopts the admission policy on its
  next start.
- More than one device: budgets are computed per device and `tensor_split` is planned in
  proportion to usable memory (section 5.3).

## 4. Settings, presets and config

### 4.1 Schema changes

`Setting.modes` and the `cli` mode are dropped; every setting is a server setting. New entries:

| key | flag | kind | default / unset | notes |
|---|---|---|---|---|
| fit | -fit | CHOICE on/off | "on" / "on" | let llama.cpp place layers for unset args |
| fit_target | -fitt | INT (MiB) | 0 / 0 | free memory margin per device for `--fit` |
| device | -dev | STR | "" / "" | comma-separated device ids; empty = all |
| cache_reuse | --cache-reuse | INT | 0 / 0 | KV shifting chunk size; agents benefit |
| sleep_idle | --sleep-idle-seconds | INT | 0 / 0 | unload after N idle seconds |
| embedding | --embedding | BOOL | False | embeddings-only server |
| pooling | --pooling | CHOICE | "" / "" | none, mean, cls, last, rank |
| threads_batch | -tb | INT | 0 / 0 | prompt/batch threads |

Each setting also gains `preset_key: str` (the flag without leading dashes) and
`router_owned: bool` (host, port, api_key, alias: omitted from gateway presets because the router
overrides them).

### 4.2 Presets

```python
@dataclass
class Preset:
    intent: str                 # an intent key, or "custom"
    profile: Profile            # concrete settings
    source: str                 # "estimated" | "tuned" | "edited"
    measured: Measurement | None  # see section 6
```

### 4.3 Config v3 (`config.json`)

```json
{
  "version": 3,
  "bin_dir": "...", "model_dirs": ["..."],
  "headroom_pct": 10, "gauge_interval": 3.0,
  "default_profile": { },
  "default_intent": "chat",
  "models": {
    "/abs/model.gguf": {
      "alias": "qwen3-8b",
      "active": "agent",
      "presets": { "agent": { "intent": "agent", "profile": { }, "source": "tuned", "measured": { } } }
    }
  },
  "gateway": { "host": "127.0.0.1", "port": 8080, "api_key": "", "models_max": 1,
               "sleep_idle": 600, "autostart": false, "metrics": true,
               "metrics_users": true, "metrics_exclude": "health" },
  "onboarded": true,
  "guide": { "model": "" }
}
```

- Migration: a v2 `profiles[path]` becomes `models[path].presets["custom"]` with
  `source: "edited"` and `active: "custom"`. The v2 file is copied to `config.v2.bak.json` once
  before the first v3 save. Unknown keys are ignored, as in v1.
- `default_profile` remains the base every plan starts from (sampling and server fields are
  never changed by the planner).
- Aliases are derived from the file stem (lower-case, quant suffix kept), unique across models,
  and editable.
- `seen.json` is retired; "new" means the model has no presets.

### 4.4 State directory

Every state file (`config.json`, `gateway.ini`, `gateway.json`, `sessions.json`, `gguf_cache.json`,
`tuning.json`, `requests.jsonl`, `hf_token`, `logs/`) lives in one directory, resolved once by
`config.state_dir()` when the package is imported: `$LLAMACTL_HOME` if set, else
`$XDG_CONFIG_HOME/llamactl` if set, else `~/.config/llamactl`. Empty variables count as unset.
Each module derives its path constants from `config.CONFIG_DIR`; the tests redirect those
constants in the `isolated` fixture, and `tests/conftest.py` additionally points
`LLAMACTL_HOME` at a temp dir for the whole session before anything is imported, so a test that
forgets `isolated` still cannot reach the real directory.

## 5. Intents and the planner

> **Models with unfused attention scores (Inkling 2).** Their CUDA compute buffer is not flat: it
> is about `8.5 B x n_head x ubatch x context` (measured: 1632 MiB at `-ub 128 -c 65536`, 3365 MiB
> at `-ub 512 -c 32768`). `ModelInfo.scores_per_head` marks them; `planner.scores_ubatch` picks the
> largest power-of-two `ubatch_size` (32..512) that keeps the buffer near 2 GiB, the budget adds
> the term, and the planner and tuner always own `ubatch_size` for these models (a value left in a preset by an earlier tune is replaced). The Optimal walkthrough also estimates the read time of a 20k-token prompt and the generation speed at that depth (`optimal.prompt_seconds`; prompt speed depends on the microbatch, not on generation speed), and warns above 60 s. Loop models
> (`*_loop`) also keep one KV per pass (`kv_passes`). On a 16 GB card this moved the usable context
> of inkling-2-mini IQ3_XXS from 65k (22 expert layers in RAM, 19 tok/s) to 131k fully on the GPU
> (42 tok/s); prompt processing is about 10-25% slower at the smaller microbatch.

> **Optimal settings (`optimal.py`, `screens/optimal.py`).** `recommend()` plans each context tier
> of an intent from the largest down with the normal planner and keeps the first whose speed reaches
> the floor (`SPEED_FLOOR` 11.5 generation tok/s). `speed_of()` returns a measured number when a
> tune of the same model used the same cache types, slots and placement, else scales the model's
> fastest all-GPU tune (or an assumed 300 GB/s) by `1 + 6 x cpu_fraction`, where `cpu_fraction`
> is the share of per-token weight traffic held in RAM. The modal pages through the steps and
> returns the changed fields to the preset editor.

### 5.1 Intents (`intents.py`)

An intent is declarative data, so adding one never touches the planner.

```python
@dataclass(frozen=True)
class Intent:
    key: str; label: str; description: str
    ctx_min: int; ctx_target: int; ctx_max: int   # ctx is per slot; 0 ctx_max = trained ctx
    slots: int
    kv_quant: str            # "never" | "if_needed" | "prefer"   (q8_0 K/V)
    spill: str               # "avoid" | "allow": may weights leave the GPU to reach ctx_target?
    extra: dict[str, Any]    # fixed settings, e.g. {"cache_reuse": 256}
    applies: Callable[[ModelInfo], bool]   # e.g. embed only for embedding models
```

| key | for | ctx per slot (min / target / max) | slots | KV q8 | spill | extra |
|---|---|---|---|---|---|---|
| chat | interactive chat frontends | 8k / 16k / 32k | 1 | if_needed | avoid | |
| agent | coding agents and tool harnesses | 32k / 64k / 128k | 1 | prefer | allow | cache_reuse 256 |
| context | largest usable window | 32k / trained / trained | 1 | prefer | allow | |
| speed | highest tokens per second | 4k / 8k / 16k | 1 | never | avoid | |
| api | several concurrent clients | 4k / 8k / 16k | 4 | if_needed | avoid | metrics on |
| embed | embedding models | trained | 4 | never | avoid | embedding on |

`embed` applies only when the GGUF declares a pooling type; the others apply only when it does
not. Total `-c` is `ctx_per_slot * slots` and `-np` is emitted explicitly.

### 5.2 Budget (`planner.py`)

`Budget`, `kv_per_token`, `estimate_budget` and `verdict` move here unchanged in meaning, with two
additions: the total is multiplied by the calibration factor for the backend (section 6.3,
1.0 when nothing has been measured), and on a `unified` host VRAM and RAM are one pool.

### 5.3 Planning

```python
@dataclass(frozen=True)
class Plan:
    intent: str
    profile: Profile
    reasons: dict[str, str]     # changed key -> one line with the numbers used
    budget: Budget
    verdict: str                # "GPU" | "GPU+CPU" | "CPU" | "NO"
    ctx_per_slot: int
    warnings: tuple[str, ...]   # e.g. "ctx below this intent's minimum"

def plan(intent: Intent, info: ModelInfo, host: Host, base: Profile,
         headroom_pct: float = 10, calibration: Calibration | None = None) -> Plan
def plan_all(info, host, base, ...) -> dict[str, Plan]   # every applicable intent
```

Algorithm (usable VRAM = total minus headroom, per device):

1. Fixed: `threads` = physical cores, `flash_attn` on with a GPU, `parallel` = slots, the
   intent's `extra`.
2. Whole model on GPU: choose the largest ctx tier between `ctx_min` and `ctx_target` that fits
   with f16 KV. If `kv_quant` is `prefer`, or `if_needed` and the target was not reached, retry
   with q8_0 K/V. On success: `gpu_layers = "all"`, `fit = "off"`, verdict `GPU`.
3. Target not reached and `spill == "allow"`: keep the highest tier that fits in VRAM + free RAM,
   leave `gpu_layers = "auto"`, set `fit = "on"` and `fit_target` = headroom in MiB, so llama.cpp
   places the layers. For MoE models set `n_cpu_moe` as in v1 instead. Verdict `GPU+CPU`.
4. Target not reached and `spill == "avoid"`: keep the largest tier that fits on GPU when it is
   at least `ctx_min`. When no GPU-only tier reaches `ctx_min` (including when the weights alone
   exceed usable VRAM), spill instead (the step 3 mechanism) but aim only for `ctx_min`, never
   `ctx_target`: verdict `GPU+CPU` with a warning that part of the model runs on the CPU to keep
   a usable context. If even spilling cannot reach `ctx_min` (no spare RAM, or unified memory),
   keep the largest GPU tier, or the largest tier spilling allows, and warn that it is below the
   minimum. A spill-"avoid" intent therefore never plans more than `ctx_min` by spilling, so more
   VRAM never gives a smaller context for the same intent and model.
5. No GPU: `gpu_layers = "0"`, ctx against free RAM, verdict `CPU`. Nothing fits: verdict `NO`
   with best-effort values.
6. Multi-GPU: `tensor_split` proportional to each device's usable memory.

llamactl owns the trade-offs that depend on intent (context, slots, KV precision); llama.cpp's
`--fit` owns exact layer placement when the model does not fit; the tuner checks both.

## 6. Measured tuning

### 6.1 Measurement

```python
@dataclass(frozen=True)          # llamactl/measure.py (no imports from config/calibration)
class Measurement:
    ok: bool; error: str             # "<kind>: detail (log: path)"; kinds: out of memory, timeout,
                                     # unknown argument, load failed, benchmark failed, cancelled
    load_s: float
    vram_used: int; ram_used: int    # bytes, delta against the pre-launch snapshot
    prompt_tps: float; gen_tps: float  # from the /completion `timings` object
    at: str                          # ISO timestamp
    build: str                       # llama-server --version string (e.g. "0.5.0-dev (build 1, commit 5fc4f3c)")
```

`vram_used` is the larger of the deltas after load and after the benchmark request.
`resource_failure` (out of memory or timeout) is the only kind the search answers by stepping down;
an unknown argument or architecture will not improve with a smaller context.

### 6.2 Tuner (`tuner.py`)

```python
class Runner(Protocol):                       # the only part that touches processes / HTTP
    def measure(self, model: Path, profile: Profile,
                cancel: Callable[[], bool] | None = None) -> Measurement: ...

def tune(intent, info, host, base, runner, *, headroom_pct=10, calibration=None, max_trials=6,
         progress: Callable[[TrialEvent], None] | None = None,
         cancel: Callable[[], bool] | None = None, goals=None, baseline=False,
         policy=None) -> TuneResult                 # always the goal search (section 14, 23)
def preflight(plan, host) -> str | None       # refusal text when free memory is clearly short
```

- `ServerRunner` launches `llama-server` on a free port bound to 127.0.0.1 (host, port and API key
  of the profile are overridden, idle sleep off), logs to a temp file in the log directory, waits
  for `/health` (timeout 60 s + 20 s per GB of model file, at most 30 min), snapshots device
  memory and RAM, posts a deterministic prompt of about `min(2048, ctx_per_slot / 2)` tokens
  (numbered paragraphs) to `/completion` (`n_predict` 128, `cache_prompt` false, seed 42,
  temperature 0), reads `timings`, then always stops the process group (SIGTERM, SIGKILL
  after 15 s) and waits for it to be gone. Embedding profiles post a fixed text to
  `/v1/embeddings` instead and report `usage.prompt_tokens` over wall time as `prompt_tps`.
  `preflight` refuses to start when free memory is below 90% of the plan's budget; offering to
  unload gateway models is the caller's job.
- `cancel` is checked before the launch, on every health poll and before the benchmark request;
  when it fires the server is stopped and the result is a failed `Measurement` whose error starts
  with `cancelled` (`Measurement.cancelled`). The search treats it as cancellation: it is neither a
  load failure to step down from nor a recorded trial (it is still reported to `progress`).
- The search is `tune_goals` (sections 14 and 23): context grows from the plan while every
  goal passes, a failure bounds it and the context is bisected, never below `ctx_min`. A trial
  only *fits* when it keeps `headroom` free after its measured `vram_used` (the Windows/WSL
  driver may fall back to system memory instead of failing, so "loaded" alone does not prove
  it fits). Memory failures walk the ladder at the same context first: more experts to RAM on
  a MoE model, next lower ctx tier, q8_0 KV if the intent allows, then llama.cpp placement
  (`gpu_layers` auto, `fit` on). Placement at each probed context is replanned and corrected
  with measured VRAM (dense all-GPU bytes, MoE expert splits).
- Speed variants of the winner run once the context search ends: its all-GPU form when
  llama.cpp split a model whose weights fit, `moe_fill` for an expert split, and one trial
  with `threads`/`threads_batch` = all logical cores for a `GPU+CPU` winner. An identical
  profile is never launched twice.
- The winner rule is `pick_winner` (section 23). Nothing passing: `ok` is false, the trials
  are still recorded.
- Saving is `actions.apply_tune`: the winner becomes the model's preset with
  `source: "tuned"` and its `Measurement`, and every trial goes to `tuning.json`.

### 6.3 Calibration (`calibration.py`)

`tuning.json` stores every trial (model path, mtime, intent, profile, estimated budget,
measurement, backend). `Trial.estimated_total` is `Budget.raw_total()` - the uncalibrated sum - so
the factor never compounds. `Calibration.factor(backend)` is the median of
`measured vram / estimated total` over successful all-GPU trials, clamped to 0.8..1.5. The
planner applies it, so estimates on this machine improve with every tune. `record`/`save` write
the file atomically (temp file, then replace); `trials_for(model, intent)` lists trials;
`is_stale(preset, model_path, build)` is true for a tuned preset whose model mtime (kept in the
trial that produced the measurement) or llama.cpp build (kept in the `Measurement`) changed; the
UI flags those "stale".

### 6.4 Tuning guide (`advisor.py`)

An optional LLM consulted once per tune, before the measured search starts. `guide.model`
names a gateway-served model (`alias` or `alias@preset`); set it with `llamactl config
guide.model=NAME` or the Settings view. When set, `llamactl tune` asks it for starting
settings unless `--no-guide` is passed (`--guide` errors when nothing is configured), and the
tune screen shows an **Ask tuning guide** button that opens a panel docked above the
setup view's buttons: a spinner and a phase line counting elapsed seconds while the call
is in flight (with a Stop button), what was sent (the full context), the live transcript
of replies and lookups, then the proposal with Apply/Discard. The guide is advisory only —
every accepted change lands in the draft the user reviews before any trial launches.
A finished tune's summary and tables, and the guide transcript, also open in `ReaderScreen`, a full-width modal with generous spacing (Read result / Read in full); inline panes stay small.

```python
def advise(messages, call, tools) -> GuideOutcome    # multi-round loop, injected callables
def validate(data, cfg, ...) -> GuideProposal         # schema/goals/cfgedit validation
def proposal_lines(proposal, base, goals) -> list[str]
```

- The prompt is deterministic context: model metadata (size, architecture, quant, expert
  counts), the hardware digest, the draft profile and goals, the past `tuning.json` trials for
  the model, and the schema fields the search may change.
- The model answers strict JSON: `{"action": "lookup", "tool": ..., "query": ...}` to consult
  a tool or `{"action": "recommend", "notes": ..., "profile": {...}, "goals": {...},
  "config": {...}}` to commit. Tools are `search_docs` (sections of this spec and llama.cpp
  flag notes ranked by query terms) and `llamacpp_help` (option blurbs from
  `llama-server --help`); tool results are fed back as user messages, capped at `MAX_ROUNDS`.
- `validate` filters every proposal through the same schema/goals/cfgedit validators the UIs
  use — unknown keys and out-of-range values are rejected individually and listed, so a bad
  suggestion can never reach `llama-server` or the config.
- The caller supplies `call` (`Gateway.chat` on the running gateway, so the guide model must
  already be served; a stopped gateway or missing model makes the step a note, not an error).
- `config` proposals (global llamactl settings) always need explicit approval; profile/goal
  changes pre-fill the review (`--yes` accepts them without prompting, like `--set`).

## 7. Serving

### 7.1 Gateway (`gateway.py`)

One `llama-server` in router mode is the default way to serve:

```
llama-server --models-preset ~/.config/llamactl/gateway.ini --models-max N \
             --host H --port P [--api-key K]
```

- Report router builds without subprocess support from the current launch's log.
  When this happens during a TUI model serve, offer to start the same preset as a
  standalone server after confirmation.
- `render_presets(cfg, models=None) -> str` builds the INI from the same registry as the argv
  builder (`command.preset_items`). Output starts with `version = 1`, then `[*]`, then models
  sorted by alias and presets by name, so it is stable and diffable. One section per preset: the
  model's active preset is `[alias]`; every other preset is `[alias@name]`, so a client asks for
  `qwen3-8b` or `qwen3-8b@agent`. The separator is `@`, not `:`: llama.cpp treats the text after
  the last `:` of a section name as a tag and rewrites it (`qwen3-8b:agent` is served as
  `qwen3-8b:AGENT`, `qwen3-8b:my-preset` as `qwen3-8b:PRESET`), which would break lookup by
  name. Each section carries `model = /abs/path` plus the preset's non-unset, non-router-owned
  settings; models whose file is gone are skipped. `[*]` carries `sleep-idle-seconds` from the
  gateway settings when above 0.
- INI details verified against llama.cpp (`common/preset.cpp`): keys are long flags without
  dashes; booleans are `true` / `false`, and llama.cpp maps `cont-batching = false` to
  `--no-cont-batching` itself (so llamactl never writes `no-` keys for registry settings); a
  value ends at the first `;` or `#` and cannot hold a line break, so a preset containing one is
  skipped with a `; skipped [...]` comment and reported; an option the running llama.cpp does
  not know (for instance a misspelt one in `extra_args`) makes the whole router refuse to
  start, which `start()` reports from the log. `extra_args` is parsed into `--flag value` /
  `--flag` pairs; a bare token cannot be expressed and is an error.
- `Gateway` class: `start()`, `stop()`, `status()`, `models()` (`GET /models`),
  `load(name)`, `unload(name)`, `reload()` (rewrite INI, `GET /models?reload=1`). State (pid, url,
  log) persists in `gateway.json` so the gateway outlives the TUI, like sessions do. Model
  states are `unloaded`, `loading`, `loaded`, `sleeping` and `failed` (the router reports a
  crashed model as `unloaded` with `failed` and an `exit_code`). The API key is sent as a
  Bearer header; `/health` needs none.
- Saving or tuning a preset regenerates the INI and reloads a running gateway.
- `models_max` defaults to 1 per GPU-sized model; the Home view explains what will be unloaded
  when a second model is requested.
- **Request metrics.** The supervisor writes one JSON line per forwarded request to
  `requests.jsonl` (owner-only, rotated to `requests.jsonl.1` past 8 MiB): caller identity
  (Open-WebUI's `X-OpenWebUI-User-*` headers, then generic proxy user headers, then the OpenAI
  `user` body field, then "local"/the peer address), endpoint family, resolved served name,
  status, time-to-first-byte, duration, and llama.cpp's `usage`/`timings` token counts and
  speeds, sniffed from the streamed response (SSE events and plain JSON; `timings` covers
  streams the client did not ask for usage on). Private `/__llamactl/` control calls are never
  recorded. `llamactl stats` aggregates the file by user, model, day or endpoint; the Home
  gateway card shows today's request and token counts. Standalone servers have no proxy and
  are not recorded. `gateway.metrics` turns recording off, `gateway.metrics_users` off
  keeps counts but drops user and peer identity, and `gateway.metrics_exclude` is a
  comma-separated list of endpoint names or `/path-prefixes` that are never recorded
  (default `health`, which covers llamactl's own probes); excluded requests still proxy
  normally and the switches apply live on the next admission, no restart needed.

### 7.2 Standalone and attached servers (`sessions.py`)

Kept for pinned servers on their own port (`serve --standalone`) and for attaching external
URLs. `launch_server(cfg, model, preset_name)` takes the preset explicitly.

### 7.3 Network access (`network.py`)

llamactl serves other frontends and harnesses, often on other machines, so binding to the
local network is a first-class path, not a hidden text field. Loopback stays the default.

- **Bind modes.** `gateway.host` keeps its meaning (any listen address). The UI and CLI talk in
  three modes: `local` (`127.0.0.1`), `lan` (`0.0.0.0`) and `custom` (any other address).
  `network.bind_mode(host) -> str` and `network.is_exposed(host) -> bool` (false only for
  loopback addresses and `localhost`) are pure.
- **Client URLs.** `network.lan_addresses() -> list[str]` lists this machine's non-loopback IPv4
  addresses, ignoring container bridges (`docker*`, `br-*`, `veth*`, `virbr*`, `cni*`, `flannel*`)
  and link-local `169.254/16`. It reads `ip -o -4 addr show` and falls back to the address of the
  default route, which it gets from a UDP socket `connect` that sends no packets. It is
  injectable and cached per process. `network.client_urls(host, port) -> list[str]` is the
  loopback URL plus one URL per LAN address for a wildcard bind, and the bind address itself
  otherwise. llamactl's own probes still connect over loopback (`Gateway.listen_url`).
  Everything that shows an endpoint to a person uses `client_urls`: Home, Serving, onboarding's
  finish pane, `up`, `serve`, `ps` (`urls` in `--json`) and the curl snippet, which uses the
  first LAN URL when the server is exposed. A standalone server bound to `0.0.0.0` is never
  shown as `http://0.0.0.0:port`.
- **API key.** When the bind is exposed and `api_key` is empty, starting the gateway or a
  standalone server warns (CLI on stderr, TUI as a notice) but does not refuse.
  `network.new_api_key()` returns `secrets.token_urlsafe(32)`.
- **WSL.** `network.wsl_mode() -> str | None` returns `None` off WSL (checked through
  `/proc/sys/kernel/osrelease`), else `mirrored` or `nat` (from `wslinfo --networking-mode`
  when present, else whether `eth0` has a `172.16/12` address), else `unknown`.
  `network.exposure_notes(host) -> list[str]` explains what an exposed bind needs on this
  machine: in NAT mode, that other machines cannot reach WSL without mirrored networking or a
  `netsh portproxy`; in mirrored mode, that the Hyper-V firewall may block inbound connections
  until a rule allows the port. Settings, `up` and `config` show these notes.
- **TUI.** Settings replaces the Host input with a "Listen on" select (This machine / Local
  network / Custom). The Custom address input is enabled only for Custom. Under the select a line
  shows the resulting client URLs, a warning when the bind is exposed without a key, and the WSL
  notes. The API key row gains a "Generate" button. Onboarding's finish step has a "Reachable
  from other machines" checkbox (off by default). When checked, it sets `lan` and generates a
  key if none is set. The PresetEditor's Host field for standalone servers gets the same three
  choices.
- **CLI.**
  - `up` and `serve` (gateway path) accept `--lan` or `--host ADDR` (mutually exclusive). They
    apply to that start only and are never saved. When the gateway is already running with a
    different bind, they fail with a hint to run `down` first.
  - `serve --standalone` accepts the same flags for that server.
  - New `llamactl config [KEY=VALUE ...] [--new-api-key] [--json]`. Without arguments it prints
    the gateway settings, `default_intent` and `headroom_pct`, with the API key masked. With
    `KEY=VALUE` pairs it validates and saves them. Keys: `gateway.host`, `gateway.port`,
    `gateway.api_key`, `gateway.models_max`, `gateway.sleep_idle`, `gateway.autostart`,
    `gateway.metrics`, `gateway.metrics_users`, `gateway.metrics_exclude`,
    `default_intent`, `headroom_pct`. `gateway.host` also accepts `local` and `lan`.
    `--new-api-key` generates, saves and prints a key once.
  - Changing a restart field while the gateway runs says that `down` and `up` apply it.

As built (Phase 9):

- `network.bind_mode` is `local` only for exactly `127.0.0.1`; `localhost`, `::1`, `::` and any
  interface address are `custom` (`is_exposed` still tells them apart). Wildcards are `0.0.0.0`,
  `::`, `[::]` and the empty string.
- The three machine lookups are module functions (`read_ip_output`, `route_address`,
  `read_osrelease`, `read_wslinfo`); `lan_addresses` and `wsl_mode` also take them as
  arguments, and only a call without arguments is cached (`reset_cache`). The test suite replaces
  them for every test. In `wsl_mode`, a `wslinfo` answer other than `mirrored` or `nat` is
  `unknown`, and without `wslinfo` the mode is `nat` only for a `172.16/12` address on `eth0`.
- A wildcard bind is still probed over loopback, so `GatewayState.url`, `GatewayStatus.url` and
  `Session.url` stay loopback URLs. The listen address is stored next to them
  (`GatewayState.host`, `GatewayStatus.host`, `Session.host`; old files without it mean the
  configured host) and `network.client_urls_for(url, host)` makes the client URLs.
- `--lan` / `--host` set `Gateway.host_override` (`actions.ensure_gateway(host=)`) or pass
  `host=` to `SessionStore.launch_server`; nothing is written to the config. The bind-conflict
  check compares the address stored in `gateway.json` with the one asked for.
- `config` keys are parsed and validated in `cfgedit.py` (pure); `config` without arguments is a
  read-only command. JSON output has `gateway`, `default_intent`, `headroom_pct`, `urls`,
  `exposed`, `warnings`, `notes`, and `new_api_key` after `--new-api-key`. The key is masked as
  `********` everywhere else. `gateway.api_key=` (empty) clears the key; giving it together with
  `--new-api-key` is a usage error.
- The warning and the WSL notes go to stderr in the CLI (`warning:` / `note:`) and to a warning
  notification in the TUI (when a start created the server), plus a permanent line in the Home
  card and the Settings URL line.
- Settings keeps the old Host input as the "Custom address" input beside the "Listen on" select;
  the Generate button shows the key (it un-hides the field) and copies it. The PresetEditor's
  Host field gets the same select above its input.
- Onboarding's checkbox starts checked when the gateway is already `0.0.0.0` (re-running setup);
  unchecking it then goes back to `127.0.0.1`, while a custom address is left alone. Finishing
  with it checked shows the generated key once in the result pane.

## 8. CLI (`cli.py`)

`llamactl` with no arguments opens the TUI. Subcommands (all accept `--json` where they print
data; models are named by alias, file stem or unique substring):

| Command | Does |
|---|---|
| `llamactl --termux` | open the TUI with Android hardware handling for the current launch |
| `llamactl hw` | devices, RAM, CPU, calibration factor |
| `llamactl ls` | models with size, quant, verdict per intent, presets |
| `llamactl plan MODEL [--for INTENT]` | print the plan, reasons and exact command; changes nothing |
| `llamactl tune MODEL [--for INTENT] [--trials N] [--guide\|--no-guide]` | measured tune, saves the preset; `--guide` asks `guide.model` for starting settings first (6.4) |
| `llamactl serve MODEL [--for INTENT] [--standalone] [--port P]` | ensure a preset exists (plan if not), then load it in the gateway (starting it if needed) or start a standalone server |
| `llamactl up [--lan\|--host ADDR]` / `llamactl down` | start / stop the gateway |
| `llamactl config [KEY=VALUE ...] [--new-api-key]` | show or change gateway and planning settings (section 7.3) |
| `llamactl ps` | gateway models and standalone sessions with state |
| `llamactl stats [--since DAYS] [--by user\|model\|day\|endpoint]` | request usage recorded by the gateway |
| `llamactl stack [--model M] [--decision M] [--intent I] [--run\|--yes]` | pick an LLM + System One pair kept loaded together; tune both (section 21) |
| `llamactl load NAME` / `unload NAME` | gateway model control |
| `llamactl stop NAME\|--all` | stop standalone servers |
| `llamactl logs NAME [-f]` | print or follow a log |
| `llamactl update [--check] [--yes] [--only PART]` | report, then pull and rebuild llamactl and llama.cpp |

`llamactl update` handles two parts. llamactl itself: the local clone it was installed
from (a `uv tool` `directory` install, or the package living in a checkout); other install
kinds get a printed instruction. llama.cpp: the source tree named by the `CMakeCache.txt`
in `bin_dir`'s parent. Each part reports its git state (new commits / up to date / dirty /
diverged / no upstream) plus "pulled but not rebuilt" when the built binary's commit does
not match HEAD, lists its steps (`git pull --ff-only`, `uv tool install --reinstall`,
`cmake --build` in the existing build dir so configured flags are kept), asks `[y/N]`
unless `--yes` or a non-TTY stdin (which reports only), refuses llama.cpp while the gateway
or a standalone session runs, and stops a part at the first failed step.

Exit codes: 0 ok, 1 runtime failure, 2 usage / unknown or ambiguous model.

As built:

- `cli.py` only parses arguments and runs commands. Each command is `cmd_x(args, services)`;
  `Services` holds the config, lazy host detection, model list, GGUF cache, calibration, `Gateway`,
  `SessionStore`, the tune `Runner` factory, clocks and the output streams, and tests replace it
  wholesale (`main(argv, services)`). `report.py` turns core objects into plain dicts (also what
  `--json` prints) and `render.py` turns those into aligned text; colour only on a TTY with
  `NO_COLOR` unset. Importing `cli` never imports Textual; no arguments launch the TUI.
- The multi-step logic the TUI needs too lives in `actions.py`: `choose_intent`, `plan_for`,
  `store_plan`, `pick_preset` (plan and store an `estimated` preset only when it is missing),
  `served_name` (`alias`, or `alias@preset` for a non-active preset), `ensure_gateway`,
  `serve_gateway`, `wait_loaded`, `wait_unloaded`, `wait_server_ready`, `run_tune` (preflight,
  search, save, reload the gateway; built from `search_tune`, `apply_tune` and `reload_after_tune`,
  and `save=False` runs only the search) and `curl_snippet`.
- `hw`, `ls`, `plan` (without `--save`), `ps` and `logs` never write the config or a state file
  (`Services(read_only=True)`: no GGUF cache writes, `sessions.json` and `gateway.json` untouched).
  Commands that save the config perform the v2 -> v3 migration and its backup.
- `plan --save` stores an `estimated` preset and refuses to replace a tuned or edited one without
  `--force`. `serve` uses an existing preset as is; `--for` makes the preset active (so it is served
  as plain `alias`) unless `--no-activate`, which serves `alias@intent`. `serve` waits for the model
  (progress dots on stderr, timeout as the tuner's health timeout, `--no-wait` to skip) and prints
  the base URL, the model name and a `curl` line. `tune` streams one line per trial to stderr;
  Ctrl-C stops the running trial's server and keeps the trials so far (exit 1).

## 9. TUI

Six views in a sidebar shell (shell, gauges and status bar carry over from v1):

1. **Home** - hardware card (devices with bars), gateway card (state, endpoint URL, `y` copies
   base URL, a ready-made `curl`/OpenAI snippet), what is loaded now, and "next step" prompts
   (no models, untuned presets, stale presets).
2. **Models** - table `Model | Size | Quant | Best for | Preset | Measured`. The detail pane
   shows one row per applicable intent with verdict, ctx and tok/s (estimated or measured).
   `Enter` serve (intent picker when several), `t` tune, `e` edit preset, `p` plan details,
   `Delete` remove preset.
3. **Serving** - gateway models (loaded / sleeping / unloaded / failed) and standalone or
   attached servers in one table; log tail; load, unload, stop, attach, copy URL.
4. **Usage** - request metrics recorded by the gateway: summary cards (requests, tokens,
   errors, users, avg gen t/s) for a period select (7/30/90 days, all), a per-day bar
   chart, and a breakdown table grouped by user, model, endpoint or day — the TUI
   counterpart of `llamactl stats`.
5. **Discover** - Hugging Face search and download (carried over). File lists mark the largest
   quant whose weights fully fit the GPU (weights only, KV unknown); after a download the intent
   picker opens; "What's new?" lists new repos that fit
   (section 25).
6. **Settings** - llama.cpp path, model dirs, gateway settings, headroom, HF token, default
   intent.

Screens: `IntentPicker` (cards with verdict/ctx/why per intent), `PlanScreen` (was
RecommendationScreen: verdict, budget, Setting/Base/Planned/Why table; save as preset, edit, tune, serve), `TuneScreen` (live trial table with
progress, cancel), `PresetEditor` (was ProfileEditor, unchanged mechanics), `Onboarding`.

As built (Phase 6; Phase 7 additions follow):

- **Services and threading.** `LlamaCtl` owns `cfg`, `host`, `models` + `infos` (GGUF headers),
  `calibration`, `gateway`, `store`, the llama-server `build` string and the last
  `ServingSnapshot`; every one is injectable (`LlamaCtl(cfg=, gateway=, store=, runner_factory=,
  build=, health=)`), which is how the tests run without llama.cpp. Views never poll: the host
  poll (`hardware.detect/refresh`), the model scan, and one serving poll (`serving.gather`:
  gateway status + models + session health, every 2 s, every 6 s while nothing runs) run in thread
  workers through `run_bg`, and the serving poll posts one `ServingChanged` message that Home and
  Serving both consume. Workers hand results back with `LlamaCtl.ui`, which never blocks and drops
  the call when the app is closing or the target widget is gone (a plain `call_from_thread`
  raised `NoMatches` into the worker during shutdown: the old intermittent `WorkerFailed`).
  Failures (`GatewayError`, `ActionError`, `LookupError`, `ValueError`, `OSError`, `GGUFError`)
  become a status-bar message plus a notification, never a traceback. `presets_changed()` is the
  one helper after any preset change: save the config, rewrite and reload the gateway presets in
  a worker, refresh the rows.
- **Keys.** `1`-`5` switch views; `r` rescans models; `q` quits.
  Home: `u` start gateway, `d` stop (confirms), `y` copy base URL (`.../v1`), `c` copy curl, Enter
  on a next step. Models: Enter opens the guided workspace, `v` explicitly serves,
  `s` standalone, `t` tune, `p` plan, `e` edit preset, `a` set active, `Delete` remove preset,
  `D` default profile. Serving: `l` load, `x` unload, `s` stop standalone (confirms), `u`/`d`
  gateway up/down, `a` attach, `o` full log, `y` copy URL, `c` copy curl. Settings: `Ctrl+S`.
  Inside editors the F-key / ctrl convention applies (`Ctrl+S`, `F1`, `F2`, `Ctrl+R`).
- **Serve rules.** Model selection opens controls without serving. Explicit serving uses
  the selected/active preset. Picking an intent in the
  picker plans and stores an `estimated` preset when missing; it only becomes active when the
  model had none, so an existing model's pick is served as `alias@intent` and its active preset
  does not change (`a` changes it).
- **Next steps** are `suggest.next_steps` (pure): llama-server missing, no models, models without
  presets, estimated active presets (tune), stale tuned presets (re-tune), gateway stopped while
  presets exist (start). At most three per rule.
- **TuneScreen** runs `actions.run_tune(save=False)` (search only) in a worker that outlives the
  screen. Completed trials are recorded independently. The UI compares the saved preset
  with the candidate and calls `actions.apply_tune` only on explicit acceptance.
  Accepted settings are saved for the next load; running definitions are preserved.
  When the app is quitting only trial history is saved. Cancel and closing
  set the cancel flag, which the tuner polls between trials and `ServerRunner.measure` polls
  while it waits for `/health` and before the benchmark: the trial in flight is stopped (its
  server too), later ones do not start, and the trials that finished are recorded.
- **Settings** saves in place into `cfg.gateway`, rewrites the presets and reloads a running
  gateway; host, port, API key and models-max are command line options of the router, so
  changing them tells the user to restart it. The model-folder editor is the shared `FolderList` widget; "Run setup again"
  opens the Onboarding screen.

**Discover** (Phase 7; `discover.py` is the pure part). The repo list sits above the file list so
the file table has the full width. Each file is judged by its size alone, weights only
(`planner.placeholder_info`: no KV cache is known before the download), so the label says so:
`GPU (weights only)`, `GPU+CPU (weights only)`, `CPU (weights only)` or `NO`. Files are sorted
largest first and the largest one whose verdict is `GPU` is marked `★ best fit` (bold name, the
cursor starts on it); with no GPU, or before the host is known, nothing is marked. A one-line legend
under the table explains the marker and names the default intent (the verdict itself does not
depend on the intent, since the context cache is not counted). Sharded models are one row: the first
shard's path, the summed size and the part count (`hf.list_gguf` groups them already, and the
download fetches every shard). After a download the library is rescanned, the header is read and
`LlamaCtl.offer_new_model` opens the `IntentPicker`; picking stores the `estimated` preset (active
only when the model had none) and the `AfterDownload` modal offers Serve / Tune / Done; cancelling the
picker leaves the model as `New`. Search results are unchanged and cost no extra requests.

**Onboarding** (Phase 7; `onboarding.py` is the pure step logic, `screens/onboarding.py` the shell).
It opens over the shell when `onboarded` is false and again from Settings ("Run setup again", where
Skip reads "Cancel" and saves nothing). A v2 config that has model presets, or a `bin_dir` /
`model_dirs` other than the defaults, counts as onboarded (set in memory when it is loaded; nothing
is saved). Five steps with Back / Next / Skip setup (also `ctrl+b`, `ctrl+n`, Esc) and a
"Step n of 5: Title" line; every step can be passed over with Next. The flow edits a `Draft`; the
config is only touched by `onboarding.finish` (on the UI thread) or `skip`. Detection, scanning and
planning run in workers through `run_bg`.

1. **llama.cpp**: looks in `cfg.bin_dir`, then `llama-server` on `PATH` (`shutil.which`, injectable);
   shows the path and the build string (`LlamaCtl.build_for`, which reuses `ServerRunner.build`) and
   an input to set another folder, validated live (folder exists and holds `llama-server`), with a
   one-line hint on how to get llama.cpp. Nothing is downloaded or built.
2. **Hardware**: devices, RAM, CPU and one sentence from the pure `hardware_sentence`: the largest
   model file that runs fully on the GPU at the default intent's context (a typical 8B model's f16
   KV cache is assumed, so it is a guide; "trained" contexts count as 32k), or the RAM equivalent
   without a GPU. On Android the step names the platform and offers an explicit optimization
   checkbox. The draft choice applies to the model preview and is saved when setup is applied.
3. **Models**: the Settings `FolderList` editor, a scan in a worker, then "N models, X GB in total".
   With none, "Find a model" applies the draft, finishes and lands on Discover.
4. **Purpose**: intent cards without per-model numbers (the highlighted one becomes the default
   intent) and an optional first model, each listed with its verdict for that intent.
5. **Finish**: summary, "Tune now" (opens the TuneScreen after closing; default off) and "Start the
   gateway" (default on; nothing permanent, `autostart` is untouched); both need a chosen model and a
   working llama.cpp folder. Finishing sets the folder, model folders and default intent, creates the
   `estimated` preset of the default intent for the chosen model (`actions.pick_preset`; an existing
   preset is never replaced and an existing active preset stays active), sets `onboarded` and saves.
   The pane then shows the endpoint URL, the served name, the `curl` snippet and how the gateway
   start went. "Skip setup" marks the config onboarded and applies nothing.

## 10. Testing

- Pure core (`hardware` parsing, `planner`, `intents`, `calibration`, `tuner` with a fake
  `Runner`, `gateway.render_presets`, `command`, config migration, `cli` with injected services)
  is covered by pytest without starting llama.cpp.
- Textual `Pilot` smoke tests for each view and screen.
- `pytest -q` is green at every commit.
- Manual check per serving phase on the reference machine (RTX 4060 Ti 16 GB): generated
  `gateway.ini` is accepted by the real router, and a tune of a local model completes.

## 11. Phases

Each phase lands as Conventional Commits on the `redesign-v2` branch. No pushing.

1. **Foundations** - remove chat and the cli mode; `hardware.py`; schema additions; config v3
   with presets and migration; `library.py`.
2. **Planner** - `intents.py`, `planner.py` (replacing `recommend.py`), calibration read path.
3. **Gateway** - preset INI rendering, router process and API client, sessions take presets.
4. **Tuner** - `Measurement`, `ServerRunner`, search, calibration store.
5. **CLI** - all subcommands over the core.
6. **TUI** - Home, Models, Serving, IntentPicker, PlanScreen, TuneScreen, PresetEditor.
7. **Onboarding and Discover** - first-run flow, fit-aware file lists.
8. **Release prep** - README, CHANGELOG, AGENTS.md, version 0.2.0 (no tag, no publish).
9. **Network access** - LAN bind modes, client URLs, API key prompts, WSL notes, `config`
   command (section 7.3); part of 0.2.0.
10. **Resource usage** - per-model CPU/RAM/VRAM in `ps` and the Serving view.
11. **Tuner: largest full-GPU context** - all-GPU trial, headroom guard, context fill.
12. **MoE safety** - section 12.2.
13. **MoE placement in the planner** - section 12.3.
14. **MoE search in the tuner** - section 12.4.
15. **Manual placement and host hints** - section 12.5, including the WSL RAM question.
16. **Architecture support** - section 13.2.
17. **Memory by architecture family** - section 13.3.

Every phase from 12 on ships the UI that explains its result (section 12.1): a core change
without its guidance is not done.

Later phases are defined in the sections that introduce them; engines, the model hub, images
and audio are phases 32-47 (section 22.11); the tuning search review is phase 50 (section 23).

## 12. MoE models on limited hardware

Mixture-of-experts models read only a few experts per token, so their expert weights can live
in RAM while everything else stays on the GPU. llama.cpp places whole layers' experts
(`--n-cpu-moe N` = the first N layers, implemented as tensor buffer overrides) or any tensor by
regex (`-ot`); a GGUF stores all experts of a layer in one tensor per projection, so a single
expert cannot be placed. This section makes llamactl plan, tune and explain that split
accurately. Verified against llama.cpp `common/common.h` (n-cpu-moe patterns),
`src/llama-model-loader.cpp` (first matching override wins) and `common/fit.cpp` (fit aborts
when layers or overrides are set by the user).

### 12.1 Guidance principle

The user should never need to know llama.cpp flags to get a good MoE setup. Every number
llamactl chose is shown with why, in the place the user looks at it:

- where the memory goes (GPU part vs experts in RAM), in Models and PlanScreen;
- what one more or one fewer expert layer on the GPU costs, in PlanScreen;
- why a tune picked its winner and which trials were rejected, in TuneScreen;
- what to do next, as Home next steps;
- limits of the host itself (WSL caps), on Home and in onboarding.

### 12.2 Safety (phase 12)

- `command.py`: argv and preset INI always carry `-fit off` when `n_cpu_moe > 0` or
  `override_tensor` is set, whatever the profile's `fit` says. llama.cpp's fit cannot adjust
  around user overrides; it logs a warning and loads unfitted.
- `tuner.SearchSpace.fits`: the headroom guard applies to every trial with `gpu_layers == "all"`
  on a non-unified GPU host, not only verdict `GPU`, so MoE trials are guarded against the
  Windows/WSL driver's sysmem fallback.
- Spill check: a loaded trial whose `gen_tps` is below a third of the best loaded trial of the
  same profile family (context aside) with at least as many expert layers in RAM
  (`n_cpu_moe` >= its own) fails `fits` with the outcome `spilled to system RAM?`. Fewer
  experts on the GPU is legitimately slower, so only the reverse counts as a spill.
- UI:
  - PresetEditor shows a warning under Auto-fit when it is on while CPU MoE layers or tensor
    overrides are set: "Auto-fit is ignored while experts are placed by hand; llamactl turns it
    off." The command preview shows the forced `-fit off`.
  - TuneScreen's outcome column shows `spilled to system RAM?` or `left less than the headroom
    free` instead of `ok` for guarded trials, with the numbers in the row's detail.
- Test: a MoE profile with `fit` on renders `-fit off` in argv and INI.

### 12.3 Placement in the planner (phase 13)

- `gguf.py` reads the tensor info table (name, dims, type, offset; never data) of every shard
  of a MoE model and merges by the `blk.N.` index in the name. Byte sizes come from the
  offsets: tensors are laid out back to back in the data section (which starts at the end of
  the tensor table rounded up to `general.alignment`, default 32), so a tensor's size is the
  next offset minus its own, and the last one runs to the end of the file. This needs no ggml
  type table and works for any quantisation. `ModelInfo` gains:
  - `expert_bytes: tuple[int, ...]` - per layer, the tensors `--n-cpu-moe` matches
    (`ffn_(up|down|gate|gate_up)_(ch|)exps`); 0 for dense layers. Shared experts (`_shexp`) are
    not included: they stay on the GPU.
  - `dense_bytes: int` - every other tensor.
  - `expert_used: int` - `<arch>.expert_used_count`.
  A tensor table that cannot be read leaves `expert_bytes` empty (also for dense models) and
  the planner falls back to today's average-per-layer estimate. `ModelInfoCache.get` treats
  entries without `expert_bytes` as stale and re-reads them.
- `planner`:
  - MoE GPU part = `dense_bytes` + KV + compute + overhead (scaled by the calibration factor);
    it must fit usable VRAM.
  - `_moe_layers` sums `expert_bytes` from layer 0 until the overflow is covered (matching
    `--n-cpu-moe` order; dense leading layers count but move nothing).
  - Experts in RAM are checked against `ram_free` minus 10% of `ram_total`; above 60% of
    `ram_total` the plan warns that the system may start swapping (CPU expert tensors can be
    repacked into anonymous memory, so mmap does not make them free).
  - Reasons quote real numbers: "experts of 14/40 layers (9.8 GB) stay in RAM".
  - `Plan` gains `expert_ram: int` (bytes of experts in RAM) and `layer_gain: int` (VRAM one
    more expert layer on the GPU would need).
- Why explicit `n_cpu_moe` with `fit off` rather than llama.cpp's own MoE fitting: placement is
  deterministic, explainable in reasons, and repeatable by the tuner.
- UI:
  - BudgetPanel, MoE plans: the VRAM bar shows only the GPU part, the RAM bar shows the experts
    in RAM, and the stacked bar gets an "experts (RAM)" segment. A valid MoE plan is never red.
  - Models detail meta line: "MoE: 128 experts, 8 per token; experts 18.4 GB of 21.0 GB can
    live in RAM".
  - Models verdict cell: `GPU+experts` for a MoE plan instead of `GPU+CPU`, so a cheap split
    reads differently from a slow dense spill.
  - PlanScreen "Expert placement" block: experts of N/L layers in RAM (size), what one more
    layer on the GPU costs, and that fewer layers in RAM is faster.
  - CLI: `plan` text shows the same block; `plan --json` adds `expert_ram` and `layer_gain`.
- Tests: the tensor table parser on a tiny generated GGUF (two layers, one expert tensor); the
  planner's `n_cpu_moe` covers the overflow from `expert_bytes`.

### 12.4 Search in the tuner (phase 14)

- `down` on a MoE memory failure: raise `n_cpu_moe` by enough layers to cover the measured or
  estimated overflow from `expert_bytes`, before lowering context. After an out-of-memory
  failure the estimate usually still claims the trial fits (that is why it was tried), so the
  step is then at least `max(1, n_layer // 8)` layers; `moe_fill` bisects back down between
  the failure and the first fit. At `n_cpu_moe == n_layer` it falls through to the existing
  ladder (context down, q8_0 KV).
- `moe_fill` (a speed variant of the winner, section 23): from the lowest fitting split at the
  winner's settings and context, predict the lowest `n_cpu_moe` whose added expert bytes fit
  the measured slack (free VRAM after load minus headroom), and try it; on a failure step back
  up halfway. Never tries a count already tried.
- At each new context the split is predicted from the largest fitting split measured at a
  smaller context plus the extra KV, and never at or below a count that failed there.
- Winner at equal context tier: effective TPS (it includes prompt processing) within
  `SPEED_TOLERANCE`, then higher speed.
- The GPU+CPU threads trial also sets `threads_batch` to all logical cores (prompt speed with
  experts on the CPU depends on it).
- Trial budget: `--trials` default 10 (section 23); MoE models get 3 more.
- UI:
  - TuneScreen gains a `CPU MoE` column; change labels read "more experts to RAM" and "experts
    back to GPU"; the summary names the winner and the reason ("n_cpu_moe 12: fastest that kept
    1.6 GB free; 10 left too little headroom; prompt 410 tok/s").
  - Home next step, above the generic tune rule: "<alias> is a MoE model with experts in RAM:
    tune it to find the fastest split" for estimated MoE presets with `n_cpu_moe > 0`.
  - Models intent table shows prompt and generation tok/s for MoE presets (`pp / tg`).
- Test: a fake runner where the plan runs out of memory, `down` raises `n_cpu_moe`, and
  `moe_fill` lands on the lowest count that fits.

### 12.5 Manual placement and host hints (phase 15)

- Schema `override_tensor`: flag `-ot`, preset key `override-tensor`, STR, MEMORY group,
  disabled for dense models. Emitted before `--n-cpu-moe` so its patterns win (first match
  wins). The planner never sets it; `tune` refuses a preset that has it ("remove the tensor
  overrides to tune; the search places experts itself").
- WSL RAM question. llamactl cannot see Windows' RAM from inside the WSL VM, so it asks once:
  - Config gains `wsl_windows_ram: int | None` (bytes). `None` = not asked yet, `0` = skipped.
  - When `network.wsl_mode()` is not None and the value is `None`, the app opens a modal on
    start (after onboarding when onboarding runs): "llamactl runs inside WSL, which can use
    25.2 GB of RAM and 12 threads. How much RAM does Windows have?" One GB input (Windows
    reports GiB, so 32 means 32 GiB), Save and Skip. Onboarding's Hardware step shows the same
    field when WSL is detected, so a new user is asked there and not again. Settings can change
    it.
  - Pure `hardware.wsl_advice(host, windows_ram) -> WslAdvice | None`: suggested
    `memory=` is Windows RAM minus max(4 GiB, 1/8 of it), rounded down to whole GiB; the gain is
    that minus what WSL sees now. Shown only when the gain is at least 2 GiB; otherwise the
    advice says WSL already has most of the RAM and more RAM is the next step. A 32 GiB machine
    gets `memory=28GB`.
- UI:
  - PresetEditor `-ot` field: example buttons ("experts of layers 20+ to CPU", "only
    down-projection experts to CPU"), live validation with Python `re` (marked as close to, not
    identical with, llama.cpp's C++ regex), and a match preview from the tensor table: "matches
    60 tensors, 6.2 GB moves to CPU; GPU part now 9.1 GB of 14.4 GB usable".
  - Home hardware card and onboarding Hardware step: the WSL advice with a Copy button for the
    `.wslconfig` snippet (`[wsl2]`, `memory=`, and `processors=` as a line to check) and the
    reminder to run `wsl --shutdown` after editing. `llamactl hw` prints the same.
  - Help screen page "Running MoE models on limited VRAM": experts in RAM, when to tune, when
    `-ot` helps, and WSL limits.
- Test: `wsl_advice` for 32 GiB Windows with 23.5 GiB visible suggests `memory=28GB`.

### 12.6 Later

Other llama.cpp builds (ik_llama.cpp, MoE hot-cache forks): capability detection from
`llama-server --help`, settings hidden when the build lacks the flag. Undecided; the gateway
runs one router binary, so builds cannot be mixed there.

## 13. Model architectures

A GGUF names its architecture in `general.architecture`. llama.cpp refuses a file whose
architecture its build does not know (`unknown model architecture: 'clef'`), and it sizes the
KV cache per architecture. Today llamactl plans such a file as if it would load, and its KV
estimate assumes every layer keeps a full cache, which is wrong for most recent architectures.
Verified against llama.cpp `src/llama-arch.cpp` (`LLM_ARCH_NAMES`), `src/llama-hparams.cpp`
and `src/llama-model.cpp`, and against the local models: `clef` and `ricursive` are on master
but not in build `5fc4f3c`; every `qwen35`/`qwen35moe` file has `full_attention_interval 4`.

### 13.1 Scope and limits

Support detection answers one question: can this llama.cpp build load this architecture? It
is not all-inclusive. A model can pass every check and still fail or misbehave, for example:

- models published for other runtimes only (vLLM, SGLang, TensorRT-LLM, MLX) whose GGUF
  conversions are unofficial or incomplete;
- a known architecture with tensors or hyperparameters the build does not handle yet (a new
  variant under an old name), which fails later in loading with a different error;
- chat templates or tool-call formats the build cannot parse;
- multimodal models whose mmproj file is missing or for another build;
- broken or truncated downloads, or quantisations the backend has no kernels for.

These surface as load errors. The tuner and serving already show llama.cpp's root-cause line;
the guidance text and the Help page say that `unsupported` is a known-bad answer, and that a
model without the mark is not guaranteed to work.

### 13.2 Architecture support (phase 16)

- New `support.py`, everything injectable (file reads, `--version`, HTTP):
  - Build check: the bytes of `libllama.so` in `bin_dir` (or `llama-server` when there is no
    shared library) are searched for `name + b"\0"`. Architecture names are string constants
    there; the compiler may store a name only as the tail of a longer one (`bert` exists only
    inside `modern-bert\0`), so the match is on the ending, not `\0name\0`. That can give a
    false "supported" for a name that is the tail of another, never a false "unsupported" for a
    name in the table. Cached by (path, size, mtime).
  - Learned failures: a load whose log has `unknown model architecture: '<x>'` records `<x>`
    as unsupported for the build (`llama-server --version`) in `arch_support.json` in the state
    directory. A different build clears the records. This is the final word over the build
    check.
  - Upstream: master's `src/llama-arch.cpp` from GitHub raw, parsed for the `LLM_ARCH_NAMES`
    strings, cached for 24 h; network failures leave it unknown and never block anything.
  - `Support` = `ok` / `update` (not in this build, in master) / `unsupported` (in neither) /
    `not_llm` (see below) / `unknown` (nothing could be checked; treated as ok).
- Not standalone text models (`not_llm`): a small table - `clip` (mmproj projectors),
  draft-only models (`eagle3`, `dflash`), audio and TTS decoders (`wavtokenizer-dec`,
  `qwen3tts`, `pockettts`). Library still skips files by the `mmproj` name; a projector
  without it in its name shows as `not a text model` instead of being planned.
- Planner: `VERDICT_UNSUPPORTED` with the reason; `plan_all` returns it for every intent.
- Serving: models whose support is `update`, `unsupported` or `not_llm` are left out of the
  router INI with a line in the gateway log; `serve`, `up`, `load` and `tune` refuse them with
  the reason (exit code for a refused request). `unknown` never blocks.
- Unsupported models are warned about in place, never hidden: a file the user downloaded must
  not seem to vanish.
- UI:
  - Models: the verdict cells read `update llama.cpp` or `unsupported` in red; the detail
    explains it ("Architecture 'clef' is not in your llama.cpp (0.5.0-dev, 5fc4f3c) but is in
    llama.cpp master: rebuild llama.cpp") with the rebuild commands and a Copy button. Tune
    and Serve are disabled with that reason. `unsupported` says llama.cpp does not run this
    architecture; it may be meant for another runtime such as vLLM.
  - Home next steps, ranked first: "2 models need a newer llama.cpp".
  - Discover: repos whose `gguf.architecture` is not `ok` are marked in the results; picking a
    file from one asks for confirmation before downloading.
  - CLI: `ls` shows the verdict; `plan` and `tune` print the reason.
  - Help page "When a model will not load": what the marks mean and the limits in 13.1.
- Tests: the build check on fake library bytes (including the tail match); parsing the
  unknown-architecture line from a load log; the planner verdict.

### 13.3 Memory by architecture family (phase 17)

`kv_per_token` becomes family-aware, using only header metadata. The family comes from the
metadata keys present, with a small per-architecture table where llama.cpp hardcodes a value:

- Hybrid recurrent (`qwen35`, `qwen35moe`, `qwen3next`, `mamba`, `mamba2`, `jamba`,
  `falcon-h1`, `granitehybrid`, `nemotron_h`, `lfm2`, ...): KV only on attention layers, taken
  from `attention.recurrent_layers`, else `full_attention_interval`, else the zeros of a
  per-layer `attention.head_count_kv`; plus a fixed recurrent state per slot from `ssm.*`
  (f32, independent of context).
- Sliding window (`gemma2/3/4`, `cohere2`, `gpt-oss`, `granite_swa`, ...): window layers from
  `attention.sliding_window_pattern` (array or period) or the table, costing at most
  window + ubatch tokens per slot unless `--swa-full`.
- Compressed cache (MLA: `deepseek2`, `kimi-*`, `hy_v4`, ...): K-only cache of
  the stored `attention.key_length` times `attention.head_count_kv`, enabled only when
  explicit `attention.key_length_mla` and `attention.value_length_mla` metadata identify MLA.
  The latter dimensions describe expanded attention heads, not the stored latent row.
  This corrects the original hypothesis after checking upstream `llama-kv-cache.cpp` and
  `llama-hparams.cpp`. Variants without explicit metadata keep the generic estimate;
  manual load-log comparison is still required.
- Shared KV (`gemma3n`, `attention.shared_kv_layers`): the last layers reuse earlier caches.
- Anything else: today's formula, labelled "generic estimate".
- Check against reality: tune reads the KV size llama.cpp logs at load and stores the
  estimated/measured ratio per architecture in the calibration store; PlanScreen warns when
  the estimate was more than 20% off.
- UI: PlanScreen and the Models detail say how the KV figure was worked out ("KV on 8 of 33
  layers (hybrid, 1 in 4 full attention) + 50 MB state"; "window layers capped at 1,024
  tokens").
- Tests: a hybrid case with Ornith's real numbers (33 layers, interval 4, 4 KV heads,
  256/256 dims) and one sliding-window case.

The implementation retains architecture-relative numeric metadata in `ModelInfo` and
invalidates older disk cache entries. Known default patterns are Qwen hybrids (interval 4),
Gemma 2/3/3n windows (periods 2/6/5), and Gemma 3n's first 20 owned KV layers.
Unknown window patterns retain full caches. Missing SSM dimensions retain a generic cache
instead of treating recurrent layers as free. Optional runtime snapshots, speculative
rollback state and padding remain build-dependent estimate limitations.

Reference implementations checked for this change:
[KV allocation](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cache.cpp),
[hybrid flags](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp),
[recurrent dimensions](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-hparams.cpp),
[window allocation](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cache-iswa.cpp).

## 14. Guided model configuration and constrained tuning

The agreed UX requirements and rationale are recorded in
[`app-design-output/recommendations.md`](../app-design-output/recommendations.md).
Selecting a model opens its controls, without loading it. A guided flow presents
purpose and goals, an optional advanced editor, tuning, a saved-versus-candidate
comparison, explicit acceptance, and a separate Serve action.

Each model preset stores a maximum context per request, minimum effective output
TPS (default 20), optional prompt/generation TPS floors, and benchmark level.
Effective output TPS is measured per turn: generated tokens over the server-reported
turn time — the turn's new input processing plus generation. Requests above the ~2k
turn delta are primed first, so the prefix is served from the KV cache and only the
delta is processed, matching how real clients behave. One discarded warmup request
runs before measurement; a workload whose result lands within 15% of an enabled
floor is sampled three times and the median counts — unless one extra turn would
cost over ~30 s of prompt processing at the measured speed, in which case the
single sample stands. A workload's cached-prefix prime is likewise capped at about
a minute of prompt processing at the previous workload's measured speed, so models
whose prompt path runs from RAM (MoE experts or a partial placement) still cover
the same occupancies in bounded time; tune setup and the CLI note this and suggest
the quick suite. Quick tests a ~2k turn; Normal adds a turn at ~25k occupancy;
Full tests 5/25/50/75/95% occupancy with room reserved for output and harness
compaction. Each required workload must pass.
Increase context toward the maximum; a failure bounds the search — memory failures
first walk the placement ladder (more experts to RAM, q8_0 KV, llama.cpp placement),
then the context is bisected against the largest proven pass until the open
interval is within ~5%. Placement at each probed context is corrected with the VRAM
earlier trials actually measured. Report unmet goals and incomplete searches.

Tuning never replaces the saved configuration before acceptance. Compare actual
saved values with the candidate, label measured versus estimated values, show
per-workload performance and explain the recommendation. Keeping current settings
preserves the preset. Accepting saves for the next load, without unloading a running
model. Maintain separate saved and effective gateway definitions across reloads and
app restarts so unrelated changes cannot apply a pending preset prematurely.

New gateway launches use a detached request supervisor: a public HTTP endpoint and
a private loopback llama.cpp router. The supervisor reconciles saved definitions and
admits model loads before forwarding inference; active request leases prevent
competing admissions from evicting a model before its request reaches the router.
Responses stream outside the admission lock. Management operations use the same
boundary, so the behavior persists when the TUI exits. Older direct-router processes
continue running and need one explicit stop/start to enable supervision.

Implementation phases:

18. Persist goals and workload measurements; implement constrained context search.
19. Preserve running gateway configurations and apply saved changes on next load.
20. Guided model workspace, explicit comparisons and candidate acceptance.
21. Integrate CLI/core behavior, regression coverage and user documentation.

## 15. Performance and configuration commentary

Use shared explanations for generation TPS, effective turn-output TPS, and input TPS.
Keep the 20 effective-TPS default for presets planned fully on the GPU; offloaded and
CPU-only presets default to a 10 TPS generation floor with the effective floor off (section
23). A streaming-only goal can always enable the generation floor and disable the effective
floor. Label legacy measurements explicitly. Persist the
suite, active-request count, workload tokens and repetitions with each measurement.

Show a zero context goal's resolved purpose ceiling, the GGUF limit/source, and whether a
typed goal was capped. Offer a draft-only Use GGUF limit action. GGUF metadata is separate
from publisher extended-context claims and their required scaling settings. Plans remain
capacity estimates. Quick/Normal do not validate an entire larger window, and current API
presets are tested with one active request. Embeddings retain their fixed-input benchmark.

Advanced must receive the workspace's unsaved goals. Reviews explain changed settings and
their scope; editor fields explain next-load timing, standalone-only networking, and client
sampling overrides. Show estimated memory changes and name extra arguments that replace
visible controls. Display saved benchmark coverage beside models and running definitions
separately in Serving. Correct help text to describe interval bisection and placement
replanning, without promising an exhaustive fastest configuration.

Phase 22 implements these incremental explanations. Additional cold-document, concurrency,
vision/reranking workloads, placement sweeps, and automatic publisher-approved context
extensions remain optional follow-up features, not claims made by existing measurements.


## 16. Review tuning settings and measure the baseline

Phase 23 adds a mandatory setup state to every TUI tune entry point. Show the matching
purpose preset as the source, regardless of the client default. When it is missing, start
with a plan based on application defaults. Resolve automatic context and slots explicitly,
show all parameter values, and offer the full existing model editor without saving drafts.
Allow editing all goals and choosing whether cache/flash attention, GPU/expert placement
and generation threads may change. Context remains the search dimension; slot count and
all unrelated fields stay as reviewed. Manual tensor overrides require fixed placement.
Free-form arguments that override typed fields must move into those fields before tuning.

Launch only after confirming the reviewed settings. Preflight and search use that exact
starting profile. The first trial measures the reviewed baseline under the selected suite,
counts toward the trial budget, and is not repeated when an identical candidate is proposed.
A passing baseline within the context ceiling remains eligible to win; an oversized baseline
is comparison data only. Compare fresh baseline/candidate context and speed, independently of
the saved-setting diff, and retain explicit result acceptance. Benchmarks still force seed 42,
temperature 0, loopback, temporary port, empty API key and no idle sleep for reproducibility.

CLI prints the setup, accepts repeatable typed `--set KEY=VALUE` draft overrides and matching
`--keep-cache`, `--keep-placement`, `--keep-threads` permissions. Interactive use confirms launch;
headless/JSON use requires `--run` (measure only) or `--yes` (launch and accept success).
Optimizer permissions are per run; accepted profiles/goals keep their normal persistence.
These controls do not add an exhaustive parameter sweep or guarantee the highest possible speed.


## 17. CPU-only tuning and model file deletion

Phase 24 adds `Profile.cpu_only` (default false) as a shared TUI/CLI execution constraint.
Tune setup defaults to CPU on GPU-less hosts and otherwise preserves saved CPU-only profiles.
CPU runs use a copied CPU/RAM host snapshot, without modifying detected hardware. Command
and router-preset rendering force zero GPU layers, device none, fit off, no tensor/expert
placement and disabled KV/operation/projector/draft offload. Conflicting free-form GPU flags
are refused. Every candidate and accepted saved profile retains this constraint. Preflight,
cache/budget UI and measurement/calibration backend use CPU/RAM, and the benchmark runner
skips GPU memory probes and settle waits. CLI exposes `tune --cpu-only`; existing draft,
baseline, floor, review and acceptance semantics remain. CPU mode does not add a thread sweep.

Model file deletion is distinct from preset deletion. Expose buttons in Models and the model
workspace, plus Ctrl+Delete in Models, including for unreadable GGUFs. Review exact filenames,
logical bytes and link-only semantics in a scrollable modal with Cancel focused by default.
Only configured model folders and the selected GGUF's exact shard set are eligible; never
include projectors, unrelated quantizations, download folders or symlink targets implicitly.
Check other-preset/default dependencies, known standalone sessions and fresh router model
state/arguments. Capture file identity, recheck before mutation, rename reviewed files within
the same directory, withdraw absent model definitions, and recheck running users before
unlinking. Restore filenames on preparation errors; report partial unlink/recovery failures.

After successful deletion, clean model configuration on the UI thread, discard metadata,
refresh library/views and keep benchmark history. Skip disappeared files and dangling links
on scans. Serialize router updates and block competing local tuning/launch operations while
deletion executes. New standalone session records retain primary/draft/projector paths for reliable checks;
legacy sessions retain name-based detection. Untracked external processes are outside these
known-session checks. Real file deletion is never performed during development beyond isolated
temporary test files; full real-model validation belongs to the owner.

## 18. Native decision / System One tuning

Phase 25 recognizes native `*.decision.type` GGUF metadata and the `clef` architecture,
independently of pooling. Offer `decision` (512/2048/4096 tokens, 500 ms) and
`decision-context` (1024/8192/16384 tokens, 2000 ms), each one slot and f16 KV without
planned CPU spill. Default to Full coverage to exercise near-ceiling request latency.
Context goals remain editable and capped by GGUF metadata. Defaults
apply only to new purposes; existing profiles/goals are retained.

Persist optional `max_latency_ms` in tuning goals (zero disables); check each workload's
latency alongside input throughput. Native decisions have no effective/generation TPS floors.
Use `/v1/systemone` with one four-option choice, never `/completion`. Discard a native
warmup, account for measured schema/template overhead, and report server usage input tokens
and local wall time. Quick tests a short request; Normal adds ~2k; Full tests context
occupancies 5/25/50/75/95%. Measure three requests per workload and retain median latency.
Vary the beginning of each state to avoid identical-state cache hits; native causal heads
can still reuse template tokens. Validate usage, allowed choice and finite normalized
probabilities. HTTP/shape failures are actionable; there is no text-generation fallback.

Search for maximum context within the latency limit, break ties by lower latency, and
allow finer 128-token bisection intervals for small decision contexts. Retain the reviewed
baseline, permissions, CPU-only isolation and explicit acceptance. Whole-prompt heads
(including Clef) require batch and microbatch capacity for the entire state plus schema.
Plans account for these sizes; a dedicated tuning permission allows them to follow context,
or users can keep them fixed in TUI/CLI. This never changes the reviewed baseline.

UI and CLI show request latency rather than generated TPS, distinguish the GGUF capacity
ceiling from publisher defaults (local Clef-Flash: 262144 vs encoder default 16384), and
explain microbatch memory and input-thread settings. Synthetic text benchmarks do not
claim decision accuracy, confidence calibration, question-count scaling, multimodal or
concurrent performance. Those remain owner validation with real workloads. No dependencies
or real-model configuration changes are introduced by development checks.

## 19. Comparable empirical memory calibration

Phase 26 replaces the hardware card's ambiguous Fit est label with Memory calibration.
Count usable candidate measurements, never whole runs; expose model counts, scope, sparse
evidence and unverified legacy identity. Keep CPU RAM, device VRAM and generation/decision/
embedding groups separate. Failed measurements, partial offload and invalid ratios are not
eligible. Successful allocation evidence remains usable when a candidate misses speed goals
or is not accepted. Hardware summaries are backend-wide; budgets disclose their selected scope.

Prefer comparable measurements of the same model revision, then matching architecture,
then backend fallback. Compare cache precision, slots, flash attention, memory/placement flags
and context/batch sizes (within 2×). Known hardware/build mismatches and known changed model
revisions are excluded. Verified identity wins over legacy evidence within the chosen scope;
old records remain loadable and explicitly unverified. Give model revisions equal weight by
taking per-model medians before an across-model median.

New Trial fields retain execution hardware digest, model size and raw compute estimate;
GGUF metadata retains file revision time. Optional Measurement.compute_bytes complements
logged attention KV bytes. Parse per-buffer device/CPU allocations without summary totals
or host staging buffers in device evidence. Correct attention KV and working buffers
separately (0.25–4×); derive the residual total factor from estimates after those corrections
(0.8–1.5×). Keep uncorrected totals/components in history so learning never compounds itself.
Missing logged allocation is unknown, not zero consumption. RAM/device availability deltas
remain subject to external-process and file-cache noise, and do not prove workload speed.
Planner capacity probes and final budgets use the same corrections; CPU masking, reviewed
parameters and acceptance semantics remain unchanged.

## 20. Hardware summary and details

Phase 27 keeps Home's hardware card compact: used/total memory bars, CPU thread/core
counts, usable candidate measurement count and runtime availability. WSL shows a short
actionable status. A Details button and `h` open a snapshot modal; `h`, Esc or Close dismiss
it. Keep Close outside the scrolling content and wrap long names, paths and guidance.

Group the full snapshot into Resources (devices/backends, free/total memory, CPU, shared
memory and units), Memory estimates (per-backend/workload counts, multiplier, identity and
limited evidence, followed by matching rules, correction methodology and practical limits),
and Runtime (full build/path and WSL allowance, suggestion and copy action). Make clear that
hardware factors are backend summaries; Budget shows the model-specific evidence. Opening
details reads existing snapshots without launching probes or modifying configuration.

## 21. Agent stack

Phase 29 adds the agent stack: one generative LLM plus one System One decision model
chosen so both can stay loaded at once. `llamactl stack` plans every compatible pair
with each member's estimated footprint reserved from the other's memory — a GPU plan's
budget becomes `Device.reserved` on the partner's host view (shrinking `vram_free` and
`gpu_limit` without changing the hardware calibration identity), a CPU plan's budget
comes out of free RAM, and a spill plan splits both — ranks the pairs that fit by GPU
residency, LLM context and size, and reports the best one with alternatives.
`--model`/`--decision` force a member, `--intent` picks the LLM intent (default
`agent`), and `--decision-intent` forces `decision` or `decision-context`; otherwise
`decision-context` is recommended when its larger state still stays on the GPU next to
the LLM, else `decision` wins on latency. A library without a decision model yields an
LLM-only stack with a note. Bare `stack` is read-only.

`--run` benchmarks both members without saving; `--yes` tunes and saves. Each member is
tuned on the host minus its partner's reservation, so the accepted candidate is sized
for co-residency. Saving activates both presets, records `stack` in the config and
raises `gateway.models_max` to the member count; a running gateway re-reads its presets.
When no decision model is present only the LLM member is tuned.

In the TUI the Home gateway card lists the stack (loaded members in green, `a` opens the
stack screen). The screen shows the same recommendation and offers "Tune & save", which
chains one tune screen per member (the tune screen takes a `partner` plan and reserves
its memory for setup, preflight and the search), and "Save estimates", which stores both
plans without benchmarking. Stopping a chain mid-way keeps saved presets usable; the
stack itself is only recorded once every member saved.

Interactive use starts with selection instead of the recommendation. On a TTY
`llamactl stack` lists the LLM candidates, then the System One candidates (or "none");
`c` at either prompt shows the ranked viable pairs to pick directly, and a pair that
cannot stay resident is explained with each member's solo verdict before the pick
repeats (`--model`/`--decision` pre-answer the prompts; non-TTY keeps the read-only
recommendation). The TUI stack screen mirrors this with an option list: saved presets
first, then the LLM candidates, then the System One candidates, plus a "compare" list
of the viable pairs. `stack.candidates` splits the library by role and `stack.evaluate`
plans one picked pair (or LLM alone) with symmetric reservation.

A picked pair can be saved as a named **stack preset**: `stacks[name]` in the config
holds the `StackSelection`, and saving gives each member an `estimated` preset when it
has none (tuned or edited ones are kept). `llamactl stack --save NAME` saves the
selected pair; `--presets` lists the saved stacks. `llamactl stack --use NAME` runs a
preset: its members' presets become active, `gateway.models_max` rises to the member
count and `active_stack` marks it — the gateway's preset file then lists only the
stack's models (with a `;` marker), so the API serves nothing else until
`llamactl stack --off` lifts the restriction and re-renders everything. The
supervisor's config-mtime refresh honours the same filter. A pre-presets `stack` entry
migrates into `stacks` as "default" without becoming active.

## 22. Engines, model hub, images and audio

Status: approved direction (2026-11-16), phases 32-47. Research and sources:
[ENGINES-RESEARCH.md](ENGINES-RESEARCH.md). Statements marked **(verify)** come from upstream
docs and must be checked against the real tool before the phase that relies on them lands; a
mismatch is fixed in this section first.

### 22.1 Scope and principles

- **Target hardware:** 8-32 GB VRAM and 16-64 GB system RAM, one or two consumer GPUs, one
  owner plus a few household clients. An engine is in scope only if it helps that range;
  vLLM, SGLang, TensorRT-LLM, NIM and engines whose minimum exceeds the range are excluded.
- **Two tiers.** *Managed* engines are processes llamactl starts, stops, places on a port and
  measures. *Attached* engines are daemons the user runs; llamactl discovers them, lists and
  loads their models through their API and routes to them, but never starts or stops them.
- **One endpoint.** Every engine is reached through the existing supervisor (7.1). Managed
  engines listen on loopback only; LAN exposure, the API key and request metrics stay the
  gateway's job.
- **Installs stay inside llamactl's data directory (22.12).** Detection order is the
  configured path, then llamactl's own install (`engines/<name>/current`), then `PATH`, then
  the engine's default URL. llamactl never runs vendor install scripts, `sudo` or a system
  package manager, and never modifies an install it did not make.
- **Planner stays llama.cpp-family.** GGUF planning, placement, calibration and preset INI
  apply to llama.cpp and dialects of it (ik_llama.cpp). Other engines get engine defaults,
  editable settings and measured tuning where their API allows it.
- **No new runtime dependencies.** Engines are driven with `subprocess` and `httpx`;
  multipart parsing uses the standard library.
- **Tests never start an engine.** Every engine takes injected `run`/`http` callables; tests use
  recorded API payloads under `tests/fixtures/engines/`.
- **No curated model lists.** Everything shown comes from the user's own hub and installed
  engines (section 1 non-goal).

### 22.2 Engine interface (`engines/`)

```
llamactl/engines/
  __init__.py     registry: ENGINES, detect_all(cfg), engine_for(name)
  base.py         Engine protocol, dataclasses below
  llamacpp.py     the existing router gateway as an engine (no behaviour change)
  ik_llamacpp.py  ollama.py  lmstudio.py  lemonade.py  strata.py  tabby.py
  koboldcpp.py    sdcpp.py   whisper.py   audiocpp.py  generic.py
```

```python
CAPS = {"chat", "completions", "responses", "messages", "embed", "systemone",
        "images", "image_edits", "speech", "transcribe"}

@dataclass(frozen=True)
class EngineInfo:
    name: str; version: str; location: str     # binary path or daemon URL
    tier: str                                   # "managed" | "attached"
    caps: frozenset[str]; problems: tuple[str, ...]  # e.g. "router mode missing"

@dataclass(frozen=True)
class EngineModel:
    engine: str; ref: str                      # engine-native id or absolute path
    kind: str                                  # text | embed | decision | image | speech | transcribe
    size: int; files: tuple[Path, ...]         # empty for attached stores
    caps: frozenset[str]

@dataclass(frozen=True)
class Residency:
    engine: str; served: str; vram: int; ram: int
    source: str                                # "measured" | "reported" | "estimated"
    idle_s: float; owned: bool                 # owned = loaded by llamactl

class Engine(Protocol):
    name: str; tier: str
    def detect(self, cfg: Config) -> EngineInfo | None: ...
    def models(self, cfg: Config) -> list[EngineModel]: ...
    def settings(self) -> list[Setting]: ...            # schema.Setting entries, engine-scoped
    def upstream(self, cfg: Config, model: EngineModel, preset: Preset) -> Upstream: ...
    def load(self, cfg: Config, served: str) -> None: ...
    def unload(self, cfg: Config, served: str) -> None: ...
    def resident(self, cfg: Config) -> list[Residency]: ...
    def usage(self, content_type: str) -> UsageSniffer: ...
```

`Upstream(url, auth_header, start, stop)`: for managed engines `start()` launches the process
on a free loopback port (`sessions.next_free_port`) and waits for its health path; for
attached engines `start`/`stop` are no-ops and `url` is the daemon's base URL.

`detect_all` runs at most once per `Services` and caches for the gauge interval; it is never
called on the UI thread. An engine that is configured but absent shows in `llamactl engines`
with its problem, and its models stay listed in the hub as "engine not running".

### 22.3 Config and credentials

Additive keys in config v3 (unknown keys are already ignored, so no version bump):

```json
"engines": {
  "ollama":   { "enabled": true, "url": "http://127.0.0.1:11434" },
  "strata":   { "enabled": true, "bin": "", "models_dir": "" },
  "sdcpp":    { "enabled": true, "bin_dir": "" },
  "hipfire":  { "command": ["hipfire", "serve", "{model}", "--port", "{port}"],
                "health": "/v1/models", "caps": ["chat"], "models_dir": "~/.hipfire/models" }
},
"gateway": { "evict": "owned" }
```

- Missing `engines` means llama.cpp only, as today. An engine block with `enabled: false`
  is never probed.
- Hub entries for non-GGUF or attached models are stored under `models` with a key of
  `"<engine>:<ref>"` (paths stay absolute paths, so the two never collide). They carry `alias`,
  `active` and `presets` like GGUF entries, plus `engine` (the chosen engine, 22.6).
  `Preset.intent` may be a media intent (22.7). llama.cpp-family presets keep `profile`;
  other engines' presets hold `settings: dict` (written only when non-empty), validated by
  `Engine.settings()`.
- **Credentials** live in `secrets.json` in the state directory, written with the gateway's
  private-write helper (0600, atomic). Shape: `{"<engine>": {"api_key": "..."}}`. Keys are
  never written to `config.json`, logs, `requests.jsonl`, `--json` output or reports; `config`
  and `engines` show `key: set|unset`. `llamactl engines key NAME` reads the key with
  `getpass` (or stdin when not a TTY); `--clear` removes it. The supervisor replaces the
  client's `Authorization` header with the engine's key when forwarding and never echoes it.

### 22.4 Supervisor routing

The supervisor (7.1) gains a route table rebuilt on the existing config-mtime refresh:

- **Served names.** llama.cpp models keep their names (`alias`, `alias@preset`). Every other
  engine's models are `<engine>/<alias>`, the prefix being the engine's config key (e.g.
  `ollama/gpt-oss-20b`, `sdcpp/flux-klein`). Router
  section names never contain `/`, so a `/` routes away from the private router.
- **Request model.** `application/json` bodies are parsed as today. `multipart/form-data`
  bodies (`/v1/audio/transcriptions`, `/v1/images/edits`) are parsed with `email.parser`
  only to read the `model` field; the original bytes are forwarded unchanged. Any other body
  type is forwarded to the default route without a model. Today a non-JSON POST is rejected
  with 400; that changes.
- **Capability check.** The path maps to a capability (`/v1/chat/completions` chat,
  `/v1/responses` responses, `/v1/messages` messages, `/v1/embeddings` embed,
  `/v1/systemone` systemone, `/v1/images/generations` images, `/v1/images/edits`
  image_edits, `/v1/audio/speech` speech, `/v1/audio/transcriptions` transcribe). A model
  whose engine lacks it gets 400 naming the endpoints it does serve.
- **`GET /v1/models`** merges every enabled engine's served names (with an extra
  `llamactl: {engine, kind, caps}` object per entry). The router-native `GET /models` used by
  llamactl's own client is unchanged.
- **Admission.** `lease(model)` resolves the route; for a managed engine it starts the
  upstream on first use, for an attached one it calls `load` when the model is not resident.
  Both go through the memory budget (22.5). Streaming stays outside the admission lock.
- **Idle stop.** Managed non-router upstreams stop after `gateway.sleep_idle` seconds without
  a request (0 keeps them running), mirroring the router's idle sleep.
- **Metrics.** `RequestRecord` gains `engine`. Each engine supplies its usage sniffer (OpenAI
  `usage`, llama.cpp `timings`, Ollama `eval_count`/`prompt_eval_count`); image and audio
  requests record duration and status with zero tokens. `stats --by engine` is added.
- **Active stack** restriction (21) applies to every engine: only the stack's served names route.

### 22.5 Shared memory budget

On an 8-16 GB card two engines loading at once is the usual failure, so admission accounts for
everything resident on the machine, not only the router's models.

- `budget.resident(cfg)` collects `Residency` from every detected engine: llama.cpp from the
  router plus the measured deltas already in `tuning.json`; Ollama from `/api/ps`
  (`size_vram`, `size`) **(verify)**; LM Studio from `lms ps` **(verify)**; managed engines
  from the device-free delta measured when they became healthy; otherwise an estimate of
  file size x 1.2, marked `estimated`.
- Before a load, the need is the preset's planned footprint (llama.cpp), the last measured
  residency for that model, or the estimate. If `vram_free - headroom` cannot hold it, the
  supervisor evicts idle models (`idle_s` above 30 s, not in the active stack) in
  least-recently-used order until it fits.
- `gateway.evict`: `"owned"` (default) evicts only models llamactl loaded, `"any"` may also
  unload models an attached engine loaded on its own, `"never"` evicts nothing. When the load
  still cannot fit, the request gets 503 with a sentence naming what holds the memory
  ("ollama/qwen3-14b holds 9.1 GB; set gateway.evict=any or unload it"). This refusal applies
  only to managed non-router engines, which cannot adapt their placement. llama.cpp-family
  loads (which `--fit` and the planner can spill to CPU) and attached engines (which place
  their own models) still evict what policy allows, then proceed when it still does not fit,
  with the same sentence written to the gateway log as a warning. Memory held by processes
  llamactl does not know about (for instance a hand-started llama-server) is never a reason
  to refuse a llama.cpp load.
- Every residency is shown with its source in `ps` and Serving, so estimates are never shown
  as measurements.

### 22.6 Model hub (`hub.py`)

`hub.py` replaces direct uses of `library.discover_models`; `library.resolve_model` resolves
against hub entries. One catalog over:

| Source | Found by | Kind detection | Served by |
|---|---|---|---|
| `model_dirs` `.gguf` | today's scan | `gguf.py` (decision, pooling, architecture) | llama.cpp, ik_llama.cpp, KoboldCpp |
| `model_dirs` diffusion files (`.gguf`, `.safetensors`) | same scan | GGUF architecture / tensor names **(verify against sample files)**; safetensors only when listed by an image engine | sd-server, KoboldCpp |
| `model_dirs` whisper `ggml-*.bin` | same scan | file name + header magic | whisper-server |
| audio.cpp GGUF | same scan | GGUF metadata **(verify)** | audio.cpp |
| EXL3 directories | directory with `config.json` and EXL3 quantization config **(verify)** | text | TabbyAPI |
| Ollama store | `GET /api/tags` | `/api/tags`/`/api/show` capabilities | Ollama |
| LM Studio | `lms ls` **(verify)**; its folder holds plain GGUF | as GGUF | LM Studio, or llama.cpp directly |
| Strata packs | `strata` models folder / `--model-path` **(verify)** | text | Strata |
| Generic engines | their `models_dir` listing | from config `caps` | that engine |

```python
@dataclass(frozen=True)
class HubModel:
    key: str                    # absolute path or "<engine>:<ref>"
    alias: str; kind: str; size: int; format: str
    engines: tuple[str, ...]    # engines that can serve it, preferred first
    engine: str                 # chosen engine (config; default = first available)
    fit: str; reason: str       # "fits" | "spills" | "too_big" | "unknown", with one sentence
    present: bool               # files exist / engine reports it
```

- **Duplicates.** The same file reached through two folders (symlinks, LM Studio's folder
  also in `model_dirs`) is one entry by `realpath`. Different paths with equal size and equal
  SHA-256 of the first 4 MiB are treated as one model with both paths listed (a heuristic;
  `ls` says "same file content" rather than "same model"). Ollama blobs are not matched to
  GGUF files in this phase.
- **Engine choice.** A model servable by several engines gets an `engine` field in its entry;
  `llamactl serve MODEL --engine E` and the Models view choose it. Changing engine never
  deletes presets of the other engine.
- **Fit.** llama.cpp-family uses the planner verdict. Other engines use measured residency,
  then engine rules (Strata: RAM must hold the pack's experts plus 10 GB, per the project's
  table **(verify)**), then size against VRAM+RAM, and say which rule was used.
- **Deletion** (17) extends per store: files through the existing confirmation; Ollama through
  `DELETE /api/delete` after the same confirmation; other attached stores print the engine's
  own command instead of deleting.
- **Kinds in the UI.** `ls --kind K --engine E`; the Models view groups by kind with engine and
  capability badges; `--json` includes `engines`, `engine`, `kind`, `caps` and `fit`.

### 22.7 Media intents

Media models are not planned by `planner.py`. Their intents are declarative like the others
but carry engine settings instead of context targets:

| key | for | engines | defaults |
|---|---|---|---|
| `image` | image generation and edits | sd-server, KoboldCpp | engine defaults; `offload_to_cpu` on when the model does not fit VRAM |
| `speech` | text to speech | audio.cpp, KoboldCpp | lazy load, one model per process |
| `transcribe` | speech to text | whisper-server, audio.cpp, KoboldCpp | `convert` on when ffmpeg is on `PATH`; CPU when the device is busy with a text model |

`Intent` gains `kind: str` ("text" default); `applies` selects by `HubModel.kind`. Tuning for
media intents measures load time, peak VRAM/RAM and one fixed request (a 512x512 image, a
10 s utterance, a 30 s clip) and records them as residency evidence; there are no speed goals
in this phase.

### 22.8 Engines

Each engine lists its control surface, what llamactl does with it, and what must be verified.

- **llama.cpp** (managed, router). Wrapped as an `Engine` with no behaviour change; all of
  sections 4-21 continue to apply.
- **ik_llama.cpp** (managed). Own `bin_dir` (a `engines.ik_llamacpp` block or llamactl's
  own install) — its `--version` is format-identical to mainline's, so location is the
  only reliable detector; a running server reports `Server: ik_llama.cpp`. Shares GGUF
  planning and path-keyed presets; a dialect overlay in `schema.py` (`Setting.engines`)
  adds its flags (`-rtr`, `-amb`, `-no-ooae`, `-no-fmoe`, `-cuda`) and drops the ones it
  lacks (`-fit`, `--load-mode`, `--cache-reuse`, `--sleep-idle-seconds`,
  `--no-op-offload`), so neither side emits a flag the other rejects. ik has **no router
  mode** (verified against its server source): each ik model runs as its own managed
  single-model upstream behind the supervisor, served as `ik_llamacpp/<alias>` on a
  loopback port with a per-launch API key, adopted after a supervisor restart and
  stopped on unload or idle reaping. Source builds are throttled by free RAM
  (`installer._build_jobs`, ~4 GiB per compiler job) because an unbounded `-j` OOMs.
- **Ollama** (attached, `:11434`; verified on 0.40.15). Models from `/api/tags` (each
  entry already carries `capabilities`; `/api/show` confirms them and is cached per
  name+digest); load and unload through `POST /api/embed` with an empty input — the
  only endpoint that warms every kind, since `/api/generate` refuses models without
  the `completion` capability — with `keep_alive` (seconds or a duration string,
  `-1` pins, `0` unloads); residency from `/api/ps` (`size`, `size_vram`,
  `expires_at`). Routes every mapped `/v1` path except the two image endpoints
  (verified: chat completions, completions, embeddings, responses, messages,
  systemone, speech, transcriptions). AutoTrust decision models are verified:
  `/v1/systemone` answers `{state, questions}` with `answers` + `usage` exactly like
  llama.cpp's, so models advertising the `decision` capability list kind `decision`.
- **LM Studio / llmster** (attached, `:1234`). `lms ls`, `lms ps`, `lms load`, `lms unload`
  (machine-readable output **(verify)**); stored API token when the server requires one. MLX
  models are listed on macOS only.
- **Lemonade** (attached, `:13305`, base path `/api/v1`). `lemonade list` / `status`
  **(verify the HTTP equivalents)**; routes chat, images, speech and transcription as it
  reports them.
- **Strata** (managed, `engines/strata.py`). Verified against docs/INSTALL.md:
  `strata launch ... --no-tui` starts the server **in the background** (its own launch
  lease refuses a second server), `launch --status` reports, `launch --stop` stops.
  llamactl launches synchronously — `strata launch --model-path P --port N --access
  local --yes --no-tui` (never port 8080), or `--family F --model Q` from preset
  settings — then waits on `/v1/models`, tracks the one live launch in a state file,
  and reuses or refuses a second model. Settings: context, parallel, family, model,
  extra_args. Models: `*.pack` files in `engines.strata.models_dir`. Caps: chat,
  responses, messages. Fit uses the RAM rule in 22.6 (pack + ~10 GB OS reserve;
  <12 GB VRAM only slows it); packs outside the host's RAM show "too_big" with the
  RAM needed.
- **TabbyAPI / ExLlamaV3** (managed). Started from the user's TabbyAPI checkout with a
  `config.yml` llamactl renders into the state directory **(verify launch command and config
  keys)**; model load/unload through its admin endpoints **(verify paths)**; admin key in
  `secrets.json`. Caps: chat, completions, embed when an embedding model is configured.
- **KoboldCpp** (managed, `engines/koboldcpp.py`). One process per preset on a free
  loopback port: `koboldcpp --model M --host 127.0.0.1 --port P` plus preset settings
  (`--gpulayers`, `--contextsize`, `--threads`, `--moecpu`, `--moe-cache-mib`,
  `--lazy-mode`, `--usemmap`, `--quiet` — flag names verified against its argparse).
  Media is component-scoped: `--sdmodel`/`--whispermodel`/`--ttsmodel` attach image,
  transcription and TTS models, and the hub model's caps reflect the **active** preset
  (the same one routing launches with), so an unattached endpoint fails the capability
  check rather than 404ing upstream. GGUFs are scanned in the shared `model_dirs`
  (path-keyed like llama.cpp; served as `koboldcpp/<alias>`). There is no `/health`:
  readiness probes `/ping` (`{"status": "healthy"}`). No auth — loopback only behind
  the gateway.
- **stable-diffusion.cpp `sd-server`** (managed, `engines/sdcpp.py`). One process per
  image model: `-m` the diffusion file + `--vae` + `--llm` components, `--offload-to-cpu`
  auto-added when the model exceeds free VRAM (preset can force yes/no), `--cfg-scale`,
  `--steps`, `extra_args`. Models come from `engines.sdcpp.models_dir` only — shared text
  dirs hold GGUFs sd-server cannot read. Caps: images, image_edits.
- **whisper.cpp `whisper-server`** (managed, `engines/whisper.py`). `-m MODEL --host
  127.0.0.1 --port P --inference-path /v1/audio/transcriptions [--convert]` — `--convert`
  auto-added when ffmpeg is on PATH (preset can force yes/no) so WebM/MP3/OGG are accepted.
  It serves one request at a time (`max_concurrent=1`): the supervisor queues per upstream
  rather than starting a second process. Scans `ggml-*.bin` in the shared `model_dirs`
  plus the engine's own `models_dir`. No auth — loopback only behind the gateway.
- **audio.cpp `audiocpp_server`** (managed, `engines/audiocpp.py`). One shared process for
  every audio model: llamactl renders `config/<name>-<port>.json` (`host`, `port`,
  `backend`, `lazy_load: true`, `max_loaded_models`, `models[]` with `id` = the rewritten
  served ref, `family`, `path`, `task` `tts|asr`, `mode` `offline` — schema verified
  against the server README) from the files in `engines.audiocpp.models_dir`, launched as
  `audiocpp_server --config`. Family names map from filename hints (kokoro, pocket_tts,
  qwen3_tts/asr, voxcpm2, yue2, parakeet_asr, ...). Caps: speech, transcribe.
  `engines/managed.py` + `engines/procs.py` hold the shared process registry and the
  Engine-protocol base these three adapters are built on.
- **Generic adapter** (managed, `engines/generic.py`). Any `engines.<name>` block
  carrying a `command` argv list becomes a managed engine — no code needed for
  hipfire, TensorFold, Basalt or future single-GPU servers. The template substitutes
  `{model}` (the model path), `{port}` and `{host}` (always 127.0.0.1); both
  `{model}` and `{port}` are required and the block stays an argv list, never a
  shell string. `health` names the readiness path probed on the port, `caps` the
  endpoints it serves, `models_dir` the scanned model folder (kind from caps),
  `env` extra launch environment. `command[0]` resolves through PATH or as a file;
  template/binary problems show on the `engines` row. Served as `<name>/<alias>`,
  one managed process per model through ProcBook like the other adapters.

### 22.9 CLI and TUI

| Command | Does |
|---|---|
| `llamactl engines [--json]` | detected engines, version, location, tier, caps, key set/unset, problems |
| `llamactl engines enable\|disable NAME` | toggle an engine block |
| `llamactl engines key NAME [--clear]` | store or remove an engine API key (22.3) |
| `llamactl ls [--kind K] [--engine E]` | the hub (22.6) |
| `llamactl serve MODEL [--engine E] [--for INTENT]` | as today, through the chosen engine |
| `llamactl ps` | adds engine and residency source per model |
| `llamactl stats --by engine` | per-engine usage |

TUI: Home gains an Engines card (one line per engine: running / not running / missing, with
the problem); the Models view groups the hub by kind with engine badges and an engine picker;
Settings gains an Engines page (enable, location, key set/clear). Every engine problem comes
with the sentence that fixes it (section 12.1 principle).

### 22.10 Homelab extras

- **`llamactl connect TOOL [--write] [--check]`** for `opencode`, `claude-code`, `codex` and
  `open-webui`: print the client config for the gateway (URL, key placeholder or key on
  `--write`, model, context), write it only on `--write` after showing a diff and backing up
  the old file, and `--check` sends one prompt and one tool call the way that client would.
  Needs the chosen model's engine to serve `messages` (Claude Code) or `responses` (Codex);
  otherwise `connect` says which models can.
- **`llamactl bakeoff MODEL [--engines A,B]`**: run the tuner's Quick workloads on every
  engine that can serve the model, one engine at a time on a fresh process, greedy, and print
  decode, prefill, time to first token and peak VRAM side by side. Results are stored as
  residency and calibration evidence and shown on the Models view as a small leaderboard.
  Nothing is saved as a preset.
- **Game mode** (`llamactl pause` / `resume`, `p` on Home): record what is resident, unload
  every owned model across engines, stop managed upstreams, and on resume reload the same
  set. Attached engines' own models are left alone unless `gateway.evict=any`.
- **Household stacks**: `stack` (21) gains roles beyond LLM + System One: `voice`
  (transcribe + LLM + speech) and `creative` (LLM + image). Members are sized with the same
  reservation logic; media members use their measured or estimated residency.
- **What this box can run**: a Home card derived from the hub's fit verdicts and the
  detected engines (never a curated list): the largest text model that fits on the GPU, the
  largest that fits with spill, and which media kinds can stay resident next to it.

### 22.11 Phases

32. **Engine core** - `engines/` package, llama.cpp as an engine, config `engines`,
    `secrets.json`, `llamactl engines`.
33. **Model hub** - `hub.py`, duplicates, engine choice, fit sources, `ls` filters, Models view.
    Routing needs the hub's served names, so the hub lands first.
34. **Supervisor routing** - route table, multipart model read, capability check, merged
    `/v1/models`, managed upstream start/idle stop, per-engine metrics.
35. **Shared memory budget** - residency collection, eviction policy, 503 explanations.
36. **Ollama** (attached).
37. **ik_llama.cpp** (managed, llama.cpp dialect).
38. **Images** - sd-server, `image` intent, bundles.
39. **Audio** - whisper-server and audio.cpp, `speech` and `transcribe` intents.
40. **Strata** (managed).
41. **LM Studio / llmster** (attached).
42. **TabbyAPI / ExLlamaV3** (managed).
43. **KoboldCpp** (managed).
44. **Generic adapter and Lemonade**.
45. **`connect`**.
48. **Engine installs** (22.12) - lands right after 36; every later engine phase adds its
    recipe.
46. **`bakeoff`** and the leaderboard.
47. **Game mode, household stacks, "what this box can run"**.

Each engine phase starts by resolving its **(verify)** items against the real tool and
updating 22.8, and ends with an owner check on the reference machine (RTX 4060 Ti 16 GB,
24 GB RAM). Engines that cannot run there (Basalt, hipfire, Strata Flash-Next) are checked
against recorded payloads and flagged for an owner with suitable hardware.

### 22.12 Engine installs (`installer.py`, `engines/recipes.py`)

llamactl installs engines so a new user never leaves the TUI/CLI to get one. Everything it
installs lives in its own data directory and carries a manifest; anything without one is a
user install and is only ever detected, never changed.

**Layout.** `data_dir()` in `config.py`: `$LLAMACTL_HOME/data` when `LLAMACTL_HOME` is set
(tests and scratch runs), else `$XDG_DATA_HOME/llamactl`, else `~/.local/share/llamactl`.

```
<data>/engines/<name>/
  <version>/               one installed version (release tag or short commit)
    install.json           manifest: engine, version, method (release|source|venv), backend,
                           assets [{name, url, sha256}], source {url, ref, commit},
                           cmake flags, installed_at, bin (path relative to the version dir)
    ...                    extracted asset / src+build / venv
  current -> <version>     symlink; config and detection point through it
  .partial/                downloads and builds in progress; removed on success or failure
```

Two versions are kept: `current` and the previous one (rollback). A successful install
prunes older ones and says which. Pinned versions (`--version`) are never pruned implicitly.

**Methods**, in this order unless the user overrides:

1. **release** (default) - a GitHub release asset matching OS, arch and backend.
   - Tag resolution lists `/repos/{repo}/releases` (never `/releases/latest`: llama.cpp's
     "latest" is not its newest build, verified 2026-11-16) and takes the newest
     non-draft release that carries every asset the recipe needs (new llama.cpp builds
     upload assets over several minutes). Every llama.cpp release is marked a prerelease
     (verified 2026-11-16), so the flag is ignored, not filtered.
   - Integrity: every asset's sha256 comes from the API's `digest` field (present on all
     surveyed repos) or the release's `SHA256SUMS`/`sha256sum.txt`; no checksum means the
     install is refused. Downloads stream through `httpx` to `.partial/` with progress.
   - Extraction: `tarfile` with `filter="data"` (auto-detects `.tar.zst` through
     `compression.zstd` on Python 3.14, else `tar --zstd`), `zipfile` with a
     path-traversal check; one top-level folder is stripped; executables keep or get
     their exec bit. llama.cpp release tarballs are flat inside their top folder
     (`llama-server` at the root, no `bin/`, verified on b12444), so `bin` is
     `llama-server` and the configured location is the version dir itself.
   - Companion assets (llama.cpp's `cudart-...` runtime tarball next to a CUDA build) are
     extracted into the same folder **(verify that the pair runs without a system CUDA
     toolkit)**.
   - `GITHUB_TOKEN`, when set in the environment, is sent to the API only (rate limit); it
     is never stored or logged.
2. **source** (`--from-source`; llama.cpp family, and engines with no matching release asset)
   - `--version` accepts a tag, a branch or a commit sha; the default comes from the
     recipe's `track` (`release` = newest release tag, `tag` = newest matching git tag,
     `branch:<name>` = that branch's head). Whatever is chosen is resolved to a commit
     sha through `/repos/{repo}/commits/{ref}` and fetched pinned, so a moving tag or
     branch cannot drift between plan and run; the version dir is the tag when the
     resolved target is one, else the sha's first 12 chars.
   - Fetch: `git init <version>/src`, `git fetch --depth 1 <url> <sha>`,
     `git checkout --detach FETCH_HEAD`, then record `rev-parse HEAD` as the manifest's
     `source.commit`. Recipes listing `submodules` get a
     `git submodule update --init --depth 1 <paths>` after checkout (sd.cpp needs
     `ggml` + `thirdparty/libwebp`; its server-frontend submodule stays out since the
     build sets `-DSD_SERVER_BUILD_FRONTEND=OFF`). Then `cmake -B build` with backend flags (`-DGGML_CUDA=ON`,
     `-DGGML_HIP=ON`, `-DGGML_VULKAN=ON`, none for CPU) plus recipe flags — always
     `-DBUILD_SHARED_LIBS=OFF` so the copied binary is self-contained — and
     `cmake --build build --config Release -j` streamed to the terminal / log. The
     binary lands at the recipe's `bin` path and `<version>/src` is then removed, so a
     version dir holds only the binary and its manifest.
   - Prerequisites (`deps.py`): each recipe declares capability needs per backend
     (`deps`: ``git``, ``cmake``, ``cxx``, ``cudatk`` / ``rocm``, and for Vulkan
     ``vulkan`` (glslc) + ``vulkandev`` (libvulkan-dev headers, probed via
     ``vulkan.h``) + ``glslang`` (glslangValidator) + ``spirvhdr``
     (SPIRV-Headers cmake config — sd.cpp requires all four, verified on a clean
     ubuntu:26.04 configure)).
     `dep_plan` skips tools already installed (probing versioned roots such as
     ``/usr/local/cuda-*/bin``) and resolves the rest to the best apt package
     set — e.g. a GCC-15 host gets the CUDA 13.1 packages, a GCC-13 host gets
     `nvidia-cuda-toolkit`, and a host whose compiler is too new for the
     available toolkit gets a compat ``g++-N`` plus a
     ``-DCMAKE_CUDA_HOST_COMPILER`` flag added to the build. The resolved
     packages show in the plan ("system packages:"); on confirm the CLI runs
     ``sudo apt-get install`` with the terminal attached (sudo prompts there;
     non-TTY falls back to `sudo -n` or prints the command) and the TUI runs it
     in a suspended shell. Anything apt cannot satisfy stays listed as a
     missing tool; `execute` rechecks tools after installing and refuses the
     build if any remain. `scripts/deps-docker-check.sh` verifies a recipe's
     package set + cmake configure inside a clean Ubuntu image.
3. **venv** (Python engines: TabbyAPI, and any recipe marked `python`) - `python -m venv
   <version>/venv`, then `pip install` from the recipe's pinned git tag or package version;
   the CUDA/ROCm wheel index is chosen from the backend. Lands with phase 42.

**Backend choice.** From the detected host: NVIDIA -> `cuda` with the highest asset CUDA
version not above the driver's (`nvidia-smi` "CUDA Version"); AMD -> `rocm`, then `vulkan`;
Apple -> `metal`; otherwise `vulkan` when a Vulkan device is listed, else `cpu`.
`--backend` overrides. When the chosen backend has no release asset the plan says so in one
sentence and offers both ways out (another backend's build, or `--from-source` with the
tools it needs); it never silently degrades.

**Recipes** (`engines/recipes.py`, data only): repo, tag pattern, `track` (what
"newest" means: `release` / `tag` / `branch:<name>`), asset patterns per
(os, arch, backend), companions, binary path inside the asset, source cmake flags and build
targets, smoke command. Surveyed 2026-11-16:

| Engine | release assets (Linux x86_64) | source | notes |
|---|---|---|---|
| llama.cpp | `llama-bN-bin-ubuntu-{cuda-12.8,cuda-13.5,rocm-10.0,vulkan,}-x64.tar.gz` (+ `cudart-` companion for CUDA); macOS arm64/x64 | yes | tags `bNNNNN` |
| ik_llama.cpp | none | yes (only method) | tracks `main` (`t000N` tags lag ~16 months, verified 2026-11-16) |
| whisper.cpp | `whisper-bin-ubuntu-x64.tar.gz` (CPU only; only `bNNNN` tags carry assets) | yes (CUDA/Vulkan) | done: `whisper-server` target verified |
| stable-diffusion.cpp | `sd-master-*-bin-Linux-Ubuntu-*-x86_64{-vulkan,-rocm-*,}.zip` | yes (CUDA/Vulkan/ROCm; needs `ggml`+`libwebp` submodules, `spirv-headers`, `glslang-tools`) | tags `master-N-sha`; done — no Linux CUDA release, Vulkan or source |
| audio.cpp | `audio-{tag}-bin-ubuntu-x64-{cpu,vulkan,cuda12.8-colab,rocm*}.tar.gz` (+ `cudart-ubuntu-x64-cuda12.8` companion) | - | done (v0.9.5 verified); repo `0xShug0/audio.cpp` |
| KoboldCpp | single binary `koboldcpp-linux-x64{,-nocuda,-oldpc}` (raw file, no archive) | - | done (v1.124.2 verified): `linux-x64` for CUDA, `-nocuda` for CPU, `mac-arm64` for Apple |
| Strata | `strata-control-*-{platform}.tar.gz` (backend-neutral CLI; engine + packs fetch on first `launch`) | - | done (v0.2.15 verified): x64/aarch64/macos control tarballs; no CPU/Vulkan engine |
| Lemonade | `lemonade-embeddable-*-ubuntu-x64.tar.gz` | - | phase 44 |
| TabbyAPI | none | - | venv; phase 42 |

Ollama is not installed by llamactl in this round: it is an attached daemon normally run as
a system service, and starting daemons is outside the attached tier (22.1).

**Every operation is plan -> confirm -> run** (the `update.py` pattern: a list of steps,
injected `run`/`stream`/`http`, a `[y/N]` question, `--yes` to skip it):

1. Plan: engine, version, method, backend, asset names and sizes, disk space needed vs free
   in the data directory (releases cost ~3x the download at peak — archive plus extracted
   payload; source builds cost the recipe's `space` MiB for the backend — clone plus build
   tree), prerequisites missing, what `current` and the config will point
   at afterwards, what gets pruned. The run re-checks free space first and refuses to start
   when the filesystem holds less than the plan's estimate.
2. Run into `.partial/`, verify checksums, extract or build, then move to `<version>/`.
3. Smoke check: the recipe's command (`llama-server --version`, `--help` for others) must
   exit 0 from the new folder; on failure the version is removed and `current` is unchanged.
4. Flip `current` atomically (new symlink + `os.replace`).
5. Config: when the engine's configured location is empty, it is pointed at `current`.
   When it points at a user install, the plan asks separately whether to switch it (default
   no); the user's own install is left as it was either way.

Refusals: switching `current`, rollback and uninstall are refused while the engine is
serving (gateway running with that engine's models, or a standalone session on it), as
`update` does; downloading and building a new version is allowed meanwhile and activation is
then left to `engines use`.

**Update.** `llamactl update` gains a third part: each llamactl-installed engine is compared
with its recipe's newest release (or upstream commit for source installs) and offers the
install of the new version as above. Pinned engines are reported but not offered. The
existing parts (llamactl, the user's llama.cpp checkout) are unchanged.

**Uninstall** removes one version or the whole `<name>` folder after a confirmation that
lists the paths and sizes; only folders with a manifest are touched. A config location that
pointed into it is cleared (detection then falls back to `PATH`), and the plan says so.

**CLI.**

| Command | Does |
|---|---|
| `llamactl engines install NAME [--version V] [--backend B] [--from-source] [--yes]` | plan, confirm, install, activate |
| `llamactl engines versions NAME [--json]` | installed versions (current, pinned) and the newest available |
| `llamactl engines use NAME VERSION` | switch `current` (rollback / pin) |
| `llamactl engines uninstall NAME [--version V] [--yes]` | remove after confirmation |
| `llamactl engines` | adds `source: llamactl vX \| user \| system` per engine |

**TUI.** An Engines screen (from Home's Engines card and Settings) lists every known engine
with its installed version, source and the newest available; `i` install, `u` update,
`r` roll back, `x` uninstall. Each opens the plan in a confirmation modal and runs in a
worker with the log streamed into a pane; the UI thread only renders. Onboarding's
"llama.cpp not found" step offers "Install llama.cpp" with the planned backend.

**Tests** script `http` (release listings and assets recorded under
`tests/fixtures/engines/releases/`, tiny tarballs built in the test) and `run`; nothing is
downloaded or built. Focused checks: tag/asset/backend selection, checksum mismatch refusal,
traversal-safe extraction, failed smoke check leaves `current` alone, uninstall never touches
a folder without a manifest.


## 23. Tuning search review (phase 50)

A review of the goal search (section 14) found that it can return valid but unhelpful
results, and that the search in 6.2 / 12.4 is no longer reached by any real tune. Phase 50
makes one search, `tune_goals`, the only search and fixes how it chooses.

**Minimum context.** A winner never falls below the intent's resolved `ctx_min` (a lower
`max_context` goal lowers the minimum with it). Bisection probes the minimum itself before
giving up and never probes below it. Passing trials below the minimum are not winners; they
can only be offered as the closest trial (below).

**Speed failures.** A speed or latency failure at context C bounds the search like before,
but a lower probe is skipped (recorded as inferred, no launch) when its replanned placement
equals the failing trial's and every failing workload would run at the same size at the lower
context. Lowering context only helps when it changes placement or shrinks the workload.

**Winner.** Trials are grouped by context capped at the intent's target, and the group with
the largest capped context wins. `speed` takes the fastest trial of that group. The other
intents drop trials more than 5% slower than the group's fastest, then take the largest
context, then the fastest. Speed is effective TPS (generation TPS without workloads), prompt
TPS for embeddings, and lowest latency for decision models.

**Speed variants.** After the context search ends, the remaining budget tries variants of the
winner at its context: the all-GPU form of a llama.cpp-placed model whose weights fit, the MoE
back-to-GPU probe (`moe_fill`: lowest `n_cpu_moe` predicted from measured slack, bisected back
on a failure), and, for GPU+CPU winners, `threads` and `threads_batch` set to every logical
core. Variants obey the tune's permissions and run through the same winner rule. The old
search (`next_candidate`, `choose_best`, `fill`, `score`, `save_result`) is removed.

**Closest trial.** When nothing qualifies, the result carries the closest trial (the fastest
loaded trial at or above the minimum context, else the largest passing context below it) and
the relaxed goals it meets: floors lowered to its measured values and, below the minimum,
`max_context` set to its context. CLI and TUI show both and offer to save it together with the
relaxed goals; `--yes` never accepts it.

**Default goals.** A new preset's goals follow its planned placement: fully on the GPU keeps
20 effective TPS; GPU+CPU, MoE experts in RAM and CPU-only use a 10 TPS generation floor with
the effective floor off, since a 2k-token turn on a RAM-bound prompt path rarely reaches 20
effective TPS. Saved goals are never rewritten.

**Stretch tiers.** Goals may carry up to three stretch tiers (`stretch`), each a context per
request with relaxed floors (`min_gen_tps`, `min_effective_tps`, `min_prompt_tps`; unset
inherits the normal floor, zero turns it off). They trade speed for context: an agent preset
can keep 12.5 generation TPS normally but accept 8 at 262,144 tokens. After the normal search,
each tier above the context it reached is probed at its context (capped at the trained
context, which may exceed the purpose ceiling), largest first, through the same memory ladder
(experts to RAM, q8_0 K/V, spill) and judged by the tier's floors. When that context fails, the
tuner bisects down toward the next tier's context (or the normal result) with the same floors,
stopping at an 8,192-token gap, and keeps the largest context that passed. The first tier with
a pass wins and receives the speed variants. Each tier adds 5 launches to the budget that the
normal search cannot spend; a profile already measured is judged from its earlier trial.
`llamactl tune --stretch "256k: gen=8, eff=0; 192k: gen=10"` sets tiers (`""` clears them). The result names the tier and keeps the normal winner as `fallback` so reviews
show what the larger context costs; accepting saves the stretch candidate with the goals.
Decision and embedding models ignore tiers. The tuning guide sees but cannot propose tiers.

**Pre-flight.** It refuses only when the memory is held by others: the reviewed baseline fits
the device's total but not its free memory. A baseline larger than the device itself is a note
("the search will step down"), not a refusal.

**Budget and progress.** The default budget is 10 launches (MoE +3). Each start event
carries an estimate of the remaining time at most (mean trial time × launches left). A baseline
that passes at the context ceiling goes straight to the speed variants.

**Coverage.** When the winning context is more than the largest occupancy a workload
measured, the result says up to which occupancy speed was verified and that Full checks more.

**Spill check.** A trial is suspected of spilling only against trials of its family with at
least as much context and at least as many experts in RAM; a trial at a lower context is
expected to be faster.

**Later.** Multi-GPU headroom is still checked on summed memory; a per-device check needs
per-device measured VRAM.

## 24. Base model attachments (phase 51)

LoRA selection belongs to a llama.cpp model preset. Each reference identifies an external
GGUF and its scale. Editing the ordered list invalidates the preset measurement and uses
the existing next-load workflow. Library discovery reads artifact type metadata before
offering a file as a base. Standalone command rendering and gateway INI rendering use
the same setting. The user chooses the base checkpoint explicitly.

For additional modifier types, start with control vectors. Discover their GGUF subtype,
validate the base architecture and layer range, and render their own scaled option.
Keep projector and draft-model references in their existing roles. Include each attachment
type in dependency tracking and measurement identity. Extend memory planning with measured
attachment overhead, then compare the same workload with and without each attachment.
Runtime per-request switching would require a separate API workflow and capability check.

The preset editor also offers local projectors under mmproj, for every engine with that
setting. Discovery classifies a GGUF as a projector by ``general.type = mmproj`` or the
``clip`` architecture and keeps it out of the model list. A projector is offered only when
one of its ``clip.*.projection_dim`` widths equals the model's embedding width (llama.cpp
refuses a mismatch), or when it declares no width. Those whose ``general.name`` matches the
model's come first, marked. A pick replaces the single mmproj value; nothing is filled in
without a pick.

Draft models get the same picker. `gguf.model_identity` reads the architecture, family
(``general.basename``, else ``general.name``) and a vocabulary summary: tokenizer type, token
count and BOS/EOS ids, without materialising the token list. A local model is offered when
it generates text (no pooling or decision head), its vocabulary matches (same tokenizer
type, token counts within 128, same BOS/EOS where both declare them) and it is at most half
the target's size. Draft-only architectures (EAGLE3, DFlash) are offered when their
vocabulary matches or they carry none. Same-family drafts come first, then smallest first.
The LoRA picker lists only adapters of the base's architecture. All pickers come from one
table in the editor (setting, prompts, finder, how a pick combines with the field).

Settings' tuning guide model is a drop-down of the served names of chat presets
(`gateway.chat_sections`, sharing the gateway's section naming), plus Off and the configured
name when no preset serves it.

The Devices field gets a picker of the host's GPUs plus "none", also in the default profile:
a GPU is appended (refused when already listed), "none" replaces the list. Each picker
supplies its own options and how a pick combines with the field.

Bin dir (Settings and the onboarding llama.cpp step) keeps its text box and gains a
`LlamaDirSelect` of the folders `onboarding.llama_dirs` finds: the configured folder,
llamactl's install, the `~/llama.cpp` source build and `PATH`, each once. Only file existence
is checked. `locate_llama` is the first of them without the source build. A pick writes the
input, so its own validation and version read run.

## 25. Discover: What's new (phase 52)

Discover's "What's new?" button (`n`) opens the `WhatsNew` modal: new Hugging Face repos that an
enabled engine can serve and whose files fit this host. `whatsnew.py` is the core (no Textual),
`screens/whats_new.py` the modal.

- **Feeds** are tabs, each a Hub ordering (descending): *Updated* (`lastModified`, shown first),
  *Uploaded* (`createdAt`) and *Trending* (`trendingScore`). A tab loads the first time it shows;
  a failed load retries on the next visit.
- **Sources** map engine families to the repos they serve: a Hub filter tag plus the accepted
  `pipeline_tag` values ("" accepts repos without one). The first source is GGUF text (tag
  `gguf`; text generation, image-text-to-text, embedding and ranking pipelines) for llama.cpp,
  ik_llama.cpp, KoboldCpp and Ollama. Image (sd.cpp) and audio (whisper.cpp, audio.cpp) engines
  get their own entries later. A source is fetched when any of its engines is enabled
  (`enabled_engines`: config blocks with `enabled`, plus llama.cpp unless its block disables it);
  with none, the modal says which engines have a feed.
- **Fit**: `hf.latest` lists `FETCH` (40) repos per source; each repo's files are listed
  (`hf.list_gguf`, `WORKERS` at once) and judged weights only by `discover.rank_files`,
  skipping projectors and vocab stubs (`library.is_model_file`). A repo stays when a file's
  verdict is not `NO`; its best file is the largest fully on GPU, else the largest that fits.
  A repo whose file listing fails is dropped, not the feed.
- **Architecture**: a repo whose `gguf.architecture` the support check calls `not_llm`
  (projector, draft, audio) or `unsupported` is dropped before its files are listed; `update`
  stays, marked red as in Discover.
- **Rows**: repo (gated marked, long names cut), fit verdict (★ when all on GPU), best file,
  size, params, arch, date (created for Uploaded, else updated), downloads, likes; the fit comes
  first so a narrow terminal still shows it. The modal opens only once the host is detected.
- **Pick**: Enter (or "Open in Discover") closes the modal, fills Discover's repo list with the
  tab's repos, moves to the picked one and lists its files, so the best-fit marker, the
  architecture confirmation and the download flow are Discover's own.

## 26. llamactl-agent (phase 53)

A focused assistant in the TUI that works only on llamactl: it runs llamactl commands through
typed tools, searches the web and GitHub / PyPI / Hugging Face for engine, source and model
information, and fixes problems such as "the engine does not support the inkling-loop
architecture" by diagnosing, proposing the exact fix and running it once approved.

**Placement.** A full-screen view with its own nav tab; `Ctrl+A` jumps to it from anywhere
(checked against existing bindings and text inputs). Failures that name a fixable cause
(failed download or load, unsupported architecture, tune failure) show an **Ask agent**
button that opens the tab with the error pre-filled. TUI only; no CLI form in the first
versions.

**Model.** Settings has an **Agent model** select listing the chat presets, like the tuning
guide's; `agent.model` is stored in the config and empty means the agent is off. The agent
talks to the gateway with native OpenAI tool calls when the preset supports them and falls
back to a strict JSON action format (parsed by llamactl, malformed output retried) when it
does not. Local models may read everything llamactl knows (config, host, engines, logs, tune
and download history, the bundled docs, the current screen and last error), except that API
keys and tokens are masked.

**Tools.** Typed tools wrap the CLI's own code paths, each marked read-only or changing in a
table, so the approval rules are enforced by code and not by the model:

- Read-only, run freely: hw, ls, plan, ps, stats, engines, config get, logs, docs, source and
  release lookups (PyPI JSON, GitHub API: releases, issues, PRs, code search), Hugging Face
  model cards, `config.json` architectures and file lists, and web search plus page fetch.
- Changing, always shown with the exact command and waiting for **Approve**: download, engine
  install / update / switch, config and preset edits (with a before / after diff), load,
  unload, stop and tune.
- Irreparable, needing a second confirmation (a second button, or typing the name): deleting
  model files or folders; deleting presets, stacks or sessions; uninstalling or replacing an
  engine build, including `llamactl update`; bulk config overwrites; and a download larger
  than the **Agent large download** setting (default 20 GB) or one that would leave under 10%
  of the disk free.

**Web.** No new dependencies: standard-library HTTP. General search uses keyless DuckDuckGo
HTML, or a SearXNG URL set in Settings. Fetched web, issue and page text is shown to the
model as untrusted data; since every change needs approval, a hostile page cannot act by
itself. Searches carry only what the model writes, shown on the tool card.

**Find models.** The agent searches Hugging Face for the request first (task, size, language,
license), then tags each result with the existing fit verdict for this host (VRAM, RAM,
headroom, engine support). Results are not dropped: a slow but smart model that fits at
about 8 tok/s is a valid answer. A pick becomes a download proposal that shows the file,
quant, size and free disk.

**Bounds.** A step cap per request (default 12 tool calls) stops and asks to continue; Stop
and Esc cancel the model call or running command; the system prompt confines it to llamactl,
its engines, models and the host.

**Conversation.** Sessions are saved under the state directory and can be reopened or cleared.
Each tool call is a collapsible card (command, output, approved / denied); the answer is plain
text in the reader's soft, narrow column. Long outputs open in the reader modal.

**Disclaimer.** Every time the tab opens a modal lists the standard risks (it can run commands
and change your setup, models make mistakes, web text is untrusted, nothing irreparable runs
without a second confirmation). It ends with the developer's note about trusting AI as much
as his dog around an unattended bag of treats, and a small line with the open count:
"you've seen this disclaimer {n} times. Have you ever read it fully?". The counter is kept in
the config.

**Status.** Phase C is implemented: any failure shown by `App.fail` reveals an "Ask agent" button in the status bar for a minute, and `Ctrl+A` (or the button) opens the agent tab with "This failed: ... how do I fix it?" in the input, ready to send. `Ctrl+A` does nothing under a dialog, and inside a text field it keeps its editing meaning (line start). Phase B is implemented too: `AgentLoop` asks `approve` for every CHANGE call and `confirm` (type the target's name) on top for IRREPARABLE ones, in the loop and not in the prompt; a download is escalated to irreparable above `agent.large_download_gb` or when under 10% of the disk would stay free. Changing tools live in `agent/changes.py`; engine and update tools run the real CLI with `--yes` and then reload the config. `delete_model` opens the existing delete review, and `tune_model` opens the tune screen, so the user still runs and accepts those. Bulk config overwrite does not exist as a tool (one setting per call). Phase A is implemented: the tab is view 7 (key `7`), the config block is `agent` (model, searxng_url, github_token, large_download_gb, opened), and the code lives in `llamactl/agent/` and `views/agent.py`.

**Phases.** A: the tab, the Settings model select, chat with tool cards and saved sessions,
read-only CLI tools, GitHub / PyPI / Hugging Face tools, web search and model finding, the
disclaimer. B: the approval flow with the changing tools and the second confirmation, and the
download threshold setting. C: Ask agent buttons and `Ctrl+A`.

## 27. Local web view

**Status:** launch scope, visual direction, and loopback-only administration approved;
implementation is tracked in the [web view plan](web-view-plan.md). On 2026-12-06 the owner
added Discover, Usage, Hardware and read-only Engines to the first release. Add a browser interface for administering this machine's llamactl instance, not a model chat client. The web
view should share the Python core with the TUI and CLI rather than parse CLI output or duplicate
planning, tuning, or serving rules. Start it explicitly (proposed: `llamactl web`); existing
commands, the default TUI, and inference client URLs stay unchanged.

### Launch scope

| Area | First release | Follow-up |
|---|---|---|
| Overview and Usage | Live gateway and session status, hardware and memory headroom, loaded models, request/token/error trends, endpoint copy; Usage grouped as `llamactl stats` | Longer live hardware history |
| Models | Searchable library with fit per purpose (as `llamactl ls`), plan explanations, typed preset editing (memory, sampling, server fields; no raw flags, paths or binds) and activation, guided tuning with progress, cancel, and workload comparisons | Adapter management and model-file deletion |
| Serving | Gateway start/stop, per-model load/unload, standalone start/stop, structured gateway request diagnostics and connection details | Attaching unmanaged sessions; raw process-log viewing remains in the CLI/TUI |
| First run and Settings | Reuse existing state; offer setup for engine path, model folders, and default intent; edit basic local serving settings | Credential editing and advanced settings |
| Discover (2026-12-06) | Hugging Face search and feeds, weights-only fit per file, one managed download into the first model folder with progress and cancel; the token stays server-side | Token editing and "What's new?" fit filtering |
| Stacks | Co-residency estimates, reviewed saves, gateway scope selection, member tuning | — |
| Hardware and Engines | Read-only `llamactl hw` and `llamactl engines` reports | Engine install, update, enable/disable and keys |
| Agent | Existing CLI/TUI workflow remains available | Evaluate the management agent separately |

This is a staged path to feature parity, not a promise that every CLI subcommand or TUI action
ships in the first web release. Do not add a model chat screen or a browser shell.
Pages share a server-rendered sidebar (navigation plus live gateway and memory status) and
one local script module for requests, formatting, confirmations and charts.

### Visual direction

Use the dark [Signal](../design-concepts/a4_signal_first_run.svg) palette and the
[Ops Deck](../design-concepts/a_ops_deck_wide.svg) hierarchy as references: a persistent
connection/status strip, compact summary cards, and detail views for models and serving. Lead
the overview with gateway and loaded-model status; put hardware and throughput charts below.
On narrow screens, collapse navigation and stack cards before detail tables. Use live charts where
there is useful variation, with visible units, a text summary, and explicit stale/offline states.
Color supports state labels rather than replacing them. Respect reduced-motion preferences and
keep controls keyboard-accessible, with visible focus and no focus jumps on refresh.

### Administration boundary

Bind the web management listener to loopback only in the first release, separately from the
inference gateway; gateway LAN settings must not expose the web view. Ship assets locally without
new runtime dependencies or external asset requests. Before exposing management actions, verify
expected Host and Origin, require a per-session request token for mutations, keep GET read-only,
and keep credentials out of browser responses and logs. Use explicit, typed actions rather than
arbitrary command execution. Confirm actions that interrupt service and identify the affected target.

### Acceptance criteria

- A packaged install can open the overview without external assets. It works against both a clean
  state directory and existing state; starting the web view alone does not start inference.
- Dashboard snapshots report data freshness and distinguish unavailable data from zero. Background
  refresh does not overwrite form edits or move keyboard focus.
- A user can choose a model and purpose, review an explained plan, tune, compare results, and
  explicitly accept or keep the saved preset. Cancellation or rejection does not replace the
  preset; accepted settings retain the existing next-load behavior.
- A user can start the gateway, load and unload a model, inspect recent gateway request statuses
  and timings, and copy its client URL. The UI distinguishes saved settings from running settings.
- Tests use a scratch `LLAMACTL_HOME` and fake engine services, cover management request protections
  and core workflows, and leave CLI/TUI behavior unchanged. Verify the packaged assets and exercise
  keyboard navigation and narrow layouts in a browser before release.
