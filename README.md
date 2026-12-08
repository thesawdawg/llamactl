# llamactl

A server manager for [llama.cpp](https://github.com/ggml-org/llama.cpp), with a terminal UI
and a headless command line over the same core. You pick what a model is for, llamactl works
out settings for your hardware, and serves models through one gateway with OpenAI-compatible
APIs and native System One decisions for compatible clients.

llamactl does not include a chat client. It starts and manages servers; use any client that
speaks the OpenAI API to talk to them.

How it works:

1. **Plan.** You choose an intent (chat, agent, context, speed, api, embed, decision,
   decision-context). The planner
   estimates context size, KV cache type, GPU offload and threads from the model's GGUF header
   and the devices llama.cpp reports (`llama-server --list-devices`, so any backend it
   supports). Each setting comes with a one-line reason.
2. **Tune (optional).** Guided tuning tests candidates against goals saved for that model and
   purpose. It compares the best candidate with the saved preset before offering to save it;
   saved settings apply on the next load. Measurements also correct later estimates on this
   machine.
3. **Serve.** Models are served by one `llama-server` in router mode (the gateway). Each model
   loads on demand. Standalone servers on their own port are also available.

## Requirements

- Python 3.11 or newer (CI covers 3.11 to 3.14; development uses 3.14).
- A llama.cpp build whose `llama-server` supports router mode (`--models-preset`,
  `--models-max`) and `--list-devices`. llamactl is checked against 0.5.0-dev (commit
  `5fc4f3c`). llamactl does not download llama.cpp; `llamactl update` pulls and rebuilds
  a checkout you already have.
- Linux is the main target. macOS is best effort.

## Install

The PyPI package is named `llama-tui`; the command and the Python module are `llamactl`.

```bash
uv tool install llama-tui
llamactl
```

Or with pip in a virtual environment: `python -m pip install llama-tui`.

On Android in Termux, `pkg install python python-pip llama-cpp` supplies Python and
`llama-server`. Install llamactl in a virtual environment, then run `llamactl hw` to
check CPU, RAM, and the devices your `llama-server --list-devices` reports. A fresh
configuration uses the `llama-server` on `PATH`. For an existing configuration, pick
its folder under **Detected** in the TUI's **Settings → Bin dir**.

If automatic detection misses Android, launch the TUI with `llamactl --termux`.
The flag applies Android hardware handling for that run and uses your regular llamactl
settings. Android serving optimizations still follow your saved opt-in preference.

### Android serving and tuning

If gateway startup reports `subprocess is not enabled on this build`, serve a model
with **Standalone** (`s` in Models) or `llamactl serve MODEL --standalone`. This uses
the selected GGUF and preset on its own port. The TUI offers this choice when serving
a model through a build without router support.

The multi-model gateway requires a build with `LLAMA_SUBPROCESS=ON`. The
[Termux package recipe](https://github.com/termux/termux-packages/blob/master/packages/llama-cpp/build.sh)
enables it. If you use that package, select its `llama-server` under **Settings → Detected builds**.

Hardware discovery runs in read-only `llamactl hw --json`. Use the configured
`llama-server --list-devices` to check which Vulkan, OpenCL or Hexagon devices that
build exposes. Termux packages Vulkan and OpenCL as `llama-cpp-backend-vulkan` and
`llama-cpp-backend-opencl` for supported devices.

Android optimizations start off. The TUI setup wizard identifies Android on its **Hardware**
step. Select **Enable Android optimizations** and finish setup to save your choice. You can
also opt in from TUI Settings or with `llamactl config android.optimize=true`.
This gives new chat and speed presets a 4K context ceiling and a
smaller default microbatch, adds phone-aware thread candidates, and checks live
shared RAM before serving. Saved presets keep their context, cache and thread
settings until you save a plan or accept a tune. Use `android.optimize=false` to
turn the policy off. Restart a running gateway to apply either change to its
admission checks.

For a single resident model that releases its memory after two idle minutes, explicitly
set `llamactl config gateway.models_max=1 gateway.sleep_idle=120`. Compare CPU and
accelerator presets with the same model and context. `llamactl tune MODEL --for speed --cpu-only --run`
benchmarks the CPU draft without accepting it. For an accelerator, use the exact listed ID.

```bash
llamactl tune MODEL --for speed --run --set device=DEVICE_ID --set cpu_only=false \
  --set gpu_layers=all --set tensor_split= --keep-placement
```

Choose a candidate to save only after reviewing the measured results.

To run from a source checkout:

```bash
uv sync --extra dev
.venv/bin/python -m llamactl            # the TUI
.venv/bin/python -m llamactl ls         # any subcommand
.venv/bin/pytest -q                     # tests
```

## Local web view

Run `llamactl web` and open <http://127.0.0.1:8765/>. The listener is loopback-only whatever
the inference gateway's bind settings, starts no inference by itself, and stops with Ctrl+C.
Running `llamactl` without arguments still opens the TUI. A sidebar shows the gateway state
and memory use on every page:

- **Overview**: gateway status and copyable endpoint, loaded models, memory headroom with
  short history, and the last 30 minutes of recorded gateway traffic.
- **Serving**: start and stop the gateway, load or unload each listed model, apply saved
  model definitions, start a loopback-only standalone server from a saved preset, stop
  managed sessions, and see recent request statuses and timings. Raw process logs stay in
  `llamactl logs` and the TUI.
- **Usage**: the `llamactl stats` numbers by model, user, day, endpoint or engine over 24 hours,
  7 or 30 days, or all history, with daily request and token charts.
- **Library**: every local GGUF with size, quant, fit per purpose and presets (as in
  `llamactl ls`); an explained plan per purpose; preset editing for memory, sampling and
  server fields (no raw flags, paths or binds) and activation for the next load; MoE trace
  viewing; and **guided tuning** with editable goals (speed floors, context ceiling, workload
  suite and stretch tiers), progress, cancel and a baseline/candidate comparison. Nothing is
  saved unless you accept a candidate; accepting also saves the goals.
- **Discover**: search Hugging Face or browse trending, updated and new GGUF repos, see a
  weights-only fit for each file, and download one (all shards) into the first model folder,
  with progress and cancel. The token comes from `HF_TOKEN` or the TUI's saved token and is
  never sent to the browser.
- **Stacks**: estimate whether an Agent-purpose text model and a System One model fit
  together, save a reviewed estimate, select it to scope the gateway's model definitions,
  and tune each member with its partner's memory reserved.
- **Hardware** and **Engines**: the `llamactl hw` and `llamactl engines` reports. Install,
  update, enable and key engines from the CLI or TUI.
- **Settings**: first-run setup and basic settings (llama-server folder, model folders,
  default purpose, gateway port, metrics). Saving restarts nothing; bind addresses and API
  keys stay in the CLI or TUI.

Every change asks for a per-session token tied to an HttpOnly cookie, and actions that
interrupt clients ask for confirmation first.

## First run

`llamactl` with no arguments opens the TUI. On the first run a five-step setup opens:

1. **llama.cpp.** It looks in the configured folder (default `~/llama.cpp/build/bin`), then
   for `llama-server` on `PATH`, and shows the build. You can enter another folder, or pick
   one under **Detected**: every `llama-server` folder found (the configured one, llamactl's
   own install, a `~/llama.cpp` source build, `PATH`). Settings' **Bin dir** has the same list.
2. **Hardware.** Devices, RAM, CPU, and a sentence on the largest model file that fits.
3. **Models.** The folders to scan for `.gguf` files (default `~/models`). With no models
   found, "Find a model" opens Discover.
4. **Purpose.** The intent you will use most (it becomes the default) and, optionally, a first
   model.
5. **Finish.** Optionally tune the model now, start the gateway, and make it reachable from
   other machines (off by default; see [Serving on your network](#serving-on-your-network)).
   The endpoint URL, model name and a `curl` command are shown at the end.

Every step can be skipped. "Run setup again" in Settings repeats it.

## Intents

An intent states what the model is for. Context sizes are per slot.

| Intent | For | Context (min / target / max) | Slots | Notes |
|--------|-----|------------------------------|-------|-------|
| `chat` | interactive chat frontends | 8k / 16k / 32k | 1 | q8_0 KV cache only if needed; stays on the GPU |
| `agent` | coding agents and tool harnesses | 32k / 64k / 128k | 1 | prefers q8_0 KV cache; may spill to CPU; prompt cache reuse (256) |
| `context` | the largest usable window | 32k / trained / trained | 1 | prefers q8_0 KV cache; may spill to CPU |
| `speed` | highest tokens per second | 4k / 8k / 16k | 1 | f16 KV cache only; stays on the GPU |
| `api` | several concurrent clients | 4k / 8k / 16k | 4 | q8_0 KV cache only if needed; stays on the GPU; metrics on |
| `embed` | embedding models | trained | 4 | embeddings-only server; f16 KV cache only |
| `decision` | native System One routing/classification | 512 / 2k / 4k | 1 | 500 ms request-latency budget; f16 KV; avoid CPU spill |
| `decision-context` | decisions over larger state/schemas | 1k / 8k / 16k | 1 | 2,000 ms latency budget; f16 KV; avoid CPU spill |

The two decision purposes apply to models with native GGUF `*.decision.type` metadata
(also recognized by the `clef` architecture). They use `/v1/systemone`. `embed` applies
to other models declaring a pooling type; text-generation intents apply to the rest.
A model can hold several presets (one per intent, plus edited
ones); one is active.

## Guided tuning

### Decision / System One models

Clef-Flash returns typed choices/probabilities without generating output tokens. The
decision profiles therefore disable output TPS goals and use an editable **maximum request
latency in milliseconds**, plus an optional input-throughput floor. Zero disables the latency
limit. Each profile searches for the largest tested context satisfying these limits; at equal
context it prefers lower latency. This is a constrained context search, not an exhaustive
latency, thread, batch or accuracy optimization.

Decision profiles default to Full so latency is checked near the requested context ceiling.
Quick measures a short request; Normal adds a ~2k request; Full checks 5/25/50/75/95% of the
configured context. State lengths account for measured schema overhead. Every workload uses
one four-option choice and one active request, discards a native warmup, and records the
median latency of three requests. Input tokens come from API usage; throughput includes the
decision head and local HTTP overhead. Requests vary their state prefix to avoid identical
state-cache hits; causal heads can still reuse template tokens. There are no text-completion
requests or cached-prefix priming. Workload reports show actual input lengths and latency;
Quick/Normal do not validate the whole context. These synthetic text probes do not measure
accuracy, confidence calibration, question/option scaling, multimodal input or concurrency.

Clef requires the entire state **and question/options schema** in one physical microbatch.
Plans size both `batch_size` and `ubatch_size` for the request context. Tune setup lets these
sizes follow context or remain fixed (`--keep-batches`); the first trial always uses the
reviewed settings exactly. Increasing microbatch size also raises working memory. Edit
`threads_batch` for CPU input processing and keep the normal CPU-only control when testing
edge deployments. Sampling settings do not control native decision probabilities.

The local Clef-Flash GGUF reports 262,144 context tokens; the publisher's encoder defaults to
16,384. The `decision-context` starting ceiling is 16,384, editable up to the GGUF limit.
Neither metadata nor a performance pass establishes decision quality at extended lengths.
Native serving needs a compatible llama.cpp build with `/v1/systemone`; the existing
architecture check still applies. See the [publisher model card](https://huggingface.co/Cloudflare/clef-flash)
and [llama.cpp System One contract](https://github.com/ggml-org/llama.cpp/tree/master/tools/server#typesafe-compatible-api-endpoints).

```bash
llamactl tune Cloudflare_clef-flash-Q8_0 --for decision --run \
  --max-latency-ms 500 --benchmark full
llamactl tune Cloudflare_clef-flash-Q8_0 --for decision-context --cpu-only --run \
  --max-context 8192 --max-latency-ms 2000 --set threads_batch=6
```

### How tuning improves memory estimates

Home shows a compact hardware summary: memory usage, CPU capacity and the available
calibration count. Select **Details (h)** to open the full snapshot, organized into
**Resources**, **Memory estimates** and **Runtime** tabs. The memory tab explains each
evidence group and its limits; Runtime includes the full build/path and WSL advice with a
copy button when available. Press **Esc**, **h**, or **Close** to return to Home.

The hardware summary's **Memory calibration** counts usable **candidate measurements**, not
whole tuning runs. Completed measurements remain evidence even when you keep the saved
preset. Failed benchmarks, hybrid GPU/CPU placement and invalid allocations do not train the
correction. CPU-only RAM, GPU VRAM, text generation, native decisions and embeddings have
separate evidence groups. This estimates memory fit; it does not predict TPS or decision latency.

Plans prefer the same model revision with comparable cache precision, slots, batch/context
size and memory settings, then matching architecture, then a backend fallback. Known device
or llama.cpp build mismatches are excluded. New trials capture an execution-hardware digest
and raw component estimates. Older history is retained as an explicitly labelled
**legacy/unverified** fallback; verified evidence takes precedence within each scope.
Backend/architecture fallbacks take a median per model revision before taking the median
across models, so repeatedly tuning one model cannot dominate other models' evidence.

Where allocation logs are available, attention KV and working buffers are corrected
separately (bounded to 0.25–4× their raw component estimate). The remaining memory multiplier
is calculated **after** those component corrections and remains bounded to 0.8–1.5×, so the
same discrepancy is not applied twice. History always stores raw estimates to avoid learning
from its own corrected outputs. CPU/device buffers are kept separate and missing log values
remain unknown. Budget details show the selected scope, corrections and measurement/model
counts; sparse evidence is labelled limited. Hardware-panel numbers are backend summaries;
a particular model's correction can differ.

Measurements use execution-memory availability snapshots, so unrelated processes and CPU
file caching can affect observations. These corrections remain estimates, with existing
headroom and explicit real-workload tuning still relevant.

### Text-generation models

Each model/purpose preset can have its own context ceiling and throughput goals. The default
minimum is 20 effective output tokens/s; optional input-processing and output-generation
floors can be set as well. Effective output speed is measured per turn: the generated tokens
over the time a real turn takes — its new input processing plus generation, with the
conversation prefix served from the KV cache like a real client's. A warmup request runs
before measuring, and a workload whose result lands near a floor is sampled three times; the
median counts.

Tuning searches for the largest context that meets the enabled goals. It increases context;
a failing trial bounds the search — memory failures first try more modest memory layouts at
the same context, then the context is bisected against the largest proven pass until the gap
is within ~5%. Placement at each probed context uses the VRAM the earlier trials actually
measured. Every required workload must pass; if the trial budget ends first, the result is
reported as the best tested candidate, not a proven maximum. Benchmark levels are:

- **Quick:** a ~2k cold turn.
- **Normal:** Quick plus a turn at ~25k occupancy: a cached ~23k prefix plus ~2k of new
  input. If the context is too small, the reduced workload is labelled in the results.
- **Full:** 5%, 25%, 50%, 75% and 95% context occupancy, with the final 5% reserved for
  harness compaction. An occupancy above ~2k is measured as a cached prefix plus a ~2k
  turn delta.

**Choosing a speed goal:** output-generation TPS is the speed while tokens are generated.
Effective turn output TPS includes processing the turn's new input, so the same model can
generate at 30 TPS but deliver only 15 effective TPS on a turn with substantial new input.
For an 18 TPS streaming-speed goal, set the optional output-generation floor to 18; set the
effective floor to 0 if you want only the streaming constraint. The existing default remains
20 effective TPS. Server timing excludes model loading, separate prefix priming, and client
overhead; it is not a measurement of time to first token.

The model workspace shows the resolved ceiling and offers **Use GGUF limit**. A context goal
of 0 inherits the purpose ceiling (for example, Chat stops at 32,768), which can be below the
GGUF limit. Context includes input, history, tools and output. GGUF values and source URLs
are metadata, not a verified model-card maximum: publisher extensions may require additional
RoPE settings. Unknown metadata is labelled unknown; its 262,144-token search fallback does
not establish model capability. Unsaved workspace goals carry into Advanced's Apply plan.

**Optimal settings** (a button in the model settings form) opens a short walkthrough: the largest
context that keeps generation at or above a floor (11.5 tok/s by default, editable in the dialog),
then the KV cache, where the model runs, the microbatch and the expected speed, each with its
reason. The speed is *measured* when one of your tunes used the same placement, otherwise an
*estimate* from how much of the model is read from RAM instead of VRAM (tune to confirm it).
**Apply** fills the form; you still review and save. A KV cache type you chose below q8_0 is kept.

Saved measurements retain their benchmark level, actual token counts, repetitions and number
of active requests. Quick/Normal do not establish speed throughout a larger allocated window.
Full checks high-occupancy turns; all current text benchmarks use one active request and
normally 128 output tokens. They do not evaluate long-context accuracy, cold ingestion of a
large document, or concurrent-client throughput. Embeddings use a fixed-input benchmark;
vision and reranking need separate task-specific performance checks.

Memory estimates now retain per-layer GGUF metadata. Hybrid models allocate KV only on
attention layers plus recurrent state; known sliding-window patterns cap window buffers;
shared-KV layers reuse storage. Explicit MLA metadata uses the stored K-only latent row.
Unknown/incomplete layouts retain a labelled generic estimate. Tune records logged KV buffer
sizes and later plans warn when a measured layout differed from its estimate by more than
20%. These remain estimates: build-specific padding, checkpoints, projectors and other
processes can affect actual usage.

Results show the saved preset beside the candidate. Saving queues the candidate for the next
load. A running model keeps its current launch settings and is not interrupted; the UI reports
the current running snapshot separately from saved changes pending the next load. The gateway
polls router state to detect when a model has stopped before applying pending settings. An
external on-demand load racing that poll can still use the old definition.

## Attach a LoRA to a llama.cpp preset

Use the base model's alias or file stem in every command. `adapters` lists the selected
preset's attachments and the local GGUF LoRAs in your model directories. Choose a LoRA
trained for your exact base checkpoint. The architecture check catches some mismatches,
and llama.cpp checks tensor compatibility when it loads the pair.

```bash
llamactl adapters Qwen3.8
llamactl adapters Qwen3.8 --for chat --set ~/models/Qwen3.8-27B-pi-lora-F16.gguf
llamactl serve Qwen3.8 --for chat
llamactl adapters Qwen3.8 --for chat --clear
```

`--set` replaces the preset's entire list. Supply several paths in order to combine adapters.
Append `:0.75` to a path to change its strength. The default scale is 1. Quote paths
containing spaces. A separate intent preset can keep a base-only configuration.
For a loaded gateway model, unload its served name and serve again to apply an edit.
For a standalone server, stop it and serve again.

In Models, open the base model’s preset editor and expand **Server & API**. Choose
**Add a local LoRA adapter**, or enter a path in **LoRA adapters**. Review the command
preview before saving. Clearing the field detaches all adapters from that preset.
Memory estimates currently cover the base model. Use tuning to measure an adapted preset.

The LoRA list holds only adapters made for the model's architecture.

A vision or audio model takes a projector (mmproj) the same way: under **mmproj**, choose
**Choose a local projector**. The list holds the local projectors whose output width matches
the model, marked ★ when they carry the model's name (shipped with it). Picking one replaces
the field; clear the field to load the model text-only.

Under **Devices** (Memory & offload), **Add a device** appends one of the detected GPUs to the
list; the order sets which device gets the first share of a split. "none" keeps everything on
the CPU.

For speculative decoding, **Choose a local draft model** under **Draft model** lists local
text models that share the model's vocabulary and are at most half its size, same family (★)
first, then smallest first. EAGLE3 and DFlash drafts are tagged "draft-only". llama.cpp still
compares the token lists when it loads the pair.

## Command line

Models are named by alias, file stem or unique substring. The alias is the lower-cased file
stem. Commands that print data accept `--json`. Exit codes: 0 success, 1 runtime failure,
2 usage error or unknown/ambiguous model.

| Command | Does |
|---------|------|
| `llamactl hw` | devices, RAM, CPU, calibration and the llama.cpp build |
| `llamactl ls [--kind K] [--engine E]` | models with the plan per intent and their presets (the model hub) |
| `llamactl adapters MODEL [--for INTENT] [--set FILE[:SCALE] ... \| --clear]` | inspect, replace or remove a preset’s local GGUF LoRAs |
| `llamactl plan MODEL [--for INTENT] [--all] [--save [--force]]` | show the plan and reasons; changes nothing unless `--save` |
| `llamactl tune MODEL [--for INTENT] [--trials N] [--cpu-only] [--force] [--min-effective-tps TPS] [--min-prompt-tps TPS] [--min-gen-tps TPS] [--max-context TOKENS] [--benchmark {quick,normal,full}] [--set KEY=VALUE] [--keep-cache] [--keep-placement] [--keep-threads] [--guide \| --no-guide] [--run] [--yes]` | measure and compare a candidate; save it after acceptance |
| `llamactl serve MODEL [--for INTENT] [--engine E] [--standalone [--port P]] [--lan \| --host ADDR] [--no-wait] [--no-activate]` | create a preset if missing, then serve it |
| `llamactl up [--lan \| --host ADDR] [--foreground]` / `llamactl down` | start / stop the gateway; `--foreground` runs it as this process (containers, service managers) |
| `llamactl apply MANIFEST [--pull] [--prune] [--force] [--dir FOLDER]` | serve the models a TOML manifest lists, planned for this host; `--pull` downloads missing files from Hugging Face |
| `llamactl config [KEY=VALUE ...] [--new-api-key]` | show or change the gateway and planning settings |
| `llamactl ps` | gateway models and standalone servers with state, CPU, RAM and VRAM |
| `llamactl stats [--since DAYS] [--by user\|model\|day\|endpoint\|engine]` | request usage the gateway recorded (tokens per user, model, day, endpoint or engine) |
| `llamactl engines [--json]` / `engines enable\|disable NAME` / `engines key NAME [--clear]` | detected inference engines and their stored API keys |
| `llamactl stack [--model M] [--decision M] [--intent I] [--decision-intent I] [--trials N] [--benchmark L] [--save NAME] [--use NAME \| --off \| --presets] [--run \| --yes]` | pick an LLM and a System One model that stay loaded together; save and run them as stack presets |
| `llamactl load NAME` / `llamactl unload NAME` | load / unload a model in the gateway |
| `llamactl stop [NAME \| --all]` | stop standalone servers (never the gateway) |
| `llamactl logs NAME [-f] [-n LINES]` | print or follow a log; `NAME` is `gateway` or a server |
| `llamactl update [--check] [-y] [--only {llamactl,llama.cpp}]` | report, then pull and rebuild llamactl and llama.cpp |

Examples:

```bash
llamactl hw                           # what llama.cpp can offload to
llamactl ls                           # what fits, per intent
llamactl plan qwen3-8b --for agent    # settings and the reason for each
llamactl plan qwen3-8b --all          # compare every applicable intent
llamactl tune qwen3-8b --for agent    # measure and compare a candidate
llamactl tune qwen3-8b --for agent --max-context 65536 --benchmark normal
llamactl tune qwen3-8b --for agent --yes  # accept the candidate for the next load
llamactl serve qwen3-8b --for agent   # start the gateway if needed, load the model
llamactl serve qwen3-8b --for speed --no-activate   # also served as qwen3-8b@speed
llamactl serve qwen3-8b --standalone --port 8090    # own server, not the gateway
llamactl up --lan                     # gateway on the local network, this start only
llamactl config gateway.host=lan --new-api-key      # make that permanent, with a key
llamactl ps
llamactl logs gateway -f
llamactl down
```

`hw`, `ls`, `plan` (without `--save`), `ps`, `logs` and `config` without arguments never write
state. `ps` samples CPU over half a second and shows each server's RAM and VRAM; a `~` marks
memory the GPU driver does not report per process (a tuned measurement or an estimate instead).
`tune` runs up to 10 trials by default (MoE models 13), prints one line per trial to stderr, and compares the
candidate with a fresh measurement of the reviewed starting profile. The first launch counts
as a baseline within the trial budget; identical profiles are not launched twice. Interactive
runs print all starting settings and ask for launch confirmation. Headless/JSON runs require
`--run` to benchmark without saving, or `--yes` to launch and accept a successful candidate.
Ctrl-C stops the running trial and keeps the trials so far.

`--set KEY=VALUE` can override any model setting for this draft, using the schema keys shown
in the setup output. Repeat it for additional parameters. `--keep-cache`, `--keep-placement`
and `--keep-threads` hold those groups at the reviewed values. A preset whose KV cache is
below q8_0 (for example `q4_0`) is kept automatically, since the tuner only tries f16 and q8_0. For Inkling 2 models the pre-flight also warns when the reviewed context and `ubatch_size` need a larger attention buffer than the GPU has, and the tuner picks a fitting `ubatch_size`. Context is searched up to the
goal; slots, batch sizes and other unrelated parameters remain fixed. For example:

```bash
llamactl tune qwen3-8b --for agent --run --set batch_size=512 --set threads=8 --keep-threads
```

Tuning uses the preset matching `--for`, even when another preset is the client default.
When that preset does not exist it starts with a plan from application defaults. Automatic
slots/context are resolved to explicit settings for review and repeatable measurement.
Conflicting extra-argument overrides must move into the corresponding typed setting fields.
Manual tensor overrides are supported with automatic placement disabled. Benchmark sampling
uses seed 42 and temperature 0; temporary servers use loopback, a temporary port, no API key
and no idle sleep. Reviewed sampling/network defaults are retained in the candidate.

### Experimental MoE routing traces

With an instrumented `llama-cli` that supports `LLAMA_MOE_TRACE`:

```sh
llamactl experts trace model.gguf --binary /path/to/llama-cli --output routing.bin
llamactl experts report routing.bin
```

Capture starts a separate inference process and requires enough free RAM and VRAM;
it does not unload served models. By default, expert weights stay on CPU. Use
`--cpu-moe N` to keep only the first N expert layers on CPU. For split GGUFs,
pass the first shard. The report shows observed routing counts, not a placement
recommendation.

In the TUI, open a MoE model’s **Tuning → Expert Usage**. To capture or refresh
calibration data, enter the instrumented binary path and a new trace path, then
choose **Capture new trace**. A successful run opens the new trace automatically;
existing traces are not overwritten.

### CPU-only tuning

Choose **CPU-only tuning (ignore available GPUs)** in Tune setup to test edge and decision
models on the CPU. It starts unchecked when GPUs are available, honors an existing CPU-only
preset, and is selected automatically on hosts without a GPU. The same setting is available
as **CPU-only execution** in the model parameter editor.

CPU-only runs use RAM for planning and preflight, exclude GPUs from placement searches, and
disable weight, KV, compute-operation, draft and projector offload. GPU placement controls are
disabled in Tune setup; CPU threads, batching, cache types, context and speed goals remain
editable. GPU memory is neither sampled nor used to accept a trial. Review the baseline,
then accept a result to retain CPU-only execution for serving that preset. These controls
use llama.cpp's [device and offload options](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp).

```bash
llamactl tune edge-model --cpu-only --run --min-effective-tps 0 --min-gen-tps 18 \
  --set threads=8 --keep-threads --benchmark quick
```

### Tuning guide

Point `guide.model` at any served model (`llamactl config guide.model=qwen-chat@chat`, or
pick one of your chat presets under **Tuning guide model** in Settings; decision and
embedding models are not offered, and a name set from the command line stays selectable) and tuning asks it once for starting settings before the
measured search begins. The guide sees the model metadata, hardware digest, draft profile and
goals, and that model's past tuning trials; it can look up the llamactl docs and
`llama-server --help` output while deciding. Its proposal — profile changes, goal changes, and
optionally llamactl settings — is validated against the same rules as the editors, shown with
its reasoning, and applies only to the settings you review before trials launch (global config
changes always ask first). Without a configured model or a running gateway the deterministic
search simply proceeds as before; `--no-guide` skips it for one run, `--guide` requires it.

Settings has a **Colour theme**: *Signal* (high contrast) or *Soft* (warm off-white text on a
lifted dark background, less glare for long reading). The reader modal keeps its text column
narrow (about 90 characters). The typeface itself belongs to your terminal.

A finished tune's summary and tables are long, so **Read result** (key `R`) opens them in a
full-width reader modal (Esc closes); the guide panel has the same **Read in full**.

The tune screen's **Ask tuning guide** button opens a guide panel docked above the
buttons: a spinner and a phase line count elapsed seconds while the call is in flight
(**Stop** cancels a hung one), a collapsible shows exactly what was sent to the model,
the transcript streams each reply and doc/flag lookup as it happens, and the proposal
lands with Apply and Discard. Pick a served model that is good at structured answers —
small ones tend to propose generic settings, and decision or embed models cannot answer
chat requests at all.

### Deleting model files

In **Models**, use **Delete selected model files…** or **Ctrl+Delete**. The model workspace
also has a **Delete model files…** button. This is separate from the existing Delete key,
which only removes a preset.

The review lists every file to be permanently deleted: the selected GGUF and its exact
matching split shards. Confirm **Delete model files permanently** to remove those files and
their saved model presets; Cancel leaves everything intact. Other quantizations, projectors,
draft models, directories and benchmark history remain. Symlink deletion removes only the
link, retaining the target. The displayed total is logical file size; reclaimed disk space
can differ for sparse or hard-linked files.

Unload known gateway instances and stop known standalone sessions using the model before
deleting it. Presets or application defaults that reference it as a draft/projector must be
edited first. Deletion stages the reviewed files and refreshes gateway definitions before
unlinking, restoring filenames if this preparation fails. The library and metadata cache
refresh after successful deletion. If an unlink fails partway through, the error reports
partial progress and any files needing recovery.

## Connecting a client

The gateway listens on `127.0.0.1:8080` by default. Change host, port and the API key in
Settings.

- **Base URL:** `http://127.0.0.1:8080/v1`
- **Model name:** the alias (`qwen3-8b`) for a model's active preset, or `alias@intent`
  (`qwen3-8b@agent`) for another preset. `llamactl ps` lists the names.
- **API key:** none by default. If one is set in Settings, send `Authorization: Bearer KEY`.
- A model that is not loaded is loaded when a request names it. With the default
  `models_max` of 1, loading a second model unloads the first. Idle models go to sleep (and
  free their memory) after 600 seconds; Settings changes this.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer YOUR_API_KEY' \
  -d '{"model": "qwen3-8b", "messages": [{"role": "user", "content": "Hello"}]}'
```

Leave out the `Authorization` header when no key is set. For an `embed` preset, call
`/v1/embeddings` with `{"model": ..., "input": ...}`. Home and Serving show a ready-made
`curl` command (`c` copies it).

A standalone server (`serve --standalone`) has its own URL, shown by `llamactl ps`, and
serves one model.

## llamactl-agent

(Not the *agent stack* below, which pairs an LLM with a System One model.) An assistant tab (`7`) that works only on llamactl. Choose a chat preset under **Settings >
Agent > Agent model** (the model must be loaded in the gateway), then ask things like "why does
inkling-2-mini say the engine does not support inkling-loop?". It reads your config, hardware,
engines, logs and tune history through typed tools, checks the architecture against your
llama.cpp build, searches llama.cpp releases and issues, PyPI, Hugging Face and the web, and
finds models for your request with a tag for how each file would run on this machine.

It can also change things, but never on its own: every change shows the exact command (and a
before/after diff for settings, or the size and free disk for a download) and waits for **Approve**.
Deleting a model or preset, removing an engine build, `llamactl update`, and downloads above the
**Large download** setting (or that would leave under 10% of the disk free) ask a second time, and
you must type the name to go ahead. Changes cover settings and preset values, load / unload / stop,
downloads, engine install / switch / enable, and opening the tune and delete screens (you run those
yourself). Engine installs and updates run `llamactl` itself and cannot be interrupted by Stop. Web text is
treated as untrusted data, API keys and tokens are masked, and every tool call is a collapsible
card. Conversations are saved and can be reopened from the list at the top. Each time the tab
opens it shows a disclaimer (with a counter). A step cap (12 tool calls) pauses a long
investigation; press **Continue** to go on and **Stop** to cancel.

After a failed download, load or tune, an **Ask agent** button appears in the status bar for a minute; it (or `Ctrl+A`, outside text fields) opens the agent tab with the error ready to send.

Settings under **Agent**: the model, an optional SearXNG address (otherwise DuckDuckGo), an
optional GitHub token and the large-download threshold used once changes arrive. Design:
[docs/agent/plan.md](docs/agent/plan.md).

## Agent stack

(Looking for the assistant tab? See [llamactl-agent](#llamactl-agent).)

The agent stack pairs a generative LLM with a System One (decision) model so both stay
loaded at once: the LLM generates, the small decision model answers typed routing and
classification questions through `/v1/systemone`. `llamactl stack` starts with
selection: it lists the LLM candidates, then the System One candidates (or "none"),
and `c` at either prompt compares the viable pairs — each planned with the other's
memory already reserved. A pair that cannot stay loaded together is explained with each
member's solo verdict, and you pick again. `--model`/`--decision` pre-answer the
prompts; non-interactive runs print the recommendation as before.

```bash
llamactl stack                    # pick interactively; `c` compares viable pairs
llamactl stack --save coding      # keep the picked pair as a named stack preset
llamactl stack --use coding       # run it: only its models are served
llamactl stack --off              # lift the restriction, serve every preset again
llamactl stack --presets          # list the saved stack presets
llamactl stack --yes              # tune both members and save the stack
llamactl stack --model qwen3-8b --intent agent --decision clef --run
```

`--run` benchmarks without saving; `--yes` tunes and saves: each member is measured on
the machine minus its partner's share, so the accepted profiles fit side by side.
Saving activates both presets, stores the pair under `stack` in the config and raises
`gateway.models_max` so the router keeps both resident. `--intent` chooses what the LLM
is tuned for (default `agent`); the System One side is `decision` or the larger-state
`decision-context`, recommended from the hardware unless `--decision-intent` forces it.
With no decision model in the library the stack is LLM-only.

A saved pair lives under `stacks` in the config. Running a preset activates its
members' presets and rewrites the gateway's preset file to the stack's models only —
the API serves nothing else until `--off`. In the TUI, Home's gateway card shows the
stack (marking the active preset) and `a` opens the same flow: pick a saved preset or
the members, compare viable pairs, then "Tune & save", "Save estimates", "Save preset"
or "Run".

## Request usage

The gateway records one line per forwarded request — who asked, the endpoint and model,
status, timings and the token counts llama.cpp reports — so `llamactl stats` can break
usage down per user, model, day or endpoint, and Home shows today's totals. Requests that
carry no identity are counted as `local` (this machine) or by their address. Standalone
servers are not proxied and are not recorded.

The user comes from upstream headers when a frontend sends them: Open-WebUI's
`X-OpenWebUI-User-*` headers (set `ENABLE_FORWARD_USER_INFO_HEADERS=true` there), generic
`X-Forwarded-User`-style proxy headers, then the OpenAI `user` request field. Token counts
come from llama.cpp's own `usage`/`timings` response objects; streamed responses report
them even when the client did not ask for `stream_options.include_usage`.

Three settings control what is captured (Settings view or `llamactl config`, applied live
without a gateway restart):

| Setting | Default | Effect |
|---|---|---|
| `gateway.metrics` | `true` | record forwarded requests at all |
| `gateway.metrics_users` | `true` | attribute requests to a user/peer; `false` counts them anonymously |
| `gateway.metrics_exclude` | `health` | comma-separated endpoint names (`chat`, `completion`, `embeddings`, `rerank`, `models`, `health`, `other`) or `/path-prefixes` never recorded — excluded routes still respond normally |

## Serving on your network

Everything listens on `127.0.0.1` (this machine only) until you change it. To serve chat
frontends or agents on other machines, the gateway has to listen on the network:

```bash
llamactl config gateway.host=lan --new-api-key   # save "listen on every interface" and a key
llamactl up                                      # (or: llamactl up --lan, for this start only)
```

`gateway.host` takes `local` (`127.0.0.1`), `lan` (`0.0.0.0`) or any other address. In the TUI
it is the "Listen on" choice in Settings (This machine, Local network, Custom address); under
it a line shows the URLs clients will use, a warning when there is no API key, and the Generate
button makes and copies a key. The setup's last step has a "Reachable from other machines"
checkbox that does the same. A standalone server's host has the same three choices in the
preset editor.

- **Client URLs.** A server listening on `0.0.0.0` is shown as one URL per address: loopback
  and each of this machine's LAN addresses (container bridges such as `docker0` and link-local
  `169.254.x.x` addresses are left out), for example `http://192.168.1.20:8080/v1`. Home,
  Serving, `up`, `serve`, `ps` (`urls` in `--json`) and the `curl` snippet show them; the snippet
  uses the first LAN URL. `0.0.0.0` is never shown as an address.
- **API key.** With no key, anyone who can reach the port can use the server and the models on
  it. Starting an exposed gateway or standalone server without a key prints a warning (and
  shows one in the TUI) but still starts. `llamactl config --new-api-key` makes a key, saves it
  and prints it once; `llamactl config` and the TUI never show it again. Clients send
  `Authorization: Bearer KEY`.
- **`--lan` and `--host ADDR`** on `up` and `serve` (mutually exclusive) apply to that start
  only and are never saved. If the gateway is already running with another bind they fail and
  tell you to run `llamactl down` first. `serve --standalone` takes the same flags for that
  server.
- **Changing the bind of a running gateway** needs `llamactl down` and `llamactl up`; saving
  the new host does not move a process that is already listening.
- **WSL2.** With the default NAT networking other machines cannot reach a server in WSL at all;
  use `networkingMode=mirrored` in `.wslconfig` or forward the port on Windows with
  `netsh interface portproxy`. With mirrored networking the Hyper-V firewall may still block
  inbound connections until a rule allows the port (`New-NetFirewallHyperVRule`, run in
  PowerShell as administrator). llamactl detects WSL and prints these notes next to an exposed
  bind in Settings, `up` and `config`.
- **Other firewalls.** llamactl does not touch the host firewall; open the port yourself if
  one is running.

`llamactl config` shows and changes `gateway.host`, `gateway.port`, `gateway.api_key`,
`gateway.models_max`, `gateway.sleep_idle`, `gateway.autostart`, `bin_dir`, `model_dirs`
(comma-separated), `default_intent` and `headroom_pct`. All `KEY=VALUE` pairs are checked before any is saved. Gateway settings except
`autostart` reach a running gateway only after `down` and `up`.

The intent levels (what `chat`, `agent`, `context`, ... plan for) ship tuned for a 16 GB GPU.
On other hardware, change them per host with `intent.<intent>.<level>=VALUE`, where the level
is `ctx_min`, `ctx_target`, `ctx_max` (tokens per slot, `32k`, or `trained`), `slots`,
`kv_quant` (`never`, `if_needed`, `prefer`) or `spill` (`avoid`, `allow`); `default` restores
the built-in value. For example, on a 48 GB card:

```sh
llamactl config intent.agent.ctx_target=128k intent.agent.ctx_max=256k intent.chat.ctx_target=32k intent.chat.ctx_max=64k
```

Settings has the same table under "Intent levels".

### Headless hosts and Docker

A node that only serves (no TUI) is driven by three commands: `llamactl config` for the
settings, `llamactl apply models.toml` for what to serve, and `llamactl up --foreground` to
run the gateway as the main process. `apply` reads a TOML manifest of `[[model]]` entries
(`alias`, `file`, optional `repo`, `intent`, `mmproj`, `settings`), downloads missing files with
`--pull`, gives each model its alias and a preset planned for this host, and with `--prune`
serves nothing else. Tuned presets are kept. `up --foreground` prints the gateway log, stops
the gateway on SIGTERM and exits when it exits; `/health` answers without the API key.
[`deploy/docker`](deploy/docker/README.md) packages this as a CUDA image with a compose file
and a fleet deployment guide. New levels apply to future plans; saved
presets keep their settings until you plan them again.

## The TUI

Seven views in a sidebar. `1` to `7` switch views (`7` is the agent), `r` rescans models, `q` quits.

| View | Shows | Keys |
|------|-------|------|
| 1 Home | devices, gateway state and endpoint URLs, what is loaded, next steps | `u` start gateway, `d` stop it, `y` copy base URL, `c` copy `curl` |
| 2 Models | models with size, quant, best intent, active preset, measurements; per-intent detail | Enter opens model workspace, `v` serve, `s` standalone, `t` tune, `p` plan, `e` edit preset, `a` set active, Delete remove preset, Ctrl+Delete delete model files, `D` default profile |
| 3 Serving | gateway models and standalone or attached servers, with a log tail | `l` load, `x` unload, `s` stop standalone, `u`/`d` gateway up/down, `a` attach a URL, `o` full log, `y` copy URL, `c` copy `curl` |
| 4 Usage | recorded request usage: summary cards, requests per day, breakdown by user/model/endpoint/day over a chosen period | `u` refresh |
| 5 Discover | Hugging Face search and download; GGUF files marked by whether the weights fit; "What's new?" lists new repos that fit and an enabled engine serves | `/` search, `n` what's new, Enter search / list files / download, `k` set token, `x` cancel download |
| 6 Settings | llama.cpp folder, model folders, default intent, intent levels, gateway, headroom, Hugging Face token | Ctrl+S save |

In the preset editor: Ctrl+S saves, Esc cancels, F1 explains the field, F2 applies the plan,
Ctrl+R resets the field. Complicated settings (KV cache types, offload, batching, slots and
friends) also carry a "?" button that opens the same panel with a longer "what this affects"
section: each level's behavior and incompatible combinations.

Field commentary explains effects and application timing. Network identity fields in a
preset apply to standalone servers; gateway connections use Settings. Sampling controls are
server defaults that clients can override. Extra arguments that replace visible fields are
identified beside the field; allocation estimates use visible values. The editor shows
estimated memory changes and a standalone command preview. Reviews show setting scope,
and Serving distinguishes captured running definitions from saved changes for the next load.

Selecting a model opens its workspace and does not load it into the gateway. Choose a purpose
there to review or edit its preset, set tuning goals, tune, or serve. Tune first opens a setup
review showing its source preset, all launch settings and editable goals. **Stretch tiers**
trade speed for context: `256k: gen=8, eff=0` lets an agent preset that normally needs 12.5
generation TPS accept 8 if that buys a 262,144-token window. The tuner tries each tier (up to
three) after the normal search; if a tier's context fails, it searches down toward the next tier
with the same floors. It keeps the largest context that passes and shows the faster normal
result beside it. On the CLI: `llamactl tune MODEL agent --stretch "256k: gen=8, eff=0"`.
Edit model settings
opens the full parameter editor without saving anything. Choose whether the optimizer may
change cache/flash attention, GPU/expert placement and generation threads, then select
**Confirm settings and start tune**. The preflight checks the reviewed starting allocation.
Results show fresh baseline and candidate speeds, context differences and saved-setting changes;
accepting saves for the next load, while keeping the current
choice leaves the preset unchanged. A running instance retains its launch settings. Its running
snapshot and any saved changes pending the next load are shown separately. New gateways use
a detached request supervisor to apply saved definitions before an external on-demand load,
even after the TUI closes. Running models retain their existing settings. Gateways started
before this update keep their direct-router behavior; stop and start the gateway once to
enable supervised loading. After a download, choose a purpose and optionally tune or serve.

## Where state lives

All state is in one directory, chosen in this order: `$LLAMACTL_HOME`, then
`$XDG_CONFIG_HOME/llamactl`, then `~/.config/llamactl`. Set `LLAMACTL_HOME` to a scratch
directory to try llamactl without touching your real setup.

| File | Holds |
|------|-------|
| `config.json` | settings, default profile, per-model aliases and presets, gateway settings |
| `gateway.ini` | router presets, generated from the config |
| `gateway.json` | pid, URL and listen address of a running gateway |
| `sessions.json` | standalone and attached servers |
| `tuning.json` | every measured trial, used to correct estimates |
| `gguf_cache.json` | parsed GGUF headers |
| `hf_token` | Hugging Face access token (the `HF_TOKEN` environment variable also works) |
| `logs/` | server logs |

The gateway and standalone servers keep running when the TUI closes.

## Upgrading from 0.1.x

The first run of 0.2 reads a 0.1.x `config.json` (config version 2) and saves it as version 3:

- Each model's saved profile becomes a preset named `custom`, marked as edited and active.
- The old file is copied to `config.v2.bak.json` once, before the first save.
- Folders and settings carry over. `seen.json` is no longer used.
- Commands that only read (`hw`, `ls`, `plan`, `ps`, `logs`) do not migrate or write.

Use `plan`, `tune` or the Models view to add intent presets next to `custom`.

## Removed in 0.2

- The built-in chat screen. Connect a frontend to the gateway instead.
- The `llama-cli` launch mode. Only `llama-server` is run.
- Launch modes, and the per-model recommendation prompts. The planner replaces them: it
  starts from an intent and shows its reasons.

## Development

```bash
uv sync --extra dev --locked
.venv/bin/pytest -q
uv build
```

The tests never start llama.cpp and never touch your real state directory. Design:
[docs/SPEC.md](docs/SPEC.md). Changes: [CHANGELOG.md](CHANGELOG.md). Release steps:
[docs/RELEASING.md](docs/RELEASING.md).
