# Engine extensions: research and recommendations

Researched 2026-11-16. Release numbers and speeds below come from each project's own pages or
release notes unless marked otherwise; none were re-measured here.

**Scope.** Homelab use on consumer hardware: **8-32 GB VRAM and 16-64 GB system RAM**, one
or two GPUs, one owner and a few household clients. Tools that only pay off on data-centre
GPUs, need more memory than that range, or target team serving are excluded (section 2.5).

**Decisions taken with the owner (2026-11-16):**

| Topic | Decision |
|---|---|
| Images and audio | In scope; served through the same gateway |
| Credentials | llamactl may store API keys for other engines (owner-only, like the gateway key) |
| Model lists | llamactl is the hub for all models, whatever engine or store they live in |

## 1. Where llamactl stands

| Layer | Coupling today | Engine-neutral already? |
|---|---|---|
| Hardware (`hardware.py`) | `llama-server --list-devices` | No |
| Planning (`planner.py`, `gguf.py`, `schema.py`, `command.py`) | GGUF header, llama.cpp flags, preset INI | No, and should stay llama.cpp-family only |
| Tuning (`tuner.py`, `measure.py`) | Launches llama-server, measures VRAM delta + HTTP timings | Partly: the HTTP workload side only needs an OpenAI endpoint with `usage` |
| Serving (`gateway.py`, `gateway_supervisor.py`) | Private llama-server router behind llamactl's own supervisor proxy | Mostly: the supervisor already proxies, admits loads and sniffs usage |
| Sessions (`sessions.py`) | Standalone llama-server, plus `attach(url)` for external servers | Yes for attach |
| Library (`library.py`) | Scans folders for `.gguf` | No: GGUF files only |

The supervisor proxy is the natural seam. It already owns the public port, the request log and
admission; routing a served name to a non-llama.cpp upstream there gives every engine the same
endpoint, metrics and `llamactl stats` without touching the planner.

## 2. Engine landscape for 8-32 GB VRAM / 16-64 GB RAM

### 2.1 The two you named

**Strata** (github.com/Niko1221/Strata, MIT, 0.2.15). A MoE-offload engine built on parts of
llama.cpp/ggml: hot experts on the GPU, all experts in RAM, an n-gram table on SSD, MTP drafting.
This is the engine most squarely aimed at the target range: a 125B-weight model on a 12 GB card.
- Models: Qwen3.8-Flash-Next and Qwen3.6-35B-A3B are in range. DeepSeek-V4.1-Flash (191-274 GB
  downloads) is not.
- Memory rule (project's own): RAM must hold the experts plus ~10 GB for the OS; 12 GB+ VRAM
  recommended, 8 GB community runs exist but are slower.

  | Flash-Next pack | RAM+VRAM | Fits with |
  |---|---|---|
  | Coder IQ1_M (coding only) | ~30 GB | 32 GB RAM |
  | Q2_0 / IQ2_XS | ~38-39 GB | 48 GB RAM |
  | IQ3_XXS / IQ3_S | ~47-55 GB | 64 GB RAM |
  | Low-RAM mode (experts mapped from disk) | | 32 GB RAM + 24 GB card, slower |

  Below 32 GB RAM only Qwen3.6-35B-A3B is realistic (so not Flash-Next on this dev machine).
- Backends: CUDA, HIP (RX 7000/9000, R9700, Strix Halo), SYCL (Intel Arc, Linux), Metal
  (Apple Silicon, macOS 15+). No CPU-only or Vulkan engine.
- Interface: `strata launch --family F --model Q --yes --no-tui`, `--status`, `--stop`,
  `--context`, `--parallel`, `--port`, `--model-path`, `--access local|lan|...`. Config in
  `strata-<model>.json` (e.g. `reasoning_budget_tokens`). Updates are explicit (`strata update`,
  Ed25519-signed feed).
- API on `127.0.0.1:8080`: `/v1/chat/completions`, stateless `/v1/responses`, Anthropic
  `/v1/messages`; an API key is created for LAN access; Prometheus metrics with vLLM's names.
- `strata connect <tool>` writes OpenCode / Claude Code / Codex configs; `--check` sends a test
  prompt and tool call.
- Caveats: very young (first release 2026-09-24, releases every few days, single core
  maintainer, no outside audit). Lookalike domains rank high in search (stratallm.org,
  stratat.com); only the GitHub repo is official. Default port 8080 collides with llama-server.

**LM Studio** (closed-source app; `lms` CLI is MIT). `llmster` is the headless daemon (Linux,
no GUI) controlled by `lms`: `lms daemon up`, `lms server start --port --bind`, `lms load`,
`lms unload`, `lms ls`, `lms ps`, `lms get`, `lms log stream`. Engines: llama.cpp and MLX
(macOS). OpenAI-compatible API on `:1234`; API tokens recommended for non-loopback binds.
- Fit: **attached**. LM Studio plans its own offload, so llamactl's planner adds little; llamactl
  adds the shared endpoint, metrics, cross-engine memory accounting and the model hub. Its MLX
  engine is the main thing llama.cpp can't give Mac users. Its model folder holds plain GGUF
  files, which llamactl can also plan and serve directly.

### 2.2 General-purpose servers

| Engine | What it adds for a homelab | Control surface | Fit |
|---|---|---|---|
| **Ollama** (0.40.x) | Biggest installed base, model library, `ollama launch <agent>`, MLX on Apple; ships "AutoTrust" decision models | REST `/api/tags`, `/api/ps`, `/api/pull`, load/unload via `keep_alive`; OpenAI `/v1` on `:11434` | Attached |
| **ik_llama.cpp** | llama.cpp fork with extra quant types and finer MoE offload knobs; aimed at hybrid CPU+GPU, which is exactly the 8-16 GB VRAM case | Same `llama-server` CLI plus extra flags (`-rtr`, `-ooae`, `-amb`) | Managed, llama.cpp dialect (reuses planner, GGUF, tuner) |
| **ExLlamaV3 + TabbyAPI** (exl3 1.6.7) | EXL3 quant: better quality per bit, so a larger model fits a 12-24 GB NVIDIA card; 2-8 bit KV cache; CPU MoE offload; splits across two consumer GPUs | FastAPI on `:5000`, `config.yml`, model load/unload endpoints, API key | Managed (user installs it; needs torch) |
| **KoboldCpp** (1.124) | One binary with LLM + image (sd.cpp) + TTS/music (audio.cpp) + Whisper; `--moe-cache-mib`, `--lazy-mode` | CLI flags / `.kcpps`, Kobold + OpenAI APIs on `:5001` | Managed. The all-in-one "fun" engine |
| **Lemonade** (AMD) | Ryzen AI NPU and Strix Halo, ONNX/FastFlowLM, plus whisper/sd/Kokoro; OpenAI, Anthropic and Ollama APIs | `lemonade pull/run/status`, `:13305` | Attached; for AMD laptops/mini-PCs |
| **LocalAI** | Meta-server over many backends (including an experimental Strata backend) | `local-ai backends install`, OpenAI API | Attached, low priority (overlaps with what llamactl becomes) |
| **llama-swap** (v272) | Not an engine: a proxy that swaps any engine by model name; `/v1/systemone` (v262), `/v1/realtime`, pause/resume for gaming (v268) | YAML config | Design reference, and an attachable upstream for users who already run it |

### 2.3 Single-GPU speed engines that fit the range

A cluster of engines appeared in Sept-Nov 2026 to run Qwen3.8 fast on one consumer card. They
are narrow (one or two model families, one GPU vendor) and churn fast, so they belong behind a
generic adapter rather than hand-written code.

| Engine | Hardware | In-range use | Notes |
|---|---|---|---|
| **hipfire** (Rust) | AMD RDNA1-4, Strix Halo | Qwen3.8-27B on 24 GB+ cards; Qwen3.5 4B/9B on smaller ones | Best AMD consumer story; `hipfire pull/serve/bench`, OpenAI API on `:11435` |
| **TensorFold** (Zig) | Metal; CUDA single GPU | Qwen3.8-27B 4-bit (~15 GB) with DFlash2 drafts: ~2x decode on code | Text-only; CUDA path unverified on pre-Blackwell cards |
| **Basalt** | NVIDIA Blackwell (sm_120) only | RTX 5090 (32 GB) + ~60 GB RAM for Flash-Next | Top of the range only, and only RTX 50-series |

### 2.4 Images and audio

| Engine | Endpoints | In-range notes |
|---|---|---|
| **stable-diffusion.cpp** `sd-server` | OpenAI `/v1/images/generations`, `/v1/images/edits`; sdapi; native async `/sdcpp/v1`; `--model-dir` model picker | ggml/GGUF like llama.cpp; `--offload-to-cpu` keeps weights in RAM for 8-12 GB cards |
| **audio.cpp** `audiocpp_server` | `/v1/audio/speech`, `/v1/audio/transcriptions`, alignments; multi-model JSON config with `lazy_load` and `max_loaded_models` | GGUF TTS (Kokoro runs on CPU; Qwen3-TTS/VoxCPM2 voice cloning), ASR (Parakeet, Qwen3-ASR), music (YuE2) |
| **whisper.cpp** `whisper-server` | `/v1/audio/transcriptions` with `--inference-path` and `--convert` (ffmpeg) | CPU-only is fine (`base.en` ~6x real time on 6 vCPUs); one request at a time; no auth, so keep on loopback behind the gateway |

All three speak OpenAI-shaped APIs, so clients already pointed at the llamactl gateway (Open
WebUI, Home Assistant, note-takers) gain images, voice in and voice out from the same URL.

### 2.5 Excluded and why

| Tool | Reason |
|---|---|
| vLLM, SGLang | Built for many concurrent users on GPUs that hold the whole model; vLLM 0.33 is CUDA 13 only. On 8-32 GB a single user gets more from llama.cpp-family engines |
| TensorRT-LLM, NVIDIA NIM, AWS EFA / multi-node features | Data-centre deployment |
| Infernix | Targets one RTX 5090 with an ~84 GiB RAM budget, above the range |
| DeepSeek-V4.1-Flash (any engine) | 191-274 GB downloads; needs far more than 64 GB RAM |
| LM Link, kubeswap, remote fleet tools | Multi-host management is a SPEC non-goal |

## 3. Recommendations

### 3.1 Architecture: an engine adapter, two tiers

Add `engines/` in the core with one small protocol (no new runtime deps; subprocess + httpx):

```python
class Engine(Protocol):
    name: str
    tier: Literal["managed", "attached"]
    def detect(self) -> EngineInfo | None: ...          # binary/daemon present, version
    def capabilities(self) -> set[str]: ...             # chat, responses, messages, embed,
                                                        # systemone, images, speech, transcribe
    def models(self) -> list[EngineModel]: ...          # what it can serve (feeds the hub)
    def start(self, model: EngineModel, port: int, settings: dict) -> Session: ...  # managed
    def load(self, name: str) -> None: ...              # attached: ask the daemon
    def unload(self, name: str) -> None: ...
    def resident(self) -> list[Residency]: ...          # loaded models and their memory
    def usage(self, event: dict) -> Usage | None: ...   # per-engine token parser
```

- **Managed** engines (llama.cpp, ik_llama.cpp, KoboldCpp, sd-server, audio.cpp,
  whisper-server, TabbyAPI, Strata, the generic `serve` adapter): llamactl starts and stops the
  process, picks the port, measures it.
- **Attached** engines (Ollama, LM Studio/llmster, Lemonade, llama-swap): llamactl never starts
  them; it finds the daemon, lists and loads models through its API and routes to it.
- **Routing.** The supervisor maps served names to upstreams: `qwen3-8b` -> private router,
  `ollama/gpt-oss:20b` -> `:11434`, `sd/flux-klein` -> sd-server. A prefix per engine avoids
  name clashes and keeps `alias@preset` intact for llama.cpp. `/v1/models` lists all of them.
- **Shared memory budget.** On a 8-32 GB card two engines fighting over VRAM is the usual
  failure. Admission counts memory held by every engine (`resident()`: Ollama `/api/ps`,
  `lms ps`, measured deltas for managed engines) before admitting a load, and can unload an
  idle model in another engine to make room. None of these engines do this for each other.
- **Planning.** The planner stays llama.cpp-family (llama.cpp, ik_llama.cpp, KoboldCpp's LLM).
  Other engines get engine defaults plus measured tuning where the engine allows it; the tuner's
  HTTP workloads already work against any OpenAI endpoint.
- **Credentials.** Per-engine API keys (LM Studio tokens, Strata, TabbyAPI, Lemonade) stored in
  an owner-only file next to `gateway.json`, written with the same private-write helper, never
  logged. The gateway's own key still guards the public endpoint; upstream keys are added by the
  supervisor and never returned to clients.
- **Installation.** Unchanged stance: llamactl does not download engines or pipe install
  scripts. It finds what the user installed and says what is missing.

### 3.2 Model hub

`llamactl ls` and the TUI library become one catalog across stores:

| Source | How it is found | Served by |
|---|---|---|
| Model folders (`.gguf`) | Today's scan | llama.cpp / ik_llama.cpp / KoboldCpp (planned) |
| LM Studio folder | `lms ls`, or the folder itself (plain GGUF) | LM Studio, or llama.cpp directly |
| Ollama store | `/api/tags` | Ollama |
| EXL3 directories | `config.json` + EXL3 quant metadata in a models folder | TabbyAPI |
| Strata packs | Strata's model folder / `--model-path` | Strata |
| Image models | `.safetensors` / `.gguf` diffusion files, sd-server `--model-dir` | sd-server, KoboldCpp |
| Audio models | audio.cpp config + GGUF, whisper `ggml-*.bin` | audio.cpp, whisper-server |

Each entry carries: kind (text, embed, decision, image, speech, transcribe), size, the engines
that can serve it, whether it fits this machine (with the reason), and its served name. The
same GGUF in two stores is shown once with both engines listed (match by size + header hash),
so the user picks the engine per model rather than keeping duplicate files. Deletion stays
per-store and confirms which engine owns the file.

### 3.3 Recommended additions, in order

| # | Addition | Why it matters at 8-32 GB / 16-64 GB | Effort |
|---|---|---|---|
| 1 | **Engine protocol, supervisor routing, shared memory budget** | Unblocks everything; prevents cross-engine VRAM fights on small cards | M |
| 2 | **Model hub** (3.2) | One place to see every model and what fits | M |
| 3 | **Ollama** (attached) | Most homelab users already run it | S |
| 4 | **ik_llama.cpp** (managed) | Better hybrid CPU+GPU MoE on 8-16 GB cards; reuses the planner | S-M |
| 5 | **stable-diffusion.cpp** (managed), intent `image` | Image generation through the same endpoint; CPU offload for 8-12 GB | M |
| 6 | **whisper.cpp + audio.cpp** (managed), intents `transcribe`, `speech` | Voice in and out; small models run on CPU and leave VRAM to the LLM | M |
| 7 | **Strata** (managed) | Flash-Next on a 12 GB card with 48-64 GB RAM; gate on the RAM table above | S-M |
| 8 | **LM Studio / llmster** (attached) | MLX on Macs, LM Studio users | S |
| 9 | **TabbyAPI / ExLlamaV3** (managed) | Larger models per GB on NVIDIA 12-24 GB cards | M |
| 10 | **KoboldCpp** (managed) | All-in-one LLM + image + audio + music for users who want one process | S-M |
| 11 | **Generic `serve` adapter** (hipfire, TensorFold, Basalt) | One config block per engine (command template, port flag, health path) | S |
| 12 | **Lemonade** (attached) | AMD NPU / Strix Halo users | S |

### 3.4 Features that make it more fun

- **`llamactl bakeoff MODEL`**: run the same workload on every engine that can serve a model
  (llama.cpp vs ik_llama.cpp vs Strata vs TabbyAPI) and show decode, prefill, time to first
  token and VRAM side by side. Reuse the tuner's workloads and a fixed method (fresh server,
  greedy, fixed prompts at several lengths). Results feed calibration and a local leaderboard
  in the TUI.
- **`llamactl connect <tool>`**: write and check client configs (OpenCode, Claude Code via
  `/v1/messages`, Codex via `/v1/responses`, Open WebUI, Home Assistant voice) for the gateway,
  with a backup and a `--check` tool-call probe.
- **Game mode**: one key unloads everything across all engines to free the GPU for a game, and
  restores the same set afterwards.
- **Household stacks**: extend `llamactl stack` beyond LLM + System One to presets such as
  "voice assistant" (whisper + LLM + TTS) and "creative" (LLM + image), each sized with the
  existing reservation logic so the whole stack stays resident on one consumer card.
- **"What can this box do?"**: a hardware-tier card on Home that lists, for this machine's
  VRAM and RAM, which engines and model classes fit (e.g. "12 GB + 64 GB: Flash-Next via Strata
  IQ3, 27B dense via EXL3, SDXL-class images with CPU offload").
- **Capability badges** (chat, tools, vision, embed, decision, image, speech, transcribe) on
  each served name in `ls` and Home.

### 3.5 Hardware tiers to test against

| Tier | Example | What the extensions unlock |
|---|---|---|
| 8 GB VRAM / 16-32 GB RAM | RTX 3060 Ti/4060, RX 7600 | 7-9B text, CPU whisper + Kokoro TTS, small image models with CPU offload; ik_llama.cpp MoE offload for 30B-A3B class |
| 12-16 GB / 32-48 GB | RTX 3060 12G, 4060 Ti 16G, RX 7800 XT | Qwen3.6-35B-A3B (Strata or ik_llama.cpp), 14-24B dense via EXL3, LLM + TTS + ASR stack co-resident; Flash-Next Coder pack at 32 GB RAM |
| 24-32 GB / 48-64 GB | RTX 3090/4090/5090, RX 7900 XTX, R9700 | Flash-Next IQ3 via Strata, Qwen3.8-27B via TensorFold/hipfire/EXL3, LLM + image models side by side |
