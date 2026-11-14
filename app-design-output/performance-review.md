# Hardware performance and configuration guidance review

Assessment: 2026-11-13, branch `redesign-v2`.
Scope: assess the existing foundation and propose incremental improvements.
Application behavior, defaults, and saved user configuration are unchanged.
This complements `recommendations.md`; its historical findings are not all current defects.

Implementation follow-up: the guidance, draft-goal routing, coverage persistence, and
architecture-aware cache estimates described below were subsequently implemented in
this working tree. See SPEC sections 13.3/15 and TODO Phase 22. The assessment and its
baseline test results below describe the code before that follow-up. Implementation
validation was limited at the owner's request: 11 focused checks passed; the single
Advanced-settings UI test reported a pass but pytest exceeded its 25-second timeout
before exiting. Full UI/hardware validation remains with the owner. Optional additional
workload families and automated extended-context setup remain follow-up features.

## Product goal

Help a user find the largest useful context per request that their hardware can
serve at their chosen minimum speed, bounded by the model's documented capability.
The owner's approximate usability threshold is 18 output tokens/s. Whether that
means generation speed or effective turn speed needs to be explicit; both already
exist in the core. Keep the existing 20 effective TPS default unless deliberately
changed, and let individual presets express the user's preference.

Four numbers should be visible together:

1. Model limit, with its source and any required extension settings.
2. Requested context ceiling per request.
3. Saved allocation per request and number of parallel slots.
4. Largest tested context meeting the speed goals, with benchmark coverage.

Context includes input, history, tool definitions/results, and generated output.
It is not an input allowance with an additional output allowance on top. Memory
capacity, speed under load, and model quality at long context are separate claims.

## What is already strong

- Shared CLI/TUI core; settings metadata and command generation are centralized.
- Per-preset simultaneous speed/context goals and explicit candidate acceptance.
- Context search uses actual token IDs, warmup, cached-prefix checks, per-workload
  constraints, repeat measurements, headroom guards, and measured VRAM corrections.
- Large-context tests distinguish cached prefixes from newly processed input.
- Saved, proposed, and running settings have distinct lifecycles. Accepting a tune
  preserves a running model and applies saved changes on its next load.
- MoE tensor accounting, CPU expert placement, WSL guidance, and architecture
  support checks address real problems on consumer hardware.
- Discover already labels its estimates as weights only. Keep that qualification.

These are reasons to improve explanations and measurement coverage in place.

## Findings ranked by impact

### 1. Make speed terminology consistent wherever results appear

**Priority: high. Type: verified presentation inconsistency. Effort: small.**

`modelrows.speed_of` prefers generation TPS. The Models table labels this simply
`Measured`, while `tuner.goal_failure` primarily judges effective TPS. Tune's live
trial table shows prompt/generation TPS but no effective TPS column. A user can
therefore see a healthy-looking speed and still fail the principal goal.

Current effective speed is generated tokens divided by server prompt time plus
generation time, falling back to HTTP wall time when those timings are absent
(`ServerRunner._turn`, `measure.WorkloadMeasurement`). It excludes startup, cached
prefix priming, and normally client/transport overhead. It is not streaming speed
or an end-to-end client latency measurement. The earlier review's wall-time
definition has been superseded by the current implementation and TODO.

Synthetic check: 2,048 new tokens processed at 500 TPS plus 128 output tokens at
30 TPS gives **15.31 effective TPS**. It passes an 18 generation-TPS floor but fails
an 18 effective-TPS floor. With a supplied HTTP duration of 10 seconds, the runner
stores 8.363 seconds from server timings, confirming the current denominator.

**Small improvement:** label `Output generation`, `Effective turn output`, and
`Input processing` consistently in the library, trial table, comparison, and CLI.
Explain the denominator beside the goal. Keep the default metric; do not silently
reinterpret existing saved goals. Add measured time to first token later if startup
wait becomes a separate goal; the current non-streaming benchmark does not measure it.
Upstream documents the distinct timing fields in its
[server API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

### 2. Resolve “model maximum” and inherited ceilings visibly

**Priority: high. Type: verified behavior plus metadata limitation. Effort: small
for disclosure; medium for model-card provenance/extension support.**

`TuningGoals.max_context = 0` inherits the purpose ceiling, not necessarily the
model maximum. With synthetic GGUF metadata reporting 131,072 tokens, the actual
ceilings are Chat 32,768, Agent 131,072, Long context 131,072, and Speed 16,384
(`goals.resolve_intent`, `intents.INTENTS`, `planner.ctx_ceiling`). This is intentional
purpose behavior, but it can obscure the owner's main objective.

`gguf.read_model_info` reads `<architecture>.context_length`; it does not establish
the model card's maximum or retain the RoPE scaling requirements. Planner caps
explicit goals at that header value. An unknown limit falls back to 262,144 in
`planner._trained`, which is a search fallback rather than verified model capability.

For example, the publisher's
[Qwen3 GGUF model card](https://huggingface.co/Qwen/Qwen3-8B-GGUF/blob/main/README.md)
distinguishes 32,768 native tokens from 131,072 with YaRN and supplies extra settings.
Consequently, treating any single header number as the model-card maximum can be
incomplete. This example demonstrates the metadata distinction; it is not evidence
of a defect in a particular local file.

**Small improvement:** show `Inherited ceiling: 32,768 (Chat)` immediately under a
zero-valued goal and offer `Use model-reported limit`. Distinguish GGUF metadata,
publisher documentation, and manual values. Explain when a typed ceiling is capped.
Represent unknown as unknown in capability summaries. A later explicit extended
context mode should bundle verified scaling settings with the ceiling, rather than
raising the numeric cap alone. Preserve offline operation and allow a source URL.

### 3. Architecture-aware memory estimates are the highest-value deeper improvement

**Priority: high for affected models. Type: confirmed existing backlog.
Effort: medium/high; already Phase 17, not a new redesign.**

`planner.kv_per_token` assumes a full conventional KV cache on every layer.
`ModelInfo` does not retain hybrid/recurrent, sliding-window, or shared-cache layout
metadata. A single backend-wide calibration factor, clamped to 0.8–1.5, cannot
describe these structural differences (`calibration.factor`).

This can misstate the marginal cost of context and encourage unnecessary CPU
placement or smaller windows. The effect on each model requires measurement;
no actual speed or memory gain is claimed here. The constrained search does use
measured VRAM to correct later probes, which already mitigates some errors.

**Next step:** complete the existing Phase 17 using supported architecture families,
retain an explicitly labelled generic fallback, and compare estimated KV bytes
with llama.cpp's load logs. Validate MLA separately as the specification requires.
Until then, show `Generic KV estimate; Tune verifies this machine` near memory
figures. A plan is a capacity estimate and does not establish an 18 TPS result.

### 4. Benchmark coverage needs a compact, persistent description

**Priority: medium. Type: verified coverage boundary. Effort: small for disclosure.**

`ServerRunner._workloads` tests one fixed output budget (normally 128 tokens),
roughly 2k new tokens, and a repeated synthetic paragraph. Normal's larger workload
primes a prefix before timing a turn at 25k occupancy. Full tests multiple
occupancies, also using cached prefixes above the turn size. Quick and Normal do
not validate generation speed near the top of a much larger allocated window.

The runner pins completions to slot 0. An API preset with four slots is therefore
allocated for concurrency but benchmarked with one active request. Embeddings use
one fixed text through `_embed`, rather than the selected occupancy suite.

**Small improvement:** persistently show benchmark level, highest tested occupancy,
new/cached/output token counts, repetition count, and `1 active request` beside the
winning configuration. Label Quick/Normal results as having limited occupancy
coverage. Offer Full when confirming a maximum-context claim.

**Optional later measurements:** one cold long-input test for document ingestion,
representative code/tool prompts, a longer answer, and concurrent-request testing.
Keep these selectable: Full already incurs substantial prefix priming cost.
Distinguish cached-turn responsiveness from first-use document ingestion time.

### 5. Correct explanations that describe an older search

**Priority: medium. Type: verified stale guidance. Effort: small.**

`ModelWorkspace.compose` says failed speed targets reduce context by 5% and retest.
The current `tune_goals` bisects between passing and failing contexts until the
remaining interval is within approximately 5%, subject to its 1,024-token absolute
tolerance. Existing tests verify a sequence such as 32,768 → 65,536 → 49,152.

`guide.MOE_GUIDE` says tuning brings expert layers back to GPU and keeps the fastest
fitting split. Those operations exist in the legacy `next_candidate`/`moe_fill`
search. The ordinary CLI/TUI path supplies goals and enters `tune_goals`, which
replans placement and has memory fallback, but does not call that legacy refinement
or its CPU-thread trial. It selects the largest passing context.

**Small improvement:** say `Searches for the largest tested context meeting your
speed goals; narrows the interval after a failure`. Describe actual placement
replanning without promising an exhaustive fastest split. Later, a bounded
placement/thread refinement could improve candidates before reducing context;
its benefit is unmeasured and it needs an explicit trial budget.

### 6. Keep draft goals visible when entering Advanced settings

**Priority: medium. Type: verified configuration-flow mismatch. Effort: small/medium.**

`ModelWorkspace.advanced` reads draft goals but passes only the purpose to
`PresetEditor`. The editor's Apply plan calls `actions.plan_for` without the draft
goals, so it resolves persisted goals or inherited defaults instead. A newly typed
ceiling can therefore differ from the plan applied inside Advanced. Draft goals
are subsequently included in the review, but did not drive that editor plan.

**Small improvement:** carry the same draft goals into the editor and its plan
preview. Show `Goal ceiling` separately from `Launch allocation`, so editing one
does not imply the other changed. Show which settings tuning may replace:
context, slots, placement, cache types, flash attention, and planner-selected threads.
An ordinary review plan starts from application defaults; tuning starts from the
saved preset before replanning selected fields (`actions.plan_for`, `search_tune`).
Explain this difference or share an explicitly selected baseline.

### 7. Replace broad hardware promises with conditional explanations

**Priority: medium. Type: wording and confidence improvement. Effort: small.**

`schema` already has per-field hints, detailed help, and live impact callbacks.
Extend these instead of creating separate explanatory text for every screen.
Current wording describes f16 as lossless, Flash attention as using less KV memory,
and CPU expert placement as almost GPU speed. These are overly broad descriptions:
separate cache storage precision, attention workspace, and measured placement speed.
Actual results depend on model, backend, workload, and hardware.

Prefer concrete commentary such as:

| Setting | Suggested explanation |
| --- | --- |
| Context | More space for input plus output; may increase memory and reduce speed at high occupancy. |
| Parallel slots | Current total allocation is shared across slots; show the resolved per-request allocation. More slots need a concurrency benchmark. |
| K/V cache precision | Lower precision can save cache memory with possible quality effects; does not change weight quantization. |
| GPU layers / CPU MoE | Trades VRAM for CPU/RAM work. Tune measures whether the split still meets your speed goal. |
| Flash attention | Can reduce attention workspace and improve speed; support depends on model/backend/cache format. |
| Batch / microbatch | Primarily affects new-input processing and workspace; measure rather than promise faster decoding. |
| Generation / batch threads | CPU work uses these differently; more threads do not guarantee more speed. |
| Headroom | Reserves device memory for other work; less reserve can permit larger contexts but leaves less room for changing load. |
| Sampling | Changes output behavior and quality; clients may override server defaults. Not a primary capacity control. |
| Extra arguments | Can override visible settings; name conflicting values in the effective command summary. |

The current upstream server also exposes unified-cache/per-slot controls; future
capability support should resolve actual runtime behavior before generalizing slot
arithmetic across builds. See the
[upstream server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).
This is a compatibility boundary, not a verified failure on the supported build.

### 8. Qualify discovery and non-text-model guidance

**Priority: lower. Type: incremental product guidance. Effort: small initially.**

`discover.rank_files` marks the largest weights-only file fitting the GPU as best.
Its legend discloses the rule, but “best fit” is not necessarily the quantization
with the most room for context at the chosen speed.

**Small improvement:** label it `Largest weights fitting GPU` and guide the user to
post-download tuning. Compare quants only when their actual context/workload
measurements exist; do not infer quality or speed from file size alone.

The existing embedding/mmproj support is a sensible boundary for other models.
Give embeddings input-TPS, batch-size, latency, and vector-output guidance; identify
reranking separately before claiming a verified `/v1/embeddings` workflow. Vision
needs projector memory and image-token workloads. Audio, diffusion, and unsupported
runtimes require different runners and metrics; label that boundary rather than
stretching the token-generation goal into a universal model benchmark.

## Commentary across the existing UI

Use one short always-visible explanation, with field help for details. Avoid a
paragraph under every control. Reuse schema metadata and shared configuration
summaries for the CLI and TUI.

| Surface | Most useful incremental addition |
| --- | --- |
| Onboarding | Explain speed versus context; show the resolved default goal without requiring a benchmark. |
| Home | Chosen model's goal, saved/tested context, named speed metric, and next useful action. |
| Models | Explicit measured metric and test coverage; qualify “Best for” as capacity-based suitability. |
| Model workspace | Resolved inherited ceiling, model-limit source, draft/saved scope, and goal explanations. |
| Plan | Explain capacity estimate versus measured speed; show why the model, purpose, or memory bounds context. |
| Advanced editor | Effect of each change, estimated memory delta, inherited/unset meaning, and gateway versus standalone scope. |
| Tune | Effective TPS in live trials; limiting workload; coverage, repeats, search status, and clear acceptance timing. |
| Review | Saved → candidate values plus one sentence about the practical tradeoff, not only raw values. |
| Serving | Running context/slots, pending changes, measured versus estimated memory, and whether live speed is available. |
| Discover | Weights-only scope and the context tradeoff when choosing a quant. |
| Settings | Scope/timing beside each control: future plans, next load, next app start, or gateway restart. |
| Help / CLI | Reuse identical terminology and metric definitions; preserve structured JSON fields. |

Suggested summary format, using illustrative values rather than measured results:

> Goal: at least 18 effective output TPS; model limit 131,072 tokens.
> Saved: 65,536 tokens/request × 1 slot. Full tested through 95% occupancy.
> Limiting turn: 18.6 effective TPS; 29.4 generation TPS. Applies on next load.

## Suggested order of small changes

1. Align labels and stale search/help wording. Show the resolved ceiling and test
   coverage. Add setting scope/timing commentary using the existing schema.
2. Pass draft goals through Advanced and show contextual saved/candidate effects.
3. Complete existing Phase 17 with measured KV validation for selected architectures.
4. Only after that, evaluate optional bounded placement refinement, representative
   workload choices, concurrency, and publisher-linked extended context support.

No new runtime dependency or top-level UI redesign is needed for the first two.
Keep workload measurements and acceptance behavior intact while improving guidance.

## Validation and limits

Reviewed planner, goals, tuner, measurement/calibration, GGUF metadata, command
generation, discovery, schema/field help, model workspace, plan/editor/tune screens,
library summaries, Settings, and Home/Serving/reporting paths.

Verified inherited ceilings and the effective-speed denominator using an isolated
in-memory synthetic run.

- **175 passed**: `test_tuning_goals`, `test_planner`, `test_gguf`,
  `test_calibration`, `test_discover`, and `test_schema` (1.34 seconds).
- A combined run also included `test_ui_workspace` and `test_ui_tune`. It was
  interrupted after the UI portion progressed unusually slowly. No failure was
  reported before interruption; this is not a completed UI-suite pass.
- `git diff --check` passed. Only this assessment document was added.

No actual llama.cpp process, real model inference, new download, or hardware
performance benchmark was run. No real state directory or llama.cpp checkout was
accessed. UI conclusions come from implementation and existing headless UI tests;
new explanatory layouts have not been designed or visually tested.
