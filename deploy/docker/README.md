# llamactl worker (Docker)

A GPU node that serves GGUF models through one OpenAI-compatible endpoint: llama.cpp in router
mode, managed headlessly by llamactl. Point LiteLLM (or any OpenAI client) at each node.

Each node plans its own settings at boot: llamactl reads the GPU, sizes context, KV cache and
offload for every model in `models.toml`, and serves exactly that list. The same image and
`compose.yaml` run everywhere; only `.env` and `models.toml` differ per host.

```
deploy/docker/
  Dockerfile            llama.cpp (CUDA, router) + llamactl; one image for the fleet
  compose.yaml          the service; identical on every host
  entrypoint.sh         configure -> apply the manifest -> run the gateway in the foreground
  .env.example          per-host settings (copy to .env)
  models.example.toml   per-host model list (copy to models.toml)
  build-wheel.sh        put an unreleased llamactl into the image
  wheels/               llamactl wheel picked up by the build, if present
```

## Strategy

1. **Build once, run everywhere.** Build the image on one machine and push it to your registry.
   It runs on every host because CPU code is chosen at run time and CUDA kernels are built for
   every architecture in `CUDA_ARCHS`. Tag it with what is inside, e.g.
   `llamactl-worker:0.3.0-5fc4f3c`.
2. **Per-host state stays on the host.** The `models` volume holds the GGUF files and the
   `llamactl-data` volume holds the config, presets, tuning history and logs. Delete the data
   volume and the next boot rebuilds it from `.env` and `models.toml`. Only presets tuned on the
   node are lost.
3. **Declarative boot.** Every start re-applies `.env` (gateway, intent levels) and
   `models.toml` (aliases, intents, presets). Editing a file and restarting is the whole
   change process. Nothing is configured by hand inside the container.
4. **Size per host with intent levels.** The built-in levels suit a 16 GB GPU. Bigger nodes
   raise them in `.env` (`INTENT_LEVELS`), and the planner fits KV cache and offload to them,
   never past a model's trained context.
5. **Download separately from serving.** Fetch models with a one-off `pull` before starting,
   so a boot never waits on a 30 GB download. (`PULL_ON_BOOT=true` exists for convenience;
   the health check allows 15 minutes for it.)

## First deploy on a host

```sh
# on the build machine (once per release)
./build-wheel.sh                 # only while the needed llamactl is unreleased
docker compose build             # CUDA_ARCHS / LLAMA_CPP_COMMIT come from .env
docker push "$IMAGE"

# on each node: this folder plus its own .env and models.toml
cp .env.example .env             # IMAGE, GATEWAY_API_KEY, INTENT_LEVELS, MODELS_MAX ...
cp models.example.toml models.toml
docker compose pull
docker compose run --rm llamactl pull    # download missing models (HF_TOKEN for gated repos)
docker compose run --rm llamactl apply   # dry boot: shows each model's plan and the settings
docker compose up -d
docker compose logs -f                   # the gateway log; `docker compose ps` shows health
```

`apply` prints one line per model:

```
ok       qwen3-8b                 agent  64k ctx/slot  GPU
warning  big-model                chat   16k ctx/slot  NO  does not fit this host; loading it will fail
missing  gemma3-12b               not found: /models/gemma-3-12b-it-Q4_K_M.gguf
```

A `warning` or `missing` line does not stop the boot; the other models are served.

## Sizing a host

`INTENT_LEVELS` holds space-separated `intent.level=value` pairs. The levels are `ctx_min`,
`ctx_target` and `ctx_max` (context per slot: tokens, `32k` or `trained`), `slots`, `kv_quant`
(`never`, `if_needed`, `prefer`) and `spill` (`avoid`, `allow`). The planner aims for
`ctx_target` and settles between `ctx_min` and `ctx_max` depending on what fits. Starting points:

| GPU   | `INTENT_LEVELS` |
|-------|-----------------|
| 16 GB | *(empty: the built-in levels)* |
| 24 GB | `chat.ctx_target=32k chat.ctx_max=64k agent.ctx_target=96k` |
| 48 GB | `chat.ctx_target=64k chat.ctx_max=128k agent.ctx_target=128k agent.ctx_max=256k api.slots=8` |

Check the result with `docker compose run --rm llamactl apply`. Levels you remove from
`.env` go back to the built-in values on the next boot. `GATEWAY_MODELS_MAX` sets how many
models stay resident together. More resident models means less memory for each, so lower the
context when you raise it.

## Changing models

Edit `models.toml`, then either restart (`docker compose restart`) or apply it live:

```sh
docker compose exec llamactl llamactl apply /etc/llamactl/models.toml --prune
```

The running gateway reloads its presets. Loaded models keep their old settings until they
unload. With `PRUNE=true` (the default) a model removed from the manifest stops being served,
and its file stays on disk.

## Connecting LiteLLM

```yaml
model_list:
  - model_name: qwen3-8b
    litellm_params:
      model: openai/qwen3-8b            # the manifest alias
      api_base: http://node-1:11434/v1
      api_key: os.environ/LLAMACTL_KEY  # GATEWAY_API_KEY of that node
```

Also served on each node:
- `alias@intent` names for a model's other presets (with `PRUNE=false`; pruning keeps
  only the manifest's preset).
- `/v1/embeddings` for `embed` models.
- `/v1/systemone` for decision models. LiteLLM cannot route those as chat.
- `/health`, which answers without the key and suits load-balancer checks.

## Operating a node

```sh
docker compose exec llamactl llamactl ps            # what is loaded, memory per model
docker compose exec llamactl llamactl stats         # request metrics
docker compose exec llamactl llamactl load ALIAS    # warm a model (or PRELOAD in .env)
docker compose exec llamactl llamactl tune ALIAS -y # measure and accept; survives reboots
docker compose exec llamactl llamactl config        # settings and intent levels
```

`llamactl update` does not apply here: upgrade by rebuilding the image.

## Upgrading

Change `LLAMA_CPP_COMMIT` and the llamactl version (`LLAMACTL_SPEC`, or a new wheel) together.
llamactl is tested against a specific llama.cpp commit. Rebuild, push, then roll the hosts one
at a time: `docker compose pull && docker compose up -d`. The data volume carries over. Re-run
`apply` and check the plan lines, because a new llama.cpp can change memory use.

## Security

- Set `GATEWAY_API_KEY` on any shared network. Every path except `/health` requires it.
- `PUBLISH_ADDR` binds the published port to one interface, for example the one LiteLLM uses.
- `HF_TOKEN` belongs in `.env`, which is never committed.
- The container runs as root so it can use the bind-mounted volumes as they are. Restrict who
  can reach the Docker socket on the node.
