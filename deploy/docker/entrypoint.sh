#!/usr/bin/env bash
# llamactl worker entrypoint.
#
#   serve  (default) configure, apply the manifest, run the gateway in the foreground
#   pull             configure and download the manifest's missing model files, then exit
#   apply            configure and apply the manifest without serving (a dry boot)
#   anything else    run as a command, e.g. `llamactl ps` or `bash`
#
# Every setting comes from the environment and the manifest on each boot, so the container is
# reproducible: what is in compose.yaml, .env and models.toml is what the node serves.
set -euo pipefail

: "${LLAMACTL_HOME:=/data/llamactl}"
: "${BIN_DIR:=/opt/llama.cpp/bin}"
: "${MODELS_DIR:=/models}"
: "${MANIFEST:=/etc/llamactl/models.toml}"
: "${GATEWAY_HOST:=lan}"             # 0.0.0.0: reachable from other hosts (LiteLLM)
: "${GATEWAY_PORT:=11434}"
: "${GATEWAY_API_KEY:=}"             # empty = no auth; set one on any shared network
: "${GATEWAY_MODELS_MAX:=1}"         # models resident at once; least recently used unloads
: "${GATEWAY_SLEEP_IDLE:=600}"       # seconds before an idle model unloads (0 = never)
: "${DEFAULT_INTENT:=chat}"          # intent for manifest entries that do not name one
: "${INTENT_LEVELS:=}"               # e.g. "chat.ctx_target=32k agent.ctx_max=256k api.slots=8"
: "${PULL_ON_BOOT:=false}"           # true = `serve` downloads missing files first
: "${PRUNE:=true}"                   # true = serve only what the manifest lists
: "${PRELOAD:=}"                     # aliases to load once the gateway is up
export LLAMACTL_HOME

log() { echo "[worker] $*" >&2; }

configure() {
    mkdir -p "$LLAMACTL_HOME" "$MODELS_DIR"
    local pairs=(
        "bin_dir=$BIN_DIR" "model_dirs=$MODELS_DIR"
        "gateway.host=$GATEWAY_HOST" "gateway.port=$GATEWAY_PORT"
        "gateway.api_key=$GATEWAY_API_KEY"
        "gateway.models_max=$GATEWAY_MODELS_MAX" "gateway.sleep_idle=$GATEWAY_SLEEP_IDLE"
        "default_intent=$DEFAULT_INTENT"
    )
    # INTENT_LEVELS is the whole truth: overrides from earlier boots that it no longer names
    # go back to llamactl's built-in levels. Both lists go in one validated call.
    local stale
    mapfile -t stale < <(llamactl config --json | python3 -c '
import json, sys
for key, levels in json.load(sys.stdin)["intents"].items():
    for name in levels["edited"]:
        print(f"intent.{key}.{name}=default")')
    local level
    for level in $INTENT_LEVELS; do
        pairs+=("intent.$level")
    done
    llamactl config "${stale[@]}" "${pairs[@]}" >/dev/null
}

apply_manifest() {
    if [ ! -f "$MANIFEST" ]; then
        log "ERROR: no manifest at $MANIFEST; mount your models.toml there"
        exit 1
    fi
    local args=(apply "$MANIFEST")
    [ "$PRUNE" = "true" ] && args+=(--prune)
    [ "${1:-}" = "pull" ] && args+=(--pull)
    llamactl "${args[@]}"
}

preload() {
    local alias
    for _ in $(seq 1 120); do
        curl -fsS "http://127.0.0.1:$GATEWAY_PORT/health" >/dev/null 2>&1 && break
        sleep 1
    done
    for alias in $PRELOAD; do
        llamactl load "$alias" >/dev/null || log "WARN: preload of '$alias' failed"
    done
}

mode="${1:-serve}"
case "$mode" in
    serve)
        configure
        step=apply; [ "$PULL_ON_BOOT" = "true" ] && step=pull
        if ! apply_manifest "$step"; then
            log "WARN: some manifest models are not served as listed (see above); serving the rest"
        fi
        if [ -n "$PRELOAD" ]; then preload & fi
        # A gateway.json left by a previous container is dropped by --foreground itself.
        exec llamactl up --foreground
        ;;
    pull)
        configure
        apply_manifest pull
        ;;
    apply)
        configure
        rc=0
        apply_manifest || rc=$?
        llamactl config
        exit "$rc"
        ;;
    *)
        exec "$@"
        ;;
esac
