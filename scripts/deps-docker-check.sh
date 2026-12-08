#!/bin/sh
# Verify a recipe's source-build dependency resolution inside a clean Ubuntu
# image: deps.py resolves the apt package set, the container installs it, and
# cmake configures the engine's repo (configure compiles toolchain probes -
# nvcc test objects for CUDA - so a green configure proves the packages).
# No GPU is needed: compilation never touches a device.
#
# Usage: scripts/deps-docker-check.sh [IMAGE] [ENGINE] [BACKEND]
#   IMAGE   default ubuntu:26.04
#   ENGINE  a RECIPES key, default ik_llamacpp
#   BACKEND coarse backend, default cuda (use cpu/cpu-only for a lean check)
set -eu

IMAGE=${1:-ubuntu:26.04}
ENGINE=${2:-ik_llamacpp}
BACKEND=${3:-cuda}
ROOT=$(cd "$(dirname "$0")/.." && pwd)

docker run --rm -e "ENGINE=$ENGINE" -e "BACKEND=$BACKEND" \
    -v "$ROOT:/src:ro" "$IMAGE" sh -ec '
    export DEBIAN_FRONTEND=noninteractive
    echo "== image: $(cat /etc/os-release | grep PRETTY)"
    apt-get update -qq
    apt-get install -y -qq python3 ca-certificates >/dev/null
    eval "$(python3 /src/scripts/deps_plan.py /src "$ENGINE" "$BACKEND")"
    echo "== packages: $PACKAGES"
    echo "== flags: $FLAGS"
    apt-get install -y -qq $PACKAGES >/dev/null
    echo "== tool versions"
    cmake --version | head -1
    g++ --version | head -1
    command -v nvcc >/dev/null && nvcc --version | tail -1 || true
    git clone --depth 1 "$CLONE" /tmp/engine
    if [ -n "$SUBMODULES" ]; then
        git -C /tmp/engine submodule update --init --depth 1 $SUBMODULES
    fi
    echo "== cmake configure"
    if cmake -S /tmp/engine -B /tmp/engine/build $FLAGS >/tmp/cmake.log 2>&1; then
        tail -15 /tmp/cmake.log
        echo "== OK: $ENGINE/$BACKEND dependency set configures clean on $0"
    else
        tail -30 /tmp/cmake.log
        echo "== FAIL: $ENGINE/$BACKEND configure failed on $0" >&2
        exit 1
    fi
' -- "$IMAGE"
