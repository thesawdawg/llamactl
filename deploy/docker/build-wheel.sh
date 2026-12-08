#!/usr/bin/env bash
# Build llamactl from this checkout into wheels/, so the image installs it instead of PyPI.
# Use it for an unreleased llamactl; delete wheels/*.whl to go back to LLAMACTL_SPEC.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
rm -f "$here"/wheels/*.whl
if command -v uv >/dev/null; then
    uv build --wheel --out-dir "$here/wheels" "$repo"
else
    python3 -m pip wheel --no-deps --wheel-dir "$here/wheels" "$repo"
fi
# uv leaves its own .gitignore ("*") here; keep ours, which keeps the folder in git.
printf '# Wheels are built per checkout (build-wheel.sh); only this file is committed.\n*\n!.gitignore\n' \
    > "$here/wheels/.gitignore"
ls -1 "$here"/wheels/*.whl
