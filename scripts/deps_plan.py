#!/usr/bin/env python3
"""Print an engine's dependency plan and build recipe as shell variables.

Stdlib-only: `deps.py` and `engines/recipes.py` load as plain files so this
runs inside a bare ubuntu image (``deps-docker-check.sh`` mounts the repo at
``/src``). Run inside or outside the container:

    scripts/deps_plan.py /path/to/repo ENGINE BACKEND
"""
from __future__ import annotations

import importlib.util
import shlex
import sys
from pathlib import Path


def _load(root: Path, name: str, rel: str):
    """Import one module file by path, bypassing package __init__ (no deps)."""
    spec = importlib.util.spec_from_file_location(name, root / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str]) -> int:
    """Emit PACKAGES, FLAGS, CLONE and CMAKE for the engine/backend pair."""
    root = Path(argv[0]).resolve()
    engine, backend = argv[1], argv[2]
    deps = _load(root, "llamactl_deps", "llamactl/deps.py")
    recipes = _load(root, "llamactl_recipes", "llamactl/engines/recipes.py")
    recipe = recipes.RECIPES[engine]
    plan = deps.dep_plan(deps.recipe_needs(recipe, backend))
    flags = list(recipe.cmake.get("", ())) + list(recipe.cmake.get(backend, ())) \
        + list(plan.cmake_flags)
    print("PACKAGES=" + shlex.quote(" ".join(plan.packages)))
    print("FLAGS=" + shlex.quote(" ".join(flags)))
    print("CLONE=" + shlex.quote(recipe.source))
    print("SUBMODULES=" + shlex.quote(" ".join(recipe.submodules)))
    for m in plan.missing:
        print(f"# unresolved: {m}", file=sys.stderr)
    return 1 if plan.missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
