"""System dependency resolution for source builds (SPEC 22.12).

A source recipe declares *capabilities* it needs (``deps`` on the recipe): git,
cmake, a C/C++ toolchain, and per-backend toolkits (CUDA, ROCm, Vulkan).
`dep_plan` checks what the host already has and maps what is missing to the
best apt package set — e.g. an Ubuntu 26.04 host whose compiler is GCC 15 gets
the CUDA 13.1 toolkit packages, while a host that can only get CUDA 12.x also
gets an older ``g++`` and the ``-DCMAKE_CUDA_HOST_COMPILER`` flag the build
needs to use it.

apt is the only package manager for now: on other systems the plan still lists
what is missing (`missing`), with empty `packages` and ``no_pm`` set.

``python -m llamactl.deps --backend cuda`` prints the resolved packages (for
the docker dependency check in ``scripts/deps-docker-check.sh``).
"""
from __future__ import annotations

import glob
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

Which = Callable[[str], str | None]
Apt = Callable[[str], "str | None"]      # package name -> candidate version, None if none
Run = Callable[..., Any]


@dataclass(frozen=True)
class Capability:
    """One thing a source build needs: tools that prove it, packages that give it.

    Attributes:
        key: Capability key used in ``Recipe.deps``.
        label: Shown when the capability cannot be satisfied or resolved.
        tools: ``which`` names; any one found (PATH or a `probe_dirs` folder)
            counts the capability as present.
        probe_dirs: Extra folders probed for `tools[0]`, or a callable returning
            them (versioned installs put tools off PATH, e.g.
            ``/usr/local/cuda-13.1/bin`` — a callable re-globs after installs).
        apt: Candidate apt package groups, best first; the first group whose
            every package has a candidate is used. The CUDA toolkit resolves
            dynamically instead (see `_CUDA_CANDIDATES`).
        cmake_flag: Optional ``(found_dir, packages) -> flag`` hook. `found_dir`
            is the dir holding the tool's real binary (a PATH hit is resolved
            through symlinks: ``/usr/local/bin/nvcc`` -> the cuda-* bin dir),
            or None when the tool is absent and `packages` is the chosen apt
            set (the hook knows where those packages put the binary). Returns
            a ``-D`` flag so the build uses the real path — cmake infers
            toolkit roots from it, which a PATH symlink would break.
    """

    key: str
    label: str
    tools: tuple[str, ...]
    probe_dirs: Any = ()
    apt: tuple[tuple[str, ...], ...] = ()
    cmake_flag: Any = None


def _cuda_bins() -> tuple[str, ...]:
    """Folders that may hold ``nvcc``: the link plus versioned toolkit roots."""
    out = ["/usr/local/cuda/bin"]
    for root in ("/usr/local/cuda-*/bin", "/usr/lib/cuda-*/bin", "/opt/cuda/bin"):
        out += sorted(glob.glob(root), reverse=True)
    return tuple(out)


CAPS: dict[str, Capability] = {
    "git": Capability("git", "git", ("git",), apt=(("git",),)),
    "cmake": Capability("cmake", "cmake", ("cmake",), apt=(("cmake",),)),
    "cxx": Capability("cxx", "a C/C++ compiler (gcc or clang)",
                      ("c++", "g++", "clang++", "cc", "gcc", "clang"),
                      apt=(("build-essential",), ("clang",))),
    "cudatk": Capability("cudatk", "nvcc (CUDA toolkit)", ("nvcc",),
                         probe_dirs=_cuda_bins, cmake_flag=lambda found, pkgs:
                         f"-DCMAKE_CUDA_COMPILER={found}/nvcc" if found else
                         "-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc"
                         if any(p.startswith("cuda-compiler-") for p in pkgs)
                         else None),
    "rocm": Capability("rocm", "hipcc (ROCm)", ("hipcc",),
                       probe_dirs=("/opt/rocm/bin",), apt=(("rocm-hip-sdk",),)),
    "vulkan": Capability("vulkan", "glslc (Vulkan SDK)", ("glslc",),
                         apt=(("glslc",), ("shaderc",))),
    # Some builds (sd.cpp) require glslangValidator alongside glslc; separate
    # capability since a capability is satisfied by ANY of its tools.
    "glslang": Capability("glslang", "glslangValidator (glslang-tools)",
                          ("glslangValidator",), apt=(("glslang-tools",),)),
    # sd.cpp's ggml-vulkan find_package(SPIRV-Headers CONFIG REQUIRED); the
    # spirv-headers deb ships the cmake config file, probed directly.
    "spirvhdr": Capability("spirvhdr", "SPIRV-Headers cmake package",
                           ("SPIRV-HeadersConfig.cmake",),
                           probe_dirs=("/usr/lib/cmake/SPIRV-Headers",
                                       "/usr/lib/x86_64-linux-gnu/cmake/SPIRV-Headers",
                                       "/usr/local/lib/cmake/SPIRV-Headers"),
                           apt=(("spirv-headers",),)),
    # find_package(Vulkan) needs headers + the loader lib, which a bare glslc
    # install does not provide; probed through the header file itself.
    # libvulkan-dev pulls the headers as a dependency (the bare vulkan-headers
    # package has no apt candidate on Ubuntu 26.04).
    "vulkandev": Capability("vulkandev", "Vulkan headers (libvulkan-dev)",
                            ("vulkan.h",),
                            probe_dirs=("/usr/include/vulkan",
                                        "/usr/local/include/vulkan"),
                            apt=(("libvulkan-dev",),)),
}

# CUDA toolkit package sets apt may offer, newest first. The number is the
# newest GCC *major* that toolkit's nvcc accepts as the host compiler: when the
# host compiler is newer, a compat g++ is added and the build gets
# -DCMAKE_CUDA_HOST_COMPILER (see `_cuda_plan`).
CUDA_CANDIDATES: tuple[tuple[tuple[str, ...], int], ...] = (
    (("cuda-compiler-13-1", "cuda-cudart-dev-13-1", "libcublas-dev-13-1"), 15),
    (("cuda-compiler-13", "cuda-cudart-dev-13", "libcublas-dev-13"), 15),
    (("cuda-compiler-12-8", "cuda-cudart-dev-12-8", "libcublas-dev-12-8"), 13),
    (("nvidia-cuda-toolkit",), 13),
)


@dataclass(frozen=True)
class DepPlan:
    """The system packages a source build needs, and how the build uses them.

    Attributes:
        missing: Labels of needs that are absent AND cannot be resolved to
            packages (or the apt lookup failed).
        packages: apt package names to install (deduplicated, in choice order).
        cmake_flags: Extra ``-D`` flags the dependency choice requires
            (compat host compiler, toolkit root).
        probe_dirs: Folders to probe for tools after the packages install.
        no_pm: No apt on this system: `packages` cannot be used, the user
            installs `missing` by hand.
    """

    missing: tuple[str, ...] = ()
    packages: tuple[str, ...] = ()
    cmake_flags: tuple[str, ...] = ()
    probe_dirs: tuple[str, ...] = ()
    no_pm: bool = False


def _probe_dirs(cap: Capability) -> tuple[str, ...]:
    """A capability's probe dirs, resolved when callable (fresh after installs)."""
    d = cap.probe_dirs
    return tuple(d() if callable(d) else d)


def _have(which: Which, cap: Capability) -> bool:
    """Any of a capability's tools on PATH or in its probe dirs."""
    if any(which(t) for t in cap.tools):
        return True
    return bool(cap.tools) and any(
        (Path(d) / cap.tools[0]).is_file() for d in _probe_dirs(cap))


def missing_caps(needs: Iterable[str], which: Which = shutil.which) -> tuple[str, ...]:
    """Labels of capabilities whose tools are not installed."""
    return tuple(c.label for key in needs if (c := CAPS.get(key)) and not _have(which, c))


def _apt_candidate(run: Run) -> Apt:
    """The apt-cache policy lookup: candidate version or None for unknown pkgs."""
    def apt(pkg: str) -> str | None:
        try:
            r = run(["apt-cache", "policy", pkg], capture_output=True, text=True)
        except (OSError, subprocess.SubprocessError):
            return None
        if getattr(r, "returncode", 1) != 0:
            return None
        m = re.search(r"^\s*Candidate:\s*(\S+)", getattr(r, "stdout", "") or "", re.M)
        return None if not m or m.group(1) in ("(none)", "") else m.group(1)
    return apt


def _gcc_major(which: Which, apt: Apt, run: Run) -> int:
    """The newest GCC major the host compiles with: installed, else apt's pick."""
    for cc in ("g++", "gcc"):
        if which(cc):
            try:
                r = run([cc, "-dumpversion"], capture_output=True, text=True)
                if getattr(r, "returncode", 1) == 0:
                    v = (getattr(r, "stdout", "") or "").strip().split(".")[0]
                    if v.isdigit():
                        return int(v)
            except (OSError, subprocess.SubprocessError):
                pass
    cand = apt("g++") or apt("gcc") or ""
    m = re.search(r"(\d+)\.", cand)
    return int(m.group(1)) if m else 0


def _cuda_plan(gcc: int, apt: Apt) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The CUDA toolkit package set plus any compat flags for the host compiler."""
    for pkgs, max_gcc in CUDA_CANDIDATES:
        if not all(apt(p) for p in pkgs):
            continue
        if gcc and gcc > max_gcc:
            compat = f"g++-{max_gcc}"
            if not apt(compat):
                continue                            # no usable host compiler: next set
            return (*pkgs, compat), (f"-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/{compat}",)
        return pkgs, ()
    return (), ()


def dep_plan(needs: Iterable[str], *, which: Which = shutil.which,
             apt: Apt | None = None, run: Run = subprocess.run) -> DepPlan:
    """Resolve capability needs to packages: present tools skipped, rest mapped to apt.

    Args:
        needs: Capability keys (from `Recipe.deps`, ``""`` group plus the
            chosen backend's group).
        which: ``shutil.which`` compatible lookup.
        apt: Package-name -> candidate-version lookup; None uses ``apt-cache
            policy`` (when apt-cache exists; else the plan is `no_pm`).
        run: ``subprocess.run`` compatible (apt-cache, ``gcc -dumpversion``).

    Returns:
        The resolved plan: packages + build flags, missing labels for what
        could not be resolved.
    """
    # nvcc always gets pinned to its real path: cmake derives the toolkit
    # root from it, so a PATH symlink (``/usr/local/bin/nvcc`` -> cuda-*), a
    # probe dir (``/usr/local/cuda-*/bin``), or a package that installs off
    # PATH all need the explicit ``-D``. Computed twice: once with what's
    # installed now, once knowing the chosen packages.
    flags = _tool_flags(needs, which, ())
    missing_needs = [CAPS[k] for k in needs if k in CAPS and not _have(which, CAPS[k])]
    if not missing_needs:
        return DepPlan(cmake_flags=tuple(flags))
    if apt is None:
        if which("apt-cache") is None:
            return DepPlan(missing=tuple(c.label for c in missing_needs),
                           cmake_flags=tuple(flags), no_pm=True)
        apt = _apt_candidate(run)
    packages: list[str] = []
    missing: list[str] = []
    flags = list(flags)
    gcc = _gcc_major(which, apt, run) if any(c.key == "cudatk" for c in missing_needs) else 0
    for cap in missing_needs:
        if cap.key == "cudatk":
            pkgs, fl = _cuda_plan(gcc, apt)
            packages += pkgs
            flags += fl
            if not pkgs:
                missing.append(cap.label)
            continue
        chosen = next((g for g in cap.apt if all(apt(p) for p in g)), ())
        if chosen:
            packages += chosen
        else:
            missing.append(cap.label)
    flags += _tool_flags(needs, which, packages)
    probes = tuple(d for c in missing_needs for d in _probe_dirs(c))
    return DepPlan(tuple(missing), tuple(dict.fromkeys(packages)),
                   tuple(dict.fromkeys(flags)), probes)


def _tool_flags(needs: Iterable[str], which: Which,
                packages: Iterable[str]) -> list[str]:
    """``-D`` flags pinning a capability's tool to its real location.

    A PATH hit is resolved through symlinks (a ``/usr/local/bin/nvcc`` symlink
    breaks cmake's toolkit-root inference: it would look for cuda_runtime.h
    under /usr/local/include). Failing that, probe dirs; failing that, the
    hook maps the chosen packages to the path they install to."""
    out: list[str] = []
    pkgs = tuple(packages)
    for key in needs:
        cap = CAPS.get(key)
        if not cap or cap.cmake_flag is None or not cap.tools:
            continue
        hit = which(cap.tools[0])
        found = (str(Path(hit).resolve().parent) if hit else
                 next((d for d in _probe_dirs(cap)
                       if (Path(d) / cap.tools[0]).is_file()), None))
        flag = cap.cmake_flag(found, pkgs)
        if flag:
            out.append(flag)
    return out


def dep_commands(packages: Iterable[str]) -> list[list[str]]:
    """The argv list to install packages (empty when none are needed).

    Args:
        packages: The apt package names (`DepPlan.packages`).

    Returns:
        ``sudo apt-get`` commands: update first, then install.
    """
    if not packages:
        return []
    return [["sudo", "apt-get", "update", "-qq"],
            ["sudo", "apt-get", "install", "-y", *packages]]


def recipe_needs(recipe: Any, backend: str) -> tuple[str, ...]:
    """The capability keys a recipe needs for `backend` (``""`` group + backend's)."""
    deps = getattr(recipe, "deps", None) or {}
    return (*deps.get("", ()), *deps.get(backend, ()))


def main(argv: list[str]) -> int:
    """``python -m llamactl.deps [--backend B]``: print the resolved package set."""
    backend = ""
    if "--backend" in argv:
        i = argv.index("--backend")
        backend = argv[i + 1] if i + 1 < len(argv) else ""
    needs = ("git", "cmake", "cxx", "cudatk" if backend == "cuda" else "")
    plan = dep_plan(tuple(n for n in needs if n))
    for p in plan.packages:
        print(p)
    for f in plan.cmake_flags:
        print(f)
    for m in plan.missing:
        print(f"# unresolved: {m}", file=sys.stderr)
    return 1 if plan.missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
