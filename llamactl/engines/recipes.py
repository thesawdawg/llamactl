"""Install recipes for engines llamactl can install itself (SPEC 22.12); data only.

A recipe says where an engine's releases live, which asset name matches a given
(os, arch, backend) triple, how to build it from source and how to smoke-check the
result. Later phases add their recipes here: sdcpp (38), whisper/audiocpp (39),
Strata (40), TabbyAPI venv (42), KoboldCpp (43), Lemonade (44).

Asset pattern keys are ``(os, arch, backend)`` with os ``linux``/``macos``/``windows``,
arch ``x64``/``arm64`` and a concrete backend: ``cpu``, ``vulkan``, ``metal``, ``rocm``
or ``cuda-X.Y`` (a CUDA build wants a runtime no newer than the driver's CUDA version,
so each shipped variant is its own key). Pattern ``{tag}`` slots are filled with the
release tag before matching.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Recipe:
    """How to install one engine (SPEC 22.12).

    Attributes:
        name: Engine key (``engines`` config key, ``engines/<name>/`` data folder).
        repo: GitHub ``owner/repo`` for releases and tags.
        methods: Install methods allowed, preferred first: ``release``, ``source``,
            ``venv``.
        tag: Regex a release tag must match.
        track: What "newest" means for this engine: ``release`` (newest complete
            release), ``tag`` (newest matching git tag) or ``branch:<name>`` (the
            named branch's head commit — for source-only engines whose tags lag
            main, e.g. ik_llama.cpp).
        assets: ``(os, arch, backend) -> regex`` matching the main asset name;
            ``{tag}`` is filled with the release tag.
        companions: Same keying, extra assets extracted into the same folder
            (e.g. llama.cpp's ``cudart-`` runtime for CUDA builds).
        bin: Binary path relative to the version folder (llama.cpp release tarballs
            are flat: ``llama-server`` at the top, no ``bin/``).
        source: Git clone URL, "" when the engine cannot be built from source.
        cmake: Backend -> extra ``-D`` flags for a source build (``""`` key applies
            to every backend).
        targets: ``cmake --build --target`` names.
        smoke: Smoke-check argv run inside the version folder; ``{bin}`` is the
            resolved binary path.
        deps: Backend -> capability keys of `deps.CAPS` a source build needs
            (``""`` key applies to every backend); resolved to system packages
            by `deps.dep_plan`.
        space: Backend -> MiB a source build occupies at peak in ``.partial/``
            (clone + build tree + staged binaries); ``""`` is the default and
            `installer.DEFAULT_SOURCE_MB` applies when nothing matches.
    """

    name: str
    repo: str
    methods: tuple[str, ...]
    tag: str
    track: str = "release"
    assets: dict[tuple[str, str, str], str] = field(default_factory=dict)
    companions: dict[tuple[str, str, str], str] = field(default_factory=dict)
    bin: str = ""
    source: str = ""
    cmake: dict[str, tuple[str, ...]] = field(default_factory=dict)
    targets: tuple[str, ...] = ()
    space: dict[str, int] = field(default_factory=dict)
    smoke: tuple[str, ...] = ()
    deps: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {"": ("git", "cmake", "cxx")})


def _gpu_deps() -> dict[str, tuple[str, ...]]:
    """The source-build needs shared by GPU recipes (toolchain + backend toolkits)."""
    return {"": ("git", "cmake", "cxx"),
            "cuda": ("cudatk",), "rocm": ("rocm",), "vulkan": ("vulkan",)}


def _gpu_space() -> dict[str, int]:
    """Peak build-tree MiB for llama.cpp-family sources: GPU kernel objects are
    an order of magnitude heavier than a CPU-only build."""
    return {"": 3072, "cuda": 8192, "rocm": 8192, "vulkan": 6144}


def _llama_assets() -> dict[tuple[str, str, str], str]:
    """The llama.cpp linux/macOS release asset table (surveyed 2026-11-16, b12444)."""
    base = "llama-{tag}-bin-ubuntu"
    return {
        ("linux", "x64", "cuda-13.5"): f"{base}-cuda-13.5-x64.tar.gz",
        ("linux", "x64", "cuda-12.8"): f"{base}-cuda-12.8-x64.tar.gz",
        ("linux", "x64", "rocm"): f"{base}-rocm-10.0-x64.tar.gz",
        ("linux", "x64", "vulkan"): f"{base}-vulkan-x64.tar.gz",
        ("linux", "x64", "cpu"): f"{base}-x64.tar.gz",
        ("linux", "arm64", "cpu"): f"{base}-arm64.tar.gz",
        ("linux", "arm64", "vulkan"): f"{base}-vulkan-arm64.tar.gz",
        ("macos", "arm64", "metal"): "llama-{tag}-bin-macos-arm64.tar.gz",
        ("macos", "x64", "cpu"): "llama-{tag}-bin-macos-x64.tar.gz",
    }


def _llama_companions() -> dict[tuple[str, str, str], str]:
    """CUDA runtime tarballs a CUDA llama.cpp build needs extracted next to it."""
    cudart = "cudart-llama-{tag}-bin-ubuntu-cuda-%s-x64.tar.gz"
    return {("linux", "x64", "cuda-13.5"): cudart % "13.5",
            ("linux", "x64", "cuda-12.8"): cudart % "12.8"}


RECIPES: dict[str, Recipe] = {
    "llamacpp": Recipe(
        name="llamacpp",
        repo="ggml-org/llama.cpp",
        methods=("release", "source"),
        tag=r"b\d+",
        assets=_llama_assets(),
        companions=_llama_companions(),
        bin="llama-server",
        source="https://github.com/ggml-org/llama.cpp",
        cmake={"": ("-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_BUILD_TESTS=OFF",
                    "-DLLAMA_BUILD_EXAMPLES=OFF"),
               "cuda": ("-DGGML_CUDA=ON",),
               "rocm": ("-DGGML_HIP=ON",),
               "vulkan": ("-DGGML_VULKAN=ON",)},
        targets=("llama-server",),
        smoke=("{bin}", "--version"),
        deps=_gpu_deps(),
        space=_gpu_space(),
    ),
    "ik_llamacpp": Recipe(
        name="ik_llamacpp",
        repo="ikawrakow/ik_llama.cpp",
        methods=("source",),
        tag=r"t\d+",
        track="branch:main",
        bin="bin/llama-server",
        source="https://github.com/ikawrakow/ik_llama.cpp",
        cmake={"": ("-DBUILD_SHARED_LIBS=OFF",),
               "cuda": ("-DGGML_CUDA=ON",),
               "rocm": ("-DGGML_HIP=ON",),
               "vulkan": ("-DGGML_VULKAN=ON",)},
        targets=("llama-server",),
        smoke=("{bin}", "--version"),
        deps=_gpu_deps(),
        space=_gpu_space(),
    ),
}
"""Installable engines by name (later phases add theirs)."""
