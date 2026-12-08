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
        submodules: Git submodule paths a source build must init after the
            shallow fetch (e.g. sd.cpp's vendored ``ggml`` and ``libwebp``).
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
    submodules: tuple[str, ...] = ()


def _gpu_deps() -> dict[str, tuple[str, ...]]:
    """The source-build needs shared by GPU recipes (toolchain + backend toolkits)."""
    return {"": ("git", "cmake", "cxx"),
            "cuda": ("cudatk",), "rocm": ("rocm",),
            "vulkan": ("vulkan", "vulkandev", "glslang", "spirvhdr")}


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
    "sdcpp": Recipe(
        name="sdcpp",
        repo="leejet/stable-diffusion.cpp",
        methods=("release", "source"),
        tag=r"master-\d+-\w+",
        # Linux ships cpu/vulkan/rocm builds only — CUDA hosts take the vulkan
        # release or a --from-source build.
        assets={
            ("linux", "x64", "cpu"):
                r"sd-master-.*-bin-Linux-Ubuntu-.*-x86_64\.zip",
            ("linux", "x64", "vulkan"):
                r"sd-master-.*-bin-Linux-Ubuntu-.*-x86_64-vulkan\.zip",
            ("linux", "x64", "rocm"):
                r"sd-master-.*-bin-Linux-Ubuntu-.*-x86_64-rocm-.*\.zip",
            ("macos", "arm64", "metal"):
                r"sd-master-.*-bin-Darwin-macOS-.*-arm64\.zip",
        },
        bin="sd-server",
        source="https://github.com/leejet/stable-diffusion.cpp",
        # The server frontend is pnpm-built; skip it so the build stays
        # toolchain-only (the HTTP API is unaffected).
        cmake={"": ("-DBUILD_SHARED_LIBS=OFF", "-DSD_SERVER_BUILD_FRONTEND=OFF"),
               "cuda": ("-DSD_CUDA=ON",),
               "rocm": ("-DSD_HIPBLAS=ON",),
               "vulkan": ("-DSD_VULKAN=ON",)},
        targets=("sd-server",),
        smoke=("{bin}", "--version"),
        deps=_gpu_deps(),
        space=_gpu_space(),
        # ggml is a submodule; libwebp is needed by the default SD_WEBP=ON.
        # The server-frontend submodule stays out (frontend build is off).
        submodules=("ggml", "thirdparty/libwebp"),
    ),
    "whisper": Recipe(
        name="whisper",
        repo="ggml-org/whisper.cpp",
        methods=("release", "source"),
        # Only bNNNN build tags carry the linux binary bundle; vX.Y.Z tags are
        # release notes without assets.
        tag=r"b\d+",
        assets={("linux", "x64", "cpu"): r"whisper-bin-ubuntu-x64\.tar\.gz"},
        bin="whisper-server",
        source="https://github.com/ggml-org/whisper.cpp",
        cmake={"": ("-DBUILD_SHARED_LIBS=OFF", "-DWHISPER_BUILD_SERVER=ON"),
               "cuda": ("-DGGML_CUDA=ON",),
               "vulkan": ("-DGGML_VULKAN=ON",)},
        targets=("whisper-server",),
        deps=_gpu_deps(),
        space={"": 2048, "cuda": 6144, "vulkan": 4096},
    ),
    "audiocpp": Recipe(
        name="audiocpp",
        repo="0xShug0/audio.cpp",
        methods=("release",),
        tag=r"v\d+\.\d+\.\d+",
        assets={
            ("linux", "x64", "cpu"): r"audio-{tag}-bin-ubuntu-x64-cpu\.tar\.gz",
            ("linux", "x64", "vulkan"):
                r"audio-{tag}-bin-ubuntu-x64-vulkan\.tar\.gz",
            # The only Linux CUDA bundle is the colab build; it pairs with the
            # matching cudart companion below.
            ("linux", "x64", "cuda-12.8"):
                r"audio-{tag}-bin-ubuntu-x64-cuda12\.8-colab\.tar\.gz",
            ("linux", "x64", "rocm"):
                r"audio-{tag}-bin-ubuntu-x64-rocm.*\.tar\.gz",
            ("macos", "arm64", "metal"):
                r"audio-{tag}-bin-macos-arm64-metal\.tar\.gz",
            ("macos", "x64", "metal"):
                r"audio-{tag}-bin-macos-x64-metal\.tar\.gz",
        },
        companions={("linux", "x64", "cuda-12.8"):
                    r"audio-{tag}-cudart-ubuntu-x64-cuda12\.8\.tar\.gz"},
        bin="audiocpp_server",
    ),
    "koboldcpp": Recipe(
        name="koboldcpp",
        repo="LostRuins/koboldcpp",
        methods=("release",),
        tag=r"v\d+\.\d+\.\d+",
        # KoboldCpp ships bare binaries, not archives: linux-x64 bundles CUDA,
        # -nocuda is CPU-only; there is no Vulkan/ROCm linux asset.
        assets={
            ("linux", "x64", "cuda"): r"koboldcpp-linux-x64$",
            ("linux", "x64", "cpu"): r"koboldcpp-linux-x64-nocuda$",
            ("macos", "arm64", "metal"): r"koboldcpp-mac-arm64$",
        },
        bin="koboldcpp-*",
        smoke=("{bin}", "--version"),
    ),
    "strata": Recipe(
        name="strata",
        repo="Niko1221/Strata",
        methods=("release",),
        tag=r"v\d+\.\d+\.\d+",
        # The install is the backend-neutral control CLI (asset names carry their
        # own component version, not the release tag): `strata launch` fetches the
        # engine build for the GPU and the model pack itself on first run. No
        # CPU/Vulkan engine exists, so those backends have no asset.
        assets={
            ("linux", "x64", "cuda"):
                r"strata-control-[\d.]+-linux-x86_64\.tar\.gz",
            ("linux", "x64", "rocm"):
                r"strata-control-[\d.]+-linux-x86_64\.tar\.gz",
            ("linux", "aarch64", "cuda"):
                r"strata-control-[\d.]+-linux-aarch64\.tar\.gz",
            ("macos", "arm64", "metal"):
                r"strata-control-[\d.]+-macos-arm64\.tar\.gz",
        },
        bin="bin/strata",
        smoke=("{bin}", "--help"),
    ),
}
"""Installable engines by name (later phases add theirs)."""
