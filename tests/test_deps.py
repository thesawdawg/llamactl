"""deps: capability->package resolution for source builds (SPEC 22.12)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from llamactl import deps

NEEDS = ("git", "cmake", "cxx", "cudatk")

# apt tables keyed by distro shape: package -> candidate version
APT_26 = {"git": "2.51", "cmake": "4.2.3", "build-essential": "12.12",
          "g++": "4:15.2.0", "g++-13": "13.4.0",
          "cuda-compiler-13-1": "13.1.115", "cuda-cudart-dev-13-1": "13.1.80",
          "libcublas-dev-13-1": "13.2.1", "nvidia-cuda-toolkit": "12.4.131"}
APT_24 = {"git": "2.43", "cmake": "3.28", "build-essential": "12.10",
          "g++": "4:13.2.0", "nvidia-cuda-toolkit": "12.0.140"}
APT_GCC15_CUDA124 = {"git": "2.51", "cmake": "4.2.3", "build-essential": "12.12",
                     "g++": "4:15.2.0", "g++-13": "13.4.0",
                     "nvidia-cuda-toolkit": "12.4.131"}


def _none(_: str) -> None:
    return None


def _fail(argv: list[str], **kw: Any) -> Any:
    """A `run` whose every probe fails (no installed compiler)."""
    from types import SimpleNamespace
    return SimpleNamespace(returncode=1, stdout="", stderr="")


@pytest.fixture()
def no_cuda_on_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend no CUDA toolkit dirs exist (the real FS probe is honest)."""
    monkeypatch.setitem(deps.CAPS, "cudatk",
                        replace(deps.CAPS["cudatk"], probe_dirs=()))


def test_nothing_missing_no_packages() -> None:
    """A host with every tool resolves to an empty plan."""
    have_all = lambda t: "/usr/bin/" + t
    plan = deps.dep_plan(NEEDS, which=have_all)
    assert plan.packages == () and plan.missing == ()


def test_ubuntu26_picks_cuda_13(no_cuda_on_disk: None) -> None:
    """GCC-15 host: the CUDA 13.1 toolkit set (nvcc accepts gcc-15 hosts)."""
    plan = deps.dep_plan(NEEDS, which=_none, apt=APT_26.get, run=_fail)
    assert "cuda-compiler-13-1" in plan.packages
    assert "libcublas-dev-13-1" in plan.packages
    assert "g++-13" not in plan.packages
    # cuda-compiler-* installs nvcc off PATH: cmake needs the explicit path
    assert plan.cmake_flags == ("-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc",)


def test_ubuntu24_picks_plain_toolkit(no_cuda_on_disk: None) -> None:
    """GCC-13 host with only nvidia-cuda-toolkit: plain package, no compat."""
    plan = deps.dep_plan(NEEDS, which=_none, apt=APT_24.get, run=_fail)
    assert "nvidia-cuda-toolkit" in plan.packages
    assert plan.cmake_flags == ()


def test_too_new_gcc_gets_compat_compiler(no_cuda_on_disk: None) -> None:
    """GCC-15 host with only CUDA 12.4: toolkit + g++-13 + host-compiler flag."""
    plan = deps.dep_plan(NEEDS, which=_none, apt=APT_GCC15_CUDA124.get, run=_fail)
    assert "nvidia-cuda-toolkit" in plan.packages
    assert "g++-13" in plan.packages
    assert "-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13" in plan.cmake_flags


def test_unresolvable_stays_missing(no_cuda_on_disk: None) -> None:
    """No CUDA packages in apt at all: the label stays as the missing message."""
    apt = {"git": "2.51", "cmake": "4.2.3", "build-essential": "12"}.get
    plan = deps.dep_plan(NEEDS, which=_none, apt=apt, run=_fail)
    assert plan.missing == ("nvcc (CUDA toolkit)",)
    assert not any("cuda" in p for p in plan.packages)


def test_no_apt_marks_no_pm(no_cuda_on_disk: None) -> None:
    """A non-apt system reports needs but no packages (install by hand)."""
    plan = deps.dep_plan(NEEDS, which=_none)        # no apt-cache either
    assert plan.no_pm and plan.packages == ()
    assert "nvcc (CUDA toolkit)" in plan.missing


def test_path_symlink_pins_real_nvcc(tmp_path: Any,
                                     no_cuda_on_disk: None) -> None:
    """nvcc on PATH via a symlink still yields the real toolkit path.

    cmake infers the toolkit root from the compiler path; a /usr/local/bin
    symlink would make it search /usr/local/include and fail.
    """
    cuda_bin = tmp_path / "cuda-13.1" / "bin"
    cuda_bin.mkdir(parents=True)
    real = cuda_bin / "nvcc"
    real.write_text("")
    link_dir = tmp_path / "bin"
    link_dir.mkdir()
    (link_dir / "nvcc").symlink_to(real)
    which = lambda t: str(link_dir / t) if t == "nvcc" else "/usr/bin/" + t
    plan = deps.dep_plan(NEEDS, which=which)
    assert plan.cmake_flags == (f"-DCMAKE_CUDA_COMPILER={real}",)


def test_dep_commands_shape() -> None:
    """The install runs apt-get update then apt-get install -y."""
    cmds = deps.dep_commands(("a", "b"))
    assert cmds[0][:3] == ["sudo", "apt-get", "update"]
    assert cmds[1][:4] == ["sudo", "apt-get", "install", "-y"]
    assert cmds[1][4:] == ["a", "b"]
    assert deps.dep_commands(()) == []


def test_missing_caps_labels_match_legacy(no_cuda_on_disk: None) -> None:
    """The labels a plan shows are the ones missing_tools always produced."""
    got = deps.missing_caps(NEEDS, _none)
    assert got == ("git", "cmake", "a C/C++ compiler (gcc or clang)",
                   "nvcc (CUDA toolkit)")


def test_vulkan_headers_need_libvulkan_dev(monkeypatch: pytest.MonkeyPatch) -> None:
    """glslc alone does not satisfy a Vulkan build: without vulkan.h the plan
    must add libvulkan-dev/vulkan-headers."""
    monkeypatch.setitem(deps.CAPS, "vulkandev",
                        replace(deps.CAPS["vulkandev"], probe_dirs=()))
    which = lambda t: "/usr/bin/" + t if t == "glslc" else None
    plan = deps.dep_plan(("vulkan", "vulkandev"), which=which, apt=lambda p: "1.0")
    assert plan.packages == ("libvulkan-dev",)
    assert plan.missing == ()
