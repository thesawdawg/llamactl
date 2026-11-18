"""ik_llama.cpp (phase 37): its flag dialect, throttled source builds, managed upstreams."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llamactl import schema
from llamactl.command import build_command
from llamactl.config import Config, EngineSettings, Preset, Profile
from llamactl.engines import ik_llamacpp, procs
from llamactl.engines.base import EngineModel
from llamactl.installer import _build_jobs
from llamactl.serving import STATE_READY

MODEL = "/models/m.gguf"


def _cmd(prof: Profile, engine: str) -> list[str]:
    return build_command(Config(bin_dir="/bin"), MODEL, prof, 8080, engine=engine)


def test_ik_command_omits_unsupported_llamacpp_flags() -> None:
    """An ik launch must not carry flags ik lacks: the server would refuse to start."""
    prof = Profile(fit="auto", fit_target=256, load_mode="full", cache_reuse=256,
                   sleep_idle=30, extra_args="")
    ik = _cmd(prof, "ik_llamacpp")
    for flag in ("-fit", "-fitt", "--load-mode", "--cache-reuse", "--sleep-idle-seconds"):
        assert flag not in ik, flag
    llama = _cmd(prof, "llamacpp")
    for flag in ("-fit", "--load-mode", "--cache-reuse", "--sleep-idle-seconds"):
        assert flag in llama, flag


def test_ik_flags_emit_only_for_ik() -> None:
    """ik's own flags render in its dialect and never in a llama.cpp command."""
    prof = Profile(run_time_repack=True, attn_max_batch=2048,
                   offload_active_experts=False, fused_moe=False,
                   cuda_params="offload-batch-size=512")
    ik = _cmd(prof, "ik_llamacpp")
    assert "-rtr" in ik
    pairs = dict(zip(ik, ik[1:]))
    assert pairs["-amb"] == "2048"
    assert pairs["-cuda"] == "offload-batch-size=512"
    assert "-no-ooae" in ik and "-no-fmoe" in ik
    llama = _cmd(prof, "llamacpp")
    for flag in ("-rtr", "-amb", "-no-ooae", "-no-fmoe", "-cuda"):
        assert flag not in llama, flag


@pytest.mark.parametrize("value,want", [("auto", "-1"), ("all", "999"), ("12", "12")])
def test_ik_gpu_layers_is_numeric(value: str, want: str) -> None:
    """ik parses -ngl with std::stoi: symbolic llama.cpp values crash it ("stoi")."""
    ik = _cmd(Profile(gpu_layers=value), "ik_llamacpp")
    assert dict(zip(ik, ik[1:]))["-ngl"] == want
    llama = _cmd(Profile(gpu_layers=value), "llamacpp")
    assert dict(zip(llama, llama[1:]))["-ngl"] == value


def test_ik_cpu_only_omits_no_op_offload() -> None:
    """The CPU-only flag set contains --no-op-offload, which ik does not know."""
    ik = _cmd(Profile(cpu_only=True), "ik_llamacpp")
    assert "--no-op-offload" not in ik
    assert "--no-op-offload" in _cmd(Profile(cpu_only=True), "llamacpp")


def test_for_engine_scoping() -> None:
    """for_engine returns shared plus engine-scoped settings, never another engine's."""
    ik = {s.key for s in schema.for_engine("ik_llamacpp")}
    llama = {s.key for s in schema.for_engine("llamacpp")}
    assert {"run_time_repack", "attn_max_batch", "ctx_size"} <= ik
    assert {"fit", "load_mode", "ctx_size"} <= llama
    assert "fit" not in ik and "run_time_repack" not in llama


@pytest.mark.parametrize("ram,cpus,want", [
    (64 * 2**30, 24, 16),      # RAM-bound: 64 GiB free -> 16 jobs, not 24
    (4 * 2**30, 24, 2),        # very low free RAM -> the floor of 2
    (64 * 2**30, 4, 4),        # CPU-bound
    (64 * 2**30, 1, 1),        # single-core host
])
def test_build_jobs_throttled(ram: int, cpus: int, want: int) -> None:
    """The source-build job count is bounded by free RAM and CPUs (the OOM fix)."""
    assert _build_jobs(lambda: ram, lambda: cpus) == want


def _engine(tmp_path: Path, launched: list[list[str]], killed: list[int],
            monkeypatch: pytest.MonkeyPatch) -> ik_llamacpp.IkLlamaCpp:
    """An ik engine whose processes are faked: launch argv is recorded, never run."""
    monkeypatch.setattr(procs, "terminate_group", lambda pid: killed.append(pid))
    return ik_llamacpp.IkLlamaCpp(
        state_file=tmp_path / "ik.json",
        popen=lambda argv, **kw: (launched.append(argv), SimpleNamespace(pid=4242))[1],
        health=lambda url: STATE_READY,
        alive=lambda pid: True,
        clock=lambda: 0.0,
        store=lambda: SimpleNamespace(get=lambda name: None))


def _cfg(bin_dir: Path, tmp_path: Path) -> Config:
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "llama-server").write_text("#!/bin/sh\n")
    return Config(bin_dir=str(tmp_path), model_dirs=["/models"],
                  engines={"ik_llamacpp": EngineSettings(bin=str(bin_dir / "llama-server"))})


def test_upstream_launches_ik_binary_and_stops(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """`upstream` builds an ik-dialect command against the ik binary; `stop` kills it."""
    launched: list[list[str]] = []
    killed: list[int] = []
    eng = _engine(tmp_path, launched, killed, monkeypatch)
    cfg = _cfg(tmp_path / "ikbin", tmp_path)
    model = EngineModel("ik_llamacpp", MODEL, "text", 1 << 30, (Path(MODEL),), ())
    up = eng.upstream(cfg, model, Preset(profile=Profile(fit="auto", run_time_repack=True)))

    up.start()
    assert len(launched) == 1
    argv = launched[0]
    assert argv[0].endswith("/llama-server") and "ikbin" in argv[0]
    pairs = dict(zip(argv, argv[1:]))
    assert pairs["-m"] == MODEL
    assert pairs["--host"] == "127.0.0.1" and "--api-key" in pairs and "--port" in pairs
    assert "-rtr" in argv and "-fit" not in argv          # dialect: ik flags only
    entries = json.loads((tmp_path / "ik.json").read_text())
    assert entries[0]["served"] == "ik_llamacpp/m" and entries[0]["pid"] == 4242

    up.stop()
    assert killed == [4242]
    assert not (tmp_path / "ik.json").exists() or not json.loads(
        (tmp_path / "ik.json").read_text())


def test_resident_and_unload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tracked process reports as a residency row and `unload` stops it by served name."""
    launched: list[list[str]] = []
    killed: list[int] = []
    eng = _engine(tmp_path, launched, killed, monkeypatch)
    cfg = _cfg(tmp_path / "ikbin", tmp_path)
    model = EngineModel("ik_llamacpp", MODEL, "text", 1 << 30, (Path(MODEL),), ())
    eng.upstream(cfg, model, Preset()).start()

    rows = eng.resident(cfg)
    assert [r.served for r in rows] == ["ik_llamacpp/m"]
    assert rows[0].engine == "ik_llamacpp"

    eng.unload(cfg, "ik_llamacpp/m")
    assert killed == [4242]
    assert eng.resident(cfg) == []


def test_detect_uses_configured_or_installed_bin(tmp_path: Path) -> None:
    """Detection is location-based (ik's --version looks like mainline's)."""
    eng = ik_llamacpp.IkLlamaCpp(run=lambda argv, **kw: SimpleNamespace(
        stdout="version: 1 (abc)", stderr="", returncode=0))
    assert eng.detect(Config(bin_dir=str(tmp_path))) is None
    cfg = _cfg(tmp_path / "ikbin", tmp_path)
    info = eng.detect(cfg)
    assert info is not None and info.name == "ik_llamacpp"
    assert "ikbin" in info.location
