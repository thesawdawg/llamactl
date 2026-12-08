"""Strata (phase 40): the launcher-managed adapter and the RAM-rule fit."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from llamactl import config
from llamactl.config import Config, EngineSettings, Preset
from llamactl.engines.base import EngineModel
from llamactl.engines.strata import Strata
from llamactl.gateway import GatewayError
from llamactl.hardware import Device, Host
from llamactl.serving import STATE_READY

import pytest

GB = 2**30


def _engine(state: Path, calls: list | None = None,
            health: Callable[[str], str] = lambda url: STATE_READY) -> Strata:
    """A Strata engine whose CLI runs are recorded, state in `state`."""
    def run(argv: list[str], **kw: object) -> subprocess.CompletedProcess:
        if calls is not None:
            calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "ok\n", "")

    return Strata(run=run, health=health, sleep=lambda s: None,
                  clock=lambda: 0.0, state_file=state)


def _model(pack: Path) -> EngineModel:
    """A text EngineModel for the pack `pack`."""
    return EngineModel("strata", str(pack), "text", pack.stat().st_size, (pack,),
                       frozenset({"chat", "responses", "messages"}))


def _cfg(bin_dir: Path, models_dir: Path | None = None) -> Config:
    cfg = Config()
    cfg.engines["strata"] = EngineSettings(
        bin_dir=str(bin_dir), models_dir=str(models_dir) if models_dir else "")
    return cfg


def test_models_scans_packs(isolated: SimpleNamespace, tmp_path: Path) -> None:
    """models_dir packs list as text models with the verified caps."""
    packs = tmp_path / "packs"
    packs.mkdir()
    pack = packs / "qwen3.8-flash.strata1.q4_0.pack"
    pack.write_bytes(b"x" * 10)
    eng = _engine(tmp_path / "state.json")
    (m,) = eng.models(_cfg(tmp_path, packs))
    assert m.ref == str(pack) and m.kind == "text"
    assert m.caps == frozenset({"chat", "responses", "messages"})
    assert eng.models(_cfg(tmp_path)) == []          # no models_dir: nothing


def test_upstream_launches_and_tracks(isolated: SimpleNamespace,
                                      tmp_path: Path) -> None:
    """start runs `strata launch` on a loopback port and records the launch."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "strata").write_text("x")
    pack = tmp_path / "m.pack"
    pack.write_bytes(b"x")
    calls: list = []
    state = tmp_path / "state.json"
    eng = _engine(state, calls)
    cfg = _cfg(bin_dir)
    up = eng.upstream(cfg, _model(pack),
                      Preset(settings={"context": 8192, "parallel": 2}))
    up.start()
    argv = calls[0]
    assert argv[:2] == [str(bin_dir / "strata"), "launch"]
    for flag, val in (("--model-path", str(pack)), ("--access", "local"),
                      ("--yes", None), ("--no-tui", None),
                      ("--context", "8192"), ("--parallel", "2")):
        i = argv.index(flag)
        if val is not None:
            assert argv[i + 1] == val
    recorded = json.loads(state.read_text())
    assert recorded["ref"] == str(pack) and recorded["port"] == int(
        up.url.rsplit(":", 1)[1])
    up.stop()                                       # launch --stop, record gone
    assert calls[1][:3] == [str(bin_dir / "strata"), "launch", "--stop"]
    assert not state.exists()


def test_upstream_reuses_live_and_refuses_a_second(isolated: SimpleNamespace,
                                                   tmp_path: Path) -> None:
    """A live launch is adopted for the same ref, refused for another."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "strata").write_text("x")
    pack = tmp_path / "m.pack"
    pack.write_bytes(b"x")
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"ref": str(pack), "served": "strata/m",
                                 "port": 8080, "url": "http://127.0.0.1:8080",
                                 "started": 0}))
    eng = _engine(state, [])
    cfg = _cfg(bin_dir)
    up = eng.upstream(cfg, _model(pack), Preset())
    assert up.url == "http://127.0.0.1:8080"
    other = tmp_path / "n.pack"
    other.write_bytes(b"x")
    with pytest.raises(GatewayError, match="one model at a time"):
        eng.upstream(cfg, _model(other), Preset())


def test_fit_uses_the_ram_rule(isolated: SimpleNamespace) -> None:
    """The pack must fit RAM with a ~10 GB OS reserve; VRAM only slows it."""
    eng = _engine(Path("/nonexistent.json"))
    pack = Path("/m.pack")
    model = EngineModel("strata", str(pack), "text", 25 * GB, (pack,), frozenset())
    big = Host(gpus=[Device.of("CUDA0", "GPU", 16 * GB, 16 * GB)],
               ram_total=64 * GB, ram_free=64 * GB)
    assert eng.fit(Config(), model, big)[0] == "fits"
    tight = Host(gpus=[Device.of("CUDA0", "GPU", 16 * GB, 16 * GB)],
                 ram_total=48 * GB, ram_free=20 * GB)
    assert eng.fit(Config(), model, tight)[0] == "spills"
    small = Host(gpus=[Device.of("CUDA0", "GPU", 16 * GB, 16 * GB)],
                 ram_total=30 * GB, ram_free=30 * GB)
    assert eng.fit(Config(), model, small)[0] == "too_big"
