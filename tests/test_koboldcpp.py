"""KoboldCpp (phase 43): the raw-binary release recipe and the managed adapter."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from unittest.mock import patch

import httpx
import pytest

from llamactl import config, installer
from llamactl.config import Config, EngineSettings, Preset
from llamactl.engines import recipes
from llamactl.engines.base import EngineModel
from llamactl.engines.koboldcpp import KoboldCpp
from llamactl.engines.managed import engine_bin, glob_match
from llamactl.hardware import Device, Host

RECIPE = recipes.RECIPES["koboldcpp"]
BLOB = b"#!/bin/sh\necho ok\n"


def _listing(name: str) -> list[dict]:
    """A one-release GitHub listing with the asset named `name` only."""
    return [{"tag_name": "v1.124.2", "assets": [
        {"name": name, "size": len(BLOB),
         "browser_download_url": f"https://example.test/{name}",
         "digest": "sha256:" + hashlib.sha256(BLOB).hexdigest()}]}]


def _serve(name: str) -> httpx.Client:
    """A github mock serving `_listing(name)` and the asset itself."""
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith(f"/{name}"):
            return httpx.Response(200, content=BLOB)
        if "/releases" in url:
            return httpx.Response(200, json=_listing(name))
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _run(ok: bool = True) -> Callable:
    """A `run` answering every command (the smoke check) successfully."""
    def run(argv: list[str], **kw: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, 0 if ok else 1,
                                           "version: test\n" if ok else "",
                                           "" if ok else "boom")
    return run


def test_release_assets_resolve_per_backend() -> None:
    """CUDA hosts get linux-x64, CPU hosts get -nocuda, ROCm falls back to CPU."""
    rel = installer.resolve_release(_serve("koboldcpp-linux-x64"), RECIPE,
                                    "linux", "x64", "cuda")
    assert rel.tag == "v1.124.2" and rel.assets[0].name == "koboldcpp-linux-x64"
    rel = installer.resolve_release(_serve("koboldcpp-linux-x64-nocuda"), RECIPE,
                                    "linux", "x64", "cpu")
    assert rel.assets[0].name == "koboldcpp-linux-x64-nocuda"
    with pytest.raises(installer.InstallError, match="available: cpu, cuda"):
        installer.resolve_release(_serve("x"), RECIPE, "linux", "x64", "rocm")


def test_raw_binary_install(isolated: SimpleNamespace) -> None:
    """A bare-binary asset installs executable, smokes it, and flips current."""
    cfg = Config()
    name = "koboldcpp-linux-x64-nocuda"
    plan = installer.plan_install(cfg, RECIPE, backend="cpu", http=_serve(name),
                                  host=Host(), run=_run())
    done = installer.execute(plan, cfg, http=_serve(name), run=_run())
    ed = config.DATA_DIR / "engines" / "koboldcpp"
    assert done.current and (ed / "current").resolve() == ed / "v1.124.2"
    binary = ed / "current" / name
    assert binary.is_file() and binary.stat().st_mode & 0o111
    manifest = json.loads((ed / "v1.124.2" / "install.json").read_text())
    assert manifest["bin"] == name
    assert engine_bin(cfg, "koboldcpp", "koboldcpp-*") == ed / "current"


def test_glob_match_and_engine_bin(isolated: SimpleNamespace, tmp_path: Path) -> None:
    """`binary` may be a glob; the bin block's file path still wins."""
    d = tmp_path / "bins"
    d.mkdir()
    (d / "koboldcpp-linux-x64").write_text("x")
    assert glob_match(d, "koboldcpp-*") == d / "koboldcpp-linux-x64"
    assert glob_match(d, "missing-*") is None
    cfg = Config()
    cfg.engines["koboldcpp"] = EngineSettings(bin_dir=str(d))
    assert engine_bin(cfg, "koboldcpp", "koboldcpp-*") == d


def _model(path: Path) -> EngineModel:
    """A text EngineModel for `path`."""
    return EngineModel("koboldcpp", str(path), "text", 1, (path,), frozenset())


def test_argv_renders_settings(tmp_path: Path) -> None:
    """Preset settings become the verified koboldcpp flags."""
    exe = tmp_path / "koboldcpp-linux-x64"
    exe.write_text("x")
    eng = KoboldCpp()
    cfg = Config()
    cfg.engines["koboldcpp"] = EngineSettings(bin_dir=str(tmp_path))
    model = _model(tmp_path / "a.gguf")
    preset = Preset(settings={"gpu_layers": 20, "contextsize": 8192,
                              "moecpu": 8, "sdmodel": "/sd.st",
                              "whispermodel": "/w.bin", "ttsmodel": "/t.gguf",
                              "lazy_mode": "on", "usemmap": "yes", "quiet": "no",
                              "extra_args": "--multiuser 2"})
    argv = eng.argv(cfg, model, preset, "a", 5001)
    assert argv[:5] == [str(exe), "--model", model.ref, "--host", "127.0.0.1"]
    for flag, val in (("--gpulayers", "20"), ("--contextsize", "8192"),
                      ("--moecpu", "8"), ("--sdmodel", "/sd.st"),
                      ("--whispermodel", "/w.bin"), ("--ttsmodel", "/t.gguf"),
                      ("--lazy-mode", "on"), ("--port", "5001")):
        i = argv.index(flag)
        assert argv[i + 1] == val
    assert "--usemmap" in argv and "--quiet" not in argv
    assert argv[-2:] == ["--multiuser", "2"]


def test_scan_media_caps_follow_the_active_preset(tmp_path: Path) -> None:
    """A text GGUF advertises media caps only when its active preset attaches one."""
    gg = tmp_path / "a.gguf"
    gg.write_bytes(b"x")
    info = SimpleNamespace(is_decision=False, is_embedding=False, size=1)
    eng = KoboldCpp(read_info=lambda p: info)
    cfg = Config(model_dirs=[str(tmp_path)])

    with patch("llamactl.library.discover_models", return_value=[gg]):
        (m,) = eng.scan(cfg)
    assert m.caps == frozenset({"chat", "completions"})

    ent = cfg.entry(str(gg))
    ent.presets["custom"] = Preset(settings={"whispermodel": "/w.bin"})
    ent.active = "custom"
    with patch("llamactl.library.discover_models", return_value=[gg]):
        (m,) = eng.scan(cfg)
    assert "transcribe" in m.caps
