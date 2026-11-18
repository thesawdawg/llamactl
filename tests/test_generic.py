"""Generic argv-template engines (phase 44, SPEC 22.8)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from llamactl.config import Config, EngineSettings, Preset
from llamactl.engines import detect_all
from llamactl.engines.generic import Generic, problems


def _cfg(bin_path: Path, models: Path, **kw: object) -> Config:
    """A config with one generic `hipfire` engine block."""
    cfg = Config()
    cfg.engines["hipfire"] = EngineSettings(
        command=(str(bin_path), "serve", "{model}", "--port", "{port}",
                 "--host", "{host}"),
        health="/v1/models", caps=("chat",), models_dir=str(models), **kw)
    return cfg


def test_detect_scan_and_argv(isolated: SimpleNamespace, tmp_path: Path) -> None:
    """A valid block detects, scans models_dir and renders the template."""
    exe = tmp_path / "hipfire"
    exe.write_text("x")
    exe.chmod(0o755)
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    m = models / "m.bin"
    m.write_bytes(b"x" * 7)
    cfg = _cfg(exe, models, env={"FOO": "1"})
    eng = Generic("hipfire")
    info = eng.detect(cfg)
    assert info is not None and info.location == str(exe)
    assert info.caps == frozenset({"chat"}) and not info.problems
    (em,) = eng.scan(cfg)
    assert em.ref == str(m) and em.kind == "text" and em.size == 7
    argv = eng.argv(cfg, em, Preset(), "m", 5001)
    assert argv == [str(exe), "serve", str(m), "--port", "5001",
                    "--host", "127.0.0.1"]
    assert eng.launch_env(cfg)["FOO"] == "1"


def test_template_validation(isolated: SimpleNamespace, tmp_path: Path) -> None:
    """A template without {model}/{port}, or a missing binary, reports problems."""
    bad = EngineSettings(command=("x", "serve", "{model}"))
    assert problems(bad) == ["command must contain {port}"]
    bad = EngineSettings(command=(str(tmp_path / "nope"), "{model}", "{port}"))
    assert problems(bad) == [f"command[0] not found: {tmp_path / 'nope'}"]
    assert problems(EngineSettings(command=())) == \
        ["engines.<name>.command must be an argv list"]


def test_detect_all_lists_generic_engines(isolated: SimpleNamespace,
                                          tmp_path: Path) -> None:
    """Non-KNOWN blocks with a `command` are probed as generic engines."""
    exe = tmp_path / "hipfire"
    exe.write_text("x")
    exe.chmod(0o755)
    cfg = _cfg(exe, tmp_path)
    (hipfire,) = [s for s in detect_all(cfg) if s.name == "hipfire"]
    assert hipfire.implemented and hipfire.label == "hipfire"
    assert hipfire.info is not None and hipfire.engine is not None
    cfg.engines["bad"] = EngineSettings(command=("x", "{model}"))
    (bad,) = [s for s in detect_all(cfg) if s.name == "bad"]
    assert bad.problems == ("command must contain {port}",)
