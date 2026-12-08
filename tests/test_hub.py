"""Model hub (phase 33): duplicate merging, engine choice, fit sources, and `ls` fields."""
from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import MINI_KVS, gguf_blob, kv_u32
from fakes import FakeSupport
from llamactl import cli, engines, hub
from llamactl.calibration import Calibration
from llamactl.config import Config, EngineSettings, ModelEntry, Preset
from llamactl.engines import llamacpp
from llamactl.engines.base import EngineInfo, EngineModel
from llamactl.onboarding import LlamaLocation

BUILD = "0.5.0-test (build 1, commit abc)"


def _em(engine: str, ref: str, kind: str = "text", size: int = 0,
        files: tuple[Path, ...] = (),
        caps: frozenset[str] = frozenset({"chat"})) -> EngineModel:
    """An `EngineModel` for a fake engine."""
    return EngineModel(engine, ref, kind, size, files, caps)


class _Engine:
    """Minimal `Engine` double: scripted `models`, no `fit` hook."""

    tier = "managed"

    def __init__(self, name: str, models: list[EngineModel]) -> None:
        self.name, self._models = name, list(models)

    def detect(self, cfg: Config) -> EngineInfo:
        """A detected info so `detect_all` keeps the instance."""
        return EngineInfo(self.name, "1.0", "", self.tier, frozenset())

    def models(self, cfg: Config) -> list[EngineModel]:
        """The scripted models."""
        return list(self._models)


class _FitEngine(_Engine):
    """An engine with a `fit` hook returning a scripted (fit, reason) or None."""

    def __init__(self, name: str, models: list[EngineModel],
                 fit_result: "tuple[str, str] | None") -> None:
        super().__init__(name, models)
        self._r = fit_result

    def fit(self, cfg: Config, model: EngineModel, host: Any) -> "tuple[str, str] | None":
        """The scripted fit verdict."""
        return self._r


def _model(path: Path, kvs: list[bytes] = MINI_KVS) -> Path:
    """A sparse >50 MB file starting with a valid GGUF header (as test_cli's _model_file)."""
    with path.open("wb") as fh:
        fh.write(gguf_blob(kvs))
        fh.truncate(60 * 1024 * 1024)
    return path


# --------------------------------------------------------------------------- merging

def test_realpath_and_digest_merge(isolated: SimpleNamespace, tmp_path: Path) -> None:
    """One file via a symlink is one entry; a byte-identical copy joins it by digest."""
    a = tmp_path / "a" / "m.gguf"
    a.parent.mkdir()
    a.write_bytes(b"same-content" * 1000)
    b_dir = tmp_path / "b"
    b_dir.mkdir()
    link = b_dir / "m.gguf"
    link.symlink_to(a)                                  # same realpath
    dup = b_dir / "copy.gguf"
    dup.write_bytes(a.read_bytes())                     # same content, different realpath
    other = tmp_path / "other.gguf"
    other.write_bytes(b"different")
    eng = _Engine("llamacpp", [_em("llamacpp", str(p), size=p.stat().st_size, files=(p,))
                               for p in (a, link, dup, other)])
    models = hub.build(Config(), [eng], isolated.host,
                       fit_gguf=lambda p, i: ("GPU", "GPU"))
    by_key = {m.key: m for m in models}
    assert len(models) == 2
    merged = by_key[str(a)]
    assert [str(p) for p in merged.paths] == sorted(str(p) for p in (a, dup, link))
    assert merged.engines == ("llamacpp",) and merged.present
    assert by_key[str(other)].paths == (other,)
    cfg = Config(models={str(dup): ModelEntry(alias="kept")})
    known = {m.key: m for m in hub.build(cfg, [eng], isolated.host,
                                         fit_gguf=lambda p, i: ("GPU", "GPU"))}
    assert known[str(dup)].alias == "kept"             # the configured duplicate keeps its key


def test_store_models_never_merge(isolated: SimpleNamespace) -> None:
    """Models without files keep their own entries and ``<engine>:<ref>`` keys."""
    eng = _Engine("ollama", [_em("ollama", "q1"), _em("ollama", "q2")])
    models = hub.build(Config(), [eng], isolated.host)
    assert [m.key for m in models] == ["ollama:q1", "ollama:q2"]
    assert all(m.served == f"ollama/{m.alias}" and m.paths == () for m in models)
    assert all(m.fit == hub.FIT_UNKNOWN and m.fit_source == "size" for m in models)


def test_resolve(isolated: SimpleNamespace) -> None:
    """served/alias, key, then unique substring; LookupError on unknown or ambiguous."""
    eng = _Engine("ollama", [_em("ollama", "qwen3-14b"), _em("ollama", "qwen3-8b")])
    models = hub.build(Config(), [eng], isolated.host)
    assert hub.resolve("ollama/qwen3-14b", models).key == "ollama:qwen3-14b"
    assert hub.resolve("ollama:qwen3-8b", models).alias.endswith("8b")
    with pytest.raises(LookupError, match="ambiguous"):
        hub.resolve("qwen3", models)
    with pytest.raises(LookupError, match="no model matches"):
        hub.resolve("nope", models)


# --------------------------------------------------------------------------- engine choice

def test_engine_choice_and_entry_persistence(isolated: SimpleNamespace,
                                             tmp_path: Path) -> None:
    """`ModelEntry.engine` picks the serving engine (only when it can serve it),
    and serialises only when set."""
    p = _model(tmp_path / "m.gguf")
    eng = _Engine("llamacpp", [_em("llamacpp", str(p), size=p.stat().st_size, files=(p,))])
    other = _Engine("lmstudio", [_em("lmstudio", str(p), size=p.stat().st_size, files=(p,))])
    fit = lambda p_, i: ("GPU", "GPU")
    cfg = Config()

    [m] = hub.build(cfg, [eng, other], isolated.host, fit_gguf=fit)
    assert m.engines == ("llamacpp", "lmstudio")
    assert m.engine == "llamacpp" and m.served == m.alias and m.key == str(p)

    cfg.models[str(p)] = ModelEntry(alias="mine", engine="lmstudio")
    [m] = hub.build(cfg, [eng, other], isolated.host, fit_gguf=fit)
    assert m.engine == "lmstudio" and m.served == "lmstudio/mine" and m.alias == "mine"

    cfg.models[str(p)].engine = "gone"
    [m] = hub.build(cfg, [eng, other], isolated.host, fit_gguf=fit)
    assert m.engine == "llamacpp"          # falls back when the stored engine is gone

    assert "engine" not in ModelEntry().to_dict()
    d = ModelEntry(engine="ollama").to_dict()
    assert d["engine"] == "ollama" and ModelEntry.from_dict(d).engine == "ollama"
    assert ModelEntry.from_dict({"alias": "a"}).engine == ""


# --------------------------------------------------------------------------- fit

@pytest.mark.parametrize("verdict,want,reason", [
    ("GPU", "fits", "GPU"), ("GPU+CPU", "spills", "spills to CPU"),
    ("CPU", "spills", "runs on CPU only"), ("NO", "too_big", "NO"),
    ("unsupported", "unknown", "update llama.cpp"),
])
def test_fit_planner_mapping(isolated: SimpleNamespace, tmp_path: Path,
                             verdict: str, want: str, reason: str) -> None:
    """The planner verdict maps to a fit with a one-line reason (source "planner")."""
    p = _model(tmp_path / "m.gguf")
    eng = _Engine("llamacpp", [_em("llamacpp", str(p), size=p.stat().st_size, files=(p,))])
    [m] = hub.build(Config(), [eng], isolated.host,
                    fit_gguf=lambda p_, i: (verdict, reason))
    assert (m.fit, m.fit_source, m.fit_reason) == (want, "planner", reason)


def test_fit_intent_by_kind(isolated: SimpleNamespace, tmp_path: Path) -> None:
    """The fit intent is the default for text, "embed"/"decision" for those kinds."""
    p = _model(tmp_path / "m.gguf")
    seen: list[str] = []
    eng = _Engine("llamacpp", [_em("llamacpp", str(p), kind="embed",
                                   size=p.stat().st_size, files=(p,))])
    hub.build(Config(default_intent="speed"), [eng], isolated.host,
              fit_gguf=lambda p_, i: (seen.append(i), ("GPU", "GPU"))[1])
    assert seen == ["embed"]


def test_fit_engine_hook_and_size_rule(isolated: SimpleNamespace) -> None:
    """An engine's `fit` hook wins (source "engine"); without one the size rule applies."""
    eng = _FitEngine("ollama", [_em("ollama", "q1", size=int(4e9))], ("spills", "needs CPU"))
    [m] = hub.build(Config(), [eng], isolated.host)
    assert (m.fit, m.fit_source, m.fit_reason) == ("spills", "engine", "needs CPU")

    eng._r = None                                        # hook declines -> size rule
    [m] = hub.build(Config(), [eng], isolated.host)
    assert m.fit_source == "size" and m.fit == "fits"    # 4 GB + headroom < 16 GB free

    big = _Engine("ollama", [_em("ollama", "big", size=int(15.5e9))])
    [m] = hub.build(Config(), [big], isolated.host)
    assert (m.fit, m.fit_source) == ("spills", "size")   # over free VRAM, inside VRAM+RAM

    huge = _Engine("ollama", [_em("ollama", "huge", size=int(60e9))])
    [m] = hub.build(Config(), [huge], isolated.host)
    assert m.fit == "too_big"


# --------------------------------------------------------------------------- preset settings

def test_preset_settings_and_validate_settings() -> None:
    """`Preset.settings` serialises only when set; `validate_settings` keeps schema keys."""
    p = Preset("custom", settings={"ctx_size": 4096})
    d = p.to_dict()
    assert d["settings"] == {"ctx_size": 4096}
    assert Preset.from_dict(d).settings == {"ctx_size": 4096}
    assert "settings" not in Preset().to_dict()

    out = engines.validate_settings(
        llamacpp.LlamaCpp(), {"ctx_size": "4096", "bogus": 1, "flash_attn": "on"})
    assert out == {"ctx_size": 4096, "flash_attn": "on"}     # coerced int, unknown dropped


# --------------------------------------------------------------------------- ls integration

def _services(cfg: Config, **kw: Any) -> cli.Services:
    """CLI services for a config, output captured, never a TTY."""
    opts: dict[str, Any] = dict(out=io.StringIO(), err=io.StringIO(), colour=False,
                                tty=lambda: False)
    opts.update(kw)
    return cli.Services(cfg, **opts)


def _llamacpp(bin_dir: Path) -> llamacpp.LlamaCpp:
    """A llama.cpp engine that "finds" the fake llama-server and fakes ``--version``."""
    def run(argv: list[str], **kw: Any) -> SimpleNamespace:
        """Fake subprocess.run answering ``llama-server --version``."""
        return SimpleNamespace(stdout=f"version: {BUILD}", stderr="", returncode=0)

    return llamacpp.LlamaCpp(locate=lambda b: LlamaLocation(str(bin_dir), "config"), run=run)


def test_ls_json_hub_fields_and_kind_filter(isolated: SimpleNamespace,
                                            tmp_path: Path) -> None:
    """``ls --json`` rows carry the hub fields; ``--kind`` filters by them."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    alpha = _model(isolated.model_dir / "alpha.gguf")
    _model(isolated.model_dir / "embed-f16.gguf",
           MINI_KVS + [kv_u32("testarch.pooling_type", 1)])
    cfg = Config(bin_dir=str(bin_dir), model_dirs=[str(isolated.model_dir)])
    eng = _llamacpp(bin_dir)
    kw: dict[str, Any] = dict(
        detect=lambda: isolated.host, calibration=Calibration(), build=lambda: BUILD,
        support=FakeSupport(),
        detect_engines=lambda c: engines.detect_all(c, implemented={"llamacpp": lambda: eng}))
    sv = _services(cfg, **kw)
    assert cli.main(["ls", "--json"], sv) == 0
    rows = {m["alias"]: m for m in json.loads(sv.out.getvalue())["models"]}
    q = rows["alpha"]
    for k in ("kind", "engines", "engine", "caps", "fit", "fit_source", "fit_reason",
              "served", "paths"):
        assert k in q, k
    assert q["kind"] == "text" and q["engines"] == ["llamacpp"] and q["engine"] == "llamacpp"
    assert q["caps"] == sorted(llamacpp.KIND_CAPS["text"]) and q["served"] == "alpha"
    assert q["fit"] == "fits" and q["fit_source"] == "planner" and q["paths"] == [str(alpha)]
    assert rows["embed-f16"]["kind"] == "embed" and rows["embed-f16"]["caps"] == ["embed"]

    sv2 = _services(cfg, **kw)
    assert cli.main(["ls", "--kind", "embed", "--json"], sv2) == 0
    assert [m["alias"] for m in json.loads(sv2.out.getvalue())["models"]] == ["embed-f16"]

    sv3 = _services(cfg, **kw)
    assert cli.main(["ls", "--engine", "ollama"], sv3) == 0
    assert "no models found" in sv3.out.getvalue()


def test_serve_engine_choice(isolated: SimpleNamespace, tmp_path: Path) -> None:
    """``serve --engine`` stores the choice; an engine that cannot serve it exits 2."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "llama-server").write_text("#!/bin/sh\n")
    m = _model(isolated.model_dir / "alpha.gguf")
    cfg = Config(bin_dir=str(bin_dir), model_dirs=[str(isolated.model_dir)],
                 engines={"lmstudio": EngineSettings()})
    eng = _Engine("llamacpp", [_em("llamacpp", str(m), size=m.stat().st_size, files=(m,))])
    lm = _Engine("lmstudio", [_em("lmstudio", str(m), size=m.stat().st_size, files=(m,))])
    kw: dict[str, Any] = dict(
        detect=lambda: isolated.host, build=lambda: BUILD,
        detect_engines=lambda c: [
            *engines.detect_all(c, implemented={"llamacpp": lambda: eng,
                                                "lmstudio": lambda: lm})])

    sv = _services(cfg, **kw)
    assert cli.main(["serve", "alpha", "--engine", "ollama"], sv) == 2
    assert "llamacpp" in sv.err.getvalue() and "lmstudio" in sv.err.getvalue()

    sv = _services(cfg, **kw)
    assert cli.main(["serve", "alpha", "--engine", "lmstudio"], sv) == 1
    assert "lands in a later phase" in sv.err.getvalue()
    saved = json.loads((isolated.cfg_dir / "config.json").read_text())
    assert saved["models"][str(m)]["engine"] == "lmstudio"
