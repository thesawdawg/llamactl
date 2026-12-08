"""Engine core (phase 32): the registry and detection, secrets.json, and the `engines` CLI."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llamactl import cli, credentials, engines
from llamactl.config import Config, EngineSettings
from llamactl.engines import llamacpp
from llamactl.onboarding import LlamaLocation

VERSION = "1.2.3 (build 4, commit abc)"


def _services(cfg: Config, **kw: Any) -> cli.Services:
    """CLI services for a config, output captured, never a TTY."""
    opts: dict[str, Any] = dict(out=io.StringIO(), err=io.StringIO(), colour=False,
                                tty=lambda: False)
    opts.update(kw)
    return cli.Services(cfg, **opts)


def _impl_found(bin_dir: Path, calls: list | None = None) -> llamacpp.LlamaCpp:
    """A llama.cpp engine that always "finds" llama-server and a fake ``--version``."""

    def run(argv: list[str], **kw: Any) -> SimpleNamespace:
        """Fake subprocess.run answering ``llama-server --version``."""
        if calls is not None:
            calls.append(argv)
        return SimpleNamespace(stdout=f"version: {VERSION}", stderr="", returncode=0)

    return llamacpp.LlamaCpp(locate=lambda b: LlamaLocation(str(bin_dir), "config"), run=run)


def test_detect_all(isolated: SimpleNamespace, tmp_path: Path) -> None:
    """llamacpp is probed; unimplemented configured engines get the later-phase problem;
    a disabled engine is never probed."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cfg = Config(bin_dir=str(bin_dir), engines={
        "ollama": EngineSettings(),
        "lmstudio": EngineSettings(enabled=False),
    })
    probed: list[str] = []

    class Probed:
        """Fake engine that records a detect call."""

        name = "lmstudio"
        tier = "attached"

        def detect(self, cfg: Config) -> None:
            probed.append(self.name)
            return None

    impl = {"llamacpp": lambda: _impl_found(bin_dir), "lmstudio": Probed}
    statuses = engines.detect_all(
        cfg, implemented=impl, get_key=lambda n: "k" if n == "ollama" else "")
    by_name = {s.name: s for s in statuses}
    assert [s.name for s in statuses] == ["llamacpp", "ollama", "lmstudio"]
    ll = by_name["llamacpp"]
    assert ll.info is not None and ll.info.version == VERSION
    assert ll.info.location == str(bin_dir / "llama-server") and ll.info.tier == "managed"
    assert ll.info.caps == llamacpp.SERVER_CAPS
    ol = by_name["ollama"]
    assert ol.implemented is False and ol.problems == (engines.LATER_PHASE,)
    assert ol.key_set is True
    st = by_name["lmstudio"]
    assert st.enabled is False and st.info is None and st.problems == ()
    assert probed == []                                  # disabled engines are never probed


def test_detect_all_missing_llamacpp(isolated: SimpleNamespace) -> None:
    """A missing llama-server reports the onboarding hint as its problem."""
    impl = {"llamacpp": lambda: llamacpp.LlamaCpp(locate=lambda b: LlamaLocation())}
    st = engines.detect_all(Config(), implemented=impl)[0]
    assert st.name == "llamacpp" and st.info is None and st.enabled and st.implemented
    assert any("llama-server" in p for p in st.problems)


def test_secrets_file_mode_and_redaction(isolated: SimpleNamespace) -> None:
    """secrets.json is 0600; the key reaches neither config.json nor ``engines --json``."""
    cfg = Config(engines={"ollama": EngineSettings()})
    credentials.set_key("ollama", "s3cr3t-k3y")
    mode = credentials.SECRETS_FILE.stat().st_mode & 0o777
    assert mode == 0o600 and credentials.get_key("ollama") == "s3cr3t-k3y"
    cfg.save()
    assert "s3cr3t-k3y" not in (isolated.cfg_dir / "config.json").read_text()

    sv = _services(cfg, detect_engines=lambda c: engines.detect_all(
        c, implemented={"llamacpp": lambda: _impl_found(isolated.cfg_dir)}))
    assert cli.main(["engines", "--json"], sv) == 0
    out = sv.out.getvalue()
    assert "s3cr3t-k3y" not in out and '"key": "set"' in out


def test_cli_enable_disable(isolated: SimpleNamespace) -> None:
    """enable creates the block; disable flips it; disabling llama.cpp is refused."""
    cfg = Config()
    sv = _services(cfg)
    assert cli.main(["engines", "enable", "ollama"], sv) == 0
    saved = json.loads((isolated.cfg_dir / "config.json").read_text())
    assert saved["engines"]["ollama"]["enabled"] is True
    assert cli.main(["engines", "disable", "ollama"], sv) == 0
    saved = json.loads((isolated.cfg_dir / "config.json").read_text())
    assert saved["engines"]["ollama"]["enabled"] is False

    assert cli.main(["engines", "disable", "llamacpp"], sv) == 2
    assert "always enabled" in sv.err.getvalue()
    assert cli.main(["engines", "enable", "bogus"], sv) == 2
    assert "ollama" in sv.err.getvalue()                    # the error lists known names


def test_cli_key_store_and_clear(isolated: SimpleNamespace,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """key reads one stdin line, stores it at 0600 and only says "key stored"."""
    cfg = Config()
    monkeypatch.setattr(sys, "stdin", io.StringIO("th3-k3y\n"))
    sv = _services(cfg)
    assert cli.main(["engines", "key", "ollama"], sv) == 0
    assert sv.out.getvalue() == "key stored for ollama\n"
    assert "th3-k3y" not in sv.out.getvalue() + sv.err.getvalue()
    assert credentials.get_key("ollama") == "th3-k3y"
    assert credentials.SECRETS_FILE.stat().st_mode & 0o777 == 0o600

    assert cli.main(["engines", "key", "ollama", "--clear"], sv) == 0
    assert sv.out.getvalue().endswith("key cleared for ollama\n")
    assert cli.main(["engines", "key", "ollama", "--clear"], sv) == 0
    assert sv.out.getvalue().endswith("no key for ollama\n")

    monkeypatch.setattr(sys, "stdin", io.StringIO(""))         # EOF: empty key
    assert cli.main(["engines", "key", "ollama"], sv) == 2


def test_running_ollama_is_found_without_a_config_block(isolated: SimpleNamespace) -> None:
    """An attached daemon is probed at its default URL even when never configured."""
    names = [s.name for s in engines.detect_all(Config(), implemented={"ollama": lambda: _Up()})]
    assert names == ["llamacpp", "ollama"]


class _Up:
    """A stand-in daemon that always answers detection."""

    def detect(self, cfg: Config) -> engines.EngineInfo:
        return engines.EngineInfo("ollama", "0", "", "attached", frozenset(), ())
