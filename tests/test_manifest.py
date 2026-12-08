"""Headless use: `llamactl apply` manifests, `--pull` downloads and `up --foreground`."""
from __future__ import annotations

import threading
from pathlib import Path

from llamactl import cli, gateway, manifest
from llamactl.config import Preset, Profile
from llamactl.gateway import GatewayState
from test_cli import world  # noqa: F401  (fixture)


def write(path: Path, text: str) -> Path:
    """Write a manifest file and return its path."""
    path.write_text(text)
    return path


def test_apply_serves_exactly_the_manifest(world, capsys, tmp_path) -> None:  # noqa: F811
    """Aliases, intent and settings land in an active preset; --prune drops everything else."""
    world.cfg.set_preset(str(world.llama), Preset("chat", Profile(ctx_size=4096), "tuned"))
    world.cfg.set_preset(str(world.qwen), Preset("chat", Profile(ctx_size=4096), "estimated"))
    man = write(tmp_path / "models.toml", f'''
[[model]]
alias = "coder"
file = "{world.qwen.name}"
intent = "agent"
settings = {{ temp = 0.6 }}

[[model]]
alias = "gone"
file = "not-downloaded.gguf"
''')
    r = world.run(capsys, "apply", str(man), "--prune")
    assert r.code == 1 and "missing" in r.out and "not-downloaded.gguf" in r.out
    ent = world.cfg.models[str(world.qwen)]
    assert ent.alias == "coder" and ent.active == "agent" and set(ent.presets) == {"agent"}
    assert ent.presets["agent"].profile.temp == 0.6
    assert world.cfg.models[str(world.llama)].presets == {}          # not listed: not served
    ini = gateway.render_presets(world.cfg)
    assert "[coder]" in ini and "llama" not in ini


def test_a_bad_manifest_changes_nothing(world, capsys, tmp_path) -> None:  # noqa: F811
    """One invalid entry refuses the whole file before anything is touched."""
    man = write(tmp_path / "models.toml", f'''
[[model]]
alias = "ok"
file = "{world.qwen.name}"

[[model]]
alias = "bad"
file = "{world.llama.name}"
settings = {{ port = 9000 }}
''')
    r = world.run(capsys, "apply", str(man))
    assert r.code == 2 and "settings.port" in r.err
    assert world.cfg.models == {}


def test_pull_fetches_only_missing_files_and_whole_shard_groups(tmp_path) -> None:
    """Present files are skipped; a sharded file brings its siblings."""
    (tmp_path / "have.gguf").write_bytes(b"x")
    man = manifest.parse({"model": [
        {"alias": "a", "file": "have.gguf", "repo": "o/a"},
        {"alias": "b", "file": "sub/big-00001-of-00002.gguf", "repo": "o/b",
         "mmproj": "mmproj-F16.gguf"},
        {"alias": "c", "file": "local-only.gguf"}]})
    calls: list[tuple[str, list[str]]] = []
    problems = manifest.pull(
        man, tmp_path, download=lambda repo, paths, dest: calls.append((repo, paths)) or [],
        list_files=lambda repo: ["sub/big-00001-of-00002.gguf", "sub/big-00002-of-00002.gguf",
                                 "other.gguf"])
    assert problems == []
    assert calls == [("o/b", ["sub/big-00001-of-00002.gguf", "sub/big-00002-of-00002.gguf",
                              "mmproj-F16.gguf"])]


def test_foreground_forgets_stale_state_and_stops_on_signal(world, capsys, monkeypatch) -> None:  # noqa: F811
    """A gateway.json left by a dead container is dropped; a stop request stops the gateway."""
    GatewayState(999999, "http://127.0.0.1:8080", "", 0.0).save()
    stop = threading.Event()
    stop.set()                                    # the signal arrives right after the start
    args = cli.build_parser().parse_args(["up", "--foreground"])
    sv = world.services()
    assert cli._up_foreground(args, sv, stop) == cli.EXIT_OK
    assert world.gw.calls == ["start", "stop"]
    assert GatewayState.load() is None


def test_foreground_fails_when_the_gateway_dies(world, capsys) -> None:  # noqa: F811
    """The command exits non-zero when the router goes away on its own."""
    stop = threading.Event()
    sv = world.services()
    world.gw.start_error = ""
    original = world.gw.start

    def start_then_die() -> GatewayState:
        st = original()
        threading.Timer(0.05, lambda: setattr(world.gw, "is_running", False)).start()
        return st

    world.gw.start = start_then_die
    args = cli.build_parser().parse_args(["up", "--foreground"])
    assert cli._up_foreground(args, sv, stop) == cli.EXIT_FAILURE
