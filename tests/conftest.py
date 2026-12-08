"""Shared test fixtures: synthetic GGUF blobs and an isolated environment."""
from __future__ import annotations

import os
import shutil
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import pytest

# Second line of defence: llamactl resolves its state directory when it is imported, so the
# variable must be set before the import below. Whatever a test forgets to redirect lands here,
# never in the real ~/.config/llamactl.
SESSION_HOME = Path(tempfile.mkdtemp(prefix="llamactl-test-home-"))
os.environ["LLAMACTL_HOME"] = str(SESSION_HOME)

from llamactl import (budget, calibration, config, credentials, gateway, gguf, hardware,  # noqa: E402
                      metrics, network, sessions, tuner)
from llamactl.hardware import Device, Host  # noqa: E402

_U32, _F32, _STR, _ARR, _I32 = 4, 6, 8, 9, 5


def kv_str(key: str, val: str) -> bytes:
    """String metadata pair."""
    k, v = key.encode(), val.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", _STR) + struct.pack("<Q", len(v)) + v


def kv_u32(key: str, val: int) -> bytes:
    """u32 metadata pair."""
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", _U32) + struct.pack("<I", val)


def kv_arr_i32(key: str, vals: list[int]) -> bytes:
    """i32 array metadata pair."""
    k = key.encode()
    return (struct.pack("<Q", len(k)) + k + struct.pack("<I", _ARR) +
            struct.pack("<I", _I32) + struct.pack("<Q", len(vals)) +
            struct.pack(f"<{len(vals)}i", *vals))


def kv_arr_str(key: str, vals: list[str]) -> bytes:
    """String array metadata pair (skipped by the reader)."""
    k = key.encode()
    out = struct.pack("<Q", len(k)) + k + struct.pack("<I", _ARR) + struct.pack("<I", _STR)
    out += struct.pack("<Q", len(vals))
    for v in vals:
        out += struct.pack("<Q", len(v)) + v.encode()
    return out


def gguf_blob(kvs: list[bytes], tensors: list[tuple[str, int]] = (),
              align: int = 32) -> bytes:
    """A minimal GGUF v3 blob; `tensors` are (name, data bytes) laid out back to back.

    The data section starts at the position after the tensor infos rounded up to `align`
    (the ``general.alignment`` value the kvs declare); each tensor's offset is the
    cumulative size.
    """
    infos, offset = [], 0
    for name, size in tensors:
        n = name.encode()
        infos.append(struct.pack("<Q", len(n)) + n + struct.pack("<I", 1) +
                     struct.pack("<Q", size) + struct.pack("<I", 0) +
                     struct.pack("<Q", offset))
        offset += size
    head = (b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) +
            struct.pack("<Q", len(kvs)) + b"".join(kvs) + b"".join(infos))
    return head + b"\0" * (-len(head) % align) + b"\0" * offset


MINI_KVS = [
    kv_str("general.architecture", "testarch"),
    kv_str("general.name", "TestModel"),
    kv_u32("general.file_type", 15),
    kv_u32("testarch.block_count", 4),
    kv_u32("testarch.embedding_length", 256),
    kv_u32("testarch.attention.head_count", 8),
    kv_u32("testarch.attention.head_count_kv", 2),
    kv_u32("testarch.context_length", 8192),
]


@pytest.fixture(scope="session", autouse=True)
def session_state_dir() -> Iterator[Path]:
    """Keep the whole session's default state directory in a temp dir and remove it at the end.

    Yields:
        The directory every state path defaults to when a test does not use `isolated`.
    """
    assert config.CONFIG_DIR == SESSION_HOME, "llamactl was imported before LLAMACTL_HOME was set"
    yield SESSION_HOME
    shutil.rmtree(SESSION_HOME, ignore_errors=True)


FAKE_LAN = "192.168.50.7"


@pytest.fixture(autouse=True)
def fake_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Never run `ip` or `wslinfo`, read /proc or open a socket for the network lookups.

    The machine is a plain Linux host with one LAN address (`FAKE_LAN` on eth1) and a docker
    bridge; tests that care replace these functions again or pass their own to `network`.
    """
    ip = ("1: lo    inet 127.0.0.1/8 scope host lo\n"
          f"2: eth1    inet {FAKE_LAN}/24 brd 192.168.50.255 scope global eth1\n"
          "3: docker0    inet 172.17.0.1/16 scope global docker0\n")
    monkeypatch.setattr(network, "read_ip_output", lambda: ip)
    monkeypatch.setattr(network, "route_address", lambda: None)
    monkeypatch.setattr(network, "read_osrelease", lambda: "6.6.0-generic")
    monkeypatch.setattr(network, "read_wslinfo", lambda: None)
    network.reset_cache()
    yield
    network.reset_cache()


@pytest.fixture(autouse=True)
def no_real_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the default Ollama URL at a closed port so a daemon on the dev host is never probed.

    Detection looks for Ollama without any config block; a real one would count as a second
    usable engine and open the engine picker in unrelated UI tests.
    """
    from llamactl.engines import ollama
    monkeypatch.setattr(ollama, "DEFAULT_URL", "http://127.0.0.1:9")


@pytest.fixture(autouse=True)
def default_intent_levels() -> Iterator[None]:
    """Put the live intent table back to the built-in levels after each test.

    A test that loads a config with ``intent_levels`` changes the module-level table.
    """
    yield
    from llamactl import intents

    intents.apply_levels({})


@pytest.fixture(autouse=True)
def quick_pilot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shorter waits where the tests would only sit through real time.

    The view debounce timers are short, and Pilot's "wait until the process is idle" slices
    (every `press` and `pause` runs several) are 5 ms instead of 20 ms; conditions are still
    awaited with `fakes.wait_for`, never assumed.
    """
    import textual._wait as tw

    monkeypatch.setattr(tw, "SLEEP_GRANULARITY", 1 / 200)
    monkeypatch.setattr(tw, "SLEEP_IDLE", 1 / 200 / 20)
    from llamactl.screens import preset_editor
    from llamactl.views import models

    monkeypatch.setattr(models, "DEBOUNCE", 0.01)
    monkeypatch.setattr(preset_editor, "DEBOUNCE", 0.02)


@pytest.fixture
def gguf_file(tmp_path: Path) -> Path:
    """A synthetic 8B-ish GGUF file in tmp_path (>= library.MIN_MODEL_BYTES is faked by size)."""
    p = tmp_path / "test.gguf"
    p.write_bytes(gguf_blob(MINI_KVS))
    with p.open("r+b") as fh:       # sparse padding: passes discover_models' 50 MB floor cheaply
        fh.truncate(50 * 1024 * 1024 + 4096)
    return p


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Redirect all llamactl state into tmp_path and pin a fixed host.

    Returns:
        Namespace with cfg_dir, model_dir and host.
    """
    cfg_dir = tmp_path / "cfg"
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    for mod, attrs in (
        (config, {"CONFIG_DIR": cfg_dir, "CONFIG_FILE": cfg_dir / "config.json",
                  "LOG_DIR": cfg_dir / "logs", "DATA_DIR": tmp_path / "data",
                  "DEFAULT_MODEL_DIRS": [str(model_dir)]}),
        (sessions, {"CONFIG_DIR": cfg_dir, "STATE_FILE": cfg_dir / "sessions.json",
                    "LOG_DIR": cfg_dir / "logs"}),
        (gguf, {"CONFIG_DIR": cfg_dir, "CACHE_FILE": cfg_dir / "gguf_cache.json"}),
        (calibration, {"CONFIG_DIR": cfg_dir, "TUNING_FILE": cfg_dir / "tuning.json"}),
        (gateway, {"CONFIG_DIR": cfg_dir, "STATE_FILE": cfg_dir / "gateway.json",
                   "PRESETS_FILE": cfg_dir / "gateway.ini", "LOG_DIR": cfg_dir / "logs"}),
        (metrics, {"REQUESTS_FILE": cfg_dir / "requests.jsonl"}),
        (credentials, {"SECRETS_FILE": cfg_dir / "secrets.json"}),
        (budget, {"RESIDENCY_FILE": cfg_dir / "residency.json"}),
        (tuner, {"LOG_DIR": cfg_dir / "logs"}),
    ):
        for name, val in attrs.items():
            monkeypatch.setattr(mod, name, val)
    host = Host(gpus=[Device.of("CUDA0", "GPU", int(16e9), int(16e9))], ram_total=int(24e9),
                ram_free=int(24e9), cpu_threads=16, cpu_cores=8, cpu_name="Test CPU")
    hardware.reset_cache()
    monkeypatch.setattr(hardware, "detect", lambda bin_dir=None, runner=None, clock=None: host)
    monkeypatch.setattr(hardware, "refresh", lambda h, bin_dir=None, runner=None, clock=None: host)
    return SimpleNamespace(cfg_dir=cfg_dir, model_dir=model_dir, host=host)


@pytest.fixture
def ui_env(isolated: SimpleNamespace, tmp_path: Path, gguf_file: Path) -> SimpleNamespace:
    """`isolated` plus a llama.cpp folder with a (fake) llama-server and a model factory.

    Returns:
        Namespace with cfg_dir, model_dir, host, bin_dir, cfg (an onboarded Config using both folders) and
        `add_model(name) -> Path`, which copies the synthetic GGUF (sparsely) into the model folder.
    """
    from fakes import sparse_copy
    from llamactl.config import Config

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "llama-server").touch()
    cfg = Config(bin_dir=str(bin_dir), model_dirs=[str(isolated.model_dir)], onboarded=True)

    def add_model(name: str = "alpha.gguf") -> Path:
        dest = isolated.model_dir / name
        return sparse_copy(gguf_file, dest)

    return SimpleNamespace(cfg_dir=isolated.cfg_dir, model_dir=isolated.model_dir,
                           host=isolated.host, bin_dir=bin_dir, cfg=cfg, add_model=add_model)
