#!/usr/bin/env python3
"""Render SVG screenshots of the llamactl TUI for the docs site.

Runs the real ``LlamaCtl`` app headless (``App.run_test``) over the test doubles in
``tests/fakes.py``: no process is launched, no network call is made and every state file
lands in a throwaway directory. One SVG per view or screen is written to
``llamactl/site/assets/`` via ``App.export_screenshot``.

Usage::

    .venv/bin/python scripts/make_docs_screenshots.py
"""
from __future__ import annotations

import asyncio
import os
import random
import struct
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO = Path(__file__).resolve().parent.parent
TESTS = REPO / "tests"
sys.path.insert(0, str(TESTS))

# llamactl resolves its state directory at import time; importing the test conftest first
# points LLAMACTL_HOME at a temp dir before any llamactl module is loaded, so nothing here
# can touch the real ~/.config/llamactl.
import conftest  # noqa: E402,F401  (side effect: LLAMACTL_HOME -> mkdtemp)
import fakes  # noqa: E402
from fakes import wait_for  # noqa: E402

from llamactl import (budget, calibration, config, credentials, engines as engines_mod,  # noqa: E402
                      gateway as gateway_mod, gguf, hardware, installer, metrics, network,
                      sessions, tuner)
from llamactl.app import LlamaCtl  # noqa: E402
from llamactl.config import Config, ModelEntry, Preset, Profile  # noqa: E402
from llamactl.engines import EngineStatus  # noqa: E402
from llamactl.engines.base import EngineInfo  # noqa: E402
from llamactl.gateway import LOADED, SLEEPING  # noqa: E402
from llamactl.hardware import Device, Host  # noqa: E402
from llamactl.intents import by_key  # noqa: E402
from llamactl.metrics import MetricsLog, RequestRecord  # noqa: E402
from llamactl.screens.engine_picker import EnginePickerScreen  # noqa: E402
from llamactl.screens.engines import EnginesScreen  # noqa: E402
from llamactl.screens.preset_editor import PresetEditor  # noqa: E402
from llamactl.screens.tune import TuneScreen  # noqa: E402
from llamactl.sessions import Session  # noqa: E402
from llamactl.usage import UsageProbe  # noqa: E402

OUT_DIR = REPO / "llamactl" / "site" / "assets"
SIZE = (140, 42)
PAD = 50 * 1024 * 1024          # library.MIN_MODEL_BYTES: discovery ignores smaller files
_U64 = 10                       # GGUF value type id (gguf._U64)

# Plausible upstream versions for the Engines screen's NEWEST column; the screen's
# `_newest` worker races its `_fill` worker, so `produce` also applies these directly.
NEWEST_VERSIONS = {"llamacpp": "b7210", "ik_llamacpp": "b4105",
                   "sdcpp": "m-311", "whisper": "v1.8.3", "audiocpp": "v0.2.0",
                   "koboldcpp": "1.92", "strata": "v0.4.0"}  # kept <= 7 chars (column width)


def kv_u64(key: str, val: int) -> bytes:
    """u64 metadata pair (conftest only ships u32; parameter counts overflow it).

    Args:
        key: Metadata key.
        val: Integer value.

    Returns:
        The encoded key/value pair.
    """
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", _U64) + struct.pack("<Q", val)


def model_kvs(arch: str, name: str, *, n_layer: int, n_embd: int, n_head: int,
              n_head_kv: int, ctx: int, params: int, file_type: int = 15,
              pooling: int | None = None) -> list[bytes]:
    """The GGUF metadata pairs of one synthetic model.

    Args:
        arch: ``general.architecture`` value.
        name: ``general.name`` value.
        n_layer: Transformer block count.
        n_embd: Embedding width.
        n_head: Attention heads.
        n_head_kv: KV heads.
        ctx: Trained context length.
        params: ``general.parameter_count``.
        file_type: ``general.file_type`` (15 ~ Q4_K_M).
        pooling: ``{arch}.pooling_type``; set it to mark an embedding model.

    Returns:
        kv pairs for `conftest.gguf_blob`.
    """
    kvs = [
        conftest.kv_str("general.architecture", arch),
        conftest.kv_str("general.name", name),
        conftest.kv_u32("general.file_type", file_type),
        conftest.kv_u32(f"{arch}.block_count", n_layer),
        conftest.kv_u32(f"{arch}.embedding_length", n_embd),
        conftest.kv_u32(f"{arch}.attention.head_count", n_head),
        conftest.kv_u32(f"{arch}.attention.head_count_kv", n_head_kv),
        conftest.kv_u32(f"{arch}.context_length", ctx),
        kv_u64("general.parameter_count", params),
    ]
    if pooling is not None:
        kvs.append(conftest.kv_u32(f"{arch}.pooling_type", pooling))
    return kvs


def write_model(model_dir: Path, filename: str, kvs: list[bytes], size: int) -> Path:
    """Write a sparse fake GGUF: real header, then zero padding to `size`.

    Args:
        model_dir: Folder the file is written into.
        filename: File name.
        kvs: Metadata pairs for `conftest.gguf_blob`.
        size: Final (sparse) file size in bytes; must exceed the discovery floor.

    Returns:
        The model's path.
    """
    path = model_dir / filename
    path.write_bytes(conftest.gguf_blob(kvs))
    with path.open("r+b") as fh:
        fh.truncate(size)
    return path


def make_host() -> Host:
    """The desktop the screenshots pretend to run on: one 24 GB GPU, half in use."""
    return Host(gpus=[Device.of("CUDA0", "NVIDIA GeForce RTX 4090", int(24e9), int(9.5e9))],
                ram_total=int(64e9), ram_free=int(40e9), cpu_threads=32, cpu_cores=16,
                cpu_name="AMD Ryzen 9 7950X")


def isolate(root: Path, host: Host) -> SimpleNamespace:
    """Point every llamactl state path and the hardware/network probes at `root`.

    Mirrors the ``isolated`` and ``fake_network`` fixtures of tests/conftest.py.

    Args:
        root: Scratch directory that receives all state.
        host: Fixed host snapshot `hardware.detect`/`refresh` report.

    Returns:
        Namespace with cfg_dir, model_dir and bin_dir.
    """
    cfg_dir = root / "cfg"
    model_dir = root / "models"
    model_dir.mkdir(parents=True)
    bin_dir = root / "bin"
    bin_dir.mkdir()
    (bin_dir / "llama-server").touch()
    for mod, attrs in (
        (config, {"CONFIG_DIR": cfg_dir, "CONFIG_FILE": cfg_dir / "config.json",
                  "LOG_DIR": cfg_dir / "logs", "DATA_DIR": root / "data",
                  "DEFAULT_MODEL_DIRS": [str(model_dir)]}),
        (sessions, {"CONFIG_DIR": cfg_dir, "STATE_FILE": cfg_dir / "sessions.json",
                    "LOG_DIR": cfg_dir / "logs"}),
        (gguf, {"CONFIG_DIR": cfg_dir, "CACHE_FILE": cfg_dir / "gguf_cache.json"}),
        (calibration, {"CONFIG_DIR": cfg_dir, "TUNING_FILE": cfg_dir / "tuning.json"}),
        (gateway_mod, {"CONFIG_DIR": cfg_dir, "STATE_FILE": cfg_dir / "gateway.json",
                       "PRESETS_FILE": cfg_dir / "gateway.ini",
                       "LOG_DIR": cfg_dir / "logs"}),
        (metrics, {"REQUESTS_FILE": cfg_dir / "requests.jsonl"}),
        (credentials, {"SECRETS_FILE": cfg_dir / "secrets.json"}),
        (budget, {"RESIDENCY_FILE": cfg_dir / "residency.json"}),
        (tuner, {"LOG_DIR": cfg_dir / "logs"}),
    ):
        for name, val in attrs.items():
            setattr(mod, name, val)
    hardware.reset_cache()
    hardware.detect = lambda bin_dir=None, runner=None, clock=None: host  # type: ignore[assignment]
    hardware.refresh = lambda h, bin_dir=None, runner=None, clock=None: host  # type: ignore[assignment]
    # Deterministic network lookups, like conftest's fake_network fixture.
    network.read_ip_output = lambda: (  # type: ignore[assignment]
        "1: lo    inet 127.0.0.1/8 scope host lo\n"
        "2: eth1    inet 192.168.50.7/24 brd 192.168.50.255 scope global eth1\n")
    network.route_address = lambda: None  # type: ignore[assignment]
    network.read_osrelease = lambda: "6.6.0-generic"  # type: ignore[assignment]
    network.read_wslinfo = lambda: None  # type: ignore[assignment]
    network.reset_cache()
    return SimpleNamespace(cfg_dir=cfg_dir, model_dir=model_dir, bin_dir=bin_dir)


def engine_statuses() -> list[EngineStatus]:
    """Detected engines for the picker and the Engines screen: three usable cards.

    Returns:
        Fabricated `EngineStatus` objects; `engine` is None so callers never probe.
    """
    def st(name: str, version: str, location: str) -> EngineStatus:
        """One found engine."""
        info = EngineInfo(name, version, location, "managed", frozenset(), ())
        return EngineStatus(name, engines_mod.KNOWN.get(name, name), True, True, info, False)

    return [st("llamacpp", "b7201", str(_env_bin())),
            st("ik_llamacpp", "b4102-ik", "~/.local/share/llamactl/engines/ik_llamacpp"),
            st("koboldcpp", "1.90", "/usr/local/bin/koboldcpp")]


_env_bin_dir = ""


def _env_bin() -> str:
    """The fake llama.cpp folder, for the llamacpp engine card."""
    return _env_bin_dir


def write_models(model_dir: Path) -> dict[str, Path]:
    """The library: three chat models plus an embedding model, sparse files.

    Args:
        model_dir: Configured model folder.

    Returns:
        Nickname -> model path.
    """
    return {
        "qwen": write_model(model_dir, "qwen3-32b-q4_k_m.gguf", model_kvs(
            "qwen3", "Qwen3 32B", n_layer=64, n_embd=5120, n_head=64, n_head_kv=8,
            ctx=40960, params=32_800_000_000), int(19.9e9)),
        "llama": write_model(model_dir, "llama-3.1-8b-instruct-q5_k_m.gguf", model_kvs(
            "llama", "Meta Llama 3.1 8B Instruct", n_layer=32, n_embd=4096, n_head=32,
            n_head_kv=8, ctx=131072, params=8_030_000_000, file_type=17), int(5.7e9)),
        "gemma": write_model(model_dir, "gemma-3-4b-it-q4_0.gguf", model_kvs(
            "gemma3", "Gemma 3 4B IT", n_layer=34, n_embd=2560, n_head=8, n_head_kv=4,
            ctx=131072, params=4_300_000_000, file_type=2), int(2.5e9)),
        "bge": write_model(model_dir, "bge-m3-q8_0.gguf", model_kvs(
            "bert", "BGE M3", n_layer=24, n_embd=1024, n_head=16, n_head_kv=16,
            ctx=8192, params=567_000_000, file_type=8, pooling=2), int(1.2e9)),
    }


def make_config(env: SimpleNamespace, models: dict[str, Path]) -> Config:
    """An onboarded config with presets the views and the fake gateway reflect.

    Args:
        env: `isolate` result (bin_dir, model_dir).
        models: `write_models` result.

    Returns:
        The config the app runs with.
    """
    cfg = Config(bin_dir=str(env.bin_dir), model_dirs=[str(env.model_dir)], onboarded=True)
    cfg.gateway.models_max = 2
    cfg.models[str(models["qwen"])] = ModelEntry(
        alias="qwen3-32b", active="chat",
        presets={
            "chat": Preset("chat", Profile(ctx_size=16384, parallel=1, cache_type_k="q8_0",
                                           cache_type_v="q8_0", flash_attn="on"),
                           "tuned", fakes.ok(58.0, int(19.5e9))),
            "agent": Preset("agent", Profile(ctx_size=65536, parallel=1, cache_reuse=256),
                            "estimated"),
        })
    cfg.models[str(models["llama"])] = ModelEntry(
        alias="llama-3.1-8b", active="chat",
        presets={"chat": Preset("chat", Profile(ctx_size=32768, parallel=1), "estimated")})
    cfg.models[str(models["gemma"])] = ModelEntry(
        alias="gemma-3-4b", active="chat",
        presets={"chat": Preset("chat", Profile(ctx_size=8192), "edited")})
    cfg.models[str(models["bge"])] = ModelEntry(
        alias="bge-m3", active="embed",
        presets={"embed": Preset("embed", Profile(embedding=True, parallel=4), "edited")})
    return cfg


class ShotGateway(fakes.FakeGateway):
    """FakeGateway plus the residency report the Serving view's Footprint column reads."""

    def residency(self) -> list[dict[str, Any]]:
        """Footprints of resident models (what the router's control action would say).

        Returns:
            One dict per resident model: served name, memory and the source label.
        """
        return [{"served": "qwen3-32b", "vram": int(19.5e9), "ram": int(0.6e9),
                 "source": "measured"},
                {"served": "bge-m3", "vram": int(0), "ram": int(0), "source": "measured"}]


def make_gateway(cfg: Config) -> ShotGateway:
    """A running router listing the config's presets; qwen3-32b loaded, bge-m3 asleep.

    Args:
        cfg: The config the names come from.

    Returns:
        The fake gateway.
    """
    gw = ShotGateway(cfg, running=True)
    gw.set_state("qwen3-32b", LOADED)
    gw.set_state("bge-m3", SLEEPING)
    return gw


def make_store() -> fakes.FakeStore:
    """One standalone server next to the gateway (this process's pid = alive).

    Returns:
        The fake session store.
    """
    standalone = Session("llama-3.1-8b-9001", "llama-3.1-8b", "http://127.0.0.1:9001",
                         os.getpid(), "/nonexistent/llama-3.1-8b.log",
                         started=time.time() - 4700, host="127.0.0.1")
    return fakes.FakeStore([standalone])


def seed_metrics() -> None:
    """A week of gateway request records in requests.jsonl (Usage view + Home cards)."""
    rng = random.Random(11)
    now = time.time()
    users = ["sawyer", "sawyer", "sawyer", "alice", "devin", "open-webui"]
    chat_models = ["qwen3-32b", "qwen3-32b", "qwen3-32b", "llama-3.1-8b"]
    endpoints = [("/v1/chat/completions", "chat", 8),
                 ("/v1/embeddings", "embeddings", 2),
                 ("/v1/completions", "completion", 1)]
    pool = [(path, name) for path, name, w in endpoints for _ in range(w)]
    records: list[RequestRecord] = []
    for _ in range(280):
        path, endpoint = rng.choice(pool)
        model = "bge-m3" if endpoint == "embeddings" else rng.choice(chat_models)
        prompt = rng.randint(80, 24000) if endpoint != "embeddings" else rng.randint(10, 400)
        completion = 0 if endpoint == "embeddings" else rng.randint(20, 900)
        failed = rng.random() < 0.04
        records.append(RequestRecord(
            ts=now - rng.random() * 6.7 * 86400,
            ms=rng.randint(120, 42000), ttfb_ms=rng.randint(40, 2000),
            method="POST", path=path, endpoint=endpoint, model=model,
            engine="llamacpp", stream=endpoint == "chat", status=500 if failed else 200,
            user=rng.choice(users), client="127.0.0.1",
            prompt_tokens=prompt, completion_tokens=completion,
            total_tokens=prompt + completion, cached_tokens=int(prompt * rng.random() * 0.7),
            prompt_tps=rng.uniform(400, 2400), gen_tps=rng.uniform(18, 72)))
    log = MetricsLog(metrics.REQUESTS_FILE)
    for rec in sorted(records, key=lambda r: r.ts):
        log.append(rec)


def quiet_probe() -> UsageProbe:
    """A process-usage probe that never shells out to ps or nvidia-smi.

    Returns:
        A UsageProbe whose runner returns an empty result.
    """
    return UsageProbe(runner=lambda *a, **k: SimpleNamespace(stdout="", returncode=1))


def fake_repos() -> list[dict]:
    """Hugging Face search results, shaped like `hf.search` returns (no network).

    Returns:
        Repo dicts for `HFView.fill_repos`.
    """
    def repo(rid: str, arch: str, params: int, ctx: int, downloads: int, likes: int,
             modified: str, gated: bool = False) -> dict:
        return {"id": rid, "gated": gated, "downloads": downloads, "likes": likes,
                "lastModified": modified,
                "gguf": {"architecture": arch, "total": params, "context_length": ctx}}

    return [repo("bartowski/Qwen3-32B-GGUF", "qwen3", 32_800_000_000, 40960, 412_300, 912,
                 "2026-01-28T10:20:00.000Z"),
            repo("unsloth/gemma-3-12b-it-GGUF", "gemma3", 12_200_000_000, 131072, 88_400,
                 340, "2026-02-02T08:00:00.000Z", gated=True),
            repo("ggml-org/embeddinggemma-300m-GGUF", "gemma3", 308_000_000, 2048,
                 51_900, 210, "2026-01-15T12:00:00.000Z")]


def fake_files() -> list[dict]:
    """GGUF file entries of the first repo, shaped like `hf.list_gguf` returns.

    Returns:
        File dicts for `HFView.fill_files` (``path``, ``size``, ``parts``, ``quant``).
    """
    return [{"path": "Qwen3-32B-Q8_0.gguf", "size": int(34.8e9), "parts": 1, "quant": "Q8_0"},
            {"path": "Qwen3-32B-Q6_K.gguf", "size": int(26.9e9), "parts": 1, "quant": "Q6_K"},
            {"path": "Qwen3-32B-Q4_K_M.gguf", "size": int(19.9e9), "parts": 1,
             "quant": "Q4_K_M"},
            {"path": "Qwen3-32B-Q4_0.gguf", "size": int(18.9e9), "parts": 1, "quant": "Q4_0"},
            {"path": "Qwen3-32B-IQ4_XS.gguf", "size": int(17.8e9), "parts": 1,
             "quant": "IQ4_XS"}]


def busy(app: LlamaCtl) -> bool:
    """True while the app still scans models or has workers in flight."""
    return app.scanning or any(w.is_running for w in app.workers)


async def settle(pilot: Any, app: LlamaCtl, timeout: float = 15.0) -> None:
    """Let background workers finish, then give the compositor a beat.

    Args:
        pilot: The test pilot.
        app: The running app.
        timeout: Most seconds to wait for quiet.
    """
    await wait_for(pilot, lambda: not busy(app), timeout=timeout)
    await asyncio.sleep(0.2)
    await pilot.pause()


def shoot(app: LlamaCtl, path: Path, title: str) -> None:
    """Write one SVG screenshot of the app's current screen.

    Args:
        app: The running app.
        path: Destination file.
        title: SVG title.
    """
    path.write_text(app.export_screenshot(title=title), encoding="utf-8")
    print(f"wrote {path.relative_to(REPO)}")


async def produce(cfg: Config, host: Host, models: dict[str, Path], out: Path) -> list[str]:
    """Run the app and write every screenshot.

    Args:
        cfg: The config.
        host: The fake host.
        models: Model paths by nickname.
        out: Asset directory.

    Returns:
        The names of the SVG files written, in order.
    """
    runner = fakes.FakeRunner(
        fakes.ok(58.0, int(19.5e9)), fakes.ok(61.0, int(19.8e9)), fakes.oom(),
        fakes.ok(62.5, int(19.4e9)), fakes.ok(63.0, int(19.6e9)))
    app = LlamaCtl(cfg=cfg, gateway=make_gateway(cfg), store=make_store(),
                   runner_factory=fakes.runner_factory(runner), support=fakes.FakeSupport(),
                   health=lambda url: "ready", build=lambda: "b7201", probe=quiet_probe())
    done: list[str] = []
    async with app.run_test(size=SIZE) as pilot:
        # The first-run engine picker comes up on mount (tui_engine unset, 3 usable engines).
        picked = await wait_for(
            pilot, lambda: isinstance(app.screen, EnginePickerScreen), timeout=20)
        await asyncio.sleep(0.2)
        await pilot.pause()
        if picked:
            shoot(app, out / "engine-picker.svg", "llamactl — pick an engine")
            done.append("engine-picker.svg")
            await pilot.press("escape")
            await wait_for(pilot, lambda: not isinstance(app.screen, EnginePickerScreen))

        # Home: wait for the scan, the host snapshot and the first serving poll.
        await wait_for(pilot, lambda: (not app.scanning and len(app.infos) >= 4
                                       and app.snapshot is not None and app.host.ram_total),
                       timeout=20)
        await settle(pilot, app)
        shoot(app, out / "home.svg", "llamactl — Home")
        done.append("home.svg")

        app.switch_view("models")
        await wait_for(pilot, lambda: bool(app.views["models"].plans), timeout=20)  # type: ignore[attr-defined]
        await settle(pilot, app)
        shoot(app, out / "models.svg", "llamactl — Models")
        done.append("models.svg")

        app.switch_view("serving")
        table = app.views["serving"].table  # type: ignore[attr-defined]
        await wait_for(pilot, lambda: table.row_count >= 5, timeout=20)
        await settle(pilot, app)
        shoot(app, out / "serving.svg", "llamactl — Serving")
        done.append("serving.svg")

        app.switch_view("usage")
        usage_table = app.views["usage"].query_one("#us_table")  # type: ignore[attr-defined]
        await wait_for(pilot, lambda: usage_table.row_count > 1, timeout=20)
        await settle(pilot, app)
        shoot(app, out / "usage.svg", "llamactl — Usage")
        done.append("usage.svg")

        app.switch_view("discover")
        hfv = app.views["discover"]
        hfv.repos = fake_repos()          # type: ignore[attr-defined]
        hfv.fill_repos()                  # type: ignore[attr-defined]
        hfv.files = fake_files()          # type: ignore[attr-defined]
        hfv.fill_files()                  # type: ignore[attr-defined]
        await settle(pilot, app)
        shoot(app, out / "discover.svg", "llamactl — Discover")
        done.append("discover.svg")

        app.switch_view("settings")
        await settle(pilot, app)
        shoot(app, out / "settings.svg", "llamactl — Settings")
        done.append("settings.svg")

        engines_screen = EnginesScreen()
        app.push_screen(engines_screen)
        await wait_for(pilot, lambda: len(engines_screen.query("#e_table")) > 0, timeout=20)
        engines_table = engines_screen.query_one("#e_table")
        await wait_for(pilot, lambda: engines_table.row_count >= 10, timeout=20)
        # `_newest` often finishes before `_fill` has populated `_names`, leaving the
        # NEWEST column blank; fill it directly now that the rows exist.
        engines_screen._newest_filled(dict(NEWEST_VERSIONS))
        await asyncio.sleep(0.2)
        await pilot.pause()
        shoot(app, out / "engines.svg", "llamactl — Engines")
        done.append("engines.svg")
        app.pop_screen()
        await pilot.pause()

        key = str(models["qwen"])
        preset = cfg.preset(key, "chat")
        editor = PresetEditor(cfg, preset.profile if preset else cfg.default_profile,
                              host, app.infos[key], "qwen3-32b / chat preset",
                              intent=by_key["chat"], apply_plan=True,
                              calibration=app.calibration)
        app.push_screen(editor)
        await asyncio.sleep(0.2)
        await pilot.pause()
        shoot(app, out / "preset-editor.svg", "llamactl — preset editor")
        done.append("preset-editor.svg")
        editor.dismiss(None)
        await pilot.pause()

        tune = TuneScreen(key, app.infos[key], by_key["chat"], engine="llamacpp")
        app.push_screen(tune)
        await asyncio.sleep(0.2)
        await pilot.pause()
        tune.query_one("#start").press()     # "Confirm settings and start tune"
        answered = await wait_for(pilot, lambda: tune.state in ("refused", "done"),
                                  timeout=60)
        if answered and tune.state == "refused":
            # The fake GPU is short on free VRAM; "Tune anyway" skips the memory check.
            tune.query_one("#anyway").press()
        finished = await wait_for(pilot, lambda: tune.state == "done", timeout=120)
        await asyncio.sleep(0.2)
        await pilot.pause()
        shoot(app, out / "tune.svg", "llamactl — tune")
        done.append("tune.svg")
        if not finished:
            print("note: the tune did not finish; tune.svg shows it mid-run", file=sys.stderr)
    return done


def main() -> None:
    """Build the fake world, then shoot every view and screen."""
    global _env_bin_dir
    root = Path(tempfile.mkdtemp(prefix="llamactl-shots-"))
    host = make_host()
    env = isolate(root, host)
    _env_bin_dir = str(env.bin_dir)
    models = write_models(env.model_dir)
    cfg = make_config(env, models)
    seed_metrics()

    # No real engine probing, no GitHub calls: statuses are fabricated, the newest-version
    # check and backend pick are stubbed for the Engines screen.
    statuses = engine_statuses()
    engines_mod.detect_all = lambda cfg_, **kw: statuses  # type: ignore[assignment]
    installer.newest_version = (  # type: ignore[assignment]
        lambda _n, recipe, *a, **k: NEWEST_VERSIONS.get(getattr(recipe, "name", ""), "-"))
    installer.default_backend = lambda *a, **k: "cuda-13.0"  # type: ignore[assignment]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    made = asyncio.run(produce(cfg, host, models, OUT_DIR))
    missing = {"home.svg", "models.svg", "serving.svg", "usage.svg", "discover.svg",
               "settings.svg", "engine-picker.svg", "engines.svg", "preset-editor.svg",
               "tune.svg"} - set(made)
    print(f"{len(made)} screenshot(s) in {OUT_DIR.relative_to(REPO)}/"
          + (f"; missing: {', '.join(sorted(missing))}" if missing else ""))


if __name__ == "__main__":
    main()
