"""Engine-install tests (SPEC 22.12): release choice, checksum, safe extraction, smoke.

Everything is injected: `http` is an ``httpx.Client`` over a ``MockTransport`` fed by
the recorded release listing under ``tests/fixtures/engines/releases/`` and tiny
tarballs built here; `run`/`stream` are scripted. Nothing downloads or builds.
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import httpx
import pytest

from llamactl import cli, config, installer
from llamactl.config import Config
from llamactl.engines import recipes
from llamactl.hardware import Device, Host
from llamactl.installer import InstallError

FIXTURE = Path(__file__).parent / "fixtures" / "engines" / "releases" / "llamacpp.json"
RECIPE = recipes.RECIPES["llamacpp"]
CPU_ASSET = "llama-b12444-bin-ubuntu-x64.tar.gz"
CUDA_ASSET = "llama-b12443-bin-ubuntu-cuda-13.5-x64.tar.gz"
CUDART_ASSET = "cudart-llama-b12443-bin-ubuntu-cuda-13.5-x64.tar.gz"


def _tarball(tag: str = "b12444", binary: str = "llama-server") -> bytes:
    """A tiny release tarball: one top folder holding an executable."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        data = b"#!/bin/sh\necho ok\n"
        info = tarfile.TarInfo(f"llama-{tag}/{binary}")
        info.size = len(data)
        info.mode = 0o755
        t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _listing() -> list[dict]:
    """The recorded llama.cpp release listing."""
    return json.loads(FIXTURE.read_text())


def _serve(blobs: dict[str, bytes] | None = None,
           listing: list[dict] | None = None) -> httpx.Client:
    """An http client whose release listing is the fixture with digests patched to
    match the test's own tarballs (or left as recorded for a mismatch)."""
    blobs = blobs or {}
    data = _listing() if listing is None else listing
    for rel in data:
        for a in rel.get("assets", []):
            if a["name"] in blobs:
                a["digest"] = "sha256:" + hashlib.sha256(blobs[a["name"]]).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        for name, blob in blobs.items():
            if url.endswith(name):     # asset downloads, checked first: their
                return httpx.Response(200, content=blob)   # paths contain /releases/
        if "/releases" in url:
            return httpx.Response(200, json=data)
        if "/tags" in url:
            return httpx.Response(200, json=[{"name": "b12444"}])
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _run(ok: bool = True) -> Callable:
    """A `run` that answers every command with --version-style output."""
    def run(argv: list[str], **kw: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, 0 if ok else 1,
                                           "version: test\n" if ok else "", "" if ok else "boom")
    return run


def _cpu_plan(cfg: Config, http: httpx.Client, **kw: object) -> installer.InstallPlan:
    """A release plan for the CPU backend on a CPU-only host."""
    return installer.plan_install(cfg, RECIPE, backend="cpu", http=http,
                                  host=Host(), run=_run(), **kw)


# --------------------------------------------------------------------------- resolution


def test_choose_backend_and_cuda_variant() -> None:
    """NVIDIA picks cuda with the highest variant at or below the driver."""
    cuda = Host(gpus=[Device.of("CUDA0", "GPU", 1, 1)])
    rocm = Host(gpus=[Device.of("ROCm0", "GPU", 1, 1)])
    vulkan = Host(gpus=[Device.of("Vulkan0", "GPU", 1, 1)])
    assert installer.choose_backend(cuda, "13.5") == "cuda"
    assert installer.choose_backend(rocm, "") == "rocm"
    assert installer.choose_backend(vulkan, "") == "vulkan"
    assert installer.choose_backend(Host(), "") == "cpu"
    assert installer.choose_backend(cuda, "13.5", "cpu") == "cpu"
    assert installer._concrete_backend(RECIPE, "linux", "x64", "cuda", "13.5") == "cuda-13.5"
    assert installer._concrete_backend(RECIPE, "linux", "x64", "cuda", "12.9") == "cuda-12.8"
    assert installer._concrete_backend(RECIPE, "linux", "x64", "cuda", "12.4") is None
    # An unversioned "cuda" asset key matches coarse cuda when no variant fits.
    kcpp = recipes.RECIPES["koboldcpp"]
    assert installer._concrete_backend(kcpp, "linux", "x64", "cuda", "13.5") == "cuda"
    strata = recipes.RECIPES["strata"]
    assert installer._concrete_backend(strata, "linux", "x64", "rocm", "") == "rocm"
    assert installer._concrete_backend(strata, "linux", "x64", "cpu", "") is None


def test_cuda_driver_version_parsing() -> None:
    """The nvidia-smi header's "CUDA Version: X.Y" is read; a failure is ""."""
    out = "| NVIDIA-SMI 590.10   Driver Version: 590.10   CUDA Version: 13.5  |\n"
    run = lambda argv, **kw: subprocess.CompletedProcess(argv, 0, out, "")
    assert installer.cuda_driver_version(run) == "13.5"
    bad = lambda argv, **kw: subprocess.CompletedProcess(argv, 1, "", "no device")
    assert installer.cuda_driver_version(bad) == ""


def test_resolve_release_picks_newest_complete() -> None:
    """A release missing a companion is skipped for the older complete one."""
    listing = _listing()
    rel = installer.resolve_release(_serve(listing=listing), RECIPE, "linux", "x64", "cpu")
    assert rel.tag == "b12444" and len(rel.assets) == 1
    listing[0]["assets"] = [a for a in listing[0]["assets"]
                          if "cudart" not in a["name"]]
    rel = installer.resolve_release(_serve(listing=listing), RECIPE, "linux", "x64",
                                    "cuda-13.5")
    assert rel.tag == "b12443"
    assert {a.name for a in rel.assets} == {CUDA_ASSET, CUDART_ASSET}
    assert all(a.sha256 for a in rel.assets)


def test_resolve_release_refuses_unknown_backend() -> None:
    """A backend with no asset fails in one sentence naming what is available."""
    with pytest.raises(InstallError, match="available: cpu"):
        installer.resolve_release(_serve(), RECIPE, "linux", "x64", "sycl")


# --------------------------------------------------------------------------- execute


def test_install_release_end_to_end(isolated: SimpleNamespace) -> None:
    """A CPU install downloads, extracts flat, writes a manifest and flips current."""
    cfg = Config(bin_dir="")
    blob = _tarball("b12444")
    plan = _cpu_plan(cfg, _serve({CPU_ASSET: blob}))
    assert plan.method == "release" and plan.backend == "cpu"
    assert plan.config_change is not None and not plan.config_change.ask
    done = installer.execute(plan, cfg, http=_serve({CPU_ASSET: blob}), run=_run())
    ed = config.DATA_DIR / "engines" / "llamacpp"
    assert done.current and (ed / "current").resolve() == ed / "b12444"
    manifest = json.loads((ed / "b12444" / "install.json").read_text())
    assert manifest["engine"] == "llamacpp" and manifest["assets"][0]["name"] == CPU_ASSET
    binary = ed / "current" / "llama-server"
    assert binary.is_file() and binary.stat().st_mode & 0o111
    assert cfg.bin_dir == str(ed / "current")
    assert not (ed / ".partial").exists()


def test_checksum_mismatch_removes_everything(isolated: SimpleNamespace) -> None:
    """A bad sha256 deletes the download; no version folder or partial survives."""
    cfg = Config(bin_dir="")
    http = _serve({CPU_ASSET: _tarball("b12444")})
    plan = _cpu_plan(cfg, _serve())            # plan digests are the fixture's real ones
    with pytest.raises(InstallError, match="sha256 mismatch"):
        installer.execute(plan, cfg, http=http, run=_run())
    ed = config.DATA_DIR / "engines" / "llamacpp"
    assert not (ed / "b12444").exists() and not (ed / ".partial").exists()


def test_zip_extraction_rejects_traversal(isolated: SimpleNamespace,
                                          tmp_path: Path) -> None:
    """Zip members resolving outside the target are refused before extraction."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil", "x")
    archive = tmp_path / "evil.zip"
    archive.write_bytes(buf.getvalue())
    with pytest.raises(InstallError, match="unsafe member"):
        installer._extract(archive, tmp_path / "out", _run())
    assert not (tmp_path / "evil").exists()


def test_failed_smoke_leaves_current_alone(isolated: SimpleNamespace) -> None:
    """A smoke failure removes the version and never flips ``current``."""
    cfg = Config(bin_dir="")
    blob = _tarball("b12444")
    plan = _cpu_plan(cfg, _serve({CPU_ASSET: blob}))
    with pytest.raises(InstallError, match="smoke check failed"):
        installer.execute(plan, cfg, http=_serve({CPU_ASSET: blob}), run=_run(ok=False))
    ed = config.DATA_DIR / "engines" / "llamacpp"
    assert not (ed / "b12444").exists() and not (ed / "current").exists()


def test_config_change_empty_vs_user_install(isolated: SimpleNamespace,
                                             tmp_path: Path) -> None:
    """An empty/default location is set without asking; a user install asks."""
    cfg = Config(bin_dir="")
    change = installer._config_change(cfg, RECIPE)
    assert change is not None and not change.ask and change.field == "bin_dir"
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "llama-server").write_text("x")
    cfg = Config(bin_dir=str(mine))
    change = installer._config_change(cfg, RECIPE)
    assert change is not None and change.ask and change.old == str(mine)


def test_uninstall_requires_a_manifest(isolated: SimpleNamespace) -> None:
    """A folder without install.json is a user install and is never removed."""
    cfg = Config(bin_dir="")
    stray = config.DATA_DIR / "engines" / "llamacpp" / "v0"
    stray.mkdir(parents=True)
    (stray / "llama-server").write_text("x")
    with pytest.raises(InstallError, match="not a llamactl install"):
        installer.plan_uninstall("llamacpp", cfg, "v0")
    assert stray.exists()


def test_uninstall_removes_and_clears_config(isolated: SimpleNamespace) -> None:
    """Removing the only version clears a config location pointing inside it."""
    cfg = Config(bin_dir="")
    blob = _tarball("b12444")
    installer.execute(_cpu_plan(cfg, _serve({CPU_ASSET: blob})),
                      cfg, http=_serve({CPU_ASSET: blob}), run=_run())
    plan = installer.plan_uninstall("llamacpp", cfg)
    assert plan.clear == "bin_dir" and plan.current
    installer.uninstall(plan, cfg)
    assert not (config.DATA_DIR / "engines" / "llamacpp").exists()
    assert cfg.bin_dir == str(config.DEFAULT_BIN_DIR)


# --------------------------------------------------------------------------- CLI


def test_engines_install_cli(isolated: SimpleNamespace) -> None:
    """``engines install llamacpp --backend cpu --yes`` runs the whole plan injected."""
    blob = _tarball("b12444")
    http = _serve({CPU_ASSET: blob})
    out, err = io.StringIO(), io.StringIO()
    sv = cli.Services(Config(bin_dir=""), out=out, err=err, detect=lambda: Host(),
                      http=http, run=_run(), stream=lambda argv: 0)
    code = cli.main(["engines", "install", "llamacpp", "--backend", "cpu", "--yes"], sv)
    assert code == 0, err.getvalue()
    ed = config.DATA_DIR / "engines" / "llamacpp"
    assert (ed / "current").is_symlink()
    assert "b12444" in out.getvalue()
    saved = json.loads(config.CONFIG_FILE.read_text())
    assert saved["bin_dir"].endswith("/engines/llamacpp/current")


def test_engines_install_rejects_a_non_installable_engine(
        isolated: SimpleNamespace) -> None:
    """An engine with no recipe is refused and names the installable ones."""
    sv = cli.Services(Config(), out=io.StringIO(), err=io.StringIO(),
                      detect=lambda: Host())
    code = cli.main(["engines", "install", "ollama", "--yes"], sv)
    assert code == 1


# --------------------------------------------------------------------------- source builds


SHA = "0123456789abcdef0123456789abcdef01234567"


def _gh(commits: dict[str, str], tags: list[str] | None = None) -> httpx.Client:
    """An http client answering /commits/<ref> and /tags for source resolution."""
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        for ref, sha in commits.items():
            if url.endswith(f"/commits/{ref}"):
                return httpx.Response(200, json={"sha": sha})
        if "/tags" in url:
            return httpx.Response(200, json=[{"name": t} for t in tags or []])
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_branch_track_resolves_the_head_sha() -> None:
    """ik_llama.cpp tracks main: the default version is the head's 12-char sha."""
    ik = recipes.RECIPES["ik_llamacpp"]
    http = _gh({"main": SHA})
    assert installer.newest_version(http, ik, "", "", "") == SHA[:12]
    ref, dirname = installer.resolve_source(http, ik)
    assert ref == SHA and dirname == SHA[:12]
    http = _gh({"t0002": SHA})
    ref, dirname = installer.resolve_source(http, ik, "t0002")
    assert dirname == "t0002"          # a given tag names the version dir


def test_source_execute_builds_static_and_removes_src(
        isolated: SimpleNamespace) -> None:
    """A source build fetches the resolved sha, configures with shared libs off,
    copies the binary out and deletes the source tree."""
    http = _gh({"b12444": SHA}, tags=["b12444"])
    git: list[list[str]] = []
    cmake: list[list[str]] = []

    def run(argv: list[str], **kw: object) -> subprocess.CompletedProcess:
        git.append(list(argv))
        if "rev-parse" in argv:
            return subprocess.CompletedProcess(argv, 0, SHA + "\n", "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def stream(argv: list[str]) -> int:
        cmake.append(list(argv))
        if argv[:2] == ["cmake", "--build"]:
            binary = Path(argv[2]) / "bin" / "llama-server"
            binary.parent.mkdir(parents=True)
            binary.write_text("#!/bin/sh\n")
            binary.chmod(0o755)
        return 0

    plan = installer.plan_install(Config(), RECIPE, from_source=True,
                                  backend="cpu", http=http, host=Host(),
                                  which=lambda tool: "/usr/bin/" + tool)
    assert plan.ref == SHA and plan.version == "b12444"
    installer.execute(plan, Config(), run=run, stream=stream,
                      progress=lambda line: None)
    assert git[0][:2] == ["git", "init"]
    assert "fetch" in git[1] and SHA in git[1]
    assert git[2][-2:] == ["--detach", "FETCH_HEAD"]
    assert "-DBUILD_SHARED_LIBS=OFF" in cmake[0]
    ed = config.DATA_DIR / "engines" / "llamacpp" / "b12444"
    assert not (ed / "src").exists()
    assert (ed / "llama-server").is_file()
    manifest = json.loads((ed / "install.json").read_text())
    assert manifest["source"]["commit"] == SHA


def test_disk_space_is_planned_and_enforced(isolated: SimpleNamespace) -> None:
    """disk_need comes from the recipe's space table (or 3x the download);
    the plan flags a short disk and execute refuses before touching anything."""
    plan = installer.plan_install(Config(), RECIPE, from_source=True,
                                  backend="cuda",
                                  http=_gh({"b12444": SHA}, tags=["b12444"]),
                                  host=Host(), which=lambda t: "/usr/bin/" + t)
    assert plan.disk_need == 8192 << 20          # recipe space["cuda"]
    blob = _tarball()
    plan = _cpu_plan(Config(), _serve({CPU_ASSET: blob}),
                     disk_free=lambda p: 0)
    assert plan.disk_need == plan.download * installer.RELEASE_PEAK_FACTOR
    assert any("not enough" in line for line in plan.lines())
    with pytest.raises(InstallError, match="not enough disk space"):
        installer.execute(plan, Config(), http=_serve({}), run=_run(),
                          disk_free=lambda p: 0)


# --------------------------------------------------------------------------- updates


def _fake_install(version: str, pinned: bool = False,
                  method: str = "release") -> None:
    """A manifest-backed installed version pointed at by ``current``."""
    ed = config.DATA_DIR / "engines" / "llamacpp" / version
    ed.mkdir(parents=True, exist_ok=True)
    (ed / "install.json").write_text(json.dumps(
        {"engine": "llamacpp", "version": version, "method": method,
         "backend": "cpu", "assets": [], "source": {}, "cmake": [],
         "installed_at": 0, "bin": "llama-server", "pinned": pinned}))
    link = ed.parent / "current"
    link.unlink(missing_ok=True)
    link.symlink_to(version)


def test_plan_engine_updates_offers_newer_and_reports_pinned(
        isolated: SimpleNamespace) -> None:
    """A newer release is offered with the install's method/backend; a pinned
    install is only reported."""
    http = _serve({CPU_ASSET: _tarball()})
    _fake_install("b12443")
    updates = installer.plan_engine_updates(Config(), http=http, host=Host(),
                                            run=_run())
    assert updates[0].line == "llamacpp: b12443 -> b12444"
    assert updates[0].plan is not None and updates[0].plan.method == "release"
    _fake_install("b12443", pinned=True)
    updates = installer.plan_engine_updates(Config(), http=http, host=Host(),
                                            run=_run())
    assert "pinned" in updates[0].line and updates[0].plan is None


def test_update_engines_cli_executes(isolated: SimpleNamespace) -> None:
    """``update --only engines --yes`` installs the newer release."""
    _fake_install("b12443")
    http = _serve({CPU_ASSET: _tarball()})
    out, err = io.StringIO(), io.StringIO()
    sv = cli.Services(Config(), out=out, err=err, detect=lambda: Host(),
                      http=http, run=_run(), stream=lambda argv: 0)
    code = cli.main(["update", "--only", "engines", "--yes"], sv)
    assert code == 0, err.getvalue()
    assert "llamacpp: b12443 -> b12444" in out.getvalue()
    assert (config.DATA_DIR / "engines" / "llamacpp" / "b12444"
            / "install.json").is_file()
