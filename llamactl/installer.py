"""Engine installs (SPEC 22.12): plan -> confirm -> run, into ``data_dir()/engines/<name>``.

Everything llamactl installs lives in its own data directory with an ``install.json``
manifest; folders without one are user installs, only ever detected. I/O is injected:
``http`` is an ``httpx.Client``-compatible object (tests use ``httpx.MockTransport``),
``run`` is ``subprocess.run`` compatible, ``stream`` runs a command with output on the
terminal, ``which`` finds prerequisites. Nothing here imports Textual.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import tarfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from . import config, deps as deps_mod, onboarding
from .config import Config, EngineSettings
from .engines.recipes import RECIPES, Recipe
from .fmt import human
from .hardware import Host
from .update import Run, Stream

GH_API = "https://api.github.com"
MANIFEST = "install.json"
# Disk estimates: a release peaks at the archive plus its extracted payload
# (~3x the download), a source build at the recipe's `space` MiB for the
# backend (clone + object tree), defaulting below when a recipe says nothing.
RELEASE_PEAK_FACTOR = 3
DEFAULT_SOURCE_MB = 4096

Which = Callable[[str], "str | None"]
DiskFree = Callable[[Path], int]
Progress = Callable[[str], None]
Http = Any  # httpx.Client-compatible; tests inject an httpx.MockTransport client


class InstallError(Exception):
    """A refused or failed install; the message is meant for the user."""


def _available_ram() -> int:
    """Bytes of RAM currently free for a build, or 0 when unknown.

    Reads Linux /proc/meminfo MemAvailable, then the POSIX sysconf counters.

    Returns:
        Available bytes, or 0 when neither source works.
    """
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGESIZE")
    except (OSError, ValueError, AttributeError):
        return 0


def _build_jobs(available_ram: Callable[[], int] = _available_ram,
                cpu_count: Callable[[], "int | None"] = os.cpu_count) -> int:
    """Parallel build jobs for a source build, throttled by free RAM.

    An unbounded ``cmake --build -j`` on a CUDA/ROCm build can launch enough
    compiler jobs to OOM or freeze the host; each C++/nvcc job needs roughly
    3-4 GB. The count is capped at free-RAM / 4 GB and at the CPU count, with
    a floor of 2 jobs (and 1 on very small hosts).

    Args:
        available_ram: Reports bytes of RAM free for the build (injectable).
        cpu_count: Reports the host CPU count (injectable).

    Returns:
        The job count to pass to ``cmake --build -j``.
    """
    cpus = cpu_count() or 4
    ram = available_ram()
    by_ram = int(ram // (4 * 1024 ** 3)) if ram else cpus
    return min(cpus, max(2, by_ram) if cpus > 1 else 1)


@dataclass(frozen=True)
class Asset:
    """One release asset to download.

    Attributes:
        name: Asset file name.
        url: Download URL.
        size: Bytes as reported by the API.
        sha256: Expected hex digest ("" when the API gave none — resolved later).
    """

    name: str
    url: str
    size: int
    sha256: str = ""


@dataclass(frozen=True)
class Release:
    """A release that carries every asset the recipe needs.

    Attributes:
        tag: Release tag.
        assets: Main plus companion assets to download, in recipe order.
    """

    tag: str
    assets: tuple[Asset, ...]


@dataclass(frozen=True)
class ConfigChange:
    """A config location the install would point at the new engine.

    Attributes:
        field: ``bin_dir`` or ``engines.<name>.bin_dir``.
        old: The configured value now.
        new: The value after the install (through ``current``).
        ask: True when the location holds a user install — the caller asks separately
            and defaults to no.
    """

    field: str
    old: str
    new: str
    ask: bool


@dataclass(frozen=True)
class InstalledVersion:
    """One folder under ``engines/<name>/`` that has a manifest.

    Attributes:
        name: Engine key.
        version: The installed tag or commit.
        method: ``release`` | ``source`` | ``venv``.
        backend: The concrete backend installed (e.g. ``cuda-13.5``).
        path: The version folder.
        pinned: Installed with an explicit ``--version`` (never pruned implicitly).
        current: The ``current`` symlink points here.
    """

    name: str
    version: str
    method: str
    backend: str
    path: Path
    pinned: bool
    current: bool


@dataclass(frozen=True)
class InstallPlan:
    """What an install would do; `lines()` is the printable plan.

    Attributes:
        recipe: The engine recipe.
        version: The tag/commit being installed (the version-dir name).
        method: ``release`` or ``source``.
        backend: The concrete backend chosen.
        ref: For source builds, the exact commit sha to fetch.
        assets: Release assets to download (empty for source).
        pinned: Explicit ``--version`` — the result is never pruned implicitly.
        download: Total download bytes.
        disk_free: Free bytes in the data directory.
        disk_need: Estimated peak bytes the install occupies (archive plus
            extracted payload, or the clone + build tree a source build grows
            into); `execute` refuses when the filesystem holds less.
        missing: Prerequisites a source build lacks that no package resolves
            (execute refuses when non-empty).
        packages: apt packages the source build needs installed (the plan
            installs them before building, after confirmation).
        dep_flags: ``-D`` flags the dependency choice requires (e.g. a compat
            host compiler for nvcc).
        no_pm: No apt on this system: `missing` tools install by hand.
        current_before: The version ``current`` names now ("" when none).
        config_change: The config location the install would set, or None.
        prune: Versions removed after the install.
        serving: A gateway or session is running — activation is deferred to
            ``engines use``.
    """

    recipe: Recipe
    version: str
    method: str
    backend: str
    ref: str = ""
    assets: tuple[Asset, ...] = ()
    pinned: bool = False
    download: int = 0
    disk_free: int = 0
    disk_need: int = 0
    missing: tuple[str, ...] = ()
    packages: tuple[str, ...] = ()
    dep_flags: tuple[str, ...] = ()
    no_pm: bool = False
    current_before: str = ""
    config_change: ConfigChange | None = None
    prune: tuple[str, ...] = ()
    serving: bool = False

    def lines(self) -> list[str]:
        """The plan as printable lines (engine, assets, disk, config, prune)."""
        out = [f"{self.recipe.name} {self.version} ({self.method}, {self.backend})"
               f" -> {_engine_dir(self.recipe.name)}"]
        for a in self.assets:
            out.append(f"  download {a.name} ({human(a.size)})")
        if self.download:
            out.append(f"  {human(self.download)} to download")
        if self.disk_need:
            low = " — not enough" if self.disk_free < self.disk_need else ""
            out.append(f"  ~{human(self.disk_need)} disk needed, "
                       f"{human(self.disk_free)} free in {config.DATA_DIR}{low}")
        if self.missing:
            out.append(f"  missing tools: {', '.join(self.missing)} — install them first")
            if self.no_pm:
                out.append("  (no apt on this system: install the tools by hand)")
        if self.packages:
            out.append(f"  system packages: {' '.join(self.packages)}")
            out.append("  (installs with `sudo apt-get install` before building)")
        if self.config_change:
            ch = self.config_change
            note = " (asks separately)" if ch.ask else ""
            out.append(f"  set {ch.field} = {ch.new}{note}")
        for v in self.prune:
            out.append(f"  removes old version {v}")
        if self.serving:
            keep = self.current_before or "nothing"
            out.append(f"  serving is running: current stays {keep}; "
                       f"run `llamactl engines use {self.recipe.name} {self.version}` "
                       "after `llamactl down`")
        return out


@dataclass(frozen=True)
class UninstallPlan:
    """What an uninstall would remove; `lines()` is the printable plan.

    Attributes:
        name: Engine key.
        version: The version to remove ("" = the whole engine folder).
        paths: (path, size in bytes) pairs to delete.
        clear: Config field to clear because it points inside, "" for none.
        current: The removal takes ``current`` with it.
    """

    name: str
    version: str
    paths: tuple[tuple[Path, int], ...]
    clear: str
    current: bool

    def lines(self) -> list[str]:
        """The plan as printable lines (paths, sizes, the config clear)."""
        out = [f"remove {p} ({human(size)})" for p, size in self.paths]
        if self.clear:
            out.append(f"  clears {self.clear} (it points inside; detection falls back)")
        return out


# --------------------------------------------------------------------------- paths


def _engine_dir(name: str) -> Path:
    """``<data>/engines/<name>`` (may not exist yet)."""
    return config.DATA_DIR / "engines" / name


def _http_client() -> Http:
    """A real httpx client for installs: release assets redirect to a CDN, so
    redirects are followed."""
    import httpx
    return httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120, connect=10))


def _os() -> str:
    """The os token recipes key on: ``linux``, ``macos`` or ``windows``."""
    sys = platform.system().lower()
    return {"darwin": "macos"}.get(sys, sys)


def _arch() -> str:
    """The arch token recipes key on: ``x64`` or ``arm64``."""
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "x64"
    if machine in ("aarch64", "arm64"):
        return "arm64"
    return machine


# --------------------------------------------------------------------------- backend choice


_CUDA_RE = re.compile(r"CUDA Version:\s*(\d+\.\d+)")


def cuda_driver_version(run: Run) -> str:
    """The driver's CUDA version from the ``nvidia-smi`` header ("" when absent).

    Args:
        run: ``subprocess.run`` compatible callable.

    Returns:
        E.g. ``"13.5"``, or "" when nvidia-smi fails or prints none.
    """
    try:
        r = run(["nvidia-smi"], capture_output=True, text=True)
    except OSError:
        return ""
    m = _CUDA_RE.search(r.stdout)
    return m.group(1) if r.returncode == 0 and m else ""


def _backend_candidates(host: Host) -> list[str]:
    """Coarse backends to try, best first: NVIDIA cuda; AMD rocm then vulkan;
    Apple metal; a listed Vulkan device vulkan; always ending at cpu."""
    backends = {g.backend for g in host.gpus}
    out: list[str] = []
    if "cuda" in backends:
        out.append("cuda")
    if "rocm" in backends:
        out += ["rocm", "vulkan"]
    if "metal" in backends:
        out.append("metal")
    if "vulkan" in backends and "vulkan" not in out:
        out.append("vulkan")
    out.append("cpu")
    return out


def choose_backend(host: Host, cuda_driver: str, override: str = "") -> str:
    """The coarse backend to install for a host.

    Args:
        host: Detected hardware.
        cuda_driver: ``cuda_driver_version`` output (e.g. ``"13.5"``).
        override: ``--backend``; returned as given when non-empty.

    Returns:
        ``cuda``, ``rocm``, ``vulkan``, ``metal`` or ``cpu``.
    """
    if override:
        return override
    return _backend_candidates(host)[0]


def default_backend(recipe: Recipe, host: Host, run: Run) -> str:
    """The concrete backend key this machine would install for `recipe`.

    The detected host's first candidate resolved through the recipe's asset table
    (highest ``cuda-X.Y`` at or below the driver); when the recipe ships no asset
    for the chosen candidate — e.g. a source-only engine — the coarse backend
    name is returned.

    Args:
        recipe: The engine recipe.
        host: Detected hardware.
        run: ``subprocess.run`` compatible (``nvidia-smi``).

    Returns:
        A backend key like ``cuda-13.5``, ``rocm``, ``vulkan``, ``metal`` or ``cpu``.
    """
    driver = cuda_driver_version(run) if any(
        g.backend == "cuda" for g in host.gpus) else ""
    coarse = choose_backend(host, driver)
    return _concrete_backend(recipe, _os(), _arch(), coarse, driver) or coarse


def _concrete_backend(recipe: Recipe, os_: str, arch: str, coarse: str,
                      cuda_driver: str) -> str | None:
    """The asset-table key a coarse backend resolves to (highest cuda- variant at or
    below the driver; other backends map one-to-one), or None when the recipe ships
    nothing for it."""
    keys = [b for (o, a, b) in recipe.assets if o == os_ and a == arch]
    if coarse != "cuda":
        return coarse if coarse in keys else None
    fits = []
    for key in keys:
        m = re.fullmatch(r"cuda-(\d+)\.(\d+)", key)
        if m and cuda_driver:
            cand = (int(m.group(1)), int(m.group(2)))
            if cand <= tuple(int(p) for p in cuda_driver.split(".")[:2]):
                fits.append((cand, key))
        elif m and not cuda_driver:
            fits.append(((99, 99), key))     # driver unreadable: take the newest variant
    if fits:
        return max(fits)[1]
    # No versioned variant fit (or the recipe uses an unversioned CUDA asset):
    # a plain "cuda" key is the fallback match.
    return "cuda" if "cuda" in keys else None


def _available_backends(recipe: Recipe, os_: str, arch: str) -> str:
    """The backends the recipe ships assets for, for error text."""
    return ", ".join(sorted({b for (o, a, b) in recipe.assets if o == os_ and a == arch})) \
        or "none"


# --------------------------------------------------------------------------- github


def _github_headers() -> dict[str, str]:
    """Auth header for api.github.com only (GITHUB_TOKEN is never stored or logged)."""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _gh_get(http: Http, path: str) -> object:
    """GET a JSON document from the GitHub API.

    Args:
        http: ``httpx.Client``-compatible object.
        path: Path under ``GH_API``.

    Returns:
        The parsed JSON body.

    Raises:
        InstallError: On transport or non-200 failure.
    """
    try:
        r = http.get(f"{GH_API}{path}", headers=_github_headers())
    except Exception as e:
        raise InstallError(f"github is not answering: {e}") from e
    if r.status_code != 200:
        raise InstallError(f"github answered HTTP {r.status_code} for {path}")
    return r.json()


def _sha256_sums(http: Http, assets: dict[str, dict]) -> dict[str, str]:
    """Parse a ``SHA256SUMS``/``sha256sums.txt``-style asset into name -> digest."""
    for a in assets.values():
        if "sha256" in a["name"].lower() and a["name"].lower().endswith(".txt"):
            try:
                r = http.get(a["browser_download_url"])
            except Exception:
                return {}
            if r.status_code != 200:
                return {}
            return {parts[1].lstrip("*"): parts[0]
                    for line in r.text.splitlines()
                    if len(parts := line.split()) >= 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0])}
    return {}


def _needed_patterns(recipe: Recipe, key: tuple[str, str, str]) -> list[str]:
    """The main and companion asset patterns for one (os, arch, backend) key."""
    out = []
    if main := recipe.assets.get(key):
        out.append(main)
    if companion := recipe.companions.get(key):
        out.append(companion)
    return out


def resolve_release(http: Http, recipe: Recipe, os_: str, arch: str, backend: str,
                    version: str = "") -> Release:
    """Pick the newest complete release and the assets this install needs.

    Lists ``/repos/{repo}/releases?per_page=30`` (never ``/latest``: llama.cpp's
    "latest" is not its newest build). Assets upload over minutes, so the newest
    non-draft release carrying every needed asset wins; sha256 comes from each
    asset's ``digest`` or a ``SHA256SUMS``-style asset in the same release.

    Args:
        http: ``httpx.Client``-compatible object.
        recipe: The engine recipe.
        os_: ``_os()`` token.
        arch: ``_arch()`` token.
        backend: The concrete asset key (e.g. ``cuda-13.5``).
        version: Exact tag wanted, "" for the newest complete one.

    Returns:
        The release tag plus the assets to download.

    Raises:
        InstallError: The recipe ships no releases, has no asset for the backend,
            no release matches, or an asset has no checksum.
    """
    if "release" not in recipe.methods:
        raise InstallError(f"{recipe.name} has no release assets; "
                           f"install it with --from-source")
    key = (os_, arch, backend)
    patterns = _needed_patterns(recipe, key)
    if not patterns:
        raise InstallError(
            f"no {recipe.name} release asset for {_os()}/{arch} on {backend} "
            f"(available: {_available_backends(recipe, os_, arch)})"
            + ("; or build it with --from-source" if "source" in recipe.methods else ""))
    listing = _gh_get(http, f"/repos/{recipe.repo}/releases?per_page=30")
    if not isinstance(listing, list):
        raise InstallError("github's release listing was not a list")
    for rel in listing:
        tag = rel.get("tag_name", "")
        if rel.get("draft") or not re.fullmatch(recipe.tag, tag):
            continue
        if version and tag != version:
            continue
        by_name = {a["name"]: a for a in rel.get("assets", [])}
        matched = []
        for pattern in patterns:
            rx = re.compile("^" + pattern.replace("{tag}", re.escape(tag)) + "$")
            hit = next((a for a in by_name.values() if rx.match(a["name"])), None)
            if hit is None:
                break
            matched.append(hit)
        else:
            sums = _sha256_sums(http, by_name)
            out = []
            for a in matched:
                digest = a.get("digest", "")
                sha = digest.removeprefix("sha256:") if digest.startswith("sha256:") \
                    else sums.get(a["name"], "")
                if not re.fullmatch(r"[0-9a-f]{64}", sha):
                    raise InstallError(f"release {tag} gives no checksum for "
                                       f"{a['name']}; refusing to install unverified")
                out.append(Asset(a["name"], a["browser_download_url"], a["size"], sha))
            return Release(tag, tuple(out))
    wanted = f"tagged {version}" if version else "complete"
    raise InstallError(f"no {recipe.name} release {wanted} on github for "
                       f"{_os()}/{arch}/{backend}")


def newest_version(http: Http | None, recipe: Recipe, os_: str = "", arch: str = "",
                   backend: str = "") -> str:
    """The newest installable tag for a recipe, "" when none or unreachable.

    Args:
        http: ``httpx.Client``-compatible object; a default one is used when None.
        recipe: The engine recipe.
        os_, arch, backend: As for `resolve_release` (release recipes only; detected
            when empty; source-only recipes read ``/repos/{repo}/tags``).

    Returns:
        The newest version per the recipe's `track`: a release tag, a git tag, or a
        branch head's 12-char sha; "" on any failure (callers still list installed).
    """
    http = http or _http_client()
    os_, arch = os_ or _os(), arch or _arch()
    try:
        if recipe.track.startswith("branch:"):
            data = _gh_get(http, f"/repos/{recipe.repo}/commits/{recipe.track[7:]}")
            return (data.get("sha", "") if isinstance(data, dict) else "")[:12]
        if "release" in recipe.methods and backend:
            return resolve_release(http, recipe, os_, arch, backend).tag
        tags = _gh_get(http, f"/repos/{recipe.repo}/tags")
        if isinstance(tags, list):
            for t in tags:
                name = t.get("name", "")
                if re.fullmatch(recipe.tag, name):
                    return name
    except InstallError:
        pass
    return ""


def resolve_source(http: Http, recipe: Recipe, version: str = "") -> tuple[str, str]:
    """The (ref, version-dir name) a source build fetches.

    `version` may be a tag, a branch or a commit sha; "" resolves through the
    recipe's `track` (a ``branch:<name>`` head, else the newest matching tag).
    The ref is always the full commit sha (GitHub fetches reachable shas), so a
    moving tag or branch cannot drift between plan and execute. The dir name is
    the tag when the resolved target is one, else the sha's first 12 chars.

    Raises:
        InstallError: When no ref can be resolved.
    """
    target = version
    if not target:
        if recipe.track.startswith("branch:"):
            target = recipe.track[7:]
        else:
            tags = _gh_get(http, f"/repos/{recipe.repo}/tags")
            if isinstance(tags, list):
                target = next((t.get("name", "") for t in tags
                               if re.fullmatch(recipe.tag, t.get("name", ""))), "")
            if not target:
                raise InstallError(f"no {recipe.name} tag matching {recipe.tag!r} "
                                   "found on github")
    data = _gh_get(http, f"/repos/{recipe.repo}/commits/{target}")
    sha = data.get("sha", "") if isinstance(data, dict) else ""
    if not sha:
        raise InstallError(f"could not resolve {target!r} on {recipe.repo}")
    dirname = target if re.fullmatch(recipe.tag, target) else sha[:12]
    return sha, dirname


# --------------------------------------------------------------------------- prerequisites


def _have(which: Which, name: str, extra: Iterable[Path] = ()) -> bool:
    """``which`` finds the tool, or it sits in one of `extra` folders."""
    return bool(which(name)) or any((p / name).is_file() for p in extra)


def missing_tools(recipe: Recipe, backend: str, which: Which) -> tuple[str, ...]:
    """Prerequisites a source build needs that are not installed.

    Args:
        recipe: The engine recipe.
        backend: The coarse backend (``cuda`` adds nvcc, ``rocm`` hipcc, ``vulkan`` glslc).
        which: ``shutil.which`` compatible lookup.

    Returns:
        Missing tool labels (see `deps.CAPS`).
    """
    return deps_mod.missing_caps(deps_mod.recipe_needs(recipe, backend), which)


# --------------------------------------------------------------------------- planning


def _disk_free(path: Path) -> int:
    """Free bytes on `path`'s filesystem, walking up to an existing parent."""
    probe = path
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            return 0
        probe = parent
    return shutil.disk_usage(probe).free


def _current_version(name: str) -> str:
    """The version ``current`` names now ("" when unset or dangling)."""
    link = _engine_dir(name) / "current"
    return link.resolve().name if link.is_symlink() else ""


def _config_change(cfg: Config, recipe: Recipe) -> ConfigChange | None:
    """The config location an install would point through ``current`` (SPEC rule:
    an empty location is set without asking; a working user install asks, default no)."""
    new = str((_engine_dir(recipe.name) / "current" / recipe.bin).parent)
    if recipe.name == "llamacpp":
        old = cfg.bin_dir
        default = str(config.DEFAULT_BIN_DIR)
        if not old.strip() or (old == default and onboarding.check_bin_dir(old)):
            return ConfigChange("bin_dir", old, new, ask=False)
        return ConfigChange("bin_dir", old, new, ask=not _inside_data(old, recipe.name))
    field = f"engines.{recipe.name}.bin_dir"
    block = cfg.engines.get(recipe.name)
    old = block.bin_dir if block else ""
    ask = bool(old.strip()) and not _inside_data(old, recipe.name)
    return ConfigChange(field, old, new, ask=ask)


def plan_install(cfg: Config, recipe: Recipe, *, version: str = "",
                 backend: str = "", from_source: bool = False,
                 serving: bool = False, http: Http | None = None,
                 host: Host | None = None, run: Run = subprocess.run,
                 which: Which = shutil.which,
                 disk_free: DiskFree | None = None) -> InstallPlan:
    """Plan one engine install: pick backend and version, cost it, name the changes.

    Args:
        cfg: The config (the location rule reads it).
        recipe: The engine recipe.
        version: ``--version`` pin (also marks the result pinned).
        backend: ``--backend`` override; "" picks from the detected host.
        from_source: Build instead of downloading a release (implied when the
            recipe ships no releases, e.g. ik_llama.cpp).
        serving: A gateway or session is running — activation stays with
            ``engines use`` afterwards.
        http: ``httpx.Client``-compatible object (a real client is made when None).
        host: Detected hardware for backend choice (None = CPU).
        run: ``subprocess.run`` compatible (``nvidia-smi``).
        which: ``shutil.which`` compatible.
        disk_free: ``shutil.disk_usage(...).free`` replacement for tests.

    Returns:
        The plan to print and confirm.

    Raises:
        InstallError: No usable backend or version, or the method is unsupported.
    """
    http = http or _http_client()
    host = host or Host()
    os_, arch = _os(), _arch()
    free = (disk_free or _disk_free)(_engine_dir(recipe.name))

    if from_source or "release" not in recipe.methods:
        if "source" not in recipe.methods or not recipe.source:
            raise InstallError(f"{recipe.name} cannot be built from source")
        coarse = choose_backend(host, "", backend)
        ref, dirname = resolve_source(http, recipe, version)
        dplan = deps_mod.dep_plan(deps_mod.recipe_needs(recipe, coarse),
                                which=which, run=run)
        mb = recipe.space.get(coarse) or recipe.space.get("") or DEFAULT_SOURCE_MB
        return InstallPlan(recipe, dirname, "source", coarse, ref=ref,
                           pinned=bool(version),
                           disk_free=free, disk_need=mb << 20,
                           missing=dplan.missing,
                           packages=dplan.packages, dep_flags=dplan.cmake_flags,
                           no_pm=dplan.no_pm,
                           current_before=_current_version(recipe.name),
                           config_change=_config_change(cfg, recipe),
                           prune=_planned_prunes(recipe.name, dirname),
                           serving=serving)

    driver = cuda_driver_version(run) if any(
        g.backend == "cuda" for g in host.gpus) or backend.startswith("cuda") else ""
    wanted = [backend] if backend else _backend_candidates(host)
    errors = []
    for coarse in wanted:
        concrete = _concrete_backend(recipe, os_, arch, coarse, driver)
        if concrete is None:
            errors.append(f"{coarse}: no asset for {os_}/{arch}")
            continue
        try:
            rel = resolve_release(http, recipe, os_, arch, concrete, version)
        except InstallError as e:
            errors.append(f"{coarse}: {e}")
            continue
        download = sum(a.size for a in rel.assets)
        return InstallPlan(recipe, rel.tag, "release", concrete, assets=rel.assets,
                           pinned=bool(version), download=download,
                           disk_free=free, disk_need=download * RELEASE_PEAK_FACTOR,
                           current_before=_current_version(recipe.name),
                           config_change=_config_change(cfg, recipe),
                           prune=_planned_prunes(recipe.name, rel.tag), serving=serving)
    hint = "; or build it with --from-source" if "source" in recipe.methods else ""
    raise InstallError(f"no {recipe.name} build for this machine: "
                       f"{'; '.join(errors)}{hint}")


def _planned_prunes(name: str, keep: str) -> tuple[str, ...]:
    """Versions an install removes: everything but the new one, the current one and
    pinned ones."""
    current = _current_version(name)
    return tuple(v.version for v in installed_versions(name)
                 if v.version not in (keep, current) and not v.pinned)


# --------------------------------------------------------------------------- executing


def _download(http: Http, asset: Asset, dest: Path) -> None:
    """Stream one asset to `dest`, verifying its sha256.

    Raises:
        InstallError: On transport failure or a checksum mismatch (the file is
            removed either way).
    """
    try:
        with http.stream("GET", asset.url) as r:
            if r.status_code != 200:
                raise InstallError(f"{asset.name}: HTTP {r.status_code}")
            digest = hashlib.sha256()
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    digest.update(chunk)
                    f.write(chunk)
    except InstallError:
        dest.unlink(missing_ok=True)
        raise
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise InstallError(f"downloading {asset.name} failed: {e}") from e
    if digest.hexdigest() != asset.sha256:
        dest.unlink(missing_ok=True)
        raise InstallError(f"{asset.name}: sha256 mismatch; deleted")


def _extract(archive: Path, dest: Path, run: Run) -> None:
    """Extract a release archive into `dest` with traversal checks.

    ``.tar.zst`` goes through ``compression.zstd`` (Python 3.14) or ``tar --zstd``;
    tar uses ``filter="data"``; zip members must resolve inside `dest`.

    Raises:
        InstallError: On an unsafe or unreadable archive.
    """
    name = archive.name
    if not name.endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.xz", ".txz",
                          ".tar.bz2", ".tbz2", ".tar.zst", ".tzst")):
        shutil.copy2(archive, dest / name)      # a raw binary/script asset
        return
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                root = dest.resolve()
                for info in z.infolist():
                    target = (root / info.filename).resolve()
                    if not target.is_relative_to(root):
                        raise InstallError(f"{name}: unsafe member {info.filename}")
                z.extractall(dest)
            return
        try:
            with tarfile.open(archive) as t:     # 3.14 auto-detects .tar.zst too
                t.extractall(dest, filter="data")
        except (tarfile.CompressionError, ImportError):
            if not name.endswith((".tar.zst", ".tzst")):
                raise
            r = run(["tar", "--zstd", "-xf", str(archive), "-C", str(dest)],
                    capture_output=True, text=True)
            if r.returncode != 0:
                raise InstallError(f"{name}: tar --zstd failed: {r.stderr.strip()}")
    except InstallError:
        raise
    except (tarfile.TarError, zipfile.BadZipFile, OSError) as e:
        raise InstallError(f"{name}: could not extract: {e}") from e


def _resolve_bin(folder: Path, pattern: str) -> Path | None:
    """The installed binary under `folder`; `pattern` may be a glob (``koboldcpp-*``)
    for releases whose file name varies by backend."""
    if "*" in pattern:
        hits = sorted(p for p in folder.glob(pattern) if p.is_file())
        return hits[0] if hits else None
    p = folder / pattern
    return p if p.is_file() else None


def _flatten(staging: Path, dest: Path) -> None:
    """Move a staging folder's contents into `dest`, stripping one top-level folder."""
    entries = list(staging.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        entries = list(entries[0].iterdir())
    for entry in entries:
        shutil.move(str(entry), str(dest / entry.name))


def _flip_current(name: str, version: str) -> None:
    """Point ``current`` at `version` atomically (tmp symlink + os.replace)."""
    ed = _engine_dir(name)
    tmp = ed / f".current.{os.getpid()}"
    tmp.symlink_to(version)
    os.replace(tmp, ed / "current")


def _apply_config(cfg: Config, change: ConfigChange) -> None:
    """Write a config location change and persist the config."""
    if change.field == "bin_dir":
        cfg.bin_dir = change.new
    else:
        engine = change.field.split(".", 2)[1]
        cfg.engines.setdefault(engine, EngineSettings()).bin_dir = change.new
    cfg.save()


def _smoke(plan: InstallPlan, final: Path, run: Run) -> str:
    """Run the recipe's smoke argv in the new version folder; stderr tail on failure."""
    resolved = _resolve_bin(final, plan.recipe.bin)
    binary = str(resolved) if resolved is not None else str(final / plan.recipe.bin)
    argv = [binary if part == "{bin}" else part for part in plan.recipe.smoke]
    try:
        r = run(argv, capture_output=True, text=True, cwd=str(final))
    except OSError as e:
        return f"could not run {argv[0]}: {e}"
    if r.returncode != 0:
        tail = "\n".join((r.stderr or r.stdout).splitlines()[-3:])
        return f"{argv[0]} exited {r.returncode}: {tail}"
    return ""


def execute(plan: InstallPlan, cfg: Config, *, http: Http | None = None,
            run: Run = subprocess.run, stream: Stream | None = None,
            which: Which = shutil.which, progress: Progress = lambda line: None,
            accept_config: bool = False,
            dep_runner: Callable[[list[str]], int] | None = None,
            disk_free: DiskFree | None = None) -> InstalledVersion:
    """Run an install plan: download+verify or build, smoke-check, activate.

    Downloads stream into ``.partial/`` with sha256 checks; the version folder moves
    into place only after the recipe's smoke check exits 0 — a failure removes it and
    leaves ``current`` alone. ``current`` flips atomically, older versions prune to
    current+previous (pinned excepted), and the config location applies when the
    caller accepted it (or the plan's location was empty). With ``plan.serving`` the
    version lands but ``current`` and the config stay as they are. When the plan
    still lacks tools and carries `packages`, `dep_runner` runs the apt commands
    (interactive sudo needs a TTY; pass None to refuse and list the command).

    Args:
        plan: The confirmed plan.
        cfg: The config to update.
        http: ``httpx.Client``-compatible object.
        run: ``subprocess.run`` compatible.
        stream: Terminal-output runner for the source build steps.
        which: ``shutil.which`` compatible (source-build prereq recheck).
        progress: Receives progress lines (the message stream).
        accept_config: The caller's answer to an ``ask`` config change.
        dep_runner: Runs one argv (e.g. ``sudo apt-get install ...``) with the
            terminal attached, returns its exit code; None = no apt install.
        disk_free: ``shutil.disk_usage(...).free`` replacement for tests.

    Returns:
        The installed version.

    Raises:
        InstallError: Missing prerequisites, insufficient disk space, a failed
            step, a checksum mismatch or a failed smoke check (with its stderr
            tail).
    """
    if plan.missing:
        raise InstallError(f"missing tools: {', '.join(plan.missing)}")
    ed = _engine_dir(plan.recipe.name)
    if plan.disk_need:
        free_now = (disk_free or _disk_free)(ed)
        if free_now < plan.disk_need:
            raise InstallError(f"not enough disk space: ~{human(plan.disk_need)} "
                               f"needed for the {plan.method} payload, "
                               f"{human(free_now)} free under {ed}")
    if plan.method == "source":
        if missing_tools(plan.recipe, plan.backend, which) and dep_runner is not None:
            for argv in deps_mod.dep_commands(plan.packages):
                progress(f"  $ {' '.join(argv)}")
                if dep_runner(argv) != 0:
                    raise InstallError(f"dependency install failed: {' '.join(argv[3:])}")
        left = missing_tools(plan.recipe, plan.backend, which)
        if left:
            cmd = ("; fix with: " + " ".join(
                deps_mod.dep_commands(plan.packages)[-1]) if plan.packages else "")
            raise InstallError(f"missing tools: {', '.join(left)}{cmd}")
    http = http or _http_client()
    final = ed / plan.version
    if final.exists():
        raise InstallError(f"{plan.recipe.name} {plan.version} is already installed")
    partial = ed / ".partial"
    work = partial / plan.version
    commit = ""
    try:
        if plan.method == "release":
            work.mkdir(parents=True)
            for asset in plan.assets:
                archive = partial / asset.name
                progress(f"downloading {asset.name} ({human(asset.size)})")
                _download(http, asset, archive)
                staging = partial / f"{plan.version}.stage"
                staging.mkdir()
                try:
                    _extract(archive, staging, run)
                    _flatten(staging, work)
                finally:
                    shutil.rmtree(staging, ignore_errors=True)
                    archive.unlink(missing_ok=True)
        else:
            work.mkdir(parents=True)
            stream = stream or (lambda argv: subprocess.run(argv).returncode)
            src = work / "src"
            src.mkdir()
            progress(f"fetching {plan.recipe.source} ({plan.version})")
            for argv in (["git", "init", str(src)],
                         ["git", "-C", str(src), "fetch", "--depth", "1",
                          plan.recipe.source, plan.ref or plan.version],
                         ["git", "-C", str(src), "checkout", "--detach", "FETCH_HEAD"]):
                r = run(argv, capture_output=True, text=True)
                if r.returncode != 0:
                    raise InstallError(f"git failed ({' '.join(argv[:4])}): "
                                       f"{r.stderr.strip()}")
            if plan.recipe.submodules:
                argv = ["git", "-C", str(src), "submodule", "update", "--init",
                        "--depth", "1", *plan.recipe.submodules]
                r = run(argv, capture_output=True, text=True)
                if r.returncode != 0:
                    raise InstallError(f"git submodule update failed: "
                                       f"{r.stderr.strip()}")
            r = run(["git", "-C", str(src), "rev-parse", "HEAD"],
                    capture_output=True, text=True)
            commit = r.stdout.strip() if r.returncode == 0 else ""
            flags = list(plan.recipe.cmake.get("", ())) + \
                list(plan.recipe.cmake.get(plan.backend, ())) + \
                list(plan.dep_flags)
            build = src / "build"
            jobs = str(_build_jobs())
            for argv in (["cmake", "-S", str(src), "-B", str(build), *flags],
                         ["cmake", "--build", str(build), "--config", "Release",
                          "-j", jobs,
                          *(["--target", *plan.recipe.targets] if plan.recipe.targets else [])]):
                progress(f"  $ {' '.join(argv)}")
                if stream(argv) != 0:
                    raise InstallError(f"build failed: {' '.join(argv[:3])}...")
            dest = work / Path(plan.recipe.bin).parent
            dest.mkdir(parents=True, exist_ok=True)
            for binary in plan.recipe.targets:
                for candidate in (build / "bin" / binary, build / binary):
                    if candidate.is_file():
                        shutil.copy2(candidate, dest / binary)
                        break
            if not (work / plan.recipe.bin).is_file():
                raise InstallError(f"the build produced no {plan.recipe.bin}")
            shutil.rmtree(src)      # the version dir holds only the binary + manifest
        binary = _resolve_bin(work, plan.recipe.bin)
        if binary is None:
            raise InstallError(f"the install produced no {plan.recipe.bin}")
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        bin_rel = str(binary.relative_to(work))
        manifest = {
            "engine": plan.recipe.name, "version": plan.version, "method": plan.method,
            "backend": plan.backend,
            "assets": [{"name": a.name, "url": a.url, "sha256": a.sha256}
                       for a in plan.assets],
            "source": ({"url": plan.recipe.source, "ref": plan.ref or plan.version,
                       "commit": commit} if plan.method == "source" else {}),
            "cmake": sorted(set(plan.recipe.cmake.get("", ()))
                            | set(plan.recipe.cmake.get(plan.backend, ()))),
            "installed_at": time.time(), "bin": bin_rel,
            "pinned": plan.pinned,
        }
        (work / MANIFEST).write_text(json.dumps(manifest, indent=1))
        os.rename(work, final)
        progress("smoke check: " + " ".join(
            bin_rel if part == "{bin}" else part for part in plan.recipe.smoke))
        if problem := _smoke(plan, final, run):
            shutil.rmtree(final, ignore_errors=True)
            raise InstallError(f"smoke check failed: {problem}")
        activated = False
        if not plan.serving:
            _flip_current(plan.recipe.name, plan.version)
            activated = True
            if plan.config_change and (accept_config or not plan.config_change.ask):
                _apply_config(cfg, plan.config_change)
        for old in plan.prune:
            if old != plan.version:
                shutil.rmtree(ed / old, ignore_errors=True)
                progress(f"removed old version {old}")
        return InstalledVersion(plan.recipe.name, plan.version, plan.method, plan.backend,
                                final, plan.pinned, activated)
    except InstallError:
        raise
    except Exception as e:
        raise InstallError(str(e)) from e
    finally:
        shutil.rmtree(partial, ignore_errors=True)


# --------------------------------------------------------------------------- versions / uninstall


def installed_versions(name: str) -> list[InstalledVersion]:
    """Every folder under ``engines/<name>/`` with a manifest, oldest first.

    Args:
        name: Engine key.

    Returns:
        The installed versions; an absent or manifest-less folder is not one.
    """
    ed = _engine_dir(name)
    current = _current_version(name)
    out = []
    if not ed.is_dir():
        return out
    for d in ed.iterdir():
        manifest = d / MANIFEST
        if not d.is_dir() or d.is_symlink() or not manifest.is_file():
            continue
        try:
            data = json.loads(manifest.read_text())
        except (OSError, ValueError):
            continue
        out.append(InstalledVersion(name, data.get("version", d.name),
                                    data.get("method", ""), data.get("backend", ""), d,
                                    bool(data.get("pinned")), d.name == current))
    return sorted(out, key=lambda v: (v.path.stat().st_mtime, v.version))


def use_version(name: str, version: str, serving: bool) -> InstalledVersion:
    """Point ``current`` at an installed version (rollback / pin).

    Args:
        name: Engine key.
        version: The version folder name.
        serving: A gateway or session is running — switching is refused.

    Returns:
        The activated version.

    Raises:
        InstallError: When serving, or `version` is not a llamactl install.
    """
    if serving:
        raise InstallError(f"{name} is serving; stop it first (llamactl down)")
    found = next((v for v in installed_versions(name) if v.version == version), None)
    if found is None:
        raise InstallError(f"{name} {version} is not a llamactl install")
    _flip_current(name, version)
    return InstalledVersion(name, found.version, found.method, found.backend, found.path,
                            found.pinned, True)


def _dir_size(path: Path) -> int:
    """Total bytes under `path` (best effort)."""
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total


def _clears_config(cfg: Config, name: str, root: Path) -> str:
    """The config field pointing inside `root` ("" for none)."""
    if name == "llamacpp":
        if cfg.bin_dir.strip():
            try:
                if Path(cfg.bin_dir).expanduser().resolve().is_relative_to(root):
                    return "bin_dir"
            except OSError:
                pass
        return ""
    block = cfg.engines.get(name)
    if block is not None and block.bin_dir.strip():
        try:
            if Path(block.bin_dir).expanduser().resolve().is_relative_to(root):
                return f"engines.{name}.bin_dir"
        except OSError:
            pass
    return ""


def plan_uninstall(name: str, cfg: Config, version: str = "") -> UninstallPlan:
    """Plan removing one version or the whole ``engines/<name>/`` folder.

    Args:
        name: Engine key.
        cfg: The config (a location pointing inside is marked to clear).
        version: One version, or "" for every installed one.

    Returns:
        The plan to print and confirm.

    Raises:
        InstallError: Nothing manifest-backed matches — only llamactl installs are
            ever removed.
    """
    ed = _engine_dir(name)
    if version:
        found = next((v for v in installed_versions(name) if v.version == version), None)
        if found is None:
            raise InstallError(f"{name} {version} is not a llamactl install")
        targets = [found]
    else:
        targets = installed_versions(name)
        if not targets:
            raise InstallError(f"{name} has no llamactl install to remove")
    paths = tuple((v.path, _dir_size(v.path)) for v in targets)
    current = _current_version(name)
    takes_current = current in {v.version for v in targets}
    root = ed if not version else targets[0].path
    return UninstallPlan(name, version, paths, _clears_config(cfg, name, root.resolve()),
                         takes_current)


def uninstall(plan: UninstallPlan, cfg: Config, *, serving: bool = False) -> None:
    """Remove a confirmed uninstall plan and clear the config location it held.

    Args:
        plan: The confirmed plan (only manifest folders are ever removed).
        cfg: The config to update when a location pointed inside.
        serving: A gateway or session is running — removal is refused.

    Raises:
        InstallError: When serving.
    """
    if serving:
        raise InstallError(f"{plan.name} is serving; stop it first (llamactl down)")
    ed = _engine_dir(plan.name)
    for path, _ in plan.paths:
        shutil.rmtree(path, ignore_errors=True)
    if not plan.version:
        shutil.rmtree(ed, ignore_errors=True)
    elif plan.current:
        (ed / "current").unlink(missing_ok=True)
    if plan.clear == "bin_dir":
        cfg.bin_dir = str(config.DEFAULT_BIN_DIR)
        cfg.save()
    elif plan.clear:
        engine = plan.clear.split(".", 2)[1]
        if engine in cfg.engines:
            cfg.engines[engine].bin_dir = ""
            cfg.save()


def line_stream(progress: Callable[[str], None]) -> Stream:
    """A `Stream` that feeds a command's combined output line by line to `progress`.

    For UIs that cannot share the terminal (the TUI's Engines screen): the command
    still streams — each stdout/stderr line becomes one progress call — instead of
    writing to the terminal under Textual.

    Args:
        progress: Receives one line per call (newlines stripped).

    Returns:
        A `Stream` returning the command's exit code.
    """
    def run(argv: Sequence[str]) -> int:
        proc = subprocess.Popen(list(argv), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            progress(line.rstrip())
        return proc.wait()
    return run


# --------------------------------------------------------------------------- updates


@dataclass(frozen=True)
class EngineUpdate:
    """One llamactl-installed engine's update report (the ``update`` engines part).

    Attributes:
        name: Engine key.
        line: The one-line report ("up to date", "old -> new", "pinned; N available").
        plan: The install plan to run, or None when there is nothing to do.
    """

    name: str
    line: str
    plan: "InstallPlan | None" = None


def current_manifest(name: str) -> dict | None:
    """The manifest of the version ``current`` names, or None."""
    link = _engine_dir(name) / "current"
    manifest = link.resolve() / MANIFEST if link.is_symlink() else None
    if manifest is None or not manifest.is_file():
        return None
    try:
        return json.loads(manifest.read_text())
    except (OSError, ValueError):
        return None


def plan_engine_updates(cfg: Config, *, http: Http | None = None,
                        run: Run = subprocess.run, host: Host | None = None,
                        serving: bool = False) -> list[EngineUpdate]:
    """Compare every llamactl-installed engine with its newest version.

    Only recipes with an install whose ``current`` exists are reported; pinned
    installs are reported but never offered. A branch-tracked source install
    compares its manifest's ``source.commit`` with the branch head.

    Args:
        cfg: The config (plans reuse the location rules).
        http: ``httpx.Client``-compatible object.
        run: ``subprocess.run`` compatible.
        host: Detected hardware for backend choice.
        serving: A gateway or session is running — plans defer activation.

    Returns:
        One update per installed recipe.
    """
    http = http or _http_client()
    host = host or Host()
    out = []
    for name, recipe in RECIPES.items():
        manifest = current_manifest(name)
        current = _current_version(name)
        if manifest is None or not current:
            continue
        backend = manifest.get("backend") or default_backend(recipe, host, run)
        newest = newest_version(http, recipe, _os(), _arch(), backend)
        if not newest:
            out.append(EngineUpdate(name, f"{name}: {current} installed; "
                                          "github unreachable — not checked"))
            continue
        have = (manifest.get("source", {}).get("commit", "")
                if manifest.get("method") == "source" else current)
        if newest == have or (have and (newest.startswith(have)
                                        or have.startswith(newest))):
            out.append(EngineUpdate(name, f"{name}: {current} is up to date"))
            continue
        if manifest.get("pinned"):
            out.append(EngineUpdate(name, f"{name}: {current} is pinned; "
                                          f"{newest} available"))
            continue
        try:
            plan = plan_install(cfg, recipe,
                                backend=manifest.get("backend") or backend,
                                from_source=manifest.get("method") == "source",
                                serving=serving, http=http, host=host, run=run)
        except InstallError as e:
            out.append(EngineUpdate(name, f"{name}: {newest} available; {e}"))
            continue
        out.append(EngineUpdate(name, f"{name}: {current} -> {plan.version}", plan))
    return out


# --------------------------------------------------------------------------- detection helper


def engine_source(name: str, cfg: Config, which: Which = shutil.which) -> str:
    """The ``source`` column of ``llamactl engines`` for one engine.

    ``llamactl <version>`` when the located binary is a llamactl install, ``user``
    for a configured path outside the data dir, ``system`` for PATH, "" for
    nothing found or engines without a binary notion yet.

    Args:
        name: Engine key.
        cfg: The config.
        which: ``shutil.which`` compatible lookup.

    Returns:
        The source string.
    """
    if name != "llamacpp":
        block = cfg.engines.get(name)
        if block is not None and block.bin_dir.strip():
            if _inside_data(block.bin_dir, name):
                return f"llamactl {_version_at(Path(block.bin_dir), name)}"
            return "user"
        return ""
    loc = onboarding.locate_llama(cfg.bin_dir, which)
    if not loc.found:
        return ""
    if loc.source == onboarding.SRC_LLAMACTL or _inside_data(loc.bin_dir, "llamacpp"):
        return f"llamactl {_version_at(Path(loc.bin_dir), 'llamacpp')}"
    return "user" if loc.source == onboarding.SRC_CONFIG else "system"


def _inside_data(bin_dir: str, name: str) -> bool:
    """Whether a folder resolves inside ``engines/<name>/`` (``current`` counts)."""
    try:
        return Path(bin_dir).expanduser().resolve().is_relative_to(_engine_dir(name).resolve())
    except OSError:
        return False


def _version_at(bin_dir: Path, name: str) -> str:
    """The installed version a bin folder belongs to (the manifest's, else dir name)."""
    resolved = bin_dir.resolve()
    root = _engine_dir(name).resolve()
    probe = resolved
    while probe.parent != root and probe.parent != probe:
        probe = probe.parent
    if probe.parent == root:
        manifest = probe / MANIFEST
        try:
            return json.loads(manifest.read_text()).get("version", probe.name)
        except (OSError, ValueError):
            return probe.name
    return resolved.name
