"""Browser Discover: Hugging Face GGUF search, fit hints and one managed download.

Searches and downloads go through the same `hf` client and `discover` fit rules as the TUI's
Discover view. The Hugging Face token never leaves this process; the browser only learns
whether one is set. Downloads land in the first configured model folder.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
import re
from secrets import token_hex
from threading import Event, Lock, Thread
import time
from typing import Literal, TypedDict

from .. import discover, hf, intents
from ..config import Config
from ..fmt import params_str
from ..hardware import Host
from ..support import SupportChecker

_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
FEEDS = {"trending": "trendingScore", "updated": "lastModified", "new": "createdAt"}

DownloadState = Literal["running", "cancelling", "done", "cancelled", "failed"]


class DiscoverError(Exception):
    """A refused or failed Discover request with text safe to show in the browser."""


class RepoRow(TypedDict):
    """One Hugging Face repo as the browser lists it."""

    id: str
    gated: bool
    params: str
    architecture: str
    context: int
    downloads: int
    likes: int
    updated: str
    blocked: str


class FileRow(TypedDict):
    """One downloadable GGUF entry (shards grouped) with its weights-only verdict."""

    path: str
    quant: str
    size: int
    parts: int
    verdict: str
    label: str
    best: bool


class DownloadView(TypedDict):
    """Public projection of the current download job."""

    id: str
    repo: str
    file: str
    state: DownloadState
    done: int
    total: int
    message: str
    started: float


@dataclass
class _Download:
    repo: str
    path: str
    id: str = field(default_factory=lambda: token_hex(16))
    cancel: Event = field(default_factory=Event)
    state: DownloadState = "running"
    done: int = 0
    total: int = 0
    message: str = "Preparing the download."
    started: float = field(default_factory=time.time)

    def view(self) -> DownloadView:
        """Project the job without destination paths or tokens."""
        return {"id": self.id, "repo": self.repo, "file": Path(self.path).name,
                "state": self.state, "done": self.done, "total": self.total,
                "message": self.message, "started": self.started}


def valid_repo(repo: str) -> bool:
    """Whether `repo` is a plain ``owner/name`` Hugging Face id.

    Args:
        repo: Candidate id.

    Returns:
        True for ids made of letters, digits, ``.``, ``_`` and ``-`` around one slash.
    """
    return bool(_REPO.fullmatch(repo)) and ".." not in repo


class Discover:
    """Search the Hub, judge files against the host, and run one download at a time."""

    def __init__(self, host: Callable[[], Host], load: Callable[[], Config] = Config.load,
                 client: object = hf, build: Callable[[Config], str] | None = None) -> None:
        """Create the Discover service.

        Args:
            host: Returns the planning host (cached by the caller).
            load: Reads the saved config.
            client: Module or object with the `hf` functions (swappable in tests).
            build: Returns the llama.cpp build string for architecture checks.
        """
        self._host, self._load, self._hf = host, load, client
        self._build = build or _local_build
        self._lock = Lock()
        self._job: _Download | None = None
        self._worker: Thread | None = None
        self._closed = False

    def status(self) -> dict:
        """Token presence, download folder readiness and the current job.

        Returns:
            ``{"token", "folder", "intent", "job"}``; folder is a name, never a full path.
        """
        cfg = self._load()
        folder = Path(cfg.model_dirs[0]).expanduser() if cfg.model_dirs else None
        label = intents.by_key[cfg.default_intent].label if cfg.default_intent in intents.by_key else "Chat"
        with self._lock:
            job = self._job.view() if self._job else None
        return {"token": bool(self._hf.load_token()), "folder": folder.name if folder else None,
                "intent": label, "job": job}

    def search(self, query: str) -> list[RepoRow]:
        """Search GGUF repos, most downloaded first.

        Args:
            query: Search words (1–100 characters).

        Returns:
            Repo rows with architecture support notes.

        Raises:
            DiscoverError: Invalid query or Hub failure.
        """
        query = query.strip()
        if not 0 < len(query) <= 100 or not query.isprintable():
            raise DiscoverError("Enter 1–100 characters to search.")
        return self._rows(lambda token: self._hf.search(query, token))

    def feed(self, name: str) -> list[RepoRow]:
        """List newest, recently updated or trending GGUF repos.

        Args:
            name: A key of `FEEDS`.

        Returns:
            Repo rows.

        Raises:
            DiscoverError: Unknown feed or Hub failure.
        """
        if name not in FEEDS:
            raise DiscoverError("Choose a listed feed.")
        return self._rows(lambda token: self._hf.latest(FEEDS[name], token))

    def _rows(self, fetch: Callable[[str | None], list[dict]]) -> list[RepoRow]:
        """Fetch repos and project them with architecture support checks."""
        try:
            repos = fetch(self._hf.load_token())
        except hf.HFError as error:
            raise DiscoverError(_hub_message(error)) from None
        cfg = self._load()
        build = self._build(cfg)
        checker = SupportChecker(cfg.bin_dir, writable=False)
        rows: list[RepoRow] = []
        for repo in repos:
            ident = str(repo.get("id", ""))
            if not valid_repo(ident):
                continue
            gguf = repo.get("gguf") or {}
            arch = str(gguf.get("architecture") or "")
            check = checker.check(arch, build) if arch else None
            rows.append({"id": ident, "gated": bool(repo.get("gated")),
                         "params": params_str(gguf.get("total")) if gguf.get("total") else "",
                         "architecture": arch, "context": int(gguf.get("context_length") or 0),
                         "downloads": int(repo.get("downloads") or 0),
                         "likes": int(repo.get("likes") or 0),
                         "updated": str(repo.get("lastModified") or "")[:10],
                         "blocked": check.reason() if check is not None and check.blocks else ""})
        return rows

    def files(self, repo: str) -> dict:
        """List a repo's GGUF entries, largest first, with weights-only fit verdicts.

        Args:
            repo: ``owner/name`` id.

        Returns:
            ``{"repo", "files", "legend"}``.

        Raises:
            DiscoverError: Invalid repo or Hub failure.
        """
        if not valid_repo(repo):
            raise DiscoverError("Choose a repo from the results.")
        try:
            listed = self._hf.list_gguf(repo, self._hf.load_token())
        except hf.HFError as error:
            raise DiscoverError(_hub_message(error)) from None
        cfg, host = self._load(), self._host()
        label = intents.by_key[cfg.default_intent].label if cfg.default_intent in intents.by_key else "Chat"
        fits = discover.rank_files(listed, host, cfg.headroom_pct)
        return {"repo": repo, "legend": discover.legend(host, label),
                "files": [{"path": f.path, "quant": f.quant, "size": f.size, "parts": f.parts,
                           "verdict": f.verdict, "label": f.label, "best": f.best} for f in fits]}

    def download(self, repo: str, path: str) -> DownloadView:
        """Start downloading one listed entry (all its shards) into the first model folder.

        Args:
            repo: ``owner/name`` id.
            path: An entry path exactly as `files` listed it.

        Returns:
            The new job.

        Raises:
            DiscoverError: Another download runs, no folder is set, or the entry is unknown.
        """
        if not valid_repo(repo) or not path.endswith(".gguf") or len(path) > 400:
            raise DiscoverError("Choose a file from the listed results.")
        cfg = self._load()
        if not cfg.model_dirs:
            raise DiscoverError("Add a model folder in Settings before downloading.")
        dest = Path(cfg.model_dirs[0]).expanduser()
        with self._lock:
            if self._closed or (self._job and self._job.state in ("running", "cancelling")):
                raise DiscoverError("A download is already running. Wait for it or cancel it.")
            job = self._job = _Download(repo, path)
            self._worker = Thread(target=self._run, args=(job, dest), name="llamactl-web-download",
                                  daemon=True)
            self._worker.start()
            return job.view()

    def _run(self, job: _Download, dest: Path) -> None:
        """Resolve the shard group from the Hub listing, then download with progress."""
        def progress(done: int, total: int, _name: str) -> None:
            with self._lock:
                job.done, job.total = done, total
                if job.state == "running":
                    job.message = "Downloading."

        token = self._hf.load_token()
        try:
            listing = list(self._hf.gguf_sizes(job.repo, token))
            if job.path not in listing:
                raise hf.HFError("That file is no longer listed in the repo.")
            group = self._hf.shard_group(job.path, listing)
            out =self._hf.download(job.repo, group, dest, token, job.cancel, progress)
            extra = f" and {len(out) - 1} more shard(s)" if len(out) > 1 else ""
            state, message = "done", f"Saved {out[0].name}{extra}. It now appears in Models."
        except hf.HFError as error:
            cancelled = job.cancel.is_set()
            state = "cancelled" if cancelled else "failed"
            message = ("Download cancelled. The partial file is kept and resumes next time."
                       if cancelled else _hub_message(error))
        except OSError:
            state, message = "failed", "Could not write to the model folder."
        with self._lock:
            job.state, job.message = state, message

    def job(self) -> DownloadView | None:
        """The current or last download, if any."""
        with self._lock:
            return self._job.view() if self._job else None

    def cancel(self, identifier: str) -> DownloadView:
        """Ask the running download to stop (partial data is kept for resume).

        Args:
            identifier: The job id the browser last saw.

        Returns:
            The job, now cancelling.

        Raises:
            DiscoverError: No such running job.
        """
        with self._lock:
            job = self._job
            if job is None or job.id != identifier or job.state != "running":
                raise DiscoverError("That download is not running.")
            job.cancel.set()
            job.state, job.message = "cancelling", "Stopping the download…"
            return job.view()

    def close(self) -> None:
        """Stop a running download when the listener shuts down."""
        with self._lock:
            self._closed = True
            if self._job:
                self._job.cancel.set()


def _hub_message(error: hf.HFError) -> str:
    """Hub errors carry repo names and HTTP reasons, never tokens; keep them short."""
    text = str(error).splitlines()[0] if str(error) else "Hugging Face request failed."
    return text[:200]


def _local_build(cfg: Config) -> str:
    """The configured llama-server build string, or "" without a binary."""
    if not (Path(cfg.bin_dir) / "llama-server").is_file():
        return ""
    from ..tuner import ServerRunner

    return ServerRunner(cfg).build()
