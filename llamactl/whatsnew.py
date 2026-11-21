"""Discover's "What's new?" feeds: new Hugging Face repos that fit this machine (no Textual).

A feed is one Hub ordering (recently updated, recently uploaded, trending). A source says which
repos a family of engines can serve: the Hub filter tag and the pipeline tags it accepts. Only
sources whose engines are enabled are fetched, and a repo stays in the list only when one of its
files fits the host, judged weights only by `discover.rank_files` like Discover's file list.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from . import hf
from .config import Config
from .discover import FileFit, rank_files
from .hardware import Host
from .library import is_model_file
from .planner import VERDICT_NO
from .support import Support

FETCH = 40
"""Repos asked of the Hub per feed and source, before the fit check thins them out."""

WORKERS = 8
"""File listings fetched at once (one Hub request per repo)."""

HIDDEN = frozenset({Support.NOT_LLM, Support.UNSUPPORTED})
"""Architecture verdicts that drop a repo: no text engine runs it ("update" stays, marked)."""


@dataclass(frozen=True)
class Feed:
    """One tab of the modal: a Hub ordering of repos.

    Attributes:
        key: Stable id (tab id, tests).
        label: Tab title.
        sort: Hub ``sort`` key.
        date_field: Repo field shown in the date column.
    """

    key: str
    label: str
    sort: str
    date_field: str


FEEDS: tuple[Feed, ...] = (
    Feed("updated", "Updated", "lastModified", "lastModified"),
    Feed("uploaded", "Uploaded", "createdAt", "createdAt"),
    Feed("trending", "Trending", "trendingScore", "lastModified"),
)
"""The tabs, first one shown first."""


@dataclass(frozen=True)
class Source:
    """Which Hub repos a family of engines can serve.

    Attributes:
        label: What the source covers, for the modal's note.
        engines: Engine keys that serve these repos; the source is fetched when any is enabled.
        tag: Hub filter tag the repos carry.
        pipelines: Accepted ``pipeline_tag`` values; "" accepts repos without one.
    """

    label: str
    engines: frozenset[str]
    tag: str
    pipelines: frozenset[str]


SOURCES: tuple[Source, ...] = (
    Source("GGUF text", frozenset({"llamacpp", "ik_llamacpp", "koboldcpp", "ollama"}), "gguf",
           frozenset({"", "text-generation", "image-text-to-text", "feature-extraction",
                      "sentence-similarity", "text-ranking"})),
)
"""Engine families with a feed; image (sd.cpp) and audio engines get their own entries later."""


@dataclass(frozen=True)
class NewModel:
    """A repo from a feed and the file of it that fits this host best.

    Attributes:
        repo: The repo as the Hub listed it (the same shape `hf.search` returns).
        best: The largest file fully on GPU, else the largest that fits at all.
        fits: Files of the repo whose verdict is not "NO".
    """

    repo: dict
    best: FileFit
    fits: int

    @property
    def id(self) -> str:
        """The repo id ("org/name")."""
        return str(self.repo["id"])


def enabled_engines(cfg: Config) -> set[str]:
    """Engine keys the user has enabled; llama.cpp counts unless its block disables it.

    Args:
        cfg: The config.

    Returns:
        The enabled engine keys.
    """
    out = {n for n, block in cfg.engines.items() if block.enabled}
    if "llamacpp" not in cfg.engines:
        out.add("llamacpp")
    return out


def sources_for(enabled: Iterable[str]) -> list[Source]:
    """The sources at least one enabled engine can serve.

    Args:
        enabled: Enabled engine keys.

    Returns:
        Matching sources in `SOURCES` order.
    """
    on = set(enabled)
    return [s for s in SOURCES if s.engines & on]


def judge(repo: dict, files: list[dict], host: Host, headroom_pct: float = 10) -> NewModel | None:
    """Pick the file of `repo` that fits best; None when no file fits.

    Args:
        repo: The repo as listed.
        files: Its files as `hf.list_gguf` returns them.
        host: Host snapshot.
        headroom_pct: Percentage of each device kept free.

    Projectors (mmproj) and vocab stubs are not judged: they never run on their own.

    Returns:
        The judged repo, or None when it has no model file or every verdict is "NO".
    """
    models = [f for f in files if is_model_file(str(f["path"]), int(f.get("size") or 0))]
    ranked = [f for f in rank_files(models, host, headroom_pct) if f.verdict != VERDICT_NO]
    if not ranked:
        return None
    best = next((f for f in ranked if f.best), ranked[0])
    return NewModel(repo, best, len(ranked))


def fetch(feed: Feed, sources: list[Source], host: Host, token: str | None, *,
          headroom_pct: float = 10, limit: int = FETCH,
          arch_ok: Callable[[str], bool] | None = None,
          listing: Callable[..., list[dict]] | None = None,
          files: Callable[[str, str | None], list[dict]] | None = None) -> list[NewModel]:
    """The feed's repos that an enabled engine serves and that fit the host, in feed order.

    A repo whose file listing fails is skipped (gated or removed meanwhile), so one bad repo
    never empties the feed.

    Args:
        feed: The ordering to fetch.
        sources: Sources to fetch (`sources_for`).
        host: Host snapshot.
        token: HF token, or None.
        headroom_pct: Percentage of each device kept free.
        limit: Repos asked of the Hub per source.
        arch_ok: False drops a repo by its ``gguf.architecture`` before its files are listed;
            None keeps every architecture.
        listing: Lists repos; None uses `hf.latest` (tests inject a fake).
        files: Lists a repo's GGUF files; None uses `hf.list_gguf`.

    Returns:
        One `NewModel` per fitting repo, duplicates across sources dropped.

    Raises:
        HFError: The feed listing itself failed.
    """
    listing = listing or hf.latest
    files = files or hf.list_gguf
    repos: dict[str, dict] = {}
    for src in sources:
        for r in listing(feed.sort, token, limit=limit, tag=src.tag):
            arch = (r.get("gguf") or {}).get("architecture", "")
            if (r.get("pipeline_tag") or "") in src.pipelines and (arch_ok is None
                                                                  or arch_ok(arch)):
                repos.setdefault(r["id"], r)

    def one(repo: dict) -> NewModel | None:
        """Judge one repo; a failed listing drops it."""
        try:
            return judge(repo, files(repo["id"], token), host, headroom_pct)
        except hf.HFError:
            return None

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return [m for m in pool.map(one, repos.values()) if m is not None]
