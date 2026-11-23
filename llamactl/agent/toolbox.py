"""The agent's concrete tools, built from the running app's state.

READ tools wrap the real ``llamactl`` CLI (run as a subprocess with fixed, validated
arguments, so the agent sees exactly what the user would), plus architecture checks, docs
search, the web clients and Hugging Face model finding with a host-fit tag.
"""
from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .. import advisor, discover, hf, intents
from ..calibration import Calibration
from ..config import Config
from ..fmt import human, params_str
from ..gguf import ModelInfo
from ..hardware import Host
from ..support import SupportChecker
from .tools import Param, Registry, Tool, ToolError
from .web import Web

if TYPE_CHECKING:
    from .changes import Hands

CLI_TIMEOUT = 90                 # seconds a CLI tool may run
FIND_REPOS = 8                   # repos whose files are judged for find_models
HISTORY_ROWS = 15

Run = Callable[..., "subprocess.CompletedProcess[str]"]


@dataclass
class Env:
    """What the tools read from the running app (callables, so they stay current).

    Attributes:
        cfg: The config.
        host: The latest host snapshot.
        build: The llama.cpp build identity ("" when unknown).
        support: Architecture support checker.
        web: Internet clients.
        info_of: Cached metadata of a local model file by path string.
        models: Local model files.
        alias_of: Alias of a model path.
        calibration: Tuning history.
        run: ``subprocess.run`` compatible launcher (tests inject a fake).
        python: Interpreter that runs ``-m llamactl``.
    """

    cfg: Callable[[], Config]
    host: Callable[[], Host]
    build: Callable[[], str]
    support: SupportChecker
    web: Web
    info_of: Callable[[str], ModelInfo | None]
    models: Callable[[], list[Path]]
    alias_of: Callable[[str], str]
    calibration: Callable[[], Calibration]
    run: Run = subprocess.run
    python: str = sys.executable


def cli(env: Env, argv: list[str], timeout: float = CLI_TIMEOUT) -> str:
    """Run one llamactl subcommand and return what it printed.

    Args:
        env: The environment (launcher and interpreter).
        argv: Arguments after ``llamactl``.
        timeout: Seconds it may run (engine installs and updates pass a long one).

    Returns:
        Output of the command (stdout then stderr), trimmed.

    Raises:
        ToolError: When it cannot start, times out or exits non-zero without output.
    """
    try:
        p = env.run([env.python, "-m", "llamactl", *argv], capture_output=True, text=True,
                    timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ToolError(f"llamactl {' '.join(argv)} did not finish: {e}") from e
    text = (p.stdout or "").strip()
    if p.stderr.strip():
        text += ("\n" if text else "") + p.stderr.strip()
    if p.returncode and not text:
        raise ToolError(f"llamactl {' '.join(argv)} failed with exit code {p.returncode}")
    return (text + (f"\n[exit code {p.returncode}]" if p.returncode else "")) or "(no output)"


def _cli_tool(env: Env, name: str, doc: str, build: Callable[[dict[str, Any]], list[str]],
              *params: Param) -> Tool:
    """A READ tool that runs a fixed llamactl subcommand."""
    return Tool(name, doc, lambda a: cli(env, build(a)), params)


def fit_tag(verdict: str) -> str:
    """Plain words for a weights-only fit verdict.

    Args:
        verdict: "GPU", "GPU+CPU", "CPU" or "NO".

    Returns:
        A short description of how the file runs on this host.
    """
    return {"GPU": "fits fully on the GPU", "GPU+CPU": "fits with CPU offload (slower)",
            "CPU": "CPU only (slow)", "NO": "too large for this machine"}.get(verdict, verdict)


def find_models(env: Env, query: str, limit: int = 6) -> str:
    """Search Hugging Face for GGUF models and tag every file with its fit on this host.

    Nothing is dropped: a slow model that still runs is a valid answer.

    Args:
        env: The environment.
        query: Search keywords.
        limit: Repos to report (at most FIND_REPOS).

    Returns:
        One block per repo with its best-fitting files.
    """
    host, cfg = env.host(), env.cfg()
    try:
        repos = hf.search(query, env.web.hf_token, limit=max(1, min(limit, FIND_REPOS)))
    except hf.HFError as e:
        raise ToolError(str(e)) from e
    if not repos:
        return f"no GGUF repositories match {query!r}; try fewer or different keywords"

    def judged(repo: dict) -> str:
        head = (f"{repo['id']}  downloads {repo.get('downloads', 0):,}  likes {repo.get('likes', 0)}"
                f"  arch {(repo.get('gguf') or {}).get('architecture', '?')}  params "
                f"{params_str((repo.get('gguf') or {}).get('total'))}")
        try:
            files = [f for f in hf.list_gguf(repo["id"], env.web.hf_token)
                     if "mmproj" not in f["path"]]
        except hf.HFError as e:
            return f"{head}\n  (files unavailable: {e})"
        ranked = discover.rank_files(files, host, cfg.headroom_pct)
        keep = [f for f in ranked if f.verdict != "NO"][:3] or ranked[:1]
        rows = [f"  {f.path}  {human(f.size)}  {fit_tag(f.verdict)}{'  [best fit]' if f.best else ''}"
                for f in keep]
        return head + "\n" + ("\n".join(rows) if rows else "  (no GGUF files)")

    with ThreadPoolExecutor(max_workers=4) as pool:
        blocks = list(pool.map(judged, repos))
    return f"This machine: {host.summary()}\n\n" + "\n\n".join(blocks)


def local_model(env: Env, query: str) -> str:
    """Describe a local model by alias, file stem or unique substring.

    Args:
        env: The environment.
        query: What to look for.

    Returns:
        Architecture, size and the support verdict for the current build.

    Raises:
        ToolError: When nothing, or several models, match.
    """
    from ..library import resolve_model        # imported here: library pulls the whole scan
    try:
        path = resolve_model(query, env.models(), env.cfg())
    except LookupError as e:
        raise ToolError(str(e)) from e
    info = env.info_of(str(path))
    if info is None:
        return f"{path}: header not read yet or unreadable"
    verdict = env.support.check(info.architecture, env.build())
    return (f"{env.alias_of(str(path))}  {path}\narchitecture {info.architecture}  "
            f"{params_str(info.parameter_count)} params  {human(info.size)}  "
            f"layers {info.n_layer}  context {info.ctx_train}\n"
            f"llama.cpp {env.build() or '?'}: {verdict.status.value}"
            f"{' - ' + verdict.reason() if verdict.reason() else ''}")


def check_architecture(env: Env, arch: str) -> str:
    """Whether the installed llama.cpp runs a GGUF architecture.

    Args:
        env: The environment.
        arch: ``general.architecture`` name.

    Returns:
        The verdict, the build and, when blocked, what to do.
    """
    build = env.build()
    verdict = env.support.check(arch.strip(), build)
    text = f"{arch}: {verdict.status.value} (llama.cpp build {build or 'unknown'})"
    if verdict.reason():
        text += f"\n{verdict.reason()}"
    if verdict.upstream:
        text += "\nllama.cpp master lists this architecture."
    return text


def tune_history(env: Env, limit: int = 10) -> str:
    """Recent measured tune trials.

    Args:
        env: The environment.
        limit: Trials to list (at most HISTORY_ROWS).

    Returns:
        One line per trial, newest last.
    """
    trials = env.calibration().trials[-max(1, min(limit, HISTORY_ROWS)):]
    if not trials:
        return "no tune trials recorded yet"
    return "\n".join(
        f"{env.alias_of(t.model)} [{t.intent}] {t.verdict}  "
        f"{'ok' if t.measurement.ok else 'failed: ' + str(t.measurement.error)[:120]}  "
        f"{t.measurement.gen_tps:.1f} tok/s  {t.architecture}" for t in trials)


def build_registry(env: Env, hands: "Hands | None" = None) -> Registry:
    """All tools of the agent for the running app.

    Args:
        env: The environment the tools read from.
        hands: The running app; without it the agent can only read.

    Returns:
        The registry; secrets (keys and tokens in the config) are masked out of every answer.
    """
    cfg = env.cfg()
    s = Param
    web = env.web
    docs = advisor.llamactl_docs()
    from .. import credentials
    secrets = [cfg.gateway.api_key, cfg.agent.github_token, web.hf_token or ""]
    secrets += [k for e in credentials.load().values() for k in e.values() if isinstance(k, str)]
    reg = Registry(secrets=[x for x in secrets if x])
    reg.add(
        _cli_tool(env, "hw", "Show devices, RAM, CPU and the llama.cpp build.", lambda a: ["hw"]),
        _cli_tool(env, "ls", "List local models with their plans and presets.",
                  lambda a: ["ls", *(["--kind", a["kind"]] if "kind" in a else [])],
                  s("kind", doc="only models of this kind", required=False,
                    choices=("text", "embed", "decision", "image", "speech", "transcribe"))),
        _cli_tool(env, "plan", "Show the plan (fit, context, speed estimate) for a model; "
                  "changes nothing.",
                  lambda a: ["plan", a["model"], *(["--for", a["intent"]] if "intent" in a else [])],
                  s("model", doc="alias, file stem or unique substring"),
                  s("intent", doc="what to plan for", required=False,
                    choices=tuple(intents.by_key))),
        _cli_tool(env, "ps", "Show gateway models and standalone servers and their state.",
                  lambda a: ["ps"]),
        _cli_tool(env, "stats", "Request usage the gateway recorded.",
                  lambda a: ["stats", "--since", str(a.get("days", 7))],
                  s("days", "integer", "days of history (0 = all)", required=False)),
        _cli_tool(env, "engines", "List detected inference engines and their versions.",
                  lambda a: ["engines"]),
        _cli_tool(env, "engine_versions", "List the installed and available builds of one "
                  "engine.", lambda a: ["engines", "versions", a["name"]],
                  s("name", doc="engine name from the engines list, e.g. llamacpp")),
        _cli_tool(env, "config_get", "Show the current llamactl settings.",
                  lambda a: ["config"]),
        _cli_tool(env, "logs", "The end of the gateway log or a server's log.",
                  lambda a: ["logs", a["name"], "-n", str(min(int(a.get("lines", 80)), 300))],
                  s("name", doc="'gateway', or a standalone server's name"),
                  s("lines", "integer", "lines from the end (default 80, at most 300)",
                    required=False)),
        Tool("search_docs", "Search llamactl's own documentation (user guide, CLI and config reference, README). Use a few keywords; hyphenated names are split.",
             lambda a: advisor.search_docs(a["query"], docs) or "no matching documentation",
             (s("query", doc="words to look for"),)),
        Tool("local_model", "Describe a local model: architecture, size and whether the "
             "installed llama.cpp runs it.", lambda a: local_model(env, a["model"]),
             (s("model", doc="alias, file stem or unique substring"),)),
        Tool("check_architecture", "Check whether the installed llama.cpp build runs a GGUF "
             "architecture such as qwen3 or inkling-loop.",
             lambda a: check_architecture(env, a["arch"]),
             (s("arch", doc="general.architecture name"),)),
        Tool("tune_history", "Recent measured tune trials and whether they worked.",
             lambda a: tune_history(env, int(a.get("limit", 10))),
             (s("limit", "integer", "trials to list", required=False),)),
        Tool("find_models", "Search Hugging Face for GGUF models and tag each file with how "
             "it would run on this machine (fully on GPU, CPU offload, too large). Use a few "
             "keywords, not a sentence.", lambda a: find_models(env, a["query"],
                                                              int(a.get("limit", 6))),
             (s("query", doc="search keywords"),
              s("limit", "integer", "repos to report (default 6)", required=False)),
             untrusted=True),
        Tool("hf_model", "Hugging Face model card facts: architectures, license, GGUF files.",
             lambda a: web.hf_model(a["repo"]), (s("repo", doc="owner/name"),),
             untrusted=True),
        Tool("github_releases", "Newest releases of a GitHub repository (default "
             "ggml-org/llama.cpp): find which build added an architecture.",
             lambda a: web.github_releases(a.get("repo", "ggml-org/llama.cpp"),
                                           int(a.get("limit", 5))),
             (s("repo", doc="owner/name", required=False),
              s("limit", "integer", "releases (default 5)", required=False)), untrusted=True),
        Tool("github_search", "Search issues or pull requests of a GitHub repository (default "
             "ggml-org/llama.cpp), e.g. for an architecture name or an error message.",
             lambda a: web.github_search(a["query"], a.get("repo", "ggml-org/llama.cpp"),
                                         a.get("kind", "issues")),
             (s("query", doc="search words"), s("repo", doc="owner/name", required=False),
              s("kind", doc="issues or prs", required=False, choices=("issues", "prs"))),
             untrusted=True),
        Tool("pypi_info", "Latest version and links of a PyPI package (default llamactl).",
             lambda a: web.pypi_info(a.get("package", "llamactl")),
             (s("package", doc="project name", required=False),), untrusted=True),
        Tool("web_search", "Search the web for docs, blog posts and discussions.",
             lambda a: web.search(a["query"]), (s("query", doc="search words"),),
             untrusted=True),
        Tool("fetch_page", "Read a public web page as text.", lambda a: web.fetch(a["url"]),
             (s("url", doc="http(s) address"),), untrusted=True),
    )
    if hands is not None:
        from .changes import change_tools          # changes imports this module
        reg.add(*change_tools(env, hands))
    return reg
