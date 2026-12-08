"""Model manifests: a TOML list of the models a headless host serves, applied in one step.

``llamactl apply models.toml`` reads a manifest, optionally downloads missing files from
Hugging Face (`pull`), then `apply` gives every listed model its alias and a planned preset
for its intent, sized for this host's hardware and intent levels. With ``prune`` the listed
models become exactly what the gateway serves. The file format::

    [[model]]
    alias = "qwen3-8b"                      # served name; required
    file = "Qwen3-8B-Q4_K_M.gguf"           # in the models folder, or a path in `repo`
    repo = "Qwen/Qwen3-8B-GGUF"             # optional: where `--pull` downloads from
    intent = "agent"                        # optional: default_intent when left out
    mmproj = "mmproj-F16.gguf"              # optional: vision projector, same rules as file
    settings = { temp = 0.6, top_k = 20 }   # optional: fixed preset settings (schema keys)

A downloaded file keeps its base name, so a ``file`` given as a path inside the repo
(``Q4_K_M/model-00001-of-00002.gguf``) lands as ``model-00001-of-00002.gguf`` in the models
folder. An absolute ``file`` is used where it is and never downloaded.
"""
from __future__ import annotations

import re
import threading
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from . import actions, hf, intents, schema
from .config import ESTIMATED, Config, derive_alias
from .gguf import GGUFError, ModelInfo
from .planner import VERDICT_NO, VERDICT_UNSUPPORTED, Plan

ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
MODEL_KEYS = frozenset({"alias", "file", "repo", "intent", "mmproj", "settings"})
# Settings a manifest may not fix: the gateway owns them, or they come from other keys.
FORBIDDEN_SETTINGS = frozenset({"host", "port", "api_key", "alias", "mmproj"})

OK, KEPT, WARN, MISSING, FAILED = "ok", "kept", "warning", "missing", "failed"


class ManifestError(ValueError):
    """The manifest cannot be read or is invalid (the message names the entry and the key)."""


@dataclass(frozen=True)
class ManifestModel:
    """One ``[[model]]`` entry.

    Attributes:
        alias: Served name.
        file: File name in the models folder, a path inside `repo`, or an absolute path.
        repo: Hugging Face repository to download from ("" = never download).
        intent: Intent key ("" = the configured default intent that fits the model).
        mmproj: Vision projector, with the same rules as `file` ("" = none).
        settings: Fixed preset settings, already validated (schema key -> value).
    """

    alias: str
    file: str
    repo: str = ""
    intent: str = ""
    mmproj: str = ""
    settings: dict[str, Any] = field(default_factory=dict, hash=False)

    def local(self, name: str, models_dir: Path) -> Path:
        """Where a file of this entry lives on disk.

        Args:
            name: `file` or `mmproj`.
            models_dir: The folder downloads go to.

        Returns:
            An absolute `name` as it is, else ``models_dir / basename(name)``.
        """
        p = Path(name).expanduser()
        return p if p.is_absolute() else models_dir / p.name


@dataclass(frozen=True)
class Manifest:
    """A parsed manifest.

    Attributes:
        models: The entries, in file order.
    """

    models: tuple[ManifestModel, ...]


@dataclass
class Row:
    """What `apply` did with one entry.

    Attributes:
        alias: The entry's alias.
        status: `OK` (planned and saved), `KEPT` (a tuned or edited preset was kept),
            `WARN` (saved, but the plan does not fit or the build cannot load it),
            `MISSING` (no file on disk) or `FAILED` (see `detail`).
        detail: One line for people.
        path: The model file.
        intent: The served preset's name ("" when none).
        verdict: The plan's verdict ("" when nothing was planned).
        ctx_per_slot: Planned context per slot (0 when nothing was planned).
    """

    alias: str
    status: str
    detail: str = ""
    path: str = ""
    intent: str = ""
    verdict: str = ""
    ctx_per_slot: int = 0


@dataclass
class Report:
    """The outcome of `apply`.

    Attributes:
        rows: One per manifest entry, in order.
        pruned: Aliases of models whose presets were removed because the manifest omits them.
    """

    rows: list[Row] = field(default_factory=list)
    pruned: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every entry was planned or kept."""
        return all(r.status in (OK, KEPT) for r in self.rows)

    def to_dict(self) -> dict:
        """JSON-able form: ``models`` (one dict per row) and ``pruned``."""
        return {"models": [vars(r) for r in self.rows], "pruned": list(self.pruned)}


def _text(entry: dict, key: str, where: str, *, required: bool = False) -> str:
    """A string field of an entry.

    Args:
        entry: The raw table.
        key: Field name.
        where: Entry label for messages.
        required: Whether the field must be present and non-empty.

    Returns:
        The stripped string ("" when absent).

    Raises:
        ManifestError: When it is not a string, or is required and empty.
    """
    value = entry.get(key, "")
    if not isinstance(value, str):
        raise ManifestError(f"{where}: {key} must be a string")
    if required and not value.strip():
        raise ManifestError(f"{where}: {key} is required")
    return value.strip()


def _settings(raw: Any, where: str) -> dict[str, Any]:
    """Validate an entry's ``settings`` table against the preset schema.

    Args:
        raw: The TOML value.
        where: Entry label for messages.

    Returns:
        Schema key -> validated value.

    Raises:
        ManifestError: For a non-table, an unknown or forbidden key, or a bad value.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ManifestError(f"{where}: settings must be a table, e.g. settings = {{ temp = 0.6 }}")
    out: dict[str, Any] = {}
    for key, value in raw.items():
        setting = schema.by_key.get(key)
        if setting is None or key in FORBIDDEN_SETTINGS:
            why = "set by the gateway or another manifest key" if setting else "unknown setting"
            raise ManifestError(f"{where}: settings.{key}: {why}")
        text = ("true" if value else "false") if isinstance(value, bool) else str(value)
        try:
            out[key] = schema.validate(setting, text)
        except ValueError as e:
            raise ManifestError(f"{where}: settings.{key}: {e}") from None
    return out


def parse(data: dict) -> Manifest:
    """Validate parsed TOML as a manifest.

    Args:
        data: The document, as `tomllib` returns it.

    Returns:
        The manifest.

    Raises:
        ManifestError: For unknown keys, a missing alias or file, an invalid or repeated
            alias, an unknown intent or a bad setting. Nothing is partially accepted.
    """
    unknown = set(data) - {"model"}
    if unknown:
        raise ManifestError(f"unknown top-level key {', '.join(sorted(unknown))} "
                            "(models are [[model]] tables)")
    raw = data.get("model", [])
    if not isinstance(raw, list) or not all(isinstance(e, dict) for e in raw):
        raise ManifestError("models must be [[model]] tables")
    models: list[ManifestModel] = []
    seen: dict[str, str] = {}
    for n, entry in enumerate(raw, 1):
        where = f"model {n}" + (f" ({entry['alias']})" if isinstance(entry.get("alias"), str) else "")
        extra = set(entry) - MODEL_KEYS
        if extra:
            raise ManifestError(f"{where}: unknown key {', '.join(sorted(extra))} "
                                f"(keys: {', '.join(sorted(MODEL_KEYS))})")
        alias = _text(entry, "alias", where, required=True)
        if not ALIAS_RE.match(alias):
            raise ManifestError(f"{where}: alias may use letters, digits, '.', '_' and '-' and "
                                "must start with a letter or digit")
        if alias.lower() in seen:
            raise ManifestError(f"{where}: alias '{alias}' is also used by {seen[alias.lower()]}")
        seen[alias.lower()] = where
        intent = _text(entry, "intent", where)
        if intent and intent not in intents.by_key:
            raise ManifestError(f"{where}: unknown intent '{intent}' "
                                f"(intents: {', '.join(intents.by_key)})")
        models.append(ManifestModel(
            alias=alias, file=_text(entry, "file", where, required=True),
            repo=_text(entry, "repo", where), intent=intent, mmproj=_text(entry, "mmproj", where),
            settings=_settings(entry.get("settings"), where)))
    return Manifest(tuple(models))


def load(path: Path) -> Manifest:
    """Read and validate a manifest file.

    Args:
        path: The TOML file.

    Returns:
        The manifest.

    Raises:
        ManifestError: When the file cannot be read, is not TOML, or is invalid.
    """
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ManifestError(f"cannot read {path}: {e.strerror or e}") from None
    except tomllib.TOMLDecodeError as e:
        raise ManifestError(f"{path} is not valid TOML: {e}") from None
    return parse(data)


Download = Callable[[str, list[str], Path], list[Path]]
ListFiles = Callable[[str], list[str]]


def _hf_download(token: str | None, progress: Callable[[int, int, str], None]) -> Download:
    """`hf.download` bound to a token and a progress callback (never cancelled)."""
    def download(repo: str, paths: list[str], dest: Path) -> list[Path]:
        """Download `paths` of `repo` into `dest`."""
        return hf.download(repo, paths, dest, token, threading.Event(), progress)
    return download


def pull(manifest: Manifest, models_dir: Path, *, token: str | None = None,
         download: Download | None = None, list_files: ListFiles | None = None,
         progress: Callable[[int, int, str], None] = lambda done, total, name: None,
         say: Callable[[str], None] = lambda line: None) -> list[str]:
    """Download the manifest's missing files from Hugging Face.

    Entries without ``repo`` and files already on disk are skipped. A sharded ``file``
    (``...-00001-of-00003.gguf``) brings its other shards along.

    Args:
        manifest: The manifest.
        models_dir: Folder the files go to.
        token: Hugging Face token, or None for public repositories.
        download: Downloads (repo, paths, dest); defaults to `hf.download`.
        list_files: Lists a repository's GGUF paths (for shards); defaults to the Hub API.
        progress: Download progress callback (done bytes, total bytes, file name).
        say: Receives one line per download started.

    Returns:
        One problem line per entry whose download failed (the others still run).
    """
    download = download or _hf_download(token, progress)
    list_files = list_files or (lambda repo: list(hf.gguf_sizes(repo, token)))
    problems: list[str] = []
    for m in manifest.models:
        if not m.repo:
            continue
        wanted = [name for name in (m.file, m.mmproj)
                  if name and not Path(name).expanduser().is_absolute()
                  and not m.local(name, models_dir).exists()]
        if not wanted:
            continue
        try:
            paths: list[str] = []
            for name in wanted:
                if hf.SHARD_RE.match(name):
                    group = hf.shard_group(name, list_files(m.repo))
                    paths += [p for p in group or [name] if not (models_dir / Path(p).name).exists()]
                else:
                    paths.append(name)
            say(f"downloading {m.alias}: {', '.join(Path(p).name for p in paths)} from {m.repo}")
            download(m.repo, paths, models_dir)
        except hf.HFError as e:
            problems.append(f"{m.alias}: {e}")
    return problems


Planner = Callable[[ModelInfo, intents.Intent], Plan]


def _plan_row(cfg: Config, m: ManifestModel, path: Path, info: ModelInfo, plan_fn: Planner,
              models_dir: Path, force: bool) -> Row:
    """Plan and store one entry's preset, or keep a measured one.

    Args:
        cfg: Config to update in memory.
        m: The entry.
        path: Its model file.
        info: Its metadata.
        plan_fn: Plans an intent for the model.
        models_dir: Folder relative files are looked up in (for the mmproj).
        force: Replace tuned or edited presets too.

    Returns:
        The row for the report.
    """
    try:
        intent = actions.choose_intent(m.intent or None, cfg.default_intent, info)
    except LookupError as e:
        return Row(m.alias, FAILED, str(e), str(path))
    key = str(path)
    old = cfg.preset(key, intent.key)
    if old is not None and old.source != ESTIMATED and not force:
        cfg.entry(key).active = intent.key
        return Row(m.alias, KEPT, f"kept the {old.source} '{intent.key}' preset", key, intent.key)
    extra = dict(m.settings)
    if m.mmproj:
        proj = m.local(m.mmproj, models_dir)
        if not proj.is_file():
            return Row(m.alias, FAILED, f"mmproj not found: {proj}", key, intent.key)
        extra["mmproj"] = str(proj)
    plan = plan_fn(info, intent)
    if extra:
        plan = replace(plan, profile=plan.profile.merged(**extra))
    actions.store_plan(cfg, key, plan, activate=True, overwrite=force, save=False)
    detail = {VERDICT_NO: "does not fit this host; loading it will fail",
              VERDICT_UNSUPPORTED: "this llama.cpp build cannot load the architecture"
              }.get(plan.verdict, "")
    return Row(m.alias, WARN if detail else OK, detail, key, intent.key, plan.verdict,
               plan.ctx_per_slot)


def apply(cfg: Config, manifest: Manifest, models_dir: Path, *,
          info: Callable[[Path], ModelInfo], plan: Planner, prune: bool = False,
          force: bool = False) -> Report:
    """Give every listed model its alias and a planned, active preset for its intent.

    Each entry is handled on its own: a missing or unreadable file fails that entry only. A
    tuned or hand-edited preset of the same intent is kept (made active) unless `force`.
    With `prune`, every model keeps only its manifest preset and models the manifest does not
    list lose their presets (their files and measurements stay), so the gateway serves
    exactly the manifest. The config is changed in memory; saving is the caller's job.

    Args:
        cfg: Config to update.
        manifest: The manifest.
        models_dir: Folder relative files are looked up in.
        info: Reads a model's metadata; raises `GGUFError`.
        plan: Plans an intent for a model on this host.
        prune: Make the served models exactly the manifest's.
        force: Replace tuned or edited presets with fresh estimates.

    Returns:
        The report.
    """
    report = Report()
    wanted = {str(m.local(m.file, models_dir)) for m in manifest.models}
    for m in manifest.models:
        path = m.local(m.file, models_dir)
        key = str(path)
        if not path.is_file():
            report.rows.append(Row(m.alias, MISSING, f"not found: {path}", key))
            continue
        holder = next((p for p, e in cfg.models.items()
                       if p != key and e.alias.lower() == m.alias.lower()), None)
        if holder is not None and not (prune or holder in wanted):
            report.rows.append(Row(m.alias, FAILED, f"alias already names {holder}", key))
            continue
        try:
            model_info = info(path)
        except (GGUFError, OSError) as e:
            report.rows.append(Row(m.alias, FAILED, f"cannot read {path.name}: {e}", key))
            continue
        if holder is not None:      # listed under another alias, or about to be pruned
            cfg.models[holder].alias = derive_alias(
                holder, {e.alias for e in cfg.models.values()} | {m.alias})
        cfg.entry(key).alias = m.alias
        report.rows.append(_plan_row(cfg, m, path, model_info, plan, models_dir, force))
    if prune:
        served = {r.path: r.intent for r in report.rows if r.status in (OK, KEPT, WARN)}
        for key, ent in cfg.models.items():
            if key in served:
                ent.presets = {n: p for n, p in ent.presets.items() if n == served[key]}
                ent.active = served[key]
            elif ent.presets and key not in wanted:
                ent.presets, ent.active = {}, ""
                report.pruned.append(ent.alias)
    return report
