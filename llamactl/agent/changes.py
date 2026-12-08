"""The agent's changing tools: every one waits for the user's approval in `AgentLoop`.

Tools that touch the running app (config, presets, the model library) run their change on the
UI thread through `Hands.ui`, so they use the same validated paths as the screens. Engine and
update tools run the real ``llamactl`` CLI and then reload the config it changed on disk.
"""
from __future__ import annotations

import shutil
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .. import actions, cfgedit, hf, intents, library, schema
from ..config import Config, Preset
from ..fmt import human
from ..gateway import GatewayError
from ..gguf import GGUFError, read_model_info
from .toolbox import Env, cli
from .tools import Param, Risk, Tool, ToolError

if TYPE_CHECKING:
    from ..app import LlamaCtl

LONG_CLI = 3600                  # seconds an engine install or update may take
LOAD_TIMEOUT = 300.0
UNLOAD_TIMEOUT = 60.0
MIN_FREE_PCT = 10                # a download leaving less of the disk free is irreparable
GB = 1_000_000_000
DOWNLOAD_STEP = 0.05             # progress shown in the status bar every 5%


@dataclass
class Hands:
    """The running app, as far as changing tools may reach it.

    Attributes:
        app: The app (config, gateway, library, screens).
        cancel: Set when the user stops the run; downloads honour it.
    """

    app: "LlamaCtl"
    cancel: threading.Event

    def ui(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run `fn` on the UI thread, wait for it and return its result.

        Args:
            fn: What to run.
            *args: Its arguments.

        Returns:
            Whatever `fn` returned; its exception is raised here.
        """
        return self.app.call_from_thread(fn, *args)

    def model(self, query: str) -> Path:
        """Resolve a model by alias, stem or unique substring.

        Args:
            query: What the user or model called it.

        Returns:
            The model file.

        Raises:
            ToolError: When nothing, or several models, match.
        """
        try:
            return library.resolve_model(query, self.app.models, self.app.cfg)
        except LookupError as e:
            raise ToolError(str(e)) from e

    def reload_config(self) -> None:
        """Adopt the config a CLI subprocess wrote, keeping the object everything points at."""
        def adopt() -> None:
            fresh = Config.load()
            self.app.cfg.__dict__.update(fresh.__dict__)
            self.app.config_changed()
            self.app.detect_build()
        self.ui(adopt)


@dataclass
class DownloadPlan:
    """What a download would do to the disk.

    Attributes:
        files: Repo paths to fetch (all shards).
        total: Bytes to download.
        dest: Folder the files land in.
        free: Free bytes at `dest`.
        disk: Total bytes of that disk.
    """

    files: list[str]
    total: int
    dest: Path
    free: int
    disk: int

    @property
    def left_pct(self) -> float:
        """Percent of the disk that stays free after the download."""
        return 100.0 * max(0, self.free - self.total) / self.disk if self.disk else 0.0


def plan_download(cfg: Config, token: str | None, repo: str, file: str,
                  usage: Callable[[Path], Any] = shutil.disk_usage) -> DownloadPlan:
    """Work out size, destination and disk space for one download.

    Args:
        cfg: Config (model folders).
        token: Hugging Face token, or None.
        repo: ``owner/name``.
        file: A GGUF path in the repo (the first shard of a split model).
        usage: ``shutil.disk_usage`` compatible (tests inject a fake).

    Returns:
        The plan.

    Raises:
        ToolError: When the file or the model folder is missing, or the Hub fails.
    """
    if not cfg.model_dirs:
        raise ToolError("no model folder is configured (Settings)")
    try:
        sizes = hf.gguf_sizes(repo, token)
    except hf.HFError as e:
        raise ToolError(str(e)) from e
    if file not in sizes:
        raise ToolError(f"{repo} has no file {file}; files: {', '.join(sorted(sizes)[:10])}")
    group = hf.shard_group(file, list(sizes))
    dest = Path(cfg.model_dirs[0]).expanduser()
    probe = dest if dest.exists() else dest.parent
    disk = usage(probe)
    return DownloadPlan(group, sum(sizes[p] for p in group), dest, disk.free, disk.total)


def change_tools(env: Env, hands: Hands) -> list[Tool]:
    """The changing tools.

    Args:
        env: Tool environment (config, web, CLI launcher).
        hands: The running app.

    Returns:
        Tools of risk CHANGE and IRREPARABLE.
    """
    app, s = hands.app, Param
    plans: dict[tuple[str, str], DownloadPlan] = {}

    def planned(a: dict[str, Any]) -> DownloadPlan:
        key = (a["repo"], a["file"])
        if key not in plans:
            plans[key] = plan_download(app.cfg, env.web.hf_token, *key)
        return plans[key]

    def long_cli(argv: list[str]) -> str:
        out = cli(env, argv, timeout=LONG_CLI)
        hands.reload_config()
        return out

    # -- config and presets ----------------------------------------------------------

    def key_of(a: dict[str, Any]) -> cfgedit.Key:
        key = cfgedit.KEYS.get(a["key"])
        if key is None:
            raise ToolError(f"unknown setting {a['key']!r}; settings: {', '.join(cfgedit.names())}")
        return key

    def config_preview(a: dict[str, Any]) -> str:
        key = key_of(a)
        try:
            new = key.parse(a["value"])
        except ValueError as e:
            raise ToolError(f"{a['key']}: {e}") from e
        note = "  (reaches a running gateway after it restarts)" if key.restart else ""
        return f"{a['key']}: {key.get(app.cfg)!r} -> {new!r}{note}"

    def config_set(a: dict[str, Any]) -> str:
        line = config_preview(a)

        def apply() -> None:
            if cfgedit.apply(app.cfg, [(a["key"], a["value"])]):
                app.cfg.save()
                app.config_changed()
        try:
            hands.ui(apply)
        except (cfgedit.ConfigError, OSError) as e:
            raise ToolError(str(e)) from e
        return "saved " + line

    def preset_edit(a: dict[str, Any]) -> tuple[Path, Preset, Any, Any]:
        path = hands.model(a["model"])
        preset = app.cfg.preset(str(path), a["preset"])
        if preset is None:
            have = ", ".join(app.cfg.models.get(str(path), None).presets) \
                if str(path) in app.cfg.models else "none"
            raise ToolError(f"{path.name} has no preset {a['preset']!r}; presets: {have}")
        setting = schema.by_key.get(a["key"])
        if setting is None:
            raise ToolError(f"unknown preset setting {a['key']!r}")
        try:
            new = schema.validate(setting, a["value"])
        except (ValueError, TypeError) as e:
            raise ToolError(f"{a['key']}: {e}") from e
        return path, preset, getattr(preset.profile, a["key"]), new

    def preset_preview(a: dict[str, Any]) -> str:
        path, preset, old, new = preset_edit(a)
        return f"{app.alias_of(str(path))} @ {preset.intent}: {a['key']}: {old!r} -> {new!r}"

    def preset_set(a: dict[str, Any]) -> str:
        path, preset, _, new = preset_edit(a)
        line = preset_preview(a)

        def apply() -> None:
            edited = replace(preset, profile=preset.profile.merged(**{a["key"]: new}),
                             source="edited", measured=None)
            app.cfg.set_preset(str(path), edited, activate=False)
            app.presets_changed(str(path))
        hands.ui(apply)
        return "saved " + line

    def delete_preset(a: dict[str, Any]) -> str:
        path = hands.model(a["model"])

        def apply() -> bool:
            gone = app.cfg.delete_preset(str(path), a["preset"])
            if gone:
                app.presets_changed(str(path))
            return gone
        if not hands.ui(apply):
            raise ToolError(f"{path.name} has no preset {a['preset']!r}")
        return f"deleted preset {a['preset']} of {app.alias_of(str(path))}"

    # -- gateway ---------------------------------------------------------------------

    def load_model(a: dict[str, Any]) -> str:
        try:
            app.gateway.load(a["name"])
            actions.wait_loaded(app.gateway, a["name"], LOAD_TIMEOUT, learn=app._learn_log)
        except (actions.ActionError, GatewayError) as e:
            raise ToolError(str(e)) from e
        hands.ui(app.refresh_serving)
        return f"{a['name']} is loaded"

    def unload_model(a: dict[str, Any]) -> str:
        try:
            app.gateway.unload(a["name"])
            gone = actions.wait_unloaded(app.gateway, a["name"], UNLOAD_TIMEOUT)
        except (actions.ActionError, GatewayError) as e:
            raise ToolError(str(e)) from e
        hands.ui(app.refresh_serving)
        return f"{a['name']} unloaded" if gone else f"{a['name']}: unload requested, still listed"

    def tune_model(a: dict[str, Any]) -> str:
        path = hands.model(a["model"])
        hands.ui(app.open_tune, str(path), a.get("intent", "chat"))
        return (f"The tune screen for {app.alias_of(str(path))} is open. The user starts, "
                "watches and accepts the tune there; it saves nothing until they do.")

    # -- downloads -------------------------------------------------------------------

    def download_label(a: dict[str, Any]) -> str:
        return f"download {a['repo']} / {a['file']}"

    def download_preview(a: dict[str, Any]) -> str:
        p = planned(a)
        return (f"{len(p.files)} file(s), {human(p.total)} into {p.dest}\n"
                f"free disk {human(p.free)}; {p.left_pct:.0f}% of the disk stays free")

    def big_download(a: dict[str, Any]) -> bool:
        p = planned(a)
        return p.total > app.cfg.agent.large_download_gb * GB or p.left_pct < MIN_FREE_PCT

    def download_model(a: dict[str, Any]) -> str:
        p = planned(a)
        step = [0.0]

        def progress(done: int, total: int, name: str) -> None:
            if total and done / total >= step[0]:
                step[0] = done / total + DOWNLOAD_STEP
                app.ui(app.say, f"Downloading {name}: {human(done)} / {human(total)}")
        try:
            out = hf.download(a["repo"], p.files, p.dest, env.web.hf_token, hands.cancel,
                              progress)
        except hf.HFError as e:
            raise ToolError(str(e)) from e
        try:
            app.info_cache.put(read_model_info(out[0]))
        except (GGUFError, OSError):
            pass                                  # the rescan reports an unreadable header
        app.ui(app.rescan)
        return f"downloaded {out[0].name} ({human(p.total)}) into {p.dest}"

    # -- engines and updates (the real CLI) ---------------------------------------------

    def engine_install(a: dict[str, Any]) -> str:
        argv = ["engines", "install", a["name"], "--yes"]
        for flag in ("version", "backend"):
            if flag in a:
                argv += [f"--{flag}", a[flag]]
        return long_cli(argv)

    def update(a: dict[str, Any]) -> str:
        return long_cli(["update", "--yes", *(["--only", a["part"]] if "part" in a else [])])

    def delete_model(a: dict[str, Any]) -> str:
        path = hands.model(a["model"])
        hands.ui(app.delete_model, str(path))
        return (f"The delete review for {path.name} is open. The files go only after the "
                "user confirms it there.")

    def alias_target(a: dict[str, Any]) -> str:
        try:
            return app.alias_of(str(hands.model(a["model"])))
        except ToolError:
            return "delete"

    model, name = s("model", doc="alias, file stem or unique substring"), s(
        "name", doc="served name from ps, e.g. alpha or alpha@chat")
    engine = s("name", doc="engine name from the engines list")
    return [
        Tool("config_set", "Change one llamactl setting (gateway.port, headroom_pct, ...).",
             config_set, (s("key", doc="setting name from config_get"),
                          s("value", doc="new value as text")),
             Risk.CHANGE, preview=config_preview),
        Tool("preset_set", "Change one launch setting of a model's preset (ctx_size, "
             "n_gpu_layers, ...). The preset becomes 'edited'.", preset_set,
             (model, s("preset", doc="preset name from ls"), s("key", doc="setting name"),
              s("value", doc="new value as text")), Risk.CHANGE, preview=preset_preview),
        Tool("load_model", "Load a served model in the gateway and wait until it is up.",
             load_model, (name,), Risk.CHANGE),
        Tool("unload_model", "Unload a model from the gateway.", unload_model, (name,),
             Risk.CHANGE),
        Tool("stop_server", "Stop a standalone llama-server by its name.",
             lambda a: cli(env, ["stop", a["name"]]),
             (s("name", doc="server name from ps"),), Risk.CHANGE),
        Tool("tune_model", "Open the tune screen for a model so the user can run a tune.",
             tune_model, (model, s("intent", doc="what to tune for", required=False,
                                   choices=tuple(intents.by_key))), Risk.CHANGE),
        Tool("download_model", "Download one GGUF file (all shards) from Hugging Face into "
             "the first model folder. Use a path from find_models or hf_model.",
             download_model, (s("repo", doc="owner/name"),
                              s("file", doc="GGUF path in the repo")),
             Risk.CHANGE, label=download_label, preview=download_preview,
             escalate=big_download, target=lambda a: "download"),
        Tool("engine_install", "Install an engine build with llamactl (a release download, "
             "or the default for this machine).", engine_install,
             (engine, s("version", doc="exact version", required=False),
              s("backend", doc="backend", required=False,
                choices=("cuda", "rocm", "vulkan", "metal", "cpu"))), Risk.CHANGE),
        Tool("engine_use", "Switch an engine to an installed version.",
             lambda a: long_cli(["engines", "use", a["name"], a["version"]]),
             (engine, s("version", doc="an installed version from engine_versions")),
             Risk.CHANGE),
        Tool("engine_enable", "Enable or disable an engine.",
             lambda a: long_cli(["engines", "enable" if a["enabled"] else "disable",
                                 a["name"]]),
             (engine, s("enabled", "boolean", "true to enable, false to disable")),
             Risk.CHANGE),
        Tool("engine_uninstall", "Remove an engine build llamactl installed. Cannot be undone.",
             lambda a: long_cli(["engines", "uninstall", a["name"], "--version", a["version"],
                                 "--yes"]),
             (engine, s("version", doc="the installed version to remove")),
             Risk.IRREPARABLE, target=lambda a: a["name"]),
        Tool("update_llamactl", "Pull and rebuild llamactl and llama.cpp. Replaces the "
             "current build; cannot be undone.", update,
             (s("part", doc="only this part", required=False,
                choices=("llamactl", "llama.cpp", "engines")),),
             Risk.IRREPARABLE, target=lambda a: "update"),
        Tool("delete_model", "Delete a model's files from disk (opens the delete review).",
             delete_model, (model,), Risk.IRREPARABLE, target=alias_target),
        Tool("delete_preset", "Delete a saved preset of a model. Cannot be undone.",
             delete_preset, (model, s("preset", doc="preset name from ls")),
             Risk.IRREPARABLE, target=lambda a: a["preset"]),
    ]
