"""Ollama wrapped as an `Engine`: an attached daemon that owns its models (SPEC 22.8).

Detection is ``GET /api/version``; the catalog is ``GET /api/tags`` with kind resolved
through a per-(name, digest) cached ``POST /api/show``; residency is ``GET /api/ps``.
Loads and unloads go through ``POST /api/embed`` with no input — verified on 0.40.15 as
the one endpoint that warms every model kind (``/api/generate`` refuses models without
the completion capability) — carrying ``keep_alive``: the gateway's idle seconds,
``-1`` when models never sleep, ``0`` to unload.
"""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Callable

import httpx

from ..config import Config, EngineSettings, Preset, derive_alias
from ..credentials import get_key as _get_key
from ..gateway import GatewayError
from ..metrics import UsageSniffer
from ..schema import Setting
from .base import EngineInfo, EngineModel, Residency, Upstream

NAME = "ollama"
DEFAULT_URL = "http://127.0.0.1:11434"
TIMEOUT = 30.0
"""Probe calls (`version`, `tags`, `show`, `ps`): the daemon answers them quickly."""
LOAD_TIMEOUT = 600.0
"""`/api/embed` warms a model inside the call; a cold multi-GB load takes minutes."""

# Verified against Ollama 0.40.15 (route exists = a JSON validation/model error, not a
# plain "404 page not found"): every mapped endpoint except the two image routes.
SERVER_CAPS = frozenset({"chat", "completions", "responses", "messages", "embed",
                         "systemone", "speech", "transcribe"})

# What one model can serve, by kind.
KIND_CAPS = {
    "text": frozenset({"chat", "completions", "responses", "messages"}),
    "embed": frozenset({"embed"}),
    "decision": frozenset({"systemone"}),
}

# Ollama's default model keep-alive; `resident` reports idle time against it.
DEFAULT_KEEPALIVE_S = 300.0


def served_name(ref: str) -> str:
    """The public served name for an Ollama ref: ``ollama/<alias>``.

    The alias is `config.derive_alias` over the ref, so ``gpt-oss:20b`` becomes
    ``ollama/gpt-oss-20b``: lowercase, hyphenated, no ``:``. Single-model lookups
    cannot reproduce the hub's collision suffixes; prefer the engine's own
    `Ollama._served` map whenever `models` has run.

    Args:
        ref: Ollama model name, e.g. ``gpt-oss:20b``.

    Returns:
        The served name clients call.
    """
    return f"{NAME}/{derive_alias(ref, set())}"


class Ollama:
    """The Ollama daemon as an attached engine.

    Served-name resolution keeps a served→ref map populated by the last `models` call;
    `load`/`unload`/`delete` also accept a raw Ollama ref, passed through unchanged.

    Args:
        client: An `httpx.Client` (tests hand a MockTransport); None builds one over
            the configured daemon URL, reused across calls.
        get_key: Reads the stored API key for the `Authorization` header.
        clock: Wall clock for residency idle computation.
    """

    name = NAME
    tier = "attached"

    def __init__(self, *, client: httpx.Client | None = None,
                 get_key: Callable[[str], str] = _get_key,
                 clock: Callable[[], float] = time.time) -> None:
        self._injected, self._local = client, None
        self._get_key, self._clock = get_key, clock
        self._shows: dict[tuple[str, str], list[str]] = {}
        self._served: dict[str, str] = {}          # served name -> Ollama ref
        self._refs: dict[str, str] = {}            # Ollama ref -> served name

    def _url(self, cfg: Config) -> str:
        """The configured daemon URL or the default loopback one."""
        block = cfg.engines.get(NAME, EngineSettings())
        return (block.url or DEFAULT_URL).rstrip("/")

    def _client(self, cfg: Config) -> httpx.Client:
        """The injected client, or one over the daemon URL kept for reuse."""
        if self._injected is not None:
            return self._injected
        url = self._url(cfg)
        if self._local is None or str(self._local.base_url) != url:
            self._local = httpx.Client(base_url=url, timeout=TIMEOUT)
        return self._local

    def _get(self, cfg: Config, path: str) -> Any:
        """One GET against the daemon; the decoded JSON body.

        Raises:
            GatewayError: The request failed or answered a non-2xx status.
        """
        try:
            response = self._client(cfg).get(path)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise GatewayError(f"Ollama {path} failed: {exc}") from exc

    def _post(self, cfg: Config, path: str, data: dict,
              timeout: float = TIMEOUT) -> Any:
        """One POST; the decoded body, with the daemon's own ``error`` surfaced.

        Raises:
            GatewayError: The request failed, answered non-2xx, or carries an error.
        """
        try:
            response = self._client(cfg).post(path, json=data, timeout=timeout)
        except httpx.HTTPError as exc:
            raise GatewayError(f"Ollama {path} failed: {exc}") from exc
        try:
            body = response.json()
        except ValueError:
            body = {}
        error = body.get("error") if isinstance(body, dict) else None
        if error or response.status_code >= 400:
            raise GatewayError(f"Ollama {path} failed: {error or response.text}")
        return body

    def _show_caps(self, cfg: Config, name: str, digest: str) -> list[str]:
        """`/api/show` capabilities for `name`, cached per (name, digest)."""
        key = (name, digest)
        if key not in self._shows:
            caps: Any = []
            try:
                body = self._post(cfg, "/api/show", {"model": name})
                if isinstance(body, dict):
                    caps = body.get("capabilities", [])
            except GatewayError:
                pass                       # capabilities fall back to [] -> text kind
            self._shows[key] = [c for c in caps if isinstance(c, str)]
        return self._shows[key]

    def _ref(self, cfg: Config, served: str) -> str:
        """The Ollama ref for `served`.

        The map `models` built is consulted first; on a miss for an
        ``<engine>/<alias>`` name the catalog is fetched once and the map retried
        (a fresh engine has not seen `models` yet). Anything still unmapped — raw
        refs, or models the store no longer has — passes through so the daemon's
        own "not found" error reports it.
        """
        ref = self._served.get(served)
        if ref is not None:
            return ref
        if "/" in served:
            self.models(cfg)
            ref = self._served.get(served)
            return ref if ref is not None else served.split("/", 1)[1]
        return served

    @staticmethod
    def _kind(caps: list[str]) -> str:
        """Model kind from daemon capabilities: decision > embed > text."""
        if "decision" in caps:
            return "decision"              # /v1/systemone semantics verified on 0.40.15
        if "embedding" in caps and "completion" not in caps:
            return "embed"
        return "text"

    def detect(self, cfg: Config) -> EngineInfo | None:
        """The daemon's version when it answers; None when it is not running."""
        try:
            data = self._get(cfg, "/api/version")
        except GatewayError:
            return None
        version = data.get("version", "") if isinstance(data, dict) else ""
        return EngineInfo(self.name, str(version), self._url(cfg), self.tier,
                          SERVER_CAPS, ())

    def models(self, cfg: Config) -> list[EngineModel]:
        """The daemon's local models from `/api/tags`, kinds per `/api/show`.

        Returns:
            One `EngineModel` per tag entry; empty when the daemon does not answer.
        """
        try:
            data = self._get(cfg, "/api/tags")
        except GatewayError:
            return []
        entries = data.get("models", []) if isinstance(data, dict) else []
        out: list[EngineModel] = []
        taken: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            ref = entry.get("name") or entry.get("model") or ""
            if not ref:
                continue
            digest = str(entry.get("digest", ""))
            caps = [c for c in entry.get("capabilities", []) if isinstance(c, str)] \
                or self._show_caps(cfg, ref, digest)
            kind = self._kind(caps)
            key = f"{NAME}:{ref}"
            configured = cfg.models.get(key)
            if configured is not None and configured.alias:
                alias = configured.alias
            else:
                alias = derive_alias(ref, taken)
                taken.add(alias)
            served = f"{NAME}/{alias}"
            self._served[served], self._refs[ref] = ref, served
            out.append(EngineModel(self.name, ref, kind, int(entry.get("size", 0)), (),
                                   KIND_CAPS[kind] & SERVER_CAPS))
        return out

    def load(self, cfg: Config, served: str) -> None:
        """Warm the model with `/api/embed`; the daemon places it itself.

        `keep_alive` is the gateway's idle seconds as a duration string, or ``-1``
        when `gateway.sleep_idle` is 0 (the daemon keeps it forever).
        """
        idle = cfg.gateway.sleep_idle
        keep: "str | int" = f"{idle}s" if idle > 0 else -1
        self._post(cfg, "/api/embed", {"model": self._ref(cfg, served), "keep_alive": keep},
                   timeout=LOAD_TIMEOUT)

    def unload(self, cfg: Config, served: str) -> None:
        """Drop the model with the same `/api/embed` call and ``keep_alive: 0``."""
        self._post(cfg, "/api/embed", {"model": self._ref(cfg, served), "keep_alive": 0},
                   timeout=LOAD_TIMEOUT)

    def delete(self, cfg: Config, ref: str) -> None:
        """Remove `ref` from the daemon's store (`DELETE /api/delete`).

        Called only through the deletion confirmation flow in `deletion.py`.
        """
        try:
            response = self._client(cfg).request("DELETE", "/api/delete",
                                                 json={"model": self._ref(cfg, ref)})
        except httpx.HTTPError as exc:
            raise GatewayError(f"Ollama delete failed: {exc}") from exc
        if response.status_code >= 400:
            raise GatewayError(f"Ollama delete failed: {response.text}")

    def resident(self, cfg: Config) -> list[Residency]:
        """Loaded models from `/api/ps`, footprints split on `size_vram`.

        `idle_s` is approximated as ``max(0, 300 - (expires_at - now))``: Ollama's
        default keep-alive is five minutes, so a model expiring soon has been idle
        nearly that long. Models pinned with ``keep_alive: -1`` (far-future expiry)
        report 0. Every resident is foreign (``owned=False``); the daemon owns it.
        """
        try:
            data = self._get(cfg, "/api/ps")
        except GatewayError:
            return []
        entries = data.get("models", []) if isinstance(data, dict) else []
        now = self._clock()
        out: list[Residency] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            ref = entry.get("name") or entry.get("model") or ""
            if not ref:
                continue
            vram = int(entry.get("size_vram", 0))
            idle = 0.0
            try:
                expires = datetime.fromisoformat(str(entry["expires_at"])).timestamp()
                idle = max(0.0, DEFAULT_KEEPALIVE_S - (expires - now))
            except (KeyError, ValueError, OverflowError):
                pass                       # unknown expiry reads as busy: never evict
            out.append(Residency(self.name, self._refs.get(ref, served_name(ref)),
                                 vram, max(0, int(entry.get("size", 0)) - vram),
                                 "reported", idle, False))
        return out

    def upstream(self, cfg: Config, model: EngineModel, preset: Preset) -> Upstream:
        """The daemon's OpenAI base URL; start/stop are no-ops (attached)."""
        key = self._get_key(self.name)
        return Upstream(self._url(cfg), f"Bearer {key}" if key else "",
                        lambda: None, lambda: None)

    def usage(self, content_type: str) -> UsageSniffer:
        """The standard OpenAI `usage` sniffer for one forwarded response."""
        return UsageSniffer(content_type)

    def settings(self) -> list[Setting]:
        """Ollama presets carry no engine-scoped settings yet."""
        return []
