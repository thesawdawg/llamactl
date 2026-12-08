"""Loopback-only HTTP listener for the local management web view."""
from __future__ import annotations

from collections.abc import Callable
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from urllib.parse import parse_qs

from ..goals import TuningGoals
from .dashboard import Dashboard, local_dashboard
from .discover import Discover, DiscoverError
from .models import ModelWorkspace, WorkspaceError
from .reports import ReportError, Reports
from .request_session import BrowserSessions
from .serving_controls import ServingControls, ServingError
from .settings import Settings, SettingsError
from .stacks import StackError
from .tuning import TuneJobError, TuneJobs

HOST = "127.0.0.1"
PORT = 8765
_PAGES = {"/": "index.html", "/models": "models.html", "/discover": "discover.html",
          "/stacks": "stacks.html", "/serving": "serving.html", "/usage": "usage.html",
          "/hardware": "hardware.html", "/engines": "engines.html", "/settings": "settings.html"}
_STATIC = ("shell.css", "common.js", "dashboard.js", "models.js", "experts.js", "tune.js", "goals.js",
           "discover.js", "stacks.js", "serving.js", "usage.js", "hardware.js", "engines.js",
           "settings.js")
_TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}
_CSP = ("default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; "
        "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
_SHELL = "<!-- shell -->"
# (route, label, icon path) grouped for the sidebar; icons are 24x24 stroke paths.
_NAV: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    ("Operate", (
        ("/", "Overview", "M3 13h8V3H3zm10 8h8V11h-8zM3 21h8v-6H3zm10-18v6h8V3z"),
        ("/serving", "Serving", "M4 5h16v5H4zm0 9h16v5H4zM8 7.5h.01M8 16.5h.01"),
        ("/usage", "Usage", "M4 20V10m6 10V4m6 16v-7m4 7H2"),
    )),
    ("Models", (
        ("/models", "Library", "M4 4h5v16H4zm7 0h4v16h-4zm6 1 3 .8-3.6 15-3-.8z"),
        ("/discover", "Discover", "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zm9 16-4-4"),
        ("/stacks", "Stacks", "m12 3 9 5-9 5-9-5zm-9 9 9 5 9-5M3 16l9 5 9-5"),
    )),
    ("System", (
        ("/hardware", "Hardware", "M7 7h10v10H7zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"),
        ("/engines", "Engines", "M12 2v4m0 12v4M4.9 4.9l2.8 2.8m8.6 8.6 2.8 2.8M2 12h4m12 0h4M4.9 19.1"
                                "l2.8-2.8m8.6-8.6 2.8-2.8M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z"),
        ("/settings", "Settings", "M4 6h10m4 0h2M4 12h4m4 0h8M4 18h12m4 0h0M14 4v4M8 10v4m8 2v4"),
    )),
)


def render_shell(route: str) -> str:
    """Build the sidebar for a page, marking its own link as current.

    Args:
        route: The page's route.

    Returns:
        Sidebar HTML with the live status placeholders `common.js` fills in.
    """
    groups = []
    current = ' aria-current="page"'
    for title, links in _NAV:
        items = "".join(
            f'<li><a href="{href}"{current if href == route else ""}>'
            f'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="{icon}"/></svg>'
            f"<span>{escape(label)}</span></a></li>" for href, label, icon in links)
        groups.append(f'<p class="nav-group">{escape(title)}</p><ul>{items}</ul>')
    return ('<aside class="sidebar">'
            '<a class="brand" href="/"><span class="brand-mark" aria-hidden="true"></span>'
            '<span>llamactl</span></a>'
            f'<nav class="navigation" aria-label="Main navigation">{"".join(groups)}</nav>'
            '<div class="shell-status" aria-label="Live status">'
            '<p class="pill" id="shell-gateway" data-tone="muted"><span class="dot"></span>'
            '<span>Gateway</span></p>'
            '<div id="shell-memory" class="shell-memory"></div>'
            '<p class="shell-foot">Local admin · loopback only</p></div></aside>')


class ShellHandler(BaseHTTPRequestHandler):
    """Serve only known assets, using the listener address as the trusted authority."""

    server: DashboardServer
    timeout = 5

    def log_message(self, format: str, *args: object) -> None:
        """Keep arbitrary request targets and headers out of terminal logs."""

    def _trusted_request(self, *, require_origin: bool = False) -> bool:
        """Require the published Host and, when supplied, its exact Origin."""
        authority = f"{HOST}:{self.server.server_port}"
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        return hosts == [authority] and (origins == [f"http://{authority}"]
                                          or (not require_origin and not origins))

    def _respond(self, status: HTTPStatus, content_type: str = "text/plain; charset=utf-8",
                 body: bytes = b"", *, cookie: str | None = None) -> None:
        """Send a non-cacheable response; HEAD carries the GET headers only."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        if status == HTTPStatus.METHOD_NOT_ALLOWED:
            self.send_header("Allow", "GET, HEAD")
        if cookie is not None:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def _json(self, status: HTTPStatus, data: object, *, cookie: str | None = None) -> None:
        """Return the public API projection or a simple error."""
        payload = json.dumps(data, allow_nan=False).encode("utf-8")
        self._respond(status, "application/json", payload, cookie=cookie)

    @staticmethod
    def _params(query: str, allowed: set[str], required: set[str]) -> dict[str, str]:
        """Parse a bounded query with single, non-empty values for known keys only.

        Args:
            query: Raw query string.
            allowed: Keys that may appear.
            required: Keys that must appear.

        Returns:
            Key to value.

        Raises:
            ReportError: Unknown, repeated, missing or empty parameters.
        """
        if len(query) > 4096:
            raise ReportError("Invalid request parameters.")
        try:
            params = parse_qs(query, keep_blank_values=True, max_num_fields=len(allowed) or 1)
        except ValueError:
            raise ReportError("Invalid request parameters.") from None
        if (not params.keys() <= allowed or not required <= params.keys()
                or not all(len(values) == 1 and values[0] for values in params.values())):
            raise ReportError("Invalid request parameters.")
        return {key: values[0] for key, values in params.items()}

    def do_GET(self) -> None:
        """Return a page, a known asset or a read-only API view; never resolve a path."""
        if not self._trusted_request():
            self._respond(HTTPStatus.FORBIDDEN)
            return
        route, _, query = self.path.partition("?")
        if route == "/api/session":
            if self.command == "HEAD":
                self._respond(HTTPStatus.OK, "application/json")
                return
            cookie, token = self.server.sessions.issue(self.headers.get("Cookie", ""))
            self._json(HTTPStatus.OK, {"token": token}, cookie=cookie)
            return
        if route in ("/api/models", "/api/models/plan"):
            self._models(route, query)
            return
        if route in ("/api/stacks", "/api/stacks/plan", "/api/stacks/saved"):
            self._stacks(route, query)
            return
        api = self._api_routes().get(route)
        if api is not None:
            self._api(api, query)
            return
        if not query and route in _PAGES:
            self._page(route)
            return
        name = route.removeprefix("/assets/")
        if query or not route.startswith("/assets/") or name not in _STATIC:
            self._respond(HTTPStatus.NOT_FOUND)
            return
        try:
            body = files(__package__).joinpath("assets", name).read_bytes()
        except OSError:
            self._respond(HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._respond(HTTPStatus.OK, _TYPES[name[name.rindex("."):]], body)

    do_HEAD = do_GET

    def _page(self, route: str) -> None:
        """Serve a page with the shared sidebar rendered into its shell marker."""
        try:
            page = files(__package__).joinpath("assets", _PAGES[route]).read_text("utf-8")
        except OSError:
            self._respond(HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        body = page.replace(_SHELL, render_shell(route), 1).encode("utf-8")
        self._respond(HTTPStatus.OK, "text/html; charset=utf-8", body)

    def _api_routes(self) -> dict[str, tuple[set[str], set[str], Callable[[dict[str, str]], object]]]:
        """Exact read-only API routes: (allowed params, required params, handler)."""
        srv = self.server
        return {
            "/api/overview": (set(), set(), lambda _: srv.dashboard.snapshot()),
            "/api/models/tune": (set(), set(), lambda _: {"job": srv.tuning.get()}),
            "/api/settings": (set(), set(), lambda _: srv.settings.snapshot()),
            "/api/serving": (set(), set(), lambda _: srv.serving.snapshot()),
            "/api/serving/diagnostics": (set(), set(), lambda _: self._diagnostics()),
            "/api/library": (set(), set(), lambda _: {"models": srv.reports.library()}),
            "/api/hardware": ({"refresh"}, set(),
                              lambda p: srv.reports.hardware(force="refresh" in p)),
            "/api/engines": ({"refresh"}, set(),
                             lambda p: srv.reports.engines(force="refresh" in p)),
            "/api/usage": ({"by", "days"}, {"by", "days"},
                           lambda p: srv.reports.usage(p["by"], _int(p["days"]))),
            "/api/discover": (set(), set(), lambda _: srv.discover.status()),
            "/api/discover/search": ({"q"}, {"q"}, lambda p: {"repos": srv.discover.search(p["q"])}),
            "/api/discover/feed": ({"name"}, {"name"}, lambda p: {"repos": srv.discover.feed(p["name"])}),
            "/api/discover/files": ({"repo"}, {"repo"}, lambda p: srv.discover.files(p["repo"])),
        }

    def _api(self, api: tuple[set[str], set[str], Callable[[dict[str, str]], object]],
             query: str) -> None:
        """Run one read-only API handler, mapping failures to safe messages."""
        allowed, required, handler = api
        if self.command == "HEAD":
            self._respond(HTTPStatus.OK, "application/json")  # never probe or search for HEAD
            return
        try:
            self._json(HTTPStatus.OK, handler(self._params(query, allowed, required)))
        except (ReportError, DiscoverError) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except (ServingError, OSError, ValueError, TypeError, KeyError, RuntimeError):
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "This view is unavailable right now."})

    def _diagnostics(self) -> dict[str, object]:
        """Recent gateway request statuses from the shared traffic cache."""
        sample = self.server.dashboard.request_activity()
        return {"state": sample["state"], "at": sample["at"],
                "recent": sample["data"]["recent"] if sample["data"] else None}

    def _models(self, route: str, query: str) -> None:
        """Handle exact catalog and plan routes with bounded selection parameters."""
        if len(query) > 4096:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Invalid model selection."})
            return
        try:
            params = parse_qs(query, keep_blank_values=True, max_num_fields=2)
        except ValueError:
            params = {"invalid": []}
        if route == "/api/models":
            valid = not params
        else:
            valid = (params.keys() <= {"model", "intent"} and bool(params.get("model"))
                     and all(len(values) == 1 and values[0] for values in params.values()))
        if not valid:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Invalid model selection."})
            return
        try:
            if route == "/api/models":
                self._json(HTTPStatus.OK, {"models": self.server.workspace.catalog()})
            else:
                self._json(HTTPStatus.OK, self.server.workspace.plan(
                    params["model"][0], params.get("intent", [None])[0]))
        except WorkspaceError as error:
            status = HTTPStatus.NOT_FOUND if error.missing else HTTPStatus.BAD_REQUEST
            self._json(status, {"error": str(error)})
        except (OSError, ValueError, TypeError, KeyError):
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Model workspace unavailable."})

    def _stacks(self, route: str, query: str) -> None:
        """Serve alias-only stack catalog and read-only estimates."""
        try:
            if len(query) > 4096:
                raise StackError("Invalid stack selection.")
            try:
                params = parse_qs(query, keep_blank_values=True, max_num_fields=3)
            except ValueError:
                raise StackError("Invalid stack selection.") from None
            if route == "/api/stacks" and not params:
                self._json(HTTPStatus.OK, self.server.workspace.stacks.catalog())
                return
            if route == "/api/stacks/saved" and not params:
                self._json(HTTPStatus.OK, {"stacks": self.server.workspace.stacks.saved()})
                return
            if (route != "/api/stacks/plan" or not {"model", "mode"} <= params.keys()
                    or not params.keys() <= {"model", "mode", "partner"}
                    or not all(len(values) == 1 and values[0] for values in params.values())):
                raise StackError("Invalid stack selection.")
            self._json(HTTPStatus.OK, self.server.workspace.stacks.plan(
                params["model"][0], params["mode"][0], params.get("partner", [None])[0]))
        except StackError as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except (OSError, ValueError, TypeError, KeyError):
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Stack planning unavailable."})

    def do_POST(self) -> None:
        """Handle only exact write routes after same-origin and session-token checks."""
        if not self._trusted_request():
            self._respond(HTTPStatus.FORBIDDEN)
            return
        if self.path not in ("/api/models/preset", "/api/models/tune", "/api/serving", "/api/settings",
                             "/api/stacks/save", "/api/discover/download"):
            self._respond(HTTPStatus.METHOD_NOT_ALLOWED)
            return
        tokens = self.headers.get_all("X-Llamactl-Token", [])
        cookies = self.headers.get_all("Cookie", [])
        if (not self._trusted_request(require_origin=True) or len(tokens) != 1 or len(cookies) != 1
                or not self.server.sessions.permits(cookies[0], tokens[0])):
            self._json(HTTPStatus.FORBIDDEN, {"error": "Request not authorized. Reload and try again."})
            return
        try:
            body = self._read_body()
            if self.path == "/api/models/tune":
                self._tune(body)
            elif self.path == "/api/serving":
                self._json(HTTPStatus.OK, {"message": self.server.serving.act(body)})
            elif self.path == "/api/settings":
                self._json(HTTPStatus.OK, self.server.settings.update(body))
            elif self.path == "/api/stacks/save":
                self._save_stack(body)
            elif self.path == "/api/discover/download":
                self._download(body)
            else:
                self._preset(body)
        except WorkspaceError as error:
            self._json(HTTPStatus.NOT_FOUND if error.missing else HTTPStatus.BAD_REQUEST,
                       {"error": str(error)})
        except (SettingsError, StackError) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except (TuneJobError, ServingError, DiscoverError) as error:
            self._json(HTTPStatus.CONFLICT, {"error": str(error)})
        except (OSError, ValueError, TypeError, KeyError):
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Could not apply the request."})

    def _download(self, body: dict[str, object]) -> None:
        """Start a reviewed download or cancel the running one."""
        action = body.get("action")
        if action == "start" and body.keys() == {"action", "repo", "path"}:
            repo, path = body["repo"], body["path"]
            if not isinstance(repo, str) or not isinstance(path, str):
                raise DiscoverError("Choose a file from the listed results.")
            self._json(HTTPStatus.ACCEPTED, {"job": self.server.discover.download(repo, path)})
        elif action == "cancel" and body.keys() == {"action", "id"} and isinstance(body["id"], str):
            self._json(HTTPStatus.OK, {"job": self.server.discover.cancel(body["id"])})
        else:
            raise DiscoverError("Invalid download request.")

    def _save_stack(self, body: dict[str, object]) -> None:
        """Save only an explicitly reviewed estimate behind browser write checks."""
        name, model, mode, review = (body.get(k) for k in ("name", "model", "mode", "review"))
        partner = body.get("partner")
        if (body.keys() - {"name", "model", "mode", "review", "partner"}
                or not isinstance(name, str) or not isinstance(model, str) or not model
                or not isinstance(mode, str) or not isinstance(review, str) or not review
                or (partner is not None and (not isinstance(partner, str) or not partner))):
            raise StackError("Invalid stack save request.")
        self.server.workspace.stacks.save(name, model, mode, partner, review)
        self._json(HTTPStatus.OK, {"message": f"Saved {name.strip()} without activating it."})

    def _preset(self, body: dict[str, object]) -> None:
        """Validate and apply a saved preset edit or activation."""
        model, name, action, revision = (body.get(k) for k in ("model", "preset", "action", "revision"))
        fields = body.get("fields", {})
        if (body.keys() - {"model", "preset", "action", "revision", "fields"}
                or not isinstance(model, str) or not model or not isinstance(name, str) or not name
                or not isinstance(action, str) or action not in ("activate", "edit")
                or not isinstance(revision, str) or not revision or not isinstance(fields, dict)
                or not all(isinstance(value, str) and len(value) <= 64 for value in fields.values())):
            raise WorkspaceError("Invalid preset request.")
        rows = self.server.workspace.update_preset(model, name, action, revision, fields)
        self._json(HTTPStatus.OK, {"presets": rows})

    def _tune(self, body: dict[str, object]) -> None:
        """Accept only an exact start or job decision payload."""
        action = body.get("action")
        model, intent, identifier = body.get("model"), body.get("intent"), body.get("id")
        if (action == "start" and {"action", "model", "intent"} <= body.keys() <= {"action", "model", "intent", "goals"}
                and isinstance(model, str) and model and isinstance(intent, str) and intent):
            try:
                goals = TuningGoals.parse(body["goals"]) if "goals" in body else None
            except (TypeError, ValueError, OverflowError) as error:
                raise WorkspaceError(f"Invalid tuning goals: {error}") from None
            job = self.server.tuning.start(model, intent,
                                           lambda: self.server.workspace.prepare_tune(model, intent, goals))
            self._json(HTTPStatus.ACCEPTED, {"job": job})
        elif action == "start-stack" and body.keys() == {"action", "stack", "member", "revision"}:
            name, member, revision = (body.get(k) for k in ("stack", "member", "revision"))
            if (not isinstance(name, str) or not name or not isinstance(member, str)
                    or member not in ("text", "decision") or not isinstance(revision, str) or not revision):
                raise WorkspaceError("Invalid stack tuning request.")
            job = self.server.tuning.start(name, f"{member} stack member",
                                           lambda: self.server.workspace.prepare_stack_tune(name, member, revision))
            self._json(HTTPStatus.ACCEPTED, {"job": job})
        elif (isinstance(action, str) and action in ("cancel", "accept", "keep")
              and body.keys() == {"action", "id"} and isinstance(identifier, str) and identifier):
            self._json(HTTPStatus.OK, {"job": self.server.tuning.action(identifier, action)})
        else:
            raise WorkspaceError("Invalid tuning request.")

    def _read_body(self) -> dict[str, object]:
        """Decode a small JSON object; reject ambiguous or unsupported HTTP framing."""
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get("Transfer-Encoding") is not None
                or self.headers.get_all("Content-Type", []) != ["application/json"]
                or len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal()
                or len(lengths[0]) > 4 or not 0 < int(lengths[0]) <= 4096):
            raise WorkspaceError("Expected a small JSON request.")
        try:
            body = json.loads(self.rfile.read(int(lengths[0])).decode("utf-8"))
        except (ValueError, RecursionError):
            raise WorkspaceError("Invalid JSON.") from None
        if not isinstance(body, dict):
            raise WorkspaceError("Expected a JSON object.")
        return body


def _int(value: str) -> int:
    """Parse a small decimal query value.

    Raises:
        ReportError: When the value is not a short non-negative integer.
    """
    if not value.isascii() or not value.isdecimal() or len(value) > 4:
        raise ReportError("Invalid request parameters.")
    return int(value)


class DashboardServer(ThreadingHTTPServer):
    """Own the overview cache, report sources and background jobs for the listener."""

    def __init__(self, port: int, dashboard: Dashboard, workspace: ModelWorkspace,
                 reports: Reports, discover: Discover | None = None) -> None:
        self.dashboard = dashboard
        self.workspace = workspace
        self.reports = reports
        self.discover = discover if discover is not None else Discover(reports.host)
        self.sessions = BrowserSessions()
        self.tuning = TuneJobs()
        self.serving = ServingControls(stacks=workspace.stacks, write_lock=workspace.config_write_lock)
        self.settings = Settings(write_lock=workspace.config_write_lock)
        super().__init__((HOST, port), ShellHandler)

    def server_close(self) -> None:
        """Stop accepting requests and cancel any local benchmark or download on shutdown."""
        super().server_close()
        self.discover.close()
        self.tuning.close()


def create_server(port: int = PORT, *, dashboard: Dashboard | None = None,
                  workspace: ModelWorkspace | None = None, reports: Reports | None = None,
                  discover: Discover | None = None) -> DashboardServer:
    """Bind IPv4 loopback; port zero and fake probes are available for tests.

    Args:
        port: TCP port (0 picks a free one).
        dashboard: Overview sources (default: local probes).
        workspace: Model workspace (default: saved config).
        reports: Hardware, usage, engine and library reports (default: saved config).
        discover: Hugging Face search and downloads (default: real Hub client).

    Returns:
        The bound, not yet serving, listener.
    """
    return DashboardServer(port, dashboard if dashboard is not None else local_dashboard(),
                           workspace if workspace is not None else ModelWorkspace(),
                           reports if reports is not None else Reports(), discover)


def run() -> None:
    """Publish the local URL and serve until interrupted; propagate listener errors."""
    with create_server() as server:
        print(f"llamactl web: http://{HOST}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
