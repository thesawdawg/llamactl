"""Loopback-only HTTP listener for the local management web view."""
from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from urllib.parse import parse_qs

from .dashboard import Dashboard, local_dashboard
from .models import ModelWorkspace, WorkspaceError
from .request_session import BrowserSessions
from .serving_controls import ServingControls, ServingError
from .settings import Settings, SettingsError
from .stacks import StackError
from .tuning import TuneJobError, TuneJobs

HOST = "127.0.0.1"
PORT = 8765
_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/models": ("models.html", "text/html; charset=utf-8"),
    "/stacks": ("stacks.html", "text/html; charset=utf-8"),
    "/assets/stacks.js": ("stacks.js", "text/javascript; charset=utf-8"),
    "/serving": ("serving.html", "text/html; charset=utf-8"),
    "/settings": ("settings.html", "text/html; charset=utf-8"),
    "/assets/settings.js": ("settings.js", "text/javascript; charset=utf-8"),
    "/assets/serving.js": ("serving.js", "text/javascript; charset=utf-8"),
    "/assets/models.js": ("models.js", "text/javascript; charset=utf-8"),
    "/assets/experts.js": ("experts.js", "text/javascript; charset=utf-8"),
    "/assets/tune.js": ("tune.js", "text/javascript; charset=utf-8"),
    "/assets/shell.css": ("shell.css", "text/css; charset=utf-8"),
    "/assets/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
}
_CSP = ("default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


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

    def do_GET(self) -> None:
        """Return the shell or a known asset; never resolve a request as a path."""
        if not self._trusted_request():
            self._respond(HTTPStatus.FORBIDDEN)
            return
        if self.path == "/api/session":
            if self.command == "HEAD":
                self._respond(HTTPStatus.OK, "application/json")
                return
            cookie, token = self.server.sessions.issue(self.headers.get("Cookie", ""))
            self._json(HTTPStatus.OK, {"token": token}, cookie=cookie)
            return
        if self.path == "/api/overview":
            payload = json.dumps(self.server.dashboard.snapshot(), allow_nan=False).encode("utf-8")
            self._respond(HTTPStatus.OK, "application/json", payload)
            return
        if self.path == "/api/models/tune":
            self._json(HTTPStatus.OK, {"job": self.server.tuning.get()})
            return
        if self.path == "/api/settings":
            try:
                self._json(HTTPStatus.OK, self.server.settings.snapshot())
            except (OSError, ValueError, TypeError, KeyError):
                self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Saved settings unavailable."})
            return
        if self.path == "/api/serving/diagnostics":
            sample = self.server.dashboard.request_activity()
            self._json(HTTPStatus.OK, {"state": sample["state"], "at": sample["at"],
                                      "recent": sample["data"]["recent"] if sample["data"] else None})
            return
        if self.path == "/api/serving":
            try:
                self._json(HTTPStatus.OK, self.server.serving.snapshot())
            except (ServingError, OSError, ValueError, TypeError, KeyError):
                self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Serving status unavailable."})
            return
        route, _, query = self.path.partition("?")
        if route in ("/api/models", "/api/models/plan"):
            self._models(route, query)
            return
        if route in ("/api/stacks", "/api/stacks/plan", "/api/stacks/saved"):
            self._stacks(route, query)
            return
        asset = _ASSETS.get(self.path)
        if asset is None:
            self._respond(HTTPStatus.NOT_FOUND)
            return
        name, content_type = asset
        try:
            body = files(__package__).joinpath("assets", name).read_bytes()
        except OSError:
            self._respond(HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._respond(HTTPStatus.OK, content_type, body)

    def _json(self, status: HTTPStatus, data: object, *, cookie: str | None = None) -> None:
        """Return the public API projection or a simple error."""
        payload = json.dumps(data, allow_nan=False).encode("utf-8")
        self._respond(status, "application/json", payload, cookie=cookie)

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

    do_HEAD = do_GET

    def do_POST(self) -> None:
        """Handle only exact write routes after same-origin and session-token checks."""
        if not self._trusted_request():
            self._respond(HTTPStatus.FORBIDDEN)
            return
        if self.path not in ("/api/models/preset", "/api/models/tune", "/api/serving", "/api/settings",
                             "/api/stacks/save"):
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
            else:
                self._preset(body)
        except WorkspaceError as error:
            self._json(HTTPStatus.NOT_FOUND if error.missing else HTTPStatus.BAD_REQUEST,
                       {"error": str(error)})
        except (SettingsError, StackError) as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except (TuneJobError, ServingError) as error:
            self._json(HTTPStatus.CONFLICT, {"error": str(error)})
        except (OSError, ValueError, TypeError, KeyError):
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Could not apply the request."})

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
        if (action == "start" and body.keys() == {"action", "model", "intent"}
                and isinstance(model, str) and model and isinstance(intent, str) and intent):
            job = self.server.tuning.start(model, intent, lambda: self.server.workspace.prepare_tune(model, intent))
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


class DashboardServer(ThreadingHTTPServer):
    """Own the overview cache for the lifetime of the listener."""

    def __init__(self, port: int, dashboard: Dashboard, workspace: ModelWorkspace) -> None:
        self.dashboard = dashboard
        self.workspace = workspace
        self.sessions = BrowserSessions()
        self.tuning = TuneJobs()
        self.serving = ServingControls(stacks=workspace.stacks, write_lock=workspace.config_write_lock)
        self.settings = Settings(write_lock=workspace.config_write_lock)
        super().__init__((HOST, port), ShellHandler)

    def server_close(self) -> None:
        """Stop accepting requests and cancel any local benchmark on shutdown."""
        super().server_close()
        self.tuning.close()


def create_server(port: int = PORT, *, dashboard: Dashboard | None = None,
                  workspace: ModelWorkspace | None = None) -> DashboardServer:
    """Bind IPv4 loopback; port zero and fake probes are available for tests."""
    return DashboardServer(port, dashboard if dashboard is not None else local_dashboard(),
                           workspace if workspace is not None else ModelWorkspace())


def run() -> None:
    """Publish the local URL and serve until interrupted; propagate listener errors."""
    with create_server() as server:
        print(f"llamactl web: http://{HOST}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
