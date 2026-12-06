"""Exercise the read-only web shell and CLI dispatch without inference services."""
from collections.abc import Iterator
import json
from http.client import HTTPConnection
from threading import Thread

import pytest

from llamactl import cli


def test_web_dispatch_skips_config_and_preserves_default_tui(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only explicit web mode starts the listener; neither path constructs CLI services."""
    from llamactl.web import server

    calls: list[str] = []

    def serve() -> None:
        calls.append("web")

    def tui() -> int:
        calls.append("tui")
        return 0

    def unexpected_config() -> None:
        pytest.fail("dispatch must not load CLI config")

    monkeypatch.setattr(server, "run", serve)
    monkeypatch.setattr(cli, "launch_tui", tui)
    monkeypatch.setattr(cli.Config, "load", unexpected_config)
    assert cli.main([]) == 0
    assert cli.main(["web"]) == 0
    assert calls == ["tui", "web"]


@pytest.fixture
def connection() -> Iterator[HTTPConnection]:
    """Use a real loopback listener on an ephemeral port and close it after the test."""
    from llamactl.config import Config
    from llamactl.web.dashboard import Dashboard
    from llamactl.web.models import ModelWorkspace
    from llamactl.web.server import create_server

    dashboard = Dashboard(lambda: None, lambda: None, lambda _: None)
    workspace = ModelWorkspace(load=lambda: Config(model_dirs=[]))
    with create_server(port=0, dashboard=dashboard, workspace=workspace) as server:
        host, port = server.server_address[:2]
        assert host == "127.0.0.1"
        thread = Thread(target=server.serve_forever)
        thread.start()
        client = HTTPConnection(host, port, timeout=2)
        try:
            yield client
        finally:
            client.close()
            server.shutdown()
            thread.join()


def test_shell_serves_only_packaged_read_only_routes(connection: HTTPConnection) -> None:
    """Serve local assets without exposing arbitrary files or accepting writes."""
    connection.request("GET", "/")
    response = connection.getresponse()
    assert response.status == 200
    assert "default-src 'none'" in response.getheader("Content-Security-Policy", "")
    assert b"/assets/shell.css" in response.read()

    for method, path, expected in (("GET", "/assets/shell.css", 200),
                                   ("HEAD", "/", 200),
                                   ("GET", "/assets/missing.css", 404),
                                   ("POST", "/", 405)):
        connection.request(method, path)
        response = connection.getresponse()
        assert response.status == expected
        payload = response.read()
        if method == "HEAD":
            assert not payload
        if path == "/assets/shell.css":
            assert b"color-scheme: dark" in payload


def test_stack_routes_are_read_only(connection: HTTPConnection) -> None:
    """Serve stack assets, reject malformed selections and disallow direct writes."""
    cases = [("GET", "/stacks", 200), ("GET", "/assets/stacks.js", 200),
             ("GET", "/api/stacks", 200), ("GET", "/api/stacks/plan?model=a&model=b&mode=auto", 400),
             ("GET", "/api/stacks/plan?model=a&mode=auto", 400), ("POST", "/api/stacks/plan", 405)]
    for method, path, expected in cases:
        connection.request(method, path)
        response = connection.getresponse()
        assert response.status == expected
        payload = response.read()
        if path == "/api/stacks":
            assert json.loads(payload) == {"generative": [], "decision": []}


def test_stack_save_requires_browser_session(connection: HTTPConnection,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """The write route does not call the workspace until same-origin authorization succeeds."""
    from llamactl.web.stacks import StackWorkspace

    calls: list[tuple[str, str, str, str | None, str]] = []

    def save(_: StackWorkspace, name: str, model: str, mode: str, partner: str | None,
             review: str) -> None:
        calls.append((name, model, mode, partner, review))

    monkeypatch.setattr(StackWorkspace, "save", save)
    origin = f"http://{connection.host}:{connection.port}"
    data = json.dumps({"model": "demo", "mode": "solo", "name": "work", "review": "reviewed"})
    headers = {"Origin": origin, "Content-Type": "application/json"}
    connection.request("POST", "/api/stacks/save", data, headers)
    response = connection.getresponse()
    assert response.status == 403
    response.read()
    assert not calls

    connection.request("GET", "/api/session")
    response = connection.getresponse()
    headers["Cookie"] = response.getheader("Set-Cookie", "").split(";", 1)[0]
    headers["X-Llamactl-Token"] = json.loads(response.read())["token"]
    connection.request("POST", "/api/stacks/save", data, headers)
    response = connection.getresponse()
    assert response.status == 200
    assert json.loads(response.read()) == {"message": "Saved work without activating it."}
    assert calls == [("work", "demo", "solo", None, "reviewed")]


def test_dashboard_route_returns_read_only_json(connection: HTTPConnection) -> None:
    """Test the fixed API and script routes over the loopback listener."""
    connection.request("GET", "/api/overview")
    response = connection.getresponse()
    assert response.status == 200
    assert response.getheader("Content-Type") == "application/json"
    assert json.loads(response.read())["hardware"] == {"state": "unavailable", "at": None, "data": None}
    connection.request("GET", "/assets/dashboard.js")
    response = connection.getresponse()
    assert response.status == 200 and b"/api/overview" in response.read()
    connection.request("POST", "/api/overview")
    response = connection.getresponse()
    assert response.status == 405
    response.read()


def test_models_page_and_api_routes(connection: HTTPConnection) -> None:
    """Serve the Models shell and allow only well-formed read-only selections."""
    for method, path, expected in (
        ("GET", "/models", 200), ("GET", "/assets/models.js", 200),
        ("GET", "/assets/experts.js", 200),
        ("GET", "/api/models", 200), ("GET", "/api/models/plan?model=missing", 404),
        ("GET", "/api/models/plan?model=one&model=two", 400),
        ("POST", "/api/models/plan?model=missing", 405),
    ):
        connection.request(method, path)
        response = connection.getresponse()
        assert response.status == expected
        payload = response.read()
        if path == "/api/models":
            assert json.loads(payload) == {"models": []}


def test_preset_writes_require_same_origin_token_bound_to_cookie(connection: HTTPConnection) -> None:
    """A token only authorizes the exact browser session, with a matching Origin."""
    def start_session() -> tuple[str, str]:
        connection.request("GET", "/api/session")
        response = connection.getresponse()
        assert response.status == 200
        cookie = response.getheader("Set-Cookie", "")
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
        return cookie.split(";", 1)[0], json.loads(response.read())["token"]

    cookie, token = start_session()
    other, _ = start_session()
    origin = f"http://127.0.0.1:{connection.port}"
    for session, supplied, source, status in (
        (cookie, "", origin, 403), (other, token, origin, 403),
        (cookie, token, "https://other.invalid", 403), (cookie, token, "", 403),
        (cookie, token, origin, 404),
    ):
        headers = {"Cookie": session, "X-Llamactl-Token": supplied, "Content-Type": "application/json"}
        if source:
            headers["Origin"] = source
        connection.request("POST", "/api/models/preset", '{"model":"missing","preset":"speed","action":"activate","revision":"example"}', headers)
        response = connection.getresponse()
        assert response.status == status
        response.read()

    connection.request("GET", "/api/models/tune")
    response = connection.getresponse()
    assert response.status == 200 and json.loads(response.read()) == {"job": None}
    body = json.dumps({"action": "accept", "id": "no-job"})
    connection.request("POST", "/api/models/tune", body, {"Origin": origin})
    response = connection.getresponse()
    assert response.status == 403
    response.read()
    connection.request("POST", "/api/models/tune", body, {
        "Cookie": cookie, "X-Llamactl-Token": token, "Content-Type": "application/json", "Origin": origin,
    })
    response = connection.getresponse()
    assert response.status == 409
    response.read()


def test_serving_route_requires_session_before_dispatch(
    connection: HTTPConnection, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The route serves the UI, and only a protected POST dispatches the action."""
    from llamactl.web.serving_controls import ServingControls

    calls: list[object] = []

    def track(_controls: ServingControls, body: object) -> str:
        calls.append(body)
        return "Gateway start requested."

    monkeypatch.setattr(ServingControls, "act", track)
    for route in ("/serving", "/assets/serving.js", "/api/serving"):
        connection.request("GET", route)
        response = connection.getresponse()
        assert response.status == 200
        response.read()
    assert calls == []

    origin = f"http://127.0.0.1:{connection.port}"
    body = '{"action":"start"}'
    connection.request("POST", "/api/serving", body, {"Origin": origin})
    response = connection.getresponse()
    assert response.status == 403
    response.read()
    assert calls == []

    connection.request("GET", "/api/session")
    response = connection.getresponse()
    cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]
    token = json.loads(response.read())["token"]
    connection.request("POST", "/api/serving", body, {
        "Cookie": cookie, "X-Llamactl-Token": token, "Content-Type": "application/json", "Origin": origin,
    })
    response = connection.getresponse()
    assert response.status == 200
    assert json.loads(response.read()) == {"message": "Gateway start requested."}
    assert calls == [{"action": "start"}]


def test_settings_and_serving_diagnostics_routes(
    connection: HTTPConnection, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read basic setup and diagnostics without exposing unrelated state or allowing anonymous writes."""
    from llamactl.web.settings import Settings

    updates: list[dict[str, object]] = []

    def track(settings: Settings, body: dict[str, object]) -> dict[str, object]:
        updates.append(body)
        return {"onboarded": True}

    monkeypatch.setattr(Settings, "update", track)
    for path in ("/settings", "/assets/settings.js", "/api/settings", "/api/serving/diagnostics"):
        connection.request("GET", path)
        response = connection.getresponse()
        assert response.status == 200
        payload = response.read()
        if path == "/api/settings":
            assert "api_key" not in json.loads(payload)
        elif path == "/api/serving/diagnostics":
            assert json.loads(payload) == {"state": "unavailable", "at": None, "recent": None}
    connection.request("POST", "/api/settings", "{}", {
        "Origin": f"http://127.0.0.1:{connection.port}", "Content-Type": "application/json",
    })
    response = connection.getresponse()
    assert response.status == 403
    response.read()
    assert not updates

    connection.request("GET", "/api/session")
    response = connection.getresponse()
    cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]
    token = json.loads(response.read())["token"]
    connection.request("POST", "/api/settings", "{}", {
        "Cookie": cookie, "X-Llamactl-Token": token, "Content-Type": "application/json",
        "Origin": f"http://127.0.0.1:{connection.port}",
    })
    response = connection.getresponse()
    assert response.status == 200 and json.loads(response.read()) == {"onboarded": True}
    assert updates == [{}]


def test_shell_checks_request_authority(connection: HTTPConnection) -> None:
    """Reject unexpected Host and Origin values, even for read-only routes."""
    for headers in ({"Host": "other.invalid"}, {"Origin": "https://other.invalid"}):
        connection.request("GET", "/", headers=headers)
        response = connection.getresponse()
        assert response.status == 403
        response.read()
    connection.request("GET", "/", headers={"Origin": f"http://127.0.0.1:{connection.port}"})
    response = connection.getresponse()
    assert response.status == 200
    response.read()


def test_new_pages_share_sidebar_and_download_requires_session(connection: HTTPConnection,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """Every page gets the server-rendered sidebar; a download starts only with a session token."""
    from llamactl.web.discover import Discover

    for path in ("/discover", "/usage", "/hardware", "/engines"):
        connection.request("GET", path)
        response = connection.getresponse()
        assert response.status == 200
        assert f'href="{path}" aria-current="page"'.encode() in response.read()

    calls: list[tuple[str, str]] = []

    def download(_: Discover, repo: str, path: str) -> dict[str, str]:
        calls.append((repo, path))
        return {"state": "running"}

    monkeypatch.setattr(Discover, "download", download)
    origin = f"http://{connection.host}:{connection.port}"
    data = json.dumps({"action": "start", "repo": "owner/repo", "path": "model.gguf"})
    headers = {"Origin": origin, "Content-Type": "application/json"}
    connection.request("POST", "/api/discover/download", data, headers)
    response = connection.getresponse()
    assert response.status == 403
    response.read()
    assert not calls

    connection.request("GET", "/api/session")
    response = connection.getresponse()
    headers["Cookie"] = response.getheader("Set-Cookie", "").split(";", 1)[0]
    headers["X-Llamactl-Token"] = json.loads(response.read())["token"]
    connection.request("POST", "/api/discover/download", data, headers)
    response = connection.getresponse()
    assert response.status == 202
    response.read()
    assert calls == [("owner/repo", "model.gguf")]
