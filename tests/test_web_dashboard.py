"""Test dashboard publication with fake core sources and scratch data."""
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from llamactl.gateway import GatewayModel, GatewayStatus
from llamactl.hardware import Device
from llamactl.serving import ServingSnapshot


def test_snapshot_preserves_last_good_values_and_distinguishes_missing_data() -> None:
    """A failed source stays stale without turning unknown values into zeros."""
    from llamactl.web.dashboard import Dashboard, Hardware, Serving, Traffic

    now = 100.0

    def memory() -> Hardware:
        if now > 100:
            raise OSError("private error")
        return {"ram": {"total": 8, "free": 0}, "devices": []}

    def serving() -> Serving:
        return {"gateway": "Offline", "urls": [], "models": None, "sessions": []}

    def traffic(at: float) -> Traffic | None:
        return None

    dashboard = Dashboard(memory, serving, traffic, clock=lambda: now, monotonic=lambda: now)
    first = dashboard.snapshot()
    assert first["hardware"]["state"] == "current"
    assert first["hardware"]["data"] == {"ram": {"total": 8, "free": 0}, "devices": []}
    assert first["traffic"] == {"state": "unavailable", "at": None, "data": None}
    assert first["serving"]["data"] == serving()
    now += 60
    old = dashboard.snapshot()["hardware"]
    assert old == {"state": "stale", "at": 100, "data": first["hardware"]["data"]}


def test_public_snapshot_omits_credentials_and_internal_data() -> None:
    """Project only approved fields from core records; endpoint copy uses a bare origin."""
    from llamactl.web.dashboard import serving_data

    snap = ServingSnapshot(GatewayStatus(True, "http://user:private@127.0.0.1:8080/?key=secret", True),
                           models=(GatewayModel("demo", "loaded", args=("private",)),),
                           log="/private/log", error="private")
    assert serving_data(snap) == {"gateway": "Ready", "urls": ["http://127.0.0.1:8080"],
                                  "models": [{"name": "demo", "state": "loaded"}], "sessions": []}


def test_traffic_buckets_keep_unreported_speed_null(tmp_path: Path) -> None:
    """Count real traffic and emit only status metadata for recent request logs."""
    from llamactl.metrics import RequestRecord
    from llamactl.web.dashboard import traffic_data

    path = tmp_path / "requests.jsonl"
    assert traffic_data(path, 1900) is None
    path.write_text("\n".join(json.dumps(asdict(rec)) for rec in (
        RequestRecord(ts=1810, status=200, gen_tps=40, total_tokens=20, user="private"),
        RequestRecord(ts=1820, status=500, user="private"),
    )) + "\n")
    data = traffic_data(path, 1900)
    assert data is not None
    assert data["buckets"][-1] == {"at": 1800, "requests": 2, "errors": 1, "tokens": 20, "tps": 40}
    assert data["buckets"][-2]["requests"] == 0 and data["buckets"][-2]["tps"] is None
    assert data["recent"][0] == {"at": 1820, "status": 500, "ms": 0}


def test_local_dashboard_does_not_mark_disabled_gateway_metrics_current(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """An old request log is not a current metric source when collection is off."""
    from llamactl.web import dashboard

    path = tmp_path / "requests.jsonl"
    path.touch()
    config = dashboard.Config()
    config.gateway.metrics = False
    monkeypatch.setattr(dashboard.Config, "load", lambda: config)
    monkeypatch.setattr(dashboard, "hardware_data", lambda _: None)
    monkeypatch.setattr(dashboard.serving, "gather", lambda *_: ServingSnapshot(
        GatewayStatus(False, "http://127.0.0.1:8080")))
    monkeypatch.setattr(dashboard.metrics, "REQUESTS_FILE", path)
    assert dashboard.local_dashboard().snapshot()["traffic"] == {
        "state": "unavailable", "at": None, "data": None,
    }


def test_memory_does_not_duplicate_unified_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    """System RAM is the only capacity charted on Metal hosts."""
    from llamactl.web import dashboard

    monkeypatch.setattr(dashboard.hardware, "read_memory", lambda: (16, 0))
    monkeypatch.setattr(dashboard.hardware, "list_devices", lambda _: [Device.of("Metal", "GPU", 16, 8)])
    assert dashboard.hardware_data("unused") == {"ram": {"total": 16, "free": 0}, "devices": []}
