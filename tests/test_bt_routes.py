# coding=utf-8
# Copyright 2024 XiaHan
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Settings API tests (GET/POST /api/settings/bt) with a fake manager."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from olah.bt.routes import router as bt_router  # noqa: E402
from olah.configs import OlahConfig  # noqa: E402

PAYLOAD = {
    "stored": {"use_bt": False, "seed_ratio": 0},
    "effective": {"use_bt": False, "seed_ratio": 0},
    "env_overrides": {"USE_BT": False, "BT_SEED_RATIO": False},
    "available": False,
    "unavailable_reason": "libtorrent_missing",
    "writable": True,
    "valid_seed_ratios": [0, 1, 2, 5, 10, -1],
    "status": {
        "torrents_active": 0,
        "uploaded_bytes": 0,
        "downloaded_bytes": 0,
        "bt_data_bytes": 0,
        "jobs": [],
    },
}


class FakeSettings:
    def __init__(self, overrides=None):
        self._overrides = overrides or {}

    def env_overrides(self):
        return dict(self._overrides)


class FakeManager:
    def __init__(self, writable=True, overrides=None):
        self.settings = FakeSettings(overrides)
        self.applied = []
        self._payload = dict(PAYLOAD)

    def api_status(self):
        return dict(self._payload)

    async def apply_settings(self, use_bt=None, seed_ratio=None):
        self.applied.append((use_bt, seed_ratio))
        if use_bt is not None:
            self._payload["stored"]["use_bt"] = use_bt
            self._payload["effective"]["use_bt"] = use_bt
        return dict(self._payload)


def make_app(manager, writable=True):
    app = FastAPI()
    app.state.app_settings = SimpleNamespace(
        config=SimpleNamespace(bt_settings_writable=writable)
    )
    app.state.bt_manager = manager
    app.include_router(bt_router)
    return TestClient(app)


def test_get_returns_full_shape():
    client = make_app(FakeManager())
    r = client.get("/api/settings/bt")
    assert r.status_code == 200
    data = r.json()
    assert data["available"] is False
    assert data["writable"] is True
    assert data["valid_seed_ratios"] == [0, 1, 2, 5, 10, -1]
    for key in ("stored", "effective", "env_overrides", "unavailable_reason", "status"):
        assert key in data
    assert set(data["status"].keys()) == {
        "torrents_active", "uploaded_bytes", "downloaded_bytes", "bt_data_bytes", "jobs",
    }


def test_get_without_manager_reports_unavailable():
    app = FastAPI()
    app.state.app_settings = SimpleNamespace(
        config=SimpleNamespace(bt_settings_writable=True)
    )
    app.include_router(bt_router)
    client = TestClient(app)
    r = client.get("/api/settings/bt")
    assert r.status_code == 200
    assert r.json()["available"] is False
    assert r.json()["unavailable_reason"] == "unconfigured"


def test_post_use_bt_applies():
    manager = FakeManager()
    client = make_app(manager)
    r = client.post("/api/settings/bt", json={"use_bt": True})
    assert r.status_code == 200
    assert r.json()["stored"]["use_bt"] is True
    assert manager.applied == [(True, None)]


def test_post_invalid_shape_400():
    client = make_app(FakeManager())
    assert client.post("/api/settings/bt", json={"use_bt": "yes"}).status_code == 400
    assert client.post("/api/settings/bt", json={}).status_code == 400
    assert client.post("/api/settings/bt", json={"use_bt": True, "bogus": 1}).status_code == 400
    r = client.post(
        "/api/settings/bt",
        content=b"not json",
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 400


def test_post_seed_ratio_invalid_value_400():
    client = make_app(FakeManager())
    assert client.post("/api/settings/bt", json={"seed_ratio": 3}).status_code == 400
    assert client.post("/api/settings/bt", json={"seed_ratio": True}).status_code == 400


def test_post_seed_ratio_accepted_but_ignored_in_pr1():
    """PR1: slider deferred -- seed_ratio is validated but NOT applied."""
    manager = FakeManager()
    client = make_app(manager)
    r = client.post("/api/settings/bt", json={"seed_ratio": 5})
    assert r.status_code == 200
    assert manager.applied == []  # ignored with a warning


def test_post_env_locked_field_400(monkeypatch):
    monkeypatch.setenv("USE_BT", "false")
    manager = FakeManager(overrides={"USE_BT": True, "BT_SEED_RATIO": False})
    client = make_app(manager)
    r = client.post("/api/settings/bt", json={"use_bt": True})
    assert r.status_code == 400
    assert "USE_BT" in r.json()["error"]
    assert manager.applied == []

    monkeypatch.setenv("BT_SEED_RATIO", "0")
    manager2 = FakeManager(overrides={"USE_BT": False, "BT_SEED_RATIO": True})
    r2 = make_app(manager2).post("/api/settings/bt", json={"seed_ratio": 5})
    assert r2.status_code == 400
    assert "BT_SEED_RATIO" in r2.json()["error"]


def test_post_read_only_403():
    client = make_app(FakeManager(), writable=False)
    r = client.post("/api/settings/bt", json={"use_bt": True})
    assert r.status_code == 403


def test_post_without_manager_400():
    app = FastAPI()
    app.state.app_settings = SimpleNamespace(
        config=SimpleNamespace(bt_settings_writable=True)
    )
    app.include_router(bt_router)
    client = TestClient(app)
    assert client.post("/api/settings/bt", json={"use_bt": True}).status_code == 400
