"""注册/登录 API 与角色权限回归：公开注册只能建 user，建库接口仅 admin 可用。

用临时 SQLite 隔离用户库；TestClient 的 lifespan 会在临时库里创建初始管理员。
"""

import pytest
from fastapi.testclient import TestClient

from api.main import app
from core.config import settings
from storage import users


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_db_path", str(tmp_path / "auth.db"))
    monkeypatch.setattr(settings, "admin_username", "root")
    monkeypatch.setattr(settings, "admin_password", "rootpass")
    monkeypatch.setattr(settings, "app_passwords", "")  # 关掉旧白名单，避免干扰角色断言
    users._reset_conn_for_test()
    with TestClient(app) as c:
        yield c
    users._reset_conn_for_test()


def _login(client, username, password):
    return client.post("/api/auth/login", json={"username": username, "password": password})


def test_admin_login_and_me(client):
    resp = _login(client, "root", "rootpass")
    assert resp.status_code == 200
    data = resp.json()
    assert data["role"] == "admin"
    assert data["owner"].startswith("u_")

    me = client.get("/api/auth/me", headers={"X-Auth-Token": data["token"]})
    assert me.status_code == 200
    assert me.json()["username"] == "root"


def test_register_creates_only_normal_user(client):
    bad = client.post("/api/auth/register", json={"username": "hacker", "password": "pw123456", "role": "admin"})
    assert bad.status_code == 201
    assert bad.json()["role"] == "user"  # 请求体里的 role 被忽略

    dup = client.post("/api/auth/register", json={"username": "hacker", "password": "pw123456"})
    assert dup.status_code == 409

    login = _login(client, "hacker", "pw123456")
    assert login.status_code == 200
    assert login.json()["role"] == "user"


def test_wrong_password_rejected(client):
    assert _login(client, "root", "wrong").status_code == 401


def test_user_cannot_ingest_but_can_read_history(client):
    client.post("/api/auth/register", json={"username": "alice", "password": "pw123456"})
    token = _login(client, "alice", "pw123456").json()["token"]
    headers = {"X-Auth-Token": token}

    # 普通用户可读历史/看板/问答接口（这里只断言非 401/403）
    assert client.get("/api/history", headers=headers).status_code == 200
    assert client.get("/api/stats", headers=headers).status_code == 200

    # 知识库管理：建库与上传均 403
    assert client.post("/api/ingest", json={"corpus_dir": "data/corpus"}, headers=headers).status_code == 403
    assert client.post("/api/ingest/upload", headers=headers).status_code == 403


def test_admin_can_reach_ingest(client):
    token = _login(client, "root", "rootpass").json()["token"]
    from unittest import mock

    with mock.patch("api.main.build_index", return_value={"ok": True}) as build:
        resp = client.post("/api/ingest", json={"corpus_dir": "data/corpus"},
                           headers={"X-Auth-Token": token})
    assert resp.status_code == 200
    assert build.called


def test_logout_revokes_token(client):
    token = _login(client, "root", "rootpass").json()["token"]
    assert client.get("/api/auth/me", headers={"X-Auth-Token": token}).status_code == 200
    client.post("/api/auth/logout", headers={"X-Auth-Token": token})
    assert client.get("/api/auth/me", headers={"X-Auth-Token": token}).status_code == 401


def test_no_token_401(client):
    assert client.get("/api/history").status_code == 401
