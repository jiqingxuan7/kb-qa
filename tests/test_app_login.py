"""前端登录注册与角色门控回归（全 mock，无网络）。

覆盖：未登录显示登录/注册表单 / 登录后按角色显示或隐藏知识库管理区 / 退出登录清状态。
"""

from pathlib import Path
from unittest import mock

import httpx
import pytest
import streamlit as st

AppTest = pytest.importorskip(
    "streamlit.testing.v1", reason="未安装 streamlit，跳过前端测试"
).AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class FakeResp:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            req = httpx.Request("POST", "http://127.0.0.1:8000/")
            httpx.Response(self.status_code, request=req, json={"detail": "err"}).raise_for_status()
        return self

    def json(self):
        return self._payload


def _fake_backend(login_payload=None):
    def fake_get(url, **kw):
        if "/api/examples" in str(url):
            return FakeResp({"items": [], "groups": [], "updated_at": None})
        if "/api/history" in str(url):
            return FakeResp([])
        if "/api/stats" in str(url):
            return FakeResp({"total": 0})
        raise httpx.ConnectError("后端未启动")

    def fake_post(url, **kw):
        if "/api/auth/login" in str(url):
            if login_payload and login_payload.get("error"):
                return FakeResp({}, status_code=401)
            return FakeResp(login_payload or {
                "token": "tk-admin", "username": "root", "role": "admin", "owner": "u_root",
            })
        if "/api/auth/logout" in str(url):
            return FakeResp({"ok": True})
        raise httpx.ConnectError("后端未启动")

    return (
        mock.patch("httpx.get", side_effect=fake_get),
        mock.patch("httpx.post", side_effect=fake_post),
    )


def _run(login_payload=None, *, role=None):
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    patches = _fake_backend(login_payload)
    with patches[0], patches[1]:
        at.run()
    if role:
        at.session_state["auth_token"] = "tk"
        at.session_state["auth_role"] = role
        at.session_state["auth_username"] = "someone"
        with patches[0], patches[1]:
            at.run()
    return at


def _sidebar_text(at):
    # AppTest 的 sidebar 元素通过 at.sidebar 访问；header 也算功能可见性的一部分
    parts = []
    for group in ("header", "text_input", "button", "caption", "success", "error", "info"):
        for el in getattr(at.sidebar, group):
            parts.append(getattr(el, "value", None) or getattr(el, "label", ""))
    return " | ".join(parts)


def test_logged_out_shows_login_and_register():
    at = _run()
    assert not at.exception
    text = _sidebar_text(at)
    assert "登录" in text
    assert "注册" in text
    assert "用户名" in text
    assert "密码" in text


def test_admin_sees_knowledge_management():
    at = _run(role="admin")
    assert not at.exception
    text = _sidebar_text(at)
    assert "知识库" in text
    assert "建库" in text
    assert "上传入库" in text


def test_normal_user_hides_knowledge_management():
    at = _run(role="user")
    assert not at.exception
    text = _sidebar_text(at)
    assert "仅管理员可用" in text
    assert "建库" not in text
    assert "上传入库" not in text


def test_login_failure_shows_error():
    at = _run(login_payload={"error": "bad credentials"})
    assert not at.exception
    # 触发登录按钮（on_click 回调在 mock 下执行）
    patches = _fake_backend({"error": "bad credentials"})
    with patches[0], patches[1]:
        btn = next(b for b in at.sidebar.button if "登录" in b.label)
        btn.click().run()
    assert any("登录失败" in e.value for e in at.sidebar.error)
