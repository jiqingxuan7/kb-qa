"""前端鉴权回归测试：口令进入所有请求头，401 给出可操作提示（全 mock，无网络）。"""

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
            req = httpx.Request("GET", "http://127.0.0.1:8000/")
            resp = httpx.Response(self.status_code, request=req, json={"detail": "401"})
            resp.raise_for_status()
        return self

    def json(self):
        return self._payload


def _fake_backend(calls, rewrite_payload=None, rewrite_401=False):
    def fake_get(url, **kw):
        calls.append(("GET", str(url), kw.get("headers") or {}))
        if "/api/examples" in str(url):
            return FakeResp({"items": [], "groups": [], "updated_at": None})
        raise httpx.ConnectError("后端未启动")

    def fake_post(url, **kw):
        calls.append(("POST", str(url), kw.get("headers") or {}))
        if "/api/rewrite" in str(url):
            if rewrite_401:
                return FakeResp({}, status_code=401)
            return FakeResp(
                rewrite_payload
                or {
                    "original": "测试",
                    "rewritten": "",
                    "needs_improvement": False,
                    "issues": [],
                    "references": [],
                    "source": "rule",
                }
            )
        raise httpx.ConnectError("后端未启动")

    return (
        mock.patch("httpx.get", side_effect=fake_get),
        mock.patch("httpx.post", side_effect=fake_post),
    )


def _run(patches, *, question=None):
    """登录态由 session_state 注入（新架构：token 来自登录接口，不再是手填口令框）。"""
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["auth_token"] = "demo-token"
    at.session_state["auth_role"] = "admin"
    at.session_state["auth_username"] = "tester"
    with patches[0], patches[1]:
        at.run()
        if question is not None:
            at.text_area(key="question").set_value(question).run()
    return at


def test_token_is_sent_on_get_and_post():
    calls: list = []
    at = _run(_fake_backend(calls), question="两年合同试用期六个月合法吗")

    assert not at.exception
    token_calls = [c for c in calls if c[2].get("X-Auth-Token") == "demo-token"]
    assert token_calls, "设置口令后的请求必须带 X-Auth-Token"
    assert any(c[0] == "GET" and "/api/examples" in c[1] for c in token_calls)

    # 触发一次改写 POST，确认写请求同样带头
    with _fake_backend(calls)[0], _fake_backend(calls)[1]:
        next(b for b in at.button if b.key == "ask_rewrite").click().run()
    assert any(c[0] == "POST" and "/api/rewrite" in c[1] and c[2].get("X-Auth-Token") == "demo-token"
               for c in calls)


def test_401_shows_actionable_hint():
    calls: list = []
    patches = _fake_backend(calls, rewrite_401=True)
    at = _run(patches, question="这合同试用期六个月行不行")
    with patches[0], patches[1]:
        next(b for b in at.button if b.key == "ask_rewrite").click().run()
    assert not at.exception
    assert any("登录" in c.value for c in at.caption)
