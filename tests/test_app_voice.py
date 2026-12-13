"""语音输入回归测试：iframe 识别脚本结构 + voice_q 回填链路（全 mock，无麦克风/网络）。"""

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
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return self

    def json(self):
        return self._payload


def _mocks():
    def fake_get(url, **kw):
        if "/api/examples" in str(url):
            return FakeResp({"items": [], "groups": [], "updated_at": None})
        raise httpx.ConnectError("后端未启动")

    def fake_post(url, **kw):
        raise httpx.ConnectError("后端未启动")

    return mock.patch("httpx.get", side_effect=fake_get), mock.patch(
        "httpx.post", side_effect=fake_post
    )


def _run(query_params=None):
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    for k, v in (query_params or {}).items():
        at.query_params[k] = v
    g, p = _mocks()
    with g, p:
        at.run()
    return at


def test_voice_html_has_recognition_and_backfill_logic():
    """主文档脚本必须含：浏览器兼容检测、中文识别、URL 参数回填、明确错误提示。"""
    captured: dict = {}

    def fake_html(body, **kw):
        captured["html"] = body
        captured["kw"] = kw

    st.cache_data.clear()
    g, p = _mocks()
    with g, p, mock.patch("streamlit.html", side_effect=fake_html):
        at = AppTest.from_file(APP, default_timeout=60)
        at.run()

    assert not at.exception
    html = captured.get("html", "")
    for token in (
        "window.isSecureContext",
        "window.SpeechRecognition || window.webkitSpeechRecognition",
        "rec.lang = 'zh-CN'",
        "rec.onresult",
        "mic-stop",
        "slice(0, 36)",
        "voice_q",
        "window.location.href",  # 必须在主文档导航；parent.location 会被 iframe sandbox 拦
        "'not-allowed':'麦克风权限被拒",
        "'no-speech':'没听到声音",
    ):
        assert token in html, f"语音脚本缺少关键片段：{token}"
    assert "window.parent.location.href" not in html
    assert captured["kw"].get("unsafe_allow_javascript") is True


def test_voice_query_param_fills_question_with_unicode_and_symbols():
    """中文 + 标点 + & 符号经 searchParams 编码后，应完整回填到问题框且参数被清除。"""
    text = "劳动合同试用期多久合法？合同期限=2年&工资=8000"
    at = _run({"voice_q": text})
    assert not at.exception
    ta = next(t for t in at.text_area if t.key == "question")
    assert ta.value == text
    assert "voice_q" not in at.query_params
    # 语音转出的口语问法自动拉起优化建议（采用与否仍由用户决定）
    assert at.session_state["rewrite_target"] == text
