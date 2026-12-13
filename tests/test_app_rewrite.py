"""前端「问题优化」区块回归测试（Streamlit AppTest，全 mock，无网络无 LLM）。

覆盖：显示诊断与改写 / 采用后回填并关闭建议 / 问题已清晰时提示 / 接口异常优雅降级。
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

REWRITE_PAYLOAD = {
    "original": "这份合同有什么问题",
    "rewritten": "这份劳动合同的试用期与工资约定是否合法？",
    "needs_improvement": True,
    "issues": [{"code": "vague", "message": "问法笼统，补上具体场景。"}],
    "references": ["两年期限的劳动合同约定六个月试用期合法吗？"],
    "source": "llm",
}


class FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return self

    def json(self):
        return self._payload


def _run(rewrite_payload=None, rewrite_error=False, examples_ok=True):
    def fake_post(url, **kw):
        if "/api/rewrite" in str(url):
            if rewrite_error:
                raise httpx.ConnectError("后端未启动")
            return FakeResp(rewrite_payload or REWRITE_PAYLOAD)
        raise httpx.ConnectError("后端未启动")

    def fake_get(url, **kw):
        if "/api/examples" in str(url):
            if not examples_ok:
                raise httpx.ConnectError("后端未启动")
            return FakeResp({"items": [], "groups": [], "updated_at": None})
        # history/stats 等端点一律快速失败，避免真实连接超时拖慢测试
        raise httpx.ConnectError("后端未启动")

    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    with mock.patch("httpx.post", side_effect=fake_post), mock.patch("httpx.get", side_effect=fake_get):
        at.run()
        ta = next(t for t in at.text_area if t.key == "question")
        ta.set_value("这份合同有什么问题").run()
        next(b for b in at.button if b.key == "ask_rewrite").click().run()
    return at


def test_rewrite_shows_diagnosis_and_suggestion():
    at = _run()
    assert not at.exception
    assert any("笼统" in c.value for c in at.caption)
    assert any("建议改为" in m.value for m in at.markdown)
    assert any("采用" in b.label for b in at.button)


def test_adopt_rewrite_fills_question_and_closes():
    at = _run()
    next(b for b in at.button if "采用" in b.label).click().run()
    assert not at.exception
    ta = next(t for t in at.text_area if t.key == "question")
    assert ta.value == REWRITE_PAYLOAD["rewritten"]
    assert not any("问题优化建议" in m.value for m in at.markdown)


def test_rewrite_error_degrades_without_breaking():
    at = _run(rewrite_error=True)
    assert not at.exception
    assert any("问题优化暂不可用" in c.value for c in at.caption)


def test_rewrite_not_needed_shows_ok():
    at = _run(rewrite_payload={"needs_improvement": False})
    assert not at.exception
    assert any("表述清晰" in c.value for c in at.caption)


def test_voice_query_param_fills_question():
    """语音识别回填：voice_q 参数写入问题框后立即清除，避免重复回填。"""
    def fake_get(url, **kw):
        if "/api/examples" in str(url):
            return FakeResp({"items": [], "groups": [], "updated_at": None})
        raise httpx.ConnectError("后端未启动")

    def fake_post(url, **kw):
        raise httpx.ConnectError("后端未启动")

    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["voice_q"] = "劳动合同试用期多久合法"
    with mock.patch("httpx.get", side_effect=fake_get), mock.patch("httpx.post", side_effect=fake_post):
        at.run()
    assert not at.exception
    ta = next(t for t in at.text_area if t.key == "question")
    assert ta.value == "劳动合同试用期多久合法"
    assert "voice_q" not in at.query_params
