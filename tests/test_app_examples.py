"""前端常见法律问题区块的回归测试（Streamlit AppTest，无头运行、无网络）。

覆盖：正常渲染 / 点击回填并自动提问 / 接口异常 / 空清单 四种状态。
注意：Streamlit 脚本本身原先不被 pytest 覆盖，这里用官方 testing.v1 跑真实脚本，
比 ast.parse + ruff 更能兜住交互回归（如 session_state 写入时机）。

所有后端调用都用 mock 注入，不依赖真实服务、不联网——因此可以在 CI 的
test job（不装 torch/chromadb、不起后端）里直接跑。
"""

from pathlib import Path
from unittest import mock

import httpx
import pytest
import streamlit as st

# streamlit 是可选依赖（CI 精简依赖集里未装时整个文件跳过，不在收集阶段报错）
AppTest = pytest.importorskip(
    "streamlit.testing.v1", reason="未安装 streamlit，跳过前端测试"
).AppTest

# AppTest 的相对路径是相对本测试文件解析的，这里给项目根目录下的绝对路径
APP = str(Path(__file__).resolve().parents[1] / "app.py")

# 真实清单（与 data/examples.json 对齐）——测试不读文件，避免依赖运行目录
EXAMPLE_ITEMS = [
    {
        "id": "labor-double-wage",
        "group": "劳动争议",
        "question": "用人单位自用工之日起超过一个月不签劳动合同要付双倍工资吗？",
        "law": "劳动合同法",
        "article": "第八十二条",
        "confidence": 0.731,
        "verified_answerable": True,
    },
    {
        "id": "company-inspection",
        "group": "公司治理",
        "question": "公司股东可以查阅公司章程和股东会会议记录吗？",
        "law": "公司法",
        "article": "第五十七条",
        "confidence": 0.731,
        "verified_answerable": True,
    },
]
EXAMPLE_GROUPS = ["劳动争议", "公司治理"]

# 问题按钮的 key 形如 ex_<id>；重试按钮是 ex_retry，用前缀匹配会误伤
EXAMPLE_KEYS = tuple(f"ex_{it['id']}" for it in EXAMPLE_ITEMS)


class _FakeResponse:
    """最小 httpx.Response 替身：只提供前端用到的两个方法。"""

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return self

    def json(self):
        return self._payload


def _patch_backend(*, examples_payload=None, examples_error=None, ask_payload=None):
    """把 httpx.get / httpx.post 换成 mock，返回补丁上下文。

    examples_error 非空 → /api/examples 抛连接错误（模拟后端未启动）。
    """
    def fake_get(url, *args, **kwargs):
        if "/api/examples" in str(url):
            if examples_error:
                raise httpx.ConnectError(examples_error)
            return _FakeResponse(examples_payload or {})
        # 其余端点（history/stats）一律快速失败，避免测试依赖真实后端或偶发缓存
        raise httpx.ConnectError("后端未启动")

    def fake_post(url, *args, **kwargs):
        if ask_payload is not None:
            return _FakeResponse(ask_payload)
        raise httpx.ConnectError("后端未启动")

    return (
        mock.patch("httpx.get", side_effect=fake_get),
        mock.patch("httpx.post", side_effect=fake_post),
    )


def _run(timeout: int = 60, **backend) -> AppTest:
    # app.py 的 _api_get 带 ttl=1 缓存；不清会让上一用例的响应用到下一用例的错误/空态断言
    st.cache_data.clear()
    get_patch, post_patch = _patch_backend(**backend)
    with get_patch, post_patch:
        at = AppTest.from_file(APP, default_timeout=timeout)
        at.run()
    return at


def _example_buttons(at: AppTest):
    return [b for b in at.button if b.key in EXAMPLE_KEYS]


def test_examples_collapsed_by_default():
    """常见问题默认收起：手机首屏不被 29 条问题挤压，且带明确的可点击标签。"""
    payload = {"items": EXAMPLE_ITEMS, "groups": EXAMPLE_GROUPS, "updated_at": None}
    at = _run(examples_payload=payload)
    assert not at.exception
    assert len(at.expander) >= 1
    exp = at.expander[0]
    assert exp.proto.expanded is False  # 默认收起，用户点开才查阅
    assert "常见法律问题" in exp.label


def test_examples_render_questions_with_tags():
    """正常态：问题全部渲染，且带法条与置信度标签、按法域分组。"""
    payload = {
        "items": EXAMPLE_ITEMS,
        "groups": EXAMPLE_GROUPS,
        "updated_at": "2026-11-19",
    }
    at = _run(examples_payload=payload)
    assert not at.exception

    btns = _example_buttons(at)
    assert len(btns) == len(EXAMPLE_ITEMS)
    # 分组标题存在
    groups = [m.value.strip() for m in at.markdown if m.value.strip().startswith("**")]
    assert "**劳动争议**" in groups
    assert "**公司治理**" in groups
    # 标签是 caption（读屏软件可读出），含法条与置信度
    caps = [c.value for c in at.caption]
    assert any("劳动合同法" in c for c in caps)
    assert any("置信度" in c for c in caps)
    assert any("预计可答" in c for c in caps)  # 端到端验证标记


def test_click_example_fills_input_and_triggers_query():
    """点击态：问题与法名回填输入框，并自动走完检索→作答链路。"""
    payload = {"items": EXAMPLE_ITEMS, "groups": EXAMPLE_GROUPS, "updated_at": "2026-11-19"}
    ask_payload = {
        "answer": "可以。股东有权查阅、复制公司章程和股东会会议记录。",
        "refused": False,
        "reason": "",
        "confidence": 0.731,
        "retrieval_note": "hybrid+rerank",
        "citations": [
            {
                "law": "公司法",
                "article": "第五十七条",
                "quote": "股东有权查阅、复制公司章程、股东名册、股东会会议记录…",
                "status": "grounded",
            }
        ],
        "retrieved": [],
        "duration_ms": 1234,
        "input_source": "text",
    }
    at = _run(timeout=120, examples_payload=payload, ask_payload=ask_payload)

    btn = next(b for b in _example_buttons(at) if b.key == "ex_company-inspection")
    btn.click()
    # 点击触发 rerun：重新打补丁后再跑一次
    get_patch, post_patch = _patch_backend(
        examples_payload=payload, ask_payload=ask_payload
    )
    with get_patch, post_patch:
        at.run()
    assert not at.exception

    ta = next(t for t in at.text_area if t.key == "question")
    assert ta.value == "公司股东可以查阅公司章程和股东会会议记录吗？"
    ti = next(t for t in at.text_input if t.key == "law_filter")
    assert ti.value == "公司法"
    # 自动触发提问：出现检索结果说明链路跑通
    assert any("检索方式" in c.value for c in at.caption)


def test_examples_error_state_offers_retry():
    """错误态：接口不可用时给出明确错误提示 + 重试按钮，不渲染问题列表。"""
    at = _run(examples_error="后端未启动")
    assert not at.exception
    assert any("加载常见问题失败" in e.value for e in at.error)
    assert any("重试" in b.label for b in at.button)
    assert not _example_buttons(at)


def test_examples_empty_state():
    """空数据：清单为空时给出提示文案，不渲染按钮，也不报错。"""
    at = _run(examples_payload={"items": [], "groups": [], "updated_at": None})
    assert not at.exception
    assert any("暂无推荐问题" in i.value for i in at.info)
    assert not _example_buttons(at)
