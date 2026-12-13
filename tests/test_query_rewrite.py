"""问题优化模块单测：规则诊断零依赖可测；LLM 层用 monkeypatch 模拟，不联网。"""

import json

import agents.query_rewrite as qr
from agents.query_rewrite import diagnose, rewrite
from core.config import settings


def test_vague_question_is_flagged():
    issues = diagnose("这份合同有什么问题")
    codes = {i.code for i in issues}
    assert "vague" in codes  # 有主题词"合同"但无具体要素 → 判笼统


def test_precise_question_not_flagged():
    issues = diagnose("两年期限的劳动合同约定六个月试用期合法吗？")
    assert issues == []


def test_colloquial_flagged():
    issues = diagnose("公司这么做太坑人了，我想告他")
    assert "colloquial" in {i.code for i in issues}


def test_rewrite_without_key_degrades_gracefully(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "")
    r = rewrite("这份合同有什么问题", use_llm=True)
    assert r.needs_improvement is True
    assert r.source == "rule"
    assert r.rewritten == ""  # 无 key 时不编造改写，只给诊断+参考问法
    assert r.issues


def test_rewrite_uses_llm_when_available(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "sk-test")

    class FakeMsg:
        content = "这份劳动合同约定两年期限、六个月试用期是否合法？"

    class FakeLLM:
        def invoke(self, _prompt):
            return FakeMsg()

    import core.llm

    monkeypatch.setattr(core.llm, "get_llm", lambda temperature=0: FakeLLM())
    r = rewrite("这合同试用期六个月行不行")
    assert r.source == "llm"
    assert "试用期" in r.rewritten


def test_rewrite_llm_failure_falls_back(monkeypatch):
    monkeypatch.setattr(settings, "deepseek_api_key", "sk-test")

    def boom(temperature=0):
        raise RuntimeError("网络挂了")

    import core.llm

    monkeypatch.setattr(core.llm, "get_llm", boom)
    r = rewrite("这合同有什么问题")
    assert r.source == "rule"
    assert r.rewritten == ""
    assert r.issues  # 诊断仍在，不因 LLM 失败而丢失


def test_references_from_examples():
    r = rewrite("试用期工资只发百分之七十合理吗", use_llm=False)
    assert r.references
    assert any("试用期" in x or "工资" in x for x in r.references)


def test_rewrite_rejects_unseen_domain(monkeypatch):
    """模型把'公司太坑了'脑补成'劳动权益'时，代码层拒绝该改写并降级。"""
    monkeypatch.setattr(settings, "deepseek_api_key", "sk-test")

    class FakeMsg:
        content = "员工认为公司存在侵害其劳动权益的行为，想知道可以采取哪些法律途径维权？"

    class FakeLLM:
        def invoke(self, _prompt):
            return FakeMsg()

    import core.llm

    monkeypatch.setattr(core.llm, "get_llm", lambda temperature=0: FakeLLM())
    r = rewrite("公司太坑了，咋办")
    assert r.source == "rule"
    assert r.rewritten == ""
    assert r.issues  # 降级后诊断仍在


def test_rewrite_allows_domain_present_in_original(monkeypatch):
    """原话含'加班'这类同域信号时，改写里的'劳动者'不算臆造。"""
    monkeypatch.setattr(settings, "deepseek_api_key", "sk-test")

    class FakeMsg:
        content = "劳动者加班后用人单位未支付加班费，可以主张哪些权利？"

    class FakeLLM:
        def invoke(self, _prompt):
            return FakeMsg()

    import core.llm

    monkeypatch.setattr(core.llm, "get_llm", lambda temperature=0: FakeLLM())
    r = rewrite("老板不给加班费怎么办")
    assert r.source == "llm"
    assert "劳动" in r.rewritten


def test_rewrite_rejects_unseen_number(monkeypatch):
    """原话没提年限，模型自行补'两年'属于臆造事实。"""
    monkeypatch.setattr(settings, "deepseek_api_key", "sk-test")

    class FakeMsg:
        content = "工作两年未签劳动合同，劳动者可以主张双倍工资吗？"

    class FakeLLM:
        def invoke(self, _prompt):
            return FakeMsg()

    import core.llm

    monkeypatch.setattr(core.llm, "get_llm", lambda temperature=0: FakeLLM())
    r = rewrite("公司不签合同")
    assert r.source == "rule"
    assert r.rewritten == ""


def test_references_skip_unverified_items(monkeypatch, tmp_path):
    """参考问法只取端到端验证过的条目，检索过关但答不出的不能拿来示范。"""
    p = tmp_path / "examples.json"
    p.write_text(
        json.dumps(
            {
                "items": [
                    {"question": "试用期工资只发百分之七十合理吗？", "verified_answerable": False},
                    {
                        "question": "两年期限的劳动合同约定六个月试用期合法吗？",
                        "verified_answerable": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(qr, "_EXAMPLES_PATH", p)
    r = rewrite("试用期工资只发百分之七十合理吗", use_llm=False)
    assert r.references == ["两年期限的劳动合同约定六个月试用期合法吗？"]
