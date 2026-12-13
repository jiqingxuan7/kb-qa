from agents.guardrails import should_refuse
from core.config import settings


def test_refuse_when_no_chunks():
    refuse, reason = should_refuse({"chunks": [], "confidence": 0.0})
    assert refuse and reason


def test_refuse_when_low_confidence(monkeypatch):
    monkeypatch.setattr(settings, "refuse_min_score", 0.3)
    refuse, _ = should_refuse({"chunks": [{"id": "x"}], "confidence": 0.1})
    assert refuse


def test_answer_when_confident(monkeypatch):
    monkeypatch.setattr(settings, "refuse_min_score", 0.3)
    refuse, _ = should_refuse({"chunks": [{"id": "x"}], "confidence": 0.5})
    assert not refuse


def test_cosine_source_uses_separate_threshold(monkeypatch):
    """降级源的置信度是余弦（数值域更高），必须用它自己的阈值，不能套 rerank 阈值。"""
    monkeypatch.setattr(settings, "refuse_min_score", 0.66)
    monkeypatch.setattr(settings, "refuse_min_score_cosine", 0.82)
    # 0.70：对 rerank 域足够，但对 cosine 域不够 → 应拒答
    refuse, reason = should_refuse(
        {"chunks": [{"id": "x"}], "confidence": 0.70, "confidence_source": "cosine"}
    )
    assert refuse and "cosine" in reason
    # 0.85：超过 cosine 阈值 → 放行
    refuse, _ = should_refuse(
        {"chunks": [{"id": "x"}], "confidence": 0.85, "confidence_source": "cosine"}
    )
    assert not refuse


def test_missing_source_defaults_to_rerank(monkeypatch):
    """旧调用方/单测传的 dict 没有 confidence_source，按 rerank 源处理，保持兼容。"""
    monkeypatch.setattr(settings, "refuse_min_score", 0.66)
    monkeypatch.setattr(settings, "refuse_min_score_cosine", 0.99)
    refuse, _ = should_refuse({"chunks": [{"id": "x"}], "confidence": 0.70})
    assert not refuse
