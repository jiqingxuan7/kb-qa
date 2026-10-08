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
