"""reranker 模块的单元/降级测试（不依赖真实模型下载）。"""

import numpy as np

from rag import reranker


def test_sigmoid_bounds():
    assert reranker._sigmoid(0.0) == 0.5
    assert 0.0 < reranker._sigmoid(5.0) < 1.0
    assert abs(reranker._sigmoid(100.0) - 1.0) < 1e-9
    # 大负数趋近 0（浮点不严格为 0，但应极小）
    assert reranker._sigmoid(-100.0) < 1e-10
    # 极端值不应抛未捕获异常，结果仍在 [0,1]
    assert 0.0 <= reranker._sigmoid(float("inf")) <= 1.0
    assert 0.0 <= reranker._sigmoid(float("-inf")) <= 1.0


def test_rerank_returns_none_when_model_missing(monkeypatch):
    # 指向不存在的模型目录 → 必须优雅降级返回 None，且 is_active()=False
    monkeypatch.setattr(reranker.settings, "reranker_model", "data/models/__not_exist__")
    monkeypatch.setattr(reranker, "_model", None)  # 重置单例缓存
    assert reranker.is_active() is False
    out = reranker.rerank("测试问题", [{"id": "x", "text": "某法条内容"}])
    assert out is None


def test_rerank_scores_and_orders_candidates(monkeypatch):
    # 用伪模型替换加载出的模型，验证 rerank 给候选打分、按分降序、附 rerank_score(0~1)
    class FakeModel:
        def predict(self, pairs, convert_to_numpy=True):
            # 文本越长给越高原始分，纯用于链路验证
            return np.array([float(len(t[1])) for t in pairs], dtype=float)

    monkeypatch.setattr(reranker, "_model", FakeModel())
    cands = [{"id": "a", "text": "短"}, {"id": "b", "text": "较长文本内容"}]
    out = reranker.rerank("q", cands)
    assert out is not None
    assert out[0]["id"] == "b"  # 分更高排前
    assert "rerank_score" in out[0]
    assert all(0.0 <= c["rerank_score"] <= 1.0 for c in out)
    # 原始分更高 → sigmoid 后也更高
    assert out[0]["rerank_score"] > out[1]["rerank_score"]
