"""retrieve() 在 rerank 启用/不可用两种状态下的集成测试（不依赖真实向量库与模型）。

思路：把向量排名、BM25、rerank 三层全部 monkeypatch 成可预测假数据，
只验证 retrieve() 的"置信度来源 + 重排重排序 + 降级"契约。
"""

import pytest

from rag import retriever

# 假向量排名（score = 向量余弦），顺序 c1 > c2
_FAKE_VEC = [
    {"id": "c1", "text": "短条款", "law": "民法典", "chapter": "X", "article": "100", "score": 0.80},
    {"id": "c2", "text": "这是一条明显更长更相关的条款内容", "law": "民法典", "chapter": "X", "article": "101", "score": 0.70},
]


@pytest.fixture
def patch_layers(monkeypatch):
    # 不接真实向量库 / BM25 索引
    monkeypatch.setattr(retriever, "_vector_rank", lambda q, where=None: list(_FAKE_VEC))
    monkeypatch.setattr(retriever, "load_bm25", lambda index_path=None: (None, {}))
    yield


def test_retrieve_uses_rerank_confidence_and_reorders(patch_layers, monkeypatch):
    # rerank 把顺序翻过来：c2 分更高排前，证明不是简单沿用向量序
    def fake_rerank(query, candidates):
        by_id = {c["id"]: c for c in candidates}
        return [
            {**by_id["c2"], "rerank_score": 0.92},
            {**by_id["c1"], "rerank_score": 0.55},
        ]

    monkeypatch.setattr(retriever, "rerank", fake_rerank)

    res = retriever.retrieve("某个法律问题")
    assert res["note"] == "hybrid+rerank"
    # 置信度取最高 rerank 分，而非向量余弦 0.80
    assert res["confidence"] == pytest.approx(0.92)
    # 被 rerank 重排：c2 在前
    assert res["chunks"][0]["id"] == "c2"
    # 每个 chunk 都带 rerank_score 且落在 0~1
    assert all(0.0 <= c["rerank_score"] <= 1.0 for c in res["chunks"])


def test_retrieve_falls_back_to_cosine_when_rerank_unavailable(patch_layers, monkeypatch):
    # rerank 不可用 → 必须优雅降级为向量余弦语义门，不抛异常
    monkeypatch.setattr(retriever, "rerank", lambda query, candidates: None)

    res = retriever.retrieve("某个法律问题")
    assert "降级" in res["note"] or "向量余弦" in res["note"]
    # 置信度回退为最高向量余弦 0.80（而非 rerank 分）
    assert res["confidence"] == pytest.approx(0.80)
    # 退回向量序：c1 在前
    assert res["chunks"][0]["id"] == "c1"
    # 降级路径不保证带 rerank_score
    assert "rerank_score" not in res["chunks"][0]
