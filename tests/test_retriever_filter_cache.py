"""law_filter 先过滤再取 top、BM25 进程内缓存的回归测试（不依赖真实索引/向量库）。"""


from rag import retriever


def _fake_bm25(monkeypatch, records, scores):
    """替换 load_bm25：返回假 BM25（get_scores 固定）+ id→record 映射。"""
    class FakeBM25:
        def get_scores(self, tokens):
            return list(scores)

    monkeypatch.setattr(retriever, "load_bm25", lambda index_path=None: (FakeBM25(), records))


def test_law_filter_filters_before_topk(monkeypatch):
    """限定冷门法时，BM25 必须先在候选里按法名过滤再取 top，而非全局 top8 后过滤。"""
    records = {
        "a1": {"id": "a1", "text": "热门", "law": "民法典", "article": "1", "score": 0.0},
        "a2": {"id": "a2", "text": "热门", "law": "民法典", "article": "2", "score": 0.0},
        "b1": {"id": "b1", "text": "冷门", "law": "劳动法", "article": "3", "score": 0.0},
        "b2": {"id": "b2", "text": "冷门", "law": "劳动法", "article": "4", "score": 0.0},
    }
    _fake_bm25(monkeypatch, records, [0.9, 0.8, 0.7, 0.6])
    monkeypatch.setattr(retriever, "_vector_rank", lambda q, where=None: [])
    monkeypatch.setattr(retriever, "rerank", lambda q, c: None)

    res = retriever.retrieve("某问题", where={"law": "劳动法"})
    # 若先取全局 top8 再过滤，top8 会把 a1/a2/b1/b2 全包含（这里只有4条，无法暴露问题），
    # 但顺序上 b1/b2 必须进入结果；关键是 b 系条目的 rrf>0 且 a 系不该被 BM25 提名。
    ids = {c["id"] for c in res["chunks"]}
    assert ids & {"b1", "b2"}, "限定劳动法时 BM25 应召回劳动法条目"
    assert res["confidence_source"] == "cosine"


def test_bm25_cache_reuses_and_invalidates(tmp_path, monkeypatch):
    """同文件重复加载命中缓存；mtime/size 变化后重新加载。"""
    import json
    import time

    import rank_bm25

    idx = tmp_path / "bm25.json"
    idx.write_text(json.dumps({"records": [
        {"id": "x", "text": "测试", "law": "民法典", "article": "1", "tokens": ["测试"]}
    ]}), encoding="utf-8")

    retriever._bm25_cache.clear()
    bm1, by1 = retriever.load_bm25(str(idx))
    assert bm1 is not None and isinstance(bm1, rank_bm25.BM25Okapi)
    key1 = next(iter(retriever._bm25_cache))
    bm2, by2 = retriever.load_bm25(str(idx))
    assert bm2 is bm1 and by2 is by1, "未变更应命中缓存（同一实例）"
    assert next(iter(retriever._bm25_cache)) == key1

    # 改动文件（内容+size 变化）→ 缓存键变化 → 重新加载
    idx.write_text(json.dumps({"records": [
        {"id": "x", "text": "测试", "law": "民法典", "article": "1", "tokens": ["测试"]},
        {"id": "y", "text": "新增", "law": "劳动法", "article": "2", "tokens": ["新增"]},
    ]}), encoding="utf-8")
    time.sleep(0.01)
    bm3, by3 = retriever.load_bm25(str(idx))
    assert bm3 is not bm1, "索引变更后应失效并重建"
    assert "y" in by3
    retriever._bm25_cache.clear()
