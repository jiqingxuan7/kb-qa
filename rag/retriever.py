"""混合检索：向量（语义）+ BM25（精确术语/条号），RRF 融合排名。

为什么混合：法律里用户会搜"第十七条""违约金上限"这类**精确术语与编号**，纯向量
会把硬匹配稀释掉；BM25 补关键词精确性、向量补语义泛化。两路各自排名后用
Reciprocal Rank Fusion 融合——工业界把召回做高的标准做法，也是本项目区别于
纯向量 chat-with-pdf 的核心。

BM25 索引由 ingest 落盘（id→tokens/text/meta）。索引文件缺失时自动降级为
纯向量检索（可先跑通、后增强）。
"""

import json
import os
import re
from collections import defaultdict

import jieba

from core.config import settings

_WS_RE = re.compile(r"\s+")

# 检索结果里不参与召回、但会污染分词的低信息词
_STOP = {"的", "了", "和", "与", "及", "或", "在", "对", "是", "有", "为", "按照", "根据", "本法", "规定"}


def tokenize(text: str) -> list[str]:
    """中文分词（jieba）+ 去空白/单标点/停用词，供 BM25 使用。"""
    toks = []
    for t in jieba.lcut(text):
        t = t.strip()
        if not t or _WS_RE.fullmatch(t) or t in _STOP:
            continue
        if re.fullmatch(r"[，。；：、（）《》\"'`~—\-\.]+", t):
            continue
        toks.append(t)
    return toks


def load_bm25(index_path: str | None = None):
    """从落盘的 JSON 语料重建 BM25Okapi。返回 (BM25 或 None, id→record 映射)。"""
    path = index_path or settings.bm25_index_path
    if not os.path.exists(path):
        return None, {}
    try:
        from rank_bm25 import BM25Okapi
    except Exception:
        return None, {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    records = data.get("records", [])
    if not records:
        return None, {}
    corpus_tokens = [r["tokens"] for r in records]
    by_id = {r["id"]: r for r in records}
    return BM25Okapi(corpus_tokens), by_id


def _rank_ids(scores: list[tuple[str, float]], top_n: int) -> list[str]:
    """按分数降序取前 top_n 个 id（分数<=0 的丢弃）。"""
    ordered = sorted(scores, key=lambda x: x[1], reverse=True)
    return [cid for cid, s in ordered if s > 0][:top_n]


def retrieve(query: str, *, where: dict | None = None) -> dict:
    """混合检索，返回 {"chunks": [...], "confidence": float, "note": str}。

    chunks 每项含 {id,text,law,chapter,article,score(vector),rrf,norm}，按 RRF 名次降序。
    confidence = 检索到的最高向量余弦相似度（0~1，语义相关性），供 guardrails 判拒答。
    """
    query = query.strip()
    if not query:
        return {"chunks": [], "confidence": 0.0, "note": "空查询"}

    # 1) 向量排名
    vec_list = _vector_rank(query, where)
    vec_ids = [c["id"] for c in vec_list]

    # 2) BM25 排名
    bm25, by_id = load_bm25()
    bm25_ids: list[str] = []
    if bm25 is not None and by_id:
        q_tokens = tokenize(query)
        scores = list(zip(list(by_id.keys()), bm25.get_scores(q_tokens), strict=True))
        bm25_ids = _rank_ids(scores, settings.bm25_top_k)
        # 只保留命中 metadata 过滤的（where 指定 law 时）
        if where:
            bm25_ids = [cid for cid in bm25_ids if _match_where(by_id.get(cid, {}), where)]

    # 3) RRF 融合
    ranked_lists = [lst for lst in (vec_ids, bm25_ids) if lst]
    rrf = defaultdict(float)
    for lst in ranked_lists:
        for rank, cid in enumerate(lst, start=1):
            rrf[cid] += 1.0 / (settings.rrf_k + rank)
    ceiling = len(ranked_lists) * (1.0 / (settings.rrf_k + 1)) or 1.0
    fused = sorted(rrf.items(), key=lambda x: x[1], reverse=True)

    # 4) 组装 top 结果（文本优先取向量命中的，其次 BM25 语料）
    vec_meta = {c["id"]: c for c in vec_list}
    chunks = []
    for cid, score in fused[: settings.final_top_k]:
        base = vec_meta.get(cid) or by_id.get(cid, {})
        chunks.append(
            {
                "id": cid,
                "text": base.get("text", ""),
                "law": base.get("law", ""),
                "chapter": base.get("chapter", ""),
                "article": base.get("article", ""),
                "score": base.get("score", 0.0),
                "rrf": round(score, 5),
                "norm": round(score / ceiling, 4),
            }
        )

    # 置信度 = 检索到的最高向量余弦相似度（语义相关性），而非 RRF 名次一致性——
    # RRF 对知识库外查询照样接近 1.0（两路都返回最近邻），拿它当拒答信号会失效。
    confidence = max((c["score"] for c in chunks), default=0.0)
    if bm25_ids:
        note = "hybrid"
    elif by_id:
        note = "hybrid(BM25本次无关键词命中,靠向量兜底)"
    else:
        note = "vector-only(BM25索引缺失,降级)"
    return {"chunks": chunks, "confidence": confidence, "note": note}


def _vector_rank(query: str, where: dict | None) -> list[dict]:
    from rag.vectorstore import query_vectors  # 延迟导入：避免建库/建索引阶段强依赖

    hits = query_vectors(query, settings.vector_top_k, where=where)
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits


def _match_where(record: dict, where: dict) -> bool:
    """粗略过滤：where 形如 {"law": "民法典"} 时按 record 的字段匹配。"""
    for key, val in where.items():
        if record.get(key) != val:
            return False
    return True
