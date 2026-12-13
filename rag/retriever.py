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
from rag.reranker import rerank

_WS_RE = re.compile(r"\s+")

# 检索结果里不参与召回、但会污染分词的低信息词
_STOP = {"的", "了", "和", "与", "及", "或", "在", "对", "是", "有", "为", "按照", "根据", "本法", "规定"}

# BM25 索引缓存：load_bm25 每次都读 2421 条 JSON + 重建 BM25Okapi（几十毫秒到上百毫秒），
# 逐请求重复做很浪费。按 (路径, mtime, size) 做键，文件不变就直接复用；建库重写索引后
# mtime/size 变化会自动失效。None 表示尚未加载或索引缺失。
_bm25_cache: dict[tuple[str, float, int], tuple] = {}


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
    """从落盘的 JSON 语料加载 BM25Okapi。返回 (BM25 或 None, id→record 映射)。

    索引文件按 mtime+size 做缓存键：内容不变则复用进程内实例，避免每请求重建。
    索引缺失返回 (None, {}) 触发上层降级；缺依赖同样降级，不让服务崩。
    """
    path = index_path or settings.bm25_index_path
    if not os.path.exists(path):
        return None, {}
    stat = os.stat(path)
    key = (os.path.abspath(path), stat.st_mtime, stat.st_size)
    if key in _bm25_cache:
        return _bm25_cache[key]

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
    result = (BM25Okapi(corpus_tokens), by_id)
    # 只保留最近一个版本，避免反复建库导致缓存无限增长
    _bm25_cache.clear()
    _bm25_cache[key] = result
    return result


def _rank_ids(scores: list[tuple[str, float]], top_n: int) -> list[str]:
    """按分数降序取前 top_n 个 id（分数<=0 的丢弃）。"""
    ordered = sorted(scores, key=lambda x: x[1], reverse=True)
    return [cid for cid, s in ordered if s > 0][:top_n]


def retrieve(query: str, *, where: dict | None = None) -> dict:
    """混合检索 + cross-encoder 重排，返回 {"chunks": [...], "confidence": float, "note": str}。

    chunks 每项含 {id,text,law,chapter,article,score(向量余弦),rrf,norm,rerank_score?}，
    按最终顺序（rerank 后）降序。
    confidence = 重排后最高 rerank 分（sigmoid 归一 0~1，真相关度）；若 rerank 不可用则回退
    为最高向量余弦（原行为），保证服务不崩、可渐进增强。
    confidence_source ∈ {"rerank", "cosine", "none"}：标明置信度来自哪个数值域，护栏据此
    选对应阈值——两者的分布差了一个量级，共用阈值会让降级路径的拒答彻底失效。

    流程：向量排名 ∪ BM25 排名 → RRF 融合 → 候选池送 cross-encoder 重排 → 取 final_top_k。
    """
    query = query.strip()
    if not query:
        return {"chunks": [], "confidence": 0.0, "note": "空查询", "confidence_source": "none"}

    # 1) 向量排名
    vec_list = _vector_rank(query, where)
    vec_ids = [c["id"] for c in vec_list]
    vec_meta = {c["id"]: c for c in vec_list}

    # 2) BM25 排名
    bm25, by_id = load_bm25()
    bm25_ids: list[str] = []
    if bm25 is not None and by_id:
        q_tokens = tokenize(query)
        all_scores = bm25.get_scores(q_tokens)
        # 先按 where 缩小候选，再取 top_k。若在全局 top_k 之后再过滤，限定冷门法时
        # top8 全是别的法 → 过滤后为空，BM25 这一路形同失效（向量路的 where 是
        # Chroma 层真过滤，两条路径语义不一致）。
        scored = [
            (cid, float(score))
            for cid, score in zip(by_id.keys(), all_scores, strict=True)
            if not where or _match_where(by_id.get(cid, {}), where)
        ]
        bm25_ids = _rank_ids(scored, settings.bm25_top_k)

    # 3) RRF 融合
    ranked_lists = [lst for lst in (vec_ids, bm25_ids) if lst]
    rrf = defaultdict(float)
    for lst in ranked_lists:
        for rank, cid in enumerate(lst, start=1):
            rrf[cid] += 1.0 / (settings.rrf_k + rank)
    ceiling = len(ranked_lists) * (1.0 / (settings.rrf_k + 1)) or 1.0
    fused = sorted(rrf.items(), key=lambda x: x[1], reverse=True)

    # 4) 组装候选池（向量∪BM25 去重，最多 rerank_candidate_k 个）
    def _assemble(cid: str) -> dict:
        base = vec_meta.get(cid) or by_id.get(cid, {})
        return {
            "id": cid,
            "text": base.get("text", ""),
            "law": base.get("law", ""),
            "chapter": base.get("chapter", ""),
            "article": base.get("article", ""),
            "score": base.get("score", 0.0),
            "rrf": round(rrf.get(cid, 0.0), 5),
            "norm": round(rrf.get(cid, 0.0) / ceiling, 4),
        }

    cand_ids = list(dict.fromkeys(vec_ids + bm25_ids))[: settings.rerank_candidate_k]
    candidates = [_assemble(cid) for cid in cand_ids]

    # 5) cross-encoder 重排（不可用则降级为 RRF 顺序 + 向量余弦置信度）
    reranked = rerank(query, candidates)
    if reranked is not None:
        chunks = reranked[: settings.final_top_k]
        confidence = max((c.get("rerank_score", 0.0) for c in reranked), default=0.0)
        note = "hybrid+rerank"
        confidence_source = "rerank"
    else:
        chunks = [_assemble(cid) for cid, _ in fused[: settings.final_top_k]]
        confidence = max((c["score"] for c in chunks), default=0.0)
        note = "hybrid(rerank不可用,降为向量余弦)" if (bm25_ids or by_id) else "vector-only(BM25缺失,降级)"
        confidence_source = "cosine"

    return {"chunks": chunks, "confidence": confidence, "note": note,
            "confidence_source": confidence_source}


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
