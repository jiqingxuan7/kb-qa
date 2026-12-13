"""向量库：整个知识库共用一个 Chroma collection（cosine 空间），每条法条带 metadata。

与 resume-optimizer 的差别：那里是"每次请求临时索引一份简历"，这里是"长期共享
知识库"，因此 collection 只有一个，chunk 用内容哈希做 id，upsert 保证幂等；
metadata 里的 law/chapter/article 让检索可按部/编过滤，也让引用可定位。

embedding 用本地 HuggingFaceEmbeddings（L0 单例，避免重复加载 ~2-3s）。
这里直接用原生 chromadb 而非 langchain 封装，是为了把 query/upsert/get 的链路写清楚
——面试问"向量库到底怎么检索"时能讲明白。
"""

import os
import threading

import chromadb
from langchain_huggingface import HuggingFaceEmbeddings

from core.config import settings

_embed: HuggingFaceEmbeddings | None = None
_embed_lock = threading.Lock()
_client: chromadb.ClientAPI | None = None
_collection = None
_coll_lock = threading.Lock()


def get_embedding() -> HuggingFaceEmbeddings:
    global _embed
    if _embed is None:
        with _embed_lock:
            if _embed is None:
                _embed = HuggingFaceEmbeddings(
                    model_name=settings.embedding_model,
                    encode_kwargs={"normalize_embeddings": True},
                )
    return _embed


def get_collection():
    """获取（或创建）共享 collection，cosine 距离空间。"""
    global _client, _collection
    with _coll_lock:
        if _collection is None:
            persist_dir = os.path.abspath(settings.chroma_persist_dir)
            os.makedirs(persist_dir, exist_ok=True)
            _client = chromadb.PersistentClient(path=persist_dir)
            _collection = _client.get_or_create_collection(
                name=settings.chroma_collection,
                metadata={"hnsw:space": "cosine"},
            )
        return _collection


def upsert_chunks(records: list[dict]) -> int:
    """把 chunk 列表 embedding 后 upsert 进库。返回写入条数。

    records 每项需含 {id, text, law, chapter, article}。
    """
    if not records:
        return 0
    emb = get_embedding()
    embeddings = emb.embed_documents([r["text"] for r in records])
    coll = get_collection()
    coll.upsert(
        ids=[r["id"] for r in records],
        embeddings=embeddings,
        documents=[r["text"] for r in records],
        metadatas=[
            {"law": r["law"], "chapter": r.get("chapter", ""), "article": r.get("article", "")}
            for r in records
        ],
    )
    return len(records)


def query_vectors(query: str, k: int, where: dict | None = None) -> list[dict]:
    """向量检索 top-k，返回 [{id, text, law, chapter, article, score}]，score 为余弦相似度。"""
    if count() == 0:
        return []
    emb = get_embedding()
    qvec = emb.embed_query(query)
    coll = get_collection()
    res = coll.query(
        query_embeddings=[qvec],
        n_results=max(1, min(int(k), count())),  # 兜底：n_results 必须 ≥ 1，否则 Chroma 抛错
        where=where or None,
        include=["metadatas", "documents", "distances"],
    )
    out = []
    for cid, dist, meta, doc in zip(
        res["ids"][0], res["distances"][0], res["metadatas"][0], res["documents"][0], strict=True
    ):
        out.append(
            {
                "id": cid,
                "text": doc,
                "law": meta.get("law", ""),
                "chapter": meta.get("chapter", ""),
                "article": meta.get("article", ""),
                "score": max(0.0, 1.0 - dist),  # cosine distance -> similarity
            }
        )
    return out


def count() -> int:
    try:
        return get_collection().count()
    except Exception:
        return 0


def clear() -> None:
    """重建前清空 collection（换 embedding 模型或全量重建时用）。"""
    global _collection
    with _coll_lock:
        client = chromadb.PersistentClient(path=os.path.abspath(settings.chroma_persist_dir))
        try:
            client.delete_collection(settings.chroma_collection)
        except Exception:
            pass
        _collection = client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
