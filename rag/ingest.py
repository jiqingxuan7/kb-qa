"""知识库摄取：扫语料目录 → 法条分块 → embedding 入向量库 → 建 BM25 索引落盘。

与 resume-optimizer 的"每请求临时索引"不同，这里是一次性/增量的**长期建库**：
- 内容哈希 id + upsert，重复摄取幂等，不产生副本
- 同时产出向量库（语义）和 bm25_index.json（关键词），供混合检索
"""

import json
import time
from pathlib import Path

from core.config import settings
from rag.chunker import chunk_legal
from rag.retriever import tokenize
from rag.vectorstore import clear, upsert_chunks

TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
SUPPORTED = TEXT_SUFFIXES | {".pdf", ".docx", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def _law_name(path: Path) -> str:
    return path.stem


def _read_text(path: Path) -> str:
    """把单个语料文件读成纯文本：文本直读；PDF/docx/图片走多模态解析器。"""
    if path.suffix.lower() in TEXT_SUFFIXES:
        return path.read_text(encoding="utf-8", errors="ignore")
    from multimodal.parsers import extract_text

    text, _meta = extract_text(path.name, path.read_bytes())
    return text


def load_corpus(corpus_dir: str | Path = "data/corpus") -> tuple[list[dict], list[str]]:
    """读取语料目录里的所有文件 → 切条 + 分词，返回 (全部 chunk 记录, 跳过说明)。

    多模态文件解析失败（如缺 VISION_API_KEY 的扫描 PDF）只跳过该文件并记 note，
    不让整个建库崩掉；纯文本语料因此不受影响。
    """
    corpus_dir = Path(corpus_dir)
    all_records: list[dict] = []
    notes: list[str] = []
    for f in sorted(corpus_dir.glob("*")):
        if f.suffix.lower() not in SUPPORTED:
            continue
        try:
            text = _read_text(f)
        except Exception as e:
            notes.append(f"跳过 {f.name}：{type(e).__name__} {str(e)[:80]}")
            continue
        if not text.strip():
            notes.append(f"跳过 {f.name}：未解析到文本（可能是扫描件且未配 VISION_API_KEY）")
            continue
        recs = chunk_legal(text, _law_name(f))
        for r in recs:
            r["tokens"] = tokenize(r["text"])
        all_records.extend(recs)
    return all_records, notes


def build_index(corpus_dir: str | Path = "data/corpus", rebuild: bool = False) -> dict:
    """建库主流程：入向量库 + 落 BM25 索引。返回概要。"""
    records, notes = load_corpus(corpus_dir)
    if not records:
        return {"laws": 0, "articles": 0, "note": "语料目录为空或无可解析文件", "skipped": notes}

    if rebuild:
        clear()

    laws = {r["law"] for r in records}
    upserted = upsert_chunks(records)

    # BM25 索引落盘（不含 embedding，纯文本 + tokens，体积小、可版本化）
    index_records = [
        {"id": r["id"], "text": r["text"], "law": r["law"],
         "chapter": r["chapter"], "article": r["article"], "tokens": r["tokens"]}
        for r in records
    ]
    Path(settings.bm25_index_path).parent.mkdir(parents=True, exist_ok=True)
    with open(settings.bm25_index_path, "w", encoding="utf-8") as fp:
        json.dump({"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "records": index_records},
                  fp, ensure_ascii=False)

    return {"laws": len(laws), "articles": len(records), "upserted": upserted,
            "bm25_index": settings.bm25_index_path, "skipped": notes}
