"""FastAPI 后端：建库 /api/ingest、问答 /api/ask、历史与看板。

复用 resume-optimizer 的工程外围：owner 鉴权（服务端派生、防跨命名空间）、
可选 per-IP 限流（默认关）、Pydantic 入参校验（before-strip 防绕过长度校验）。
"""

import re
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from agents.answer import answer_question
from agents.citation import grounding_rate
from agents.guardrails import refusal_message, should_refuse
from core.config import settings
from multimodal.parsers import MAX_UPLOAD_BYTES, extract_text, sniff_kind
from rag.ingest import build_index
from rag.retriever import retrieve
from storage import database as db

app = FastAPI(title="法律知识库问答助手 API")


def _client_ip(request: Request) -> str:
    """真实客户端 IP：优先 X-Forwarded-For 首段（反向代理后 client.host 是代理，会集体误伤）。"""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return get_remote_address(request)


limiter = Limiter(key_func=_client_ip, enabled=settings.rate_limit_enabled)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


def require_owner(x_auth_token: str | None = Header(default=None)) -> str:
    owner = settings.resolve_owner(x_auth_token)
    if owner is None:
        raise HTTPException(status_code=401, detail="缺少或错误的访问口令（X-Auth-Token）")
    return owner


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=settings.max_query_chars)
    law_filter: str | None = Field(default=None, description="可选：只在此法名内检索")

    @field_validator("question", mode="before")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) else v


class IngestRequest(BaseModel):
    corpus_dir: str = Field(default="data/corpus")
    rebuild: bool = Field(default=False, description="true 先清空 collection 再全量重建")


class AskResponse(BaseModel):
    answer: str
    refused: bool
    reason: str = ""
    confidence: float
    retrieval_note: str
    citations: list[dict]
    retrieved: list[dict]
    grounded_rate: float | None = None
    duration_ms: int | None = None
    history_id: str = ""
    input_source: str = "text"
    extracted_preview: str = ""


@app.get("/health")
def health():
    from rag.vectorstore import count as vs_count

    return {"ok": True, "collection_size": vs_count()}


@app.post("/api/ingest")
@limiter.limit(lambda: settings.rate_limit_llm)
def ingest(request: Request, body: IngestRequest, owner: str = Depends(require_owner)):
    summary = build_index(body.corpus_dir, rebuild=body.rebuild)
    return summary


def _safe_filename(name: str | None) -> str:
    """清洗上传文件名：只留目录基名、只允许 字母/数字/下划线/点/横线/中文，防路径穿越与奇怪字符。"""
    base = Path(name or "upload").name
    base = re.sub(r"[^\w.\-]", "_", base)
    return base[:120] or "upload"


def _run_qa(query_text: str, law_filter: str | None, owner: str,
            *, input_source: str = "text", extracted_preview: str = "") -> AskResponse:
    """检索→护栏→(拒答 | LLM作答+引用核验)→落历史的公共链路。文本与多模态共用。"""
    t0 = time.perf_counter()
    where = {"law": law_filter} if law_filter else None
    result = retrieve(query_text, where=where)

    refuse, reason = should_refuse(result)
    if refuse:
        payload = refusal_message(reason)
        dur = int((time.perf_counter() - t0) * 1000)
        hid = db.save_history(query_text[: settings.max_query_chars], payload["answer"],
                              True, result["confidence"], [], dur, owner)
        return AskResponse(
            answer=payload["answer"], refused=True, reason=reason,
            confidence=result["confidence"], retrieval_note=result["note"],
            citations=[], retrieved=[], duration_ms=dur, history_id=hid,
            input_source=input_source, extracted_preview=extracted_preview,
        )

    try:
        out = answer_question(query_text, result["chunks"])
    except Exception as e:
        # LLM 侧失败（缺/错 API key、超时、上游 5xx）→ 干净的 502，不裸抛 500
        raise HTTPException(
            status_code=502,
            detail=f"检索已完成，但生成回答失败：LLM 调用异常（请检查 DEEPSEEK_API_KEY/网络）。{type(e).__name__}: {str(e)[:120]}",
        ) from e
    dur = int((time.perf_counter() - t0) * 1000)
    hid = db.save_history(query_text[: settings.max_query_chars], out["answer"], False,
                          result["confidence"], out["citations"], dur, owner)
    return AskResponse(
        answer=out["answer"], refused=out["insufficient"], reason="",
        confidence=result["confidence"], retrieval_note=result["note"],
        citations=out["citations"],
        retrieved=[{k: c[k] for k in ("law", "article", "score", "norm")} for c in result["chunks"]],
        grounded_rate=grounding_rate(out["citations"]),
        duration_ms=dur, history_id=hid,
        input_source=input_source, extracted_preview=extracted_preview,
    )


@app.post("/api/ask")
@limiter.limit(lambda: settings.rate_limit_llm)
def ask(request: Request, body: AskRequest, owner: str = Depends(require_owner)):
    return _run_qa(body.question, body.law_filter, owner, input_source="text")


@app.post("/api/ask/file")
@limiter.limit(lambda: settings.rate_limit_llm)
def ask_file(
    request: Request,
    file: UploadFile = File(..., description="图片/扫描或文本 PDF/docx"),
    question: str = Form(default="", description="可选：针对附件的问题；留空则解析附件内容作答"),
    law_filter: str | None = Form(default=None),
    owner: str = Depends(require_owner),
):
    """多模态提问：先让'眼睛'把图/扫描件读成文字，再走与文本完全相同的检索→护栏→作答→引用核验链路。"""
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传文件为空")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"文件过大（>{MAX_UPLOAD_BYTES // 1024 // 1024}MB）")

    name = _safe_filename(file.filename)
    kind = sniff_kind(name, data)
    try:
        extracted, meta = extract_text(name, data)
    except ValueError as e:
        raise HTTPException(status_code=415, detail=f"无法解析该文件：{e}") from e
    except RuntimeError as e:
        raise HTTPException(
            status_code=422, detail=f"视觉功能未就绪：{e}（请在 .env 配置 VISION_API_KEY）",
        ) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"解析文件失败：{type(e).__name__}: {str(e)[:120]}") from e

    q = question.strip()
    query_text = ((q + "\n" + extracted) if q else extracted)[: settings.max_query_chars]
    if not query_text.strip():
        raise HTTPException(status_code=422, detail="未从附件读到可用文字，且未提供问题文本")

    src = f"{meta.get('method', 'parse')}({kind})"
    return _run_qa(query_text, law_filter, owner,
                   input_source=src, extracted_preview=extracted[:1200])


@app.post("/api/ingest/upload")
@limiter.limit(lambda: settings.rate_limit_llm)
def ingest_upload(
    request: Request,
    file: UploadFile = File(..., description="要入库的法律文档：PDF(含扫描件)/docx/图片/文本"),
    corpus_dir: str = Form(default="data/corpus"),
    owner: str = Depends(require_owner),
):
    """知识库侧多模态：上传文件落到语料目录后增量建库（内容哈希 upsert，幂等不产生副本）。"""
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传文件为空")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"文件过大（>{MAX_UPLOAD_BYTES // 1024 // 1024}MB）")

    name = _safe_filename(file.filename)
    if sniff_kind(name, data) == "unsupported":
        raise HTTPException(status_code=415, detail=f"不支持的入库文件类型：{name}")

    dest = Path(corpus_dir)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / name).write_bytes(data)

    summary = build_index(corpus_dir, rebuild=False)
    summary["saved_as"] = name
    return summary


@app.get("/api/history")
def history(limit: int = Query(30, ge=1, le=200), owner: str = Depends(require_owner)):
    return db.list_history(limit=limit, owner=owner)


@app.get("/api/history/{hid}")
def history_detail(hid: str, owner: str = Depends(require_owner)):
    item = db.get_history(hid, owner=owner)
    if not item:
        raise HTTPException(status_code=404, detail="记录不存在")
    return item


@app.get("/api/stats")
def stats(owner: str = Depends(require_owner)):
    return db.compute_stats(owner=owner)


@app.delete("/api/history/{hid}")
def delete(hid: str, owner: str = Depends(require_owner)):
    return {"deleted": db.delete_history(hid, owner=owner)}
