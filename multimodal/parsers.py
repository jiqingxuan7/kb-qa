"""多模态输入解析：按文件类型分发到 文本解码 / PDF 抽取 / 图片视觉 OCR / docx。

设计要点：
- sniff_kind + 分发决策是**纯逻辑**，可离线单测（不联网、不调模型）。
- 视觉、pymupdf、python-docx 全部**惰性 import**：纯文本问答与单测不会被强行拉起。
- PDF 逐页判断：有文字层的页直接抽（免费、快、确定）；只有空白页(扫描件)才渲染成图
  交给视觉模型，尽量少花 token；没有文字层又缺视觉 key 时优雅降级、不炸整库。
"""

from pathlib import Path

from core.config import settings

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
PDF_EXTS = {".pdf"}
TEXT_EXTS = {".txt", ".md", ".markdown"}
DOCX_EXTS = {".docx"}

# 上传体积上限（防把视觉额度/内存打满）；按 provider 计费与显存自行调整。
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def sniff_kind(name: str, data: bytes) -> str:
    """返回 'pdf' | 'image' | 'docx' | 'text' | 'unsupported'：魔数优先、后缀兜底。

    魔数优先能挡住"改了后缀的伪装文件"（把 .exe 改名 .txt 传上来）；后缀兜底应付
    没有明显魔数的纯文本。
    """
    if data[:5] == b"%PDF-":
        return "pdf"
    if (
        data[:8] == b"\x89PNG\r\n\x1a\n"
        or data[:3] == b"\xff\xd8\xff"
        or data[:6] in (b"GIF87a", b"GIF89a")
        or data[:2] == b"BM"
        or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    ):
        return "image"
    if data[:2] == b"PK" and name.lower().endswith(".docx"):
        return "docx"

    ext = Path(name).suffix.lower()
    if ext in PDF_EXTS:
        return "pdf"
    if ext in IMAGE_EXTS:
        return "image"
    if ext in DOCX_EXTS:
        return "docx"
    if ext in TEXT_EXTS:
        return "text"
    return "unsupported"


def _extract_image_text(data: bytes) -> tuple[str, dict]:
    from multimodal.vision import image_to_text

    text = image_to_text(data)
    return text, {"method": "vision", "pages": 1}


def _extract_pdf_text(data: bytes) -> tuple[str, dict]:
    import pymupdf

    doc = pymupdf.open(stream=data, filetype="pdf")
    n = doc.page_count
    thresh = settings.pdf_scanned_min_chars_per_page

    page_texts: list[str | None] = []
    scanned_pages: list[int] = []
    for i, page in enumerate(doc):
        t = page.get_text().strip()
        if len(t) >= thresh:
            page_texts.append(t)
        else:
            page_texts.append(None)  # 占位：待视觉补 / 或缺 key 时丢弃
            scanned_pages.append(i)

    has_text_layer = n - len(scanned_pages)
    method = "pymupdf"
    if scanned_pages:
        if not settings.vision_enabled:
            # 缺视觉 key：扫描件读不了，返回已抽到的文字层，标注降级
            method = "pymupdf(no-vision)"
        else:
            method = "mixed" if has_text_layer else "vision"
            from multimodal.vision import image_to_text

            for i in scanned_pages:
                pix = doc[i].get_pixmap(matrix=pymupdf.Matrix(2, 2))
                page_texts[i] = image_to_text(pix.tobytes("png"))
    doc.close()

    text = "\n\n".join(t for t in page_texts if t)
    return text, {"method": method, "pages": n, "scanned_pages": len(scanned_pages)}


def _extract_docx(data: bytes) -> tuple[str, dict]:
    import io

    from docx import Document

    doc = Document(io.BytesIO(data))
    text = "\n".join(p.text for p in doc.paragraphs)
    return text, {"method": "python-docx"}


def extract_text(name: str, data: bytes) -> tuple[str, dict]:
    """统一入口：文件名字 + 原始字节 → (纯文本, 元信息)。未知后缀尝试按 UTF-8 兜底。"""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"文件过大（{len(data)} bytes > {MAX_UPLOAD_BYTES}）")

    kind = sniff_kind(name, data)
    if kind == "pdf":
        return _extract_pdf_text(data)
    if kind == "image":
        return _extract_image_text(data)
    if kind == "docx":
        return _extract_docx(data)
    if kind == "text":
        return data.decode("utf-8", errors="ignore"), {"method": "utf-8"}

    # 未知类型：能当文本就兜底，否则明确报错让上层给 415
    try:
        txt = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"不支持的文件类型：{name}") from None
    if txt.strip():
        return txt, {"method": "utf-8(fallback)"}
    raise ValueError(f"不支持的文件类型：{name}")
