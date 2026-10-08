"""多模态解析器的离线单测：sniff 分发决策 + 文本/PDF 解析。

原则：不联网、不调视觉模型的用例必须真跑；需要视觉的用例 skipif 缺 key 跳过。
文本 PDF 用 pymupdf 现场造一份，能端到端验证"有文字层的 PDF 直接抽、不花 token"。
"""

import pytest

from core.config import settings
from multimodal.parsers import extract_text, sniff_kind

# ---------- sniff_kind：纯逻辑，魔数优先 / 后缀兜底 ----------

def test_sniff_pdf_by_magic():
    assert sniff_kind("合同.pdf", b"%PDF-1.7\n...rest") == "pdf"

def test_sniff_png_by_magic():
    assert sniff_kind("photo", b"\x89PNG\r\n\x1a\n" + b"\x00" * 10) == "image"

def test_sniff_jpeg_by_magic():
    assert sniff_kind("a", b"\xff\xd8\xff\xe0" + b"\x00" * 10) == "image"

def test_sniff_text_by_ext():
    assert sniff_kind("法条.txt", "第五百七十七条".encode()) == "text"

def test_sniff_docx_needs_zip_and_ext():
    assert sniff_kind("law.docx", b"PK\x03\x04" + b"\x00" * 20) == "docx"

def test_sniff_unsupported():
    assert sniff_kind("malware.exe", b"\x4d\x5a\x90\x00garbage") == "unsupported"


# ---------- extract_text：文本直解 + 不支持类型明确报错 ----------

def test_extract_text_utf8():
    text, meta = extract_text("a.txt", "第一章 违约责任".encode())
    assert "违约责任" in text
    assert meta["method"] == "utf-8"

def test_extract_unsupported_raises():
    with pytest.raises(ValueError):
        extract_text("bin.exe", b"\x00\x01\x02\x03\xfe\xff binary")


# ---------- 文本层 PDF：端到端离线解析，不需要任何 key ----------

def _make_text_pdf(line: str) -> bytes:
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), line, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data

def test_pdf_with_text_layer_no_vision_needed():
    pdf = _make_text_pdf("Article 577: party must bear liability for breach.")
    text, meta = extract_text("law.pdf", pdf)
    assert meta["method"] == "pymupdf"       # 有文字层 → 直接抽，不调视觉
    assert meta["scanned_pages"] == 0
    assert "breach" in text


# ---------- 视觉路径：没配 key 就跳过，配了才真跑 ----------

@pytest.mark.skipif(not settings.vision_enabled, reason="未配置 VISION_API_KEY，跳过真实视觉 OCR")
def test_image_vision_roundtrip():
    pymupdf = pytest.importorskip("pymupdf")
    # 造一张含文字的图片当"扫描件"：用 PDF 渲染一页成 PNG
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), "Article 585 penalty clause", fontsize=20)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(3, 3))
    png = pix.tobytes("png")
    doc.close()
    text, meta = extract_text("scan.png", png)
    assert meta["method"] == "vision"
    assert "585" in text or "penalty" in text.lower()
