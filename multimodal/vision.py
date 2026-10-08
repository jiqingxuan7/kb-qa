"""视觉大模型客户端：把图片 / 扫描 PDF 页面里的文字"读"出来（只做 OCR，不做法律判断）。

刻意只当"眼睛"：它负责 transcribe 图中文字，读出的文本回流到 rag.retriever +
agents.answer，最终答案仍受知识库覆盖与 citation 核验约束——不会因为"会看图"就乱编。

为什么不是 DeepSeek：DeepSeek 无视觉模型，所以视觉走**独立的** OpenAI 兼容 provider
（默认阿里通义 qwen-vl-plus）。base_url / model / key 全从 settings 读，可换供应商
（硅基流动 Qwen2.5-VL、OpenAI gpt-4o-mini 等同接口通用）。
"""

import base64
import io

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from core.config import settings

# 只要逐字转录，不要模型发挥解读——解读交给下游的法律问答链路。
_READ_PROMPT = (
    "请逐字转录图片中出现的所有文字，保持原有顺序与换行。"
    "只输出文字本身，不要添加解释、翻译、总结或评论。"
    "无法辨认之处用〔?〕标注；若图片几乎没有可读文字，只回复 NO_TEXT。"
)

_vision_cache: dict[str, "ChatOpenAI"] = {}


def _client() -> ChatOpenAI:
    if not settings.vision_enabled:
        raise RuntimeError("未配置 VISION_API_KEY，视觉功能未启用（图片/扫描件无法读取）")
    key = f"{settings.vision_model}@{settings.vision_base_url}"
    llm = _vision_cache.get(key)
    if llm is None:
        llm = ChatOpenAI(
            model=settings.vision_model,
            api_key=settings.vision_api_key,
            base_url=settings.vision_base_url,
            temperature=0.0,
            timeout=settings.vision_timeout,
            max_retries=settings.vision_max_retries,
        )
        _vision_cache[key] = llm
    return llm


def _prepare(data: bytes, mime: str, max_side: int = 1568) -> tuple[bytes, str]:
    """用 Pillow 等比压大图 → JPEG，省 token、降延迟。任何异常都退回原图，不阻断。"""
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(data))
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue(), "image/jpeg"
    except Exception:
        return data, mime or "image/png"


def image_to_text(data: bytes, mime: str = "image/png") -> str:
    """单张图片 → 逐字转录文本（模型说没字就返回空串，交由上层判定）。"""
    data, mime = _prepare(data, mime)
    b64 = base64.b64encode(data).decode("ascii")
    url = f"data:{mime};base64,{b64}"
    msg = HumanMessage(content=[
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": _READ_PROMPT},
    ])
    resp = _client().invoke([msg])
    content = resp.content
    text = content if isinstance(content, str) else "".join(
        p.get("text", "") if isinstance(p, dict) else str(p) for p in content
    )
    text = text.strip()
    if text.upper().startswith("NO_TEXT"):
        return ""
    return text
