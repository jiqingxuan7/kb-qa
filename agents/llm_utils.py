"""LLM 工具：JSON 提取 + 结构化输出降级。复用自 resume-optimizer。

背景：deepseek-chat 不支持 LangChain 的 with_structured_output（底层注入
response_format 会返回 400）。所有结构化输出都走：prompt 要求 JSON → 正则提取
→ Pydantic 校验 → 失败退避重试。
"""

import json
import re
import time

from pydantic import BaseModel

from core.llm import get_llm


def extract_json(text: str) -> dict:
    """从模型输出中稳健提取 JSON：优先 ```json 代码块，否则回退首个 { 到末个 }。"""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        return json.loads(fenced.group(1))
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"输出中找不到 JSON：{text[:200]}")
    return json.loads(text[start : end + 1])


def structured_invoke(
    prompt_text: str,
    schema: type[BaseModel],
    *,
    temperature: float = 0,
    max_retries: int = 2,
) -> BaseModel:
    """让 LLM 输出符合 schema 的 JSON 并校验为结构化对象。

    纯 prompt + 手动解析（不依赖 response_format）；失败时退避重试并在下一轮
    追加"请严格输出 JSON"的提醒。
    """
    last_error: Exception | None = None
    text = prompt_text
    for attempt in range(max_retries + 1):
        try:
            raw = get_llm(temperature=temperature).invoke(text).content
            data = extract_json(raw)
            return schema.model_validate(data)
        except Exception as e:
            last_error = e
            if attempt < max_retries:
                time.sleep(min(0.5 * (2**attempt), 4.0))
                text = text + (
                    f"\n\n上一次输出解析失败：{e}。请严格按 schema 输出，不要任何解释，"
                    "用 ```json 代码块包裹。"
                )
    raise last_error  # type: ignore[misc]
