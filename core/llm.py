"""LLM 封装。供应商为 DeepSeek（OpenAI 兼容接口），换供应商只改 .env。

直接复用自 resume-optimizer：按 temperature 缓存 ChatOpenAI 实例，让底层
httpx 连接池在多次调用间复用；带 timeout + SDK 层指数退避重试防公网抖动翻车。
"""

import threading

from langchain_openai import ChatOpenAI

from core.config import settings

_llm_cache: dict[float, ChatOpenAI] = {}
_cache_lock = threading.Lock()


def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    """获取（或创建）指定 temperature 的 ChatOpenAI 实例（连接池复用）。"""
    key = round(temperature, 1)
    with _cache_lock:
        if key not in _llm_cache:
            _llm_cache[key] = ChatOpenAI(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
                model=settings.deepseek_model,
                temperature=temperature,
                timeout=settings.llm_timeout,
                max_retries=settings.llm_max_retries,
            )
        return _llm_cache[key]
