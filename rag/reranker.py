"""Cross-encoder 重排（retrieve-then-rerank）：用真正的 (query, doc) 相关性分，
替代单路向量余弦相似度充当拒答/排序信号。

为什么需要这一层：
    bi-encoder（向量召回）的余弦相似度只衡量"语义邻近"，在 2421 条全文语料里，
    库外查询也能撞到"看起来相关"的法条，导致"最高余弦"在可答/库外两类间严重交叠——
    这正是 baseline 实测到的根因：gap=-0.200、库外误答率 0.50、单纯挪阈值无效。
    cross-encoder 把 query 与 doc 拼接过 BERT，输出更贴近"真相关"的分数，能把两类
    分布拉开。这是治本，而非线性挪阈值。

模型：BAAI/bge-reranker-v2-m3（多语言、中文友好，本地加载，零 API 调用/零外网依赖）。
降级策略（保证服务不崩、可渐进增强）：
    - 模型未下载 / 路径不存在 → 本次返回 None，上层退化为"最高向量余弦"（原行为），
      且不永久标记失败，下载完成后下次请求会懒加载自动启用。
    - 模型存在但加载抛错 → 永久降级为向量余弦，并告警。
"""

import math
import os
import threading
import warnings

from core.config import settings

_model = None          # 懒加载的 CrossEncoder 单例
_lock = threading.Lock()


def _sigmoid(x: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


def _load():
    """懒加载 cross-encoder；返回模型或 None。线程安全。

    关键不变量：只有权重文件真正就绪才尝试加载，避免"下载进行中目录已建但文件不全"
    被误判为永久失败。下载完成（权重落盘）后，下次请求会自动懒加载启用，无需重启。
    """
    global _model
    if _model is not None:
        return _model

    path = settings.reranker_model
    if not path or not os.path.isdir(path):
        return None  # 尚未下载
    # 权重就绪才算数，防止下载中途误判为加载失败
    weight_files = ("model.safetensors", "pytorch_model.bin", "model.pt")
    if not any(os.path.exists(os.path.join(path, w)) for w in weight_files):
        return None

    with _lock:
        if _model is not None:
            return _model
        try:
            import torch
            from sentence_transformers import CrossEncoder

            # fp16 加载：权重从 2.2G 压到约 1.1G，2G 小内存机器可部署；实测分数与 fp32 一致。
            dtype = torch.float16 if str(settings.rerank_dtype).lower() != "fp32" else torch.float32
            _model = CrossEncoder(
                path, max_length=512, device="cpu", model_kwargs={"torch_dtype": dtype}
            )
        except Exception as e:  # noqa: BLE001 - 任何加载异常都降级，绝不让服务崩
            warnings.warn(
                f"[reranker] 模型加载失败，降级为向量余弦置信度：{type(e).__name__}: {e}",
                stacklevel=2,
            )
        return _model


def rerank(query: str, candidates: list[dict]) -> list[dict] | None:
    """对候选法条用 cross-encoder 打分，返回按相关性降序的列表，每项附 rerank_score（sigmoid 0~1）。

    模型不可用时返回 None，调用方据此退化。candidates 每项至少含 {id, text, ...}。
    """
    model = _load()
    if model is None or not candidates:
        return None

    pairs = [(query, c.get("text", "")) for c in candidates]
    try:
        logits = model.predict(pairs, convert_to_numpy=True)
    except Exception as e:  # noqa: BLE001
        warnings.warn(f"[reranker] 推理失败，降级为向量余弦：{e}", stacklevel=2)
        return None

    scores = [_sigmoid(float(s)) for s in logits]
    out = []
    for c, s in zip(candidates, scores, strict=True):
        cc = dict(c)
        cc["rerank_score"] = round(s, 6)
        out.append(cc)
    out.sort(key=lambda x: x["rerank_score"], reverse=True)
    return out


def is_active() -> bool:
    """是否已成功加载 reranker（用于状态展示/哨兵）。"""
    return _load() is not None
