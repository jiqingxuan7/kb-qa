"""低置信拒答：检索质量不够就别硬答。

直接问大模型的隐患是"没依据也编"。置信度来自检索链路，但**信号数值域随 rerank 是否
可用而不同**，所以阈值必须按来源分开：

- rerank 启用（正常路径）：confidence = 最高 cross-encoder 真相关分（sigmoid 0~1，
  可答集中在 0.66~0.73）→ 用 settings.refuse_min_score（默认 0.66）。
- rerank 不可用（降级路径）：confidence = 最高向量余弦。全文语料下余弦分布整体上移
  （库外最高可到 0.818），必须改用更高的 settings.refuse_min_score_cosine（默认 0.82），
  否则降级时库外问题会被大量放行——这个坑正是把阈值按来源拆开的原因。

早期版本误用 RRF 融合名次当置信度：RRF 对库外查询也接近 1.0（向量层总能返回最近邻），
导致拒答从不触发，是评测集（eval/）先抓出来的。阈值不是拍脑袋：跑
`python -m eval.threshold_sweep` 扫可答/库外两堆分布定出，换 embedding / 大改语料后要重扫。

兼容性：retrieval 未带 confidence_source 时默认按 rerank 源处理（旧调用方/单测不受影响）。
"""

from core.config import settings


def should_refuse(retrieval: dict) -> tuple[bool, str]:
    """返回 (是否拒答, 原因)。按置信度来源选阈值，避免降级路径拒答失效。"""
    chunks = retrieval.get("chunks") or []
    confidence = retrieval.get("confidence", 0.0)
    if not chunks:
        return True, "未检索到任何相关法条"

    source = retrieval.get("confidence_source", "rerank")
    threshold = (settings.refuse_min_score_cosine if source == "cosine"
                 else settings.refuse_min_score)
    if confidence < threshold:
        return True, f"检索置信度过低（{source} 域 {confidence:.2f} < {threshold}）"
    return False, ""


def refusal_message(reason: str) -> dict:
    return {
        "answer": (
            "抱歉，当前知识库中没有覆盖与该问题足够相关的法律条文，"
            "为避免误导我不作推测性回答。请尝试补充关键词，或确认该领域是否已收录进知识库。"
        ),
        "refused": True,
        "reason": reason,
        "citations": [],
    }
