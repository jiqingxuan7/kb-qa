"""低置信拒答：检索质量不够就别硬答。

直接问大模型的隐患是"没依据也编"。这里用检索到的**最高向量余弦相似度**（语义相关性）
当置信度：无命中、或最高余弦分低于阈值 → 判定"知识库未覆盖"，不进生成，返回明确拒答。

注：早期版本误用 RRF 融合名次当置信度——但 RRF 衡量的是两路检索是否都把它排第一
（一致性），对知识库外查询照样接近 1.0（向量层总能返回一个最近邻），导致拒答从不触发。
评测集（eval/）暴露了这点，遂改用语义更贴切的余弦相似度。阈值不是拍脑袋：跑
`python -m eval.threshold_sweep` 在评测集上扫可答/库外两堆的余弦分布，取"零库外误答带"
定出并随语料更新（当前 0.62，见 config.refuse_min_score 与 eval/threshold_report.json）。
"""

from core.config import settings


def should_refuse(retrieval: dict) -> tuple[bool, str]:
    """返回 (是否拒答, 原因)。"""
    chunks = retrieval.get("chunks") or []
    confidence = retrieval.get("confidence", 0.0)
    if not chunks:
        return True, "未检索到任何相关法条"
    if confidence < settings.refuse_min_score:
        return True, f"检索置信度过低（{confidence:.2f} < {settings.refuse_min_score}）"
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
