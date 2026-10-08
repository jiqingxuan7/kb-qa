"""引用可核对：把从 resume-optimizer 迁移过来的"绝不盲信模型给的引用"落到通用问答。

模型会为答案的每条论点摘出它依据的法条原文；随后**代码核验**这段引用是否真在
本次检索到的某条 chunk 里（空白归一化子串匹配）。核得上 → grounded（并纠正/补全
它到底出自哪部哪条）；核不上 → unverified，交人工确认。核对对象从"简历原文"换成
"检索到的法条 chunk"，思路一致。
"""

import re

_WS_RE = re.compile(r"\s+")


def _norm(s: str) -> str:
    """折叠所有空白——容忍原文里的空格/换行差异，做逐字（非空白）核对。"""
    return _WS_RE.sub("", s or "")


def verify_quote(quote: str, chunks: list[dict]) -> dict:
    """核对一条引用是否真在给定检索结果集中。

    返回 {status: grounded|unverified, matched: {law,article} | None}
    空引用视为无出处（这里归 unverified，由上层决定是否标 advisory）。
    """
    q = _norm(quote)
    if not q:
        return {"status": "unverified", "matched": None}
    for c in chunks:
        if q in _norm(c.get("text", "")):
            return {"status": "grounded", "matched": {"law": c.get("law", ""), "article": c.get("article", "")}}
    return {"status": "unverified", "matched": None}


def verify_citations(citations: list[dict], chunks: list[dict]) -> list[dict]:
    """批量核验答案里的引用，逐条补上 status 与真正命中的法条出处。"""
    out = []
    for c in citations:
        res = verify_quote(c.get("quote", ""), chunks)
        matched = res["matched"] or {}
        out.append(
            {
                "law": c.get("law", "") or matched.get("law", ""),
                "article": c.get("article", "") or matched.get("article", ""),
                "quote": c.get("quote", ""),
                "status": res["status"],
            }
        )
    return out


def grounding_rate(citations: list[dict]) -> float | None:
    """grounded 引用占比（答案忠实度的一个代理指标）。无引用返回 None。"""
    if not citations:
        return None
    grounded = sum(1 for c in citations if c.get("status") == "grounded")
    return round(grounded / len(citations), 3)
