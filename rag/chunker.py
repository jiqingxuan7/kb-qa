"""法条结构化分块：以"条"为最小检索单元，父级保留 编/章/节 作 metadata。

为什么按"条"切：一条法条自包含、语义纯净、天然可逐字引用——检索"违约金上限"
直接命中具体条文，而不是整篇章节；条号是精确匹配信号，配合 metadata 可按
"只查民法典合同编"过滤。这替代 resume-optimizer 里简历专用的 chunk_resume。
"""

import hashlib
import re

# 章/节/编 级标题：形如「第一章　一般规定」「第二编 合同」。不含"条"。
_HEADING_RE = re.compile(r"^第[一二三四五六七八九十百千零〇0-9]+[编章节]\s*\S*")
# 条 级起始：形如「第五百八十五条　当事人可以约定...」
# 兼容「第X条之N」增补条款（如刑法「第一百三十三条之一」）：N 属于条号的一部分，
# 不能被拦腰截断成「第一百三十三条」+ 正文「之一…」，否则条号标注错误、逐字引用对不上。
_NUM = r"[一二三四五六七八九十百千零〇0-9]+"
_ARTICLE_RE = re.compile(rf"^(第{_NUM}条(?:之{_NUM})?)\s*(.*)")


def _article_id(law: str, article: str, body: str) -> str:
    """内容哈希做稳定 id：同一条法条重复摄取幂等（upsert 覆盖，不产生副本）。"""
    src = f"{law}|{article}|{body}"
    return hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]


def chunk_legal(text: str, law_name: str) -> list[dict]:
    """把一部法律/法规的纯文本切成"条"级 chunk 列表。

    返回每项：{id, text, law, chapter, article}
      - text 保留"法名 + 条号 + 正文"，使 embedding 与逐字引用都含可定位信息
      - chapter 为该条所处的最近 编/章/节 标题（可能为空字符串）
    检测不到任何"条"时，退化为按空行分段兜底，保证不丢内容。
    """
    records: list[dict] = []
    current_chapter = ""
    pending_article = None  # {"article", "lines":[]}

    def flush():
        nonlocal pending_article
        if pending_article is None:
            return
        body = " ".join(pending_article["lines"]).strip()
        if not body:
            pending_article = None
            return
        article = pending_article["article"]
        chunk_text = f"{law_name}｜{current_chapter}｜{article}　{body}" if current_chapter \
            else f"{law_name}｜{article}　{body}"
        records.append(
            {
                "id": _article_id(law_name, article, body),
                "text": chunk_text,
                "law": law_name,
                "chapter": current_chapter,
                "article": article,
            }
        )
        pending_article = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_art = _ARTICLE_RE.match(line)
        if m_art:
            flush()  # 上一条收尾
            pending_article = {"article": m_art.group(1), "lines": [m_art.group(2).strip()]}
            continue
        if _HEADING_RE.match(line) and not _ARTICLE_RE.match(line):
            flush()
            current_chapter = line
            continue
        # 普通正文行：归入当前条；若还没有当前条（文件开头导语、或被章节标题
        # 隔开的节前说明文字），直接丢弃——这些无"条号"的文本不可被逐字引用，
        # 留着只会污染检索，故不生成"第0条(说明)"垃圾分块。
        if pending_article is None:
            continue
        else:
            pending_article["lines"].append(line)
    flush()

    if records:
        return records

    # 兜底：没有任何"条"结构 → 按空行分段
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for i, p in enumerate(paras):
        records.append(
            {
                "id": _article_id(law_name, f"段落{i}", p),
                "text": f"{law_name}｜段落{i}｜{p}",
                "law": law_name,
                "chapter": "",
                "article": f"段落{i}",
            }
        )
    return records
