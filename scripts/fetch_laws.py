"""把 Wikisource 的 HTML 抓取结果清洗成项目语料格式（章标题 + 「第X条　正文」）。

用法：先手工 curl 抓 HTML 到 data/_scratch/<key>.html（见 LICENSE 来源说明），
再 `python -m scripts.fetch_laws` 清洗输出。抓取与清洗分离，避免脚本依赖网络。

清洗规则：
- <h2>/<h3> 作为章标题（保留「第一章　总则」格式）
- <p> 里以 <b>第X条</b> 开头的作为新条文起点，续行（如「（一）…」）并入当前条
- 去掉脚注上标、缩进 span、wiki 编辑痕迹
"""

import html
import re
from pathlib import Path

SCRATCH = Path("data/_scratch")
CORPUS = Path("data/corpus")

# key -> 语料文件名（与 law 名一致，chunker 用文件名当法名）
LAWS = {
    "xzcf": "行政处罚法",
    "zl": "专利法",
    "zzq": "著作权法",
}

_TAG = re.compile(r"<[^>]+>")
_ART = re.compile(r"<b[^>]*>(第[一二三四五六七八九十百千零〇0-9]+条(?:之[一二三四五六七八九十]+)?)</b>\s*(.*)", re.S)
_HEAD = re.compile(r"<h[23][^>]*>(.*?)</h[23]>", re.S)


def _clean(s: str) -> str:
    s = _TAG.sub("", s)
    s = html.unescape(s)
    s = s.replace("\u3000", " ").replace("\xa0", " ")
    # 去脚注上标数字（Wikisource 常见 [1] 之类）
    s = re.sub(r"\[\d+\]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def convert(key: str, law: str) -> str:
    raw = (SCRATCH / f"{key}.html").read_text(encoding="utf-8")
    lines: list[str] = []
    cur: str | None = None

    def flush() -> None:
        nonlocal cur
        if cur:
            lines.append(cur)
            cur = None

    # 按块处理：章标题或段落
    for m in re.finditer(r"<h[23][^>]*>.*?</h[23]>|<p[^>]*>.*?</p>", raw, re.S):
        block = m.group(0)
        hm = _HEAD.match(block)
        if hm:
            title = _clean(hm.group(1))
            if title and re.match(r"^第[一二三四五六七八九十百千]+[章节编]", title):
                flush()
                lines.append("")
                lines.append(title)
            continue
        pm = re.match(r"<p[^>]*>(.*)</p>", block, re.S)
        if not pm:
            continue
        inner = pm.group(1)
        am = _ART.search(inner)
        if am:
            flush()
            body = _clean(am.group(2))
            cur = f"{am.group(1)}　{body}" if body else am.group(1)
        elif cur is not None:
            cont = _clean(inner)
            if cont:
                cur += cont  # 续行（款项）直接拼接，与现有语料一致

    flush()
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    for key, law in LAWS.items():
        try:
            text = convert(key, law)
        except FileNotFoundError:
            print(f"跳过 {law}：缺少 {SCRATCH / (key + '.html')}")
            continue
        n = len(re.findall(r"^第[一二三四五六七八九十百千]+条", text, re.M))
        out = CORPUS / f"{law}.txt"
        out.write_text(text, encoding="utf-8")
        print(f"{law}: {n} 条 -> {out}")


if __name__ == "__main__":
    main()
