"""问题优化：规则诊断 + LLM 改写，帮非专业用户把口语问法转成可检索的法律问法。

双保险设计：
- 规则层（零依赖、永远可用）：诊断问题质量，并从实测问法清单里找同主题参考问法。
  这些参考问法都经过本地检索实测（置信度 ≥ 阈值），是"别人都这么问"的可靠示范。
- LLM 层（有 DEEPSEEK_API_KEY 时）：把原问题改写成规范、具体、可检索的法律问法。
  LLM 失败 / 无 key 时自动降级，只返回规则层结果——服务不崩，零 key 也能用。

核心洞察（来自项目反复验证）：置信度由"问法"决定，不由附件内容决定。
"这份合同有什么问题"是库外大白话（~0.55 被拒），而"两年期限劳动合同约定六个月
试用期合法吗"稳定 0.73。本模块就是把前者引导成后者。
"""

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from core.config import settings

_EXAMPLES_PATH = Path("data/examples.json")

# 法律主题词 → 用于匹配参考问法。命中越多，参考问法越相关。
_TOPIC_WORDS = (
    "试用期", "工资", "违约金", "加班", "经济补偿", "双倍工资", "劳动合同", "工伤", "社保",
    "消费者", "三倍赔偿", "退货", "欺诈", "酒驾", "醉驾", "饮酒", "驾驶", "交通", "事故",
    "正当防卫", "刑事", "股东", "公司",     "合同", "违约", "民法典", "离婚", "继承", "婚姻",
    "房产", "租赁", "押金", "侵权", "赔偿", "担保", "身份证", "试用期工资", "最低工资",
    "加班费", "诈骗", "故意伤害", "专利", "著作权", "行政处罚", "定金", "解除",
    "逃逸", "会计账簿", "表决权", "虚假宣传", "运费", "法定继承",
)

# 笼统问法标志：出现这些且问题很短/无具体要素时，检索分会被拉低。
_VAGUE_MARKERS = ("有什么问题", "有哪些问题", "怎么办", "怎么弄", "合法吗", "违法吗",
                  "能告吗", "算不算", "合理吗", "帮帮我", "看一下", "分析一下", "看看")

# 情绪化 / 非法律表述：建议改成客观的法律要件描述。
_COLLOQUIAL = ("坑", "骗", "黑心", "太狠", "恶心", "离谱", "坑人", "霸王",
               "行不行", "行吗", "可以不", "咋办", "咋整")


class Issue(BaseModel):
    code: str = Field(description="诊断码，供前端/测试稳定判断")
    message: str = Field(description="给人看的诊断说明")


class RewriteResult(BaseModel):
    original: str
    rewritten: str = Field(default="", description="优化后问法；降级时可能为空")
    needs_improvement: bool
    issues: list[Issue] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list, description="同主题的实测高置信参考问法")
    source: str = Field(description="改写来源：llm / rule / none")


def diagnose(question: str) -> list[Issue]:
    """纯规则诊断问题质量（零 LLM、零网络，可在 CI 直接测）。"""
    q = question.strip()
    issues: list[Issue] = []
    if len(q) < 8:
        issues.append(Issue(code="too_short", message="问题太短，缺少具体情形（时间、金额、行为、主体），检索难以定位法条。"))
    has_topic = any(w in q for w in _TOPIC_WORDS)
    has_article = "条" in q and any(c.isdigit() for c in q)
    # 具体要素 = 阿拉伯数字 / 中文数字 / 金额单位。中文数字要认，否则"两年六个月"被当笼统。
    has_number = any(c.isdigit() for c in q) or any(
        c in q for c in "一二三四五六七八九十百千万两三俩〇零"
    ) or any(u in q for u in "元万块个月年天")
    # 判"笼统"要看有没有具体要素（主题词 + 数字/金额）。
    # "两年期限劳动合同约定六个月试用期合法吗"含主题词+数字，虽带"合法吗"但很精准，不能误伤。
    has_detail = (has_topic and has_number) or has_article
    vague_hit = any(m in q for m in _VAGUE_MARKERS)
    if vague_hit and not has_detail:
        issues.append(Issue(code="vague", message="问法笼统。补上具体场景再问（如合同期限、约定内容），置信度会明显提高。"))
    if not has_topic and not has_article:
        issues.append(Issue(code="no_topic", message="未识别到明确的法律主题或法条号。请说明涉及哪类法律问题（劳动、消费、交通、刑事等）。"))
    if any(w in q for w in _COLLOQUIAL):
        issues.append(Issue(code="colloquial", message="口语化表述建议改成客观描述，例如把'太坑了'换成具体条款内容。"))
    return issues


def _load_references(question: str, limit: int = 2) -> list[str]:
    """从 data/examples.json 挑同主题、且端到端验证可答的问法。文件缺失时静默返回空。"""
    try:
        data = json.loads(_EXAMPLES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = data.get("items") or []
    scored = []
    for it in items:
        # 只推荐端到端验证过（检索→作答→引用核验）的问法；旧清单无此字段视为未验证。
        if not it.get("verified_answerable"):
            continue
        text = it.get("question") or ""
        overlap = sum(1 for w in _TOPIC_WORDS if w in question and w in text)
        if overlap:
            scored.append((overlap, text))
    scored.sort(key=lambda x: -x[0])
    return [text for _, text in scored[:limit]]


_LLM_PROMPT = """你是法律问答系统的查询优化器。把用户的口语问题改写成一条规范、具体、可检索的法律问题。

要求：
- 保留用户的真实意图和关键事实（时间、金额、行为、主体），不要臆造事实。
- 补足问法要素：谁 + 做了什么 + 争议点 + 想知道什么（如"是否合法/能主张多少/承担什么责任"）。
- 严禁引入原话未出现的领域、主体类型、时间、金额、数量。例如用户只说"公司太坑了"，不得自行补成"劳动权益"；用户没说金额，不得写出具体数额。
- 关键事实缺失时用中性措辞（如"相关约定""相应责任"），不要替用户假定具体事实。
- 不要编造具体法条号；只有用户原话里已有的条号才保留。
- 输出前自检：改写句里的每个具体名词和数字都能在原话中找到依据，否则删掉。
- 只输出改写后的问题文本，一行，不要引号、不要解释、不要 Markdown。

用户原问题：{question}

改写后的问题："""


# prompt 是软约束，这里加一层代码硬校验：改写后出现了原话完全没有的领域词或数字，
# 判定为模型臆造，拒绝该改写并降级为"规则诊断 + 参考问法"。
_DOMAIN_HINTS = {
    "劳动": ("劳动", "工资", "加班", "试用期", "社保", "工伤", "老板", "员工", "用人单位", "劳动者", "经济补偿", "双倍工资"),
    "消费者": ("消费", "网购", "退货", "欺诈", "三倍赔偿"),
    "刑事": ("刑事", "犯罪", "酒驾", "醉驾", "正当防卫", "判刑", "坐牢"),
    "交通": ("交通", "机动车", "驾驶", "事故"),
    "婚姻": ("婚姻", "离婚", "结婚", "夫妻"),
    "继承": ("继承", "遗产", "遗嘱"),
    "房产": ("房产", "租房", "租赁", "押金", "房屋"),
    "公司": ("公司", "股东", "股权", "章程"),
}


def _introduces_unseen_facts(original: str, candidate: str) -> bool:
    """改写引入了原话完全没有的领域或阿拉伯数字 → 不采纳。"""
    for domain, hints in _DOMAIN_HINTS.items():
        if domain in candidate and not any(h in original for h in hints):
            return True
    if set(re.findall(r"\d+", candidate)) - set(re.findall(r"\d+", original)):
        return True
    return False


def rewrite(question: str, *, use_llm: bool = True) -> RewriteResult:
    """诊断 + 改写。规则层必跑；LLM 层有 key 且未禁用时才尝试，失败自动降级。"""
    issues = diagnose(question)
    refs = _load_references(question)
    needs = bool(issues)

    # 问题质量已经不错时不必改写，省一次 LLM 调用。
    if not needs:
        return RewriteResult(original=question, rewritten=question,
                             needs_improvement=False, issues=[], references=refs, source="none")

    rewritten = ""
    source = "rule"
    if use_llm and settings.deepseek_api_key:
        try:
            from core.llm import get_llm  # 惰性导入：无 key / 测试环境不触发 langchain 依赖

            raw = get_llm(temperature=0).invoke(_LLM_PROMPT.format(question=question)).content
            candidate = (raw or "").strip().strip('"').strip("'").splitlines()[0].strip()
            # 基本护栏：非空、不能比原问题短太多、不能臆造原话没有的领域/数字。
            if (candidate and len(candidate) >= max(8, len(question) // 2)
                    and not _introduces_unseen_facts(question, candidate)):
                rewritten = candidate
                source = "llm"
        except Exception:
            rewritten = ""  # 降级：只用规则诊断 + 参考问法

    return RewriteResult(original=question, rewritten=rewritten,
                         needs_improvement=True, issues=issues,
                         references=refs, source=source)
