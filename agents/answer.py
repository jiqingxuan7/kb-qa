"""答案生成：严格基于检索到的法条作答，每条论点要求逐字摘录出处。

设计要点：
- 只允许依据【参考法条】作答；信息不足就明确说"未覆盖"，不编。
- 输出结构化 JSON（走 llm_utils.structured_invoke，因为 DeepSeek 不支持
  with_structured_output）。
- 返回后由 citation.verify_citations 用代码核对每条引用是否真在检索结果里。
"""

from pydantic import BaseModel, Field

from agents.citation import verify_citations
from agents.llm_utils import structured_invoke
from core.config import settings

_MAX_CTX = 8000  # 进 prompt 的法条上下文长度上限


class AnswerCitation(BaseModel):
    law: str = Field(default="", description="引用的法名，如 民法典")
    article: str = Field(default="", description="条号，如 第五百八十五条")
    quote: str = Field(default="", description="所依据法条的逐字片段（从参考文本原样复制）")


class AnswerSchema(BaseModel):
    answer: str = Field(description="基于参考法条的简明回答；若参考文本不足以回答，直接写'知识库未覆盖'")
    insufficient: bool = Field(default=False, description="参考法条是否不足以回答")
    citations: list[AnswerCitation] = Field(default_factory=list, description="每条论点的原文依据")


def build_context(chunks: list[dict]) -> str:
    """把检索到的法条拼成带编号的参考文本（保留 法名/章/条 定位信息）。"""
    parts = []
    used = 0
    for i, c in enumerate(chunks, start=1):
        block = f"[{i}] {c['text']}"
        used += len(block)
        if used > _MAX_CTX:
            parts.append(f"[{i}]（后续法条因长度上限省略）")
            break
        parts.append(block)
    return "\n\n".join(parts)


_ANSWER_PROMPT = """你是一名严谨的法律知识助手。请**只依据**下面提供的【参考法条】回答用户问题。

硬性要求：
- 不得引入参考法条之外的任何法律结论、条号或数字；参考法条不足以回答时，
  令 insufficient=true 并在 answer 写明"知识库未覆盖"。
- answer 用通顺中文简明作答（可分点），不要堆砌。
- 每条关键结论都要在 citations 里给出依据：law、article 从参考法条标注中原样填，
  quote 从对应参考法条正文里**逐字复制**一小段（不得改写或拼接不同条文）。
- 宁缺毋滥：没有对应原文依据的结论就不要写进 answer。

必须用 ```json 代码块包裹，严格按以下 schema：
```json
{{"answer": "...", "insufficient": false,
  "citations": [{{"law": "民法典", "article": "第五百八十五条", "quote": "逐字片段"}}]}}
```
只输出一个 json 代码块，不要任何解释。

【问题】
{question}

【参考法条】
{context}"""


def answer_question(question: str, chunks: list[dict]) -> dict:
    """生成答案 + 代码核验过的引用。返回 {answer, insufficient, citations(带status)}。"""
    context = build_context(chunks)
    result = structured_invoke(
        _ANSWER_PROMPT.format(question=question[: settings.max_query_chars], context=context),
        AnswerSchema,
        temperature=0.2,
    )
    citations = [c.model_dump() for c in result.citations]
    verified = verify_citations(citations, chunks)
    return {
        "answer": result.answer,
        "insufficient": result.insufficient,
        "citations": verified,
    }
