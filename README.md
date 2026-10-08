# 法律知识库问答助手（Hybrid-RAG）

上传/内置法律语料 → **结构化法条分块 → 混合检索（向量 + BM25 + RRF）→ 带可核对出处的回答 + 低置信拒答**，并内嵌**离线评测台**量化检索质量。支持**多模态**：不仅能打字提问，还能上传合同照片 / 法条截图 / PDF（含扫描件）来问，知识库也能直接吃 PDF/扫描件——视觉模型只当"眼睛"读出文字，回流到同一条可溯源链路，答案依旧只在法条里作答、带引用核验。

> 这是 resume-optimizer 的姊妹项目，复用其工程骨架（LLM 连接池封装、结构化输出降级、鉴权/限流、SQLite WAL、CI 思路），把重心从"Agentic RAG + 防简历编造"转向"**检索质量工程 + 引用可信 + 可验证**"——凡是 README 里写出来的数字，都能用仓库内的脚本复现，而不是口头断言。

## 为什么不是"直接问大模型"

直接问 LLM 在法律场景有四个结构性缺陷，本项目逐个用工程手段解决：

| 缺陷 | 本项目的解法 | 可验证点 |
| --- | --- | --- |
| 时效滞后（法条年年改） | 语料可增量重建，不动模型 | `/api/ingest` |
| 编造条号 | 每条引用**代码核验**是否真在检索到的法条里 | citation grounded/unverified |
| 无法溯源 | 答案带逐字法条出处 | 前端 🟢/🟡 标注 |
| 私有语料不覆盖 | metadata 按部/编过滤 | `law_filter` |

配套**低置信拒答**（检索语义置信度低于阈值就不硬答）与**评测台**（recall@k / MRR / 库外误答率），把"它到底准不准"变成能跑、能复现、能防退化的数——详见下方[可验证性工程](#可验证性工程把口号变成可跑可复现的数)。

## 多模态：让系统长出"眼睛"

覆盖两侧——

- **提问侧**：上传合同照片、法条截图或 PDF（含扫描件）来提问，可不填文字直接解析附件作答，也可"文字问题 + 附件"一起给。
- **知识库侧**：`data/corpus` 与上传接口都能直接吃 `.pdf / .docx / 图片`，扫描页自动 OCR 后按条切块入库。

链路是：**先把附件读成纯文本 → 再走和文字提问完全一样的** `retrieve → guardrails → answer → citation` 链路。核心原则：

- **视觉模型只当"眼睛"，绝不当"嘴"**。它只负责逐字转录图中文字；法律判断和作答仍由下游"只依据检索到的法条"的链路完成，并做引用核验。引入看图**不会**破坏"可溯源、不乱编"这个立身之本。
- **省 token / 少调用**：有文字层的 PDF 用 pymupdf 直接抽（离线、免费、确定，零模型调用）；只有空白/扫描页才渲染成图交给视觉模型。逐页判断，混合也支持。
- **可换 provider**：DeepSeek 无视觉模型，故视觉单独配一个 OpenAI 兼容接口，默认阿里通义 `qwen-vl-plus`（`VISION_BASE_URL / VISION_MODEL / VISION_API_KEY`），可换硅基流动 Qwen2.5-VL、OpenAI 等。
- **优雅降级**：没配 `VISION_API_KEY` 时，纯文本问答照常工作，图片/扫描件入口自动提示"未启用"，建库时缺 key 的扫描文件只跳过不炸整库。

新端点：`POST /api/ask/file`（多模态提问，返回带 `input_source` 与 `extracted_preview` 供前端展示"眼睛"读到什么）、`POST /api/ingest/upload`（上传即入库，内容哈希幂等 upsert）。

## 可验证性工程（把口号变成可跑、可复现的数）

上面表格里"它到底准不准"、以及"拒答阈值怎么定的"这类话，凡是写进 README 的数字，这一层都配一条**能在本仓库复现的命令**和一个**防退化的闸门**——全部零 LLM、离线、可进 CI。三块：

**1. 阈值是数据扫出来的，不是拍脑袋。** `eval/threshold_sweep.py` 对每个评测问题跑检索，取"最高向量余弦相似度"分成「应可答」「库外应拒答」两堆，扫出最优切点（最大化 Youden 指数 J=TPR−FPR，再取间距更大的切点）。语料从 12 条扩到 25 条后重扫，暴露了原来的 `0.55` 已经站不住：库外问题撞到的最近邻最高到 **0.593**，可答置信带下沿 **0.558**，两堆交叠，@0.55 会误答 3/8 库外。sweep 定出 `(0.593, 0.623]` 这段"零库外误答带"，据此把阈值钉到 **0.62**（仅牺牲 1 条极简关键词问）。扩语料后要重跑校准——这正是把口头承诺变成可跑脚本的意义。

**2. 评测报告落盘 + 基线回归闸门。** `run_eval.py --save` 把逐条命中/名次/置信度 + 聚合指标写成 JSON；`--baseline <path>` 与钉死的 `eval/baseline.json` 对比，任一项**变差**超容差（recall@k 掉 >0.02、MRR 掉 >0.05、库外误答率升 >0.05）即 `exit 1`。于是"改了分块 / 检索参数 / 阈值会不会偷偷变差"不再靠肉眼看，而是 CI 里一条可跑的断言。（`baseline.json` 提交入库；每次跑生成的 `report.json`/`threshold_report.json` 含时间戳、已进 `.gitignore`。）

**3. 度量函数本身也进单测。** `recommend_threshold`、`regression_check` 是 `eval/metrics.py` 里零依赖纯函数，被 `tests/test_metrics.py` 直接断言（可分/交叠/缺侧/容差内/退化五种情形）——评测的"尺子"本身也被验证，而不是只跑一遍看绿不绿。

当前指标（25 条法 / 3 部法；评测集 29 条可答 + 8 条库外）：

| 指标 | 值 | 怎么复现 |
| --- | --- | --- |
| recall@5 | **1.00** | `python -m eval.run_eval --k 5` |
| MRR | **0.983** | 同上（1 条精确条号问被语义近邻挤到名次 2，诚实反映检索边界） |
| 库外误答率 | **0.00** @阈值0.62 | `python -m eval.threshold_sweep` |
| 阈值哨兵 | **PASS**（误拒 1/29=3.4%≤10%，库外误答 0/8） | 同上，看退出码 |
| 回归闸门 | **PASS / 掉点即 FAIL** | `python -m eval.run_eval --baseline eval/baseline.json` |

```bash
python -m scripts.build_index --rebuild                 # 先建库（零 LLM）
python -m eval.threshold_sweep --save eval/threshold_report.json   # 扫阈值：分布/最优切点/哨兵
python -m eval.run_eval --k 5 --save eval/report.json   # 出指标 + 落报告
python -m eval.run_eval --k 5 --baseline eval/baseline.json        # 防退化闸门
```

**诚实边界**：两堆交叠意味着**不存在"既不误答又不误拒"的完美阈值**，0.62 是在"零库外误答"前提下把误拒压到最低。语料继续扩，最近邻只会更近、交叠更宽——那时单纯挪阈值边际收益递减，真正的解是上 cross-encoder rerank 或换更大 embedding，而不是自欺地找一个"看起来满分"的阈值。这一层的作用不是让数字好看，而是**让数字可信、可追、掉点会被拦**。

## 技术栈

Streamlit · FastAPI · httpx · pydantic-settings · DeepSeek(langchain-openai) · Chroma · sentence-transformers(bge-small-zh) · **rank_bm25 + jieba（混合检索）** · **pymupdf + qwen-vl（多模态：PDF/扫描件→文字）** · python-multipart(上传) · SQLite(WAL) · pytest · ruff · GitHub Actions

## 架构与数据流

```
app.py (Streamlit) ──httpx──▶ api/main.py (FastAPI)
   /api/ingest  → rag/ingest.build_index → chunker(按条) → vectorstore(Chroma单库+metadata) + bm25_index.json
   /api/ask     → rag/retriever.retrieve(向量+BM25+RRF)
   /api/ask/file     ┐                         多模态提问/入库先"读成文字"
   /api/ingest/upload┘ → multimodal/parsers(+vision：图片/扫描PDF→OCR) → 得到纯文本
                        提问：文本并入 _run_qa，走与 /api/ask 相同的↓
                        入库：落到 corpus 目录后 build_index(幂等 upsert)
                 → agents/guardrails.should_refuse?  → 拒答
                 → agents/answer.answer_question(仅依据检索法条)
                 → agents/citation.verify_citations(代码核对引用)
                 → storage/database.save_history
```

## 目录

```
core/      config(阈值/模型/鉴权) · llm(连接池+超时+重试, 复用)
rag/       chunker(法条分块) · vectorstore(共享 collection) · retriever(混合检索) · ingest(建库, 含PDF/扫描件)
multimodal/ vision(视觉模型读图OCR) · parsers(按类型分发/文本层PDF/扫描件检测, 惰性调用)
agents/    answer(结构化作答) · citation(引用核验) · guardrails(拒答) · llm_utils(复用)
storage/   database(SQLite WAL + 看板聚合)
eval/      dataset(29+8 ground-truth) · metrics(recall@k/MRR/阈值推荐/回归检查) · threshold_sweep(扫阈值) · run_eval(报告+基线闸门) · baseline.json(钉死参照)
api/       main(端点 + 鉴权 + 限流 + 多模态上传)
scripts/   build_index(CLI 建库)
data/corpus 示例法条（民法典/劳动法/劳动合同法节选，共 25 条 / 3 部法）
tests/     chunker/citation/guardrails/metrics/multimodal 纯逻辑用例
```

## 快速开始

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env                 # 填 DEEPSEEK_API_KEY(作答必需)；VISION_API_KEY(看图/扫描件选填)

python -m scripts.build_index        # 建向量库 + BM25 索引（首次会下载 embedding 模型）
uvicorn api.main:app --reload        # 后端 (终端1)
streamlit run app.py                 # 前端 (终端2)

pytest tests/                        # 纯逻辑测试（含 metrics 阈值/回归函数单测）
python -m eval.threshold_sweep       # 扫拒答阈值：可答/库外余弦分布 + 最优切点 + 哨兵退出码
python -m eval.run_eval --k 5 --baseline eval/baseline.json  # 离线评测 + 防退化闸门（需先建库，检索零 LLM）
```

## 关键设计（相对基础 RAG 进阶处）

- **结构化分块**：以"条"为检索单元 + 编/章 metadata，替代按字数乱切。
- **混合检索**：向量补语义、BM25 补精确术语/条号，RRF 融合两路排名。
- **拒答置信度=最高向量余弦相似度（语义门）**：不是归一化 RRF！RRF 对知识库外查询照样接近 1.0（两路都返回最近邻），拿它当拒答信号会失效——这个坑是**评测台**先抓出来的（库外误答率一度 1.00），改用余弦相似度语义门后，阈值由 `eval.threshold_sweep` 扫定（当前语料下可答带下沿 0.558、库外天花板 0.593，钉 0.62 使库外误答=0）。扩语料后交叠会变宽，需重跑 sweep 校准。
- **每个数字都可复现、掉点会被拦**：README 里的 recall@k/MRR/误答率/阈值都不是口头断言——`threshold_sweep` 复现阈值、`run_eval --save` 落报告、`run_eval --baseline` 与钉死的 `eval/baseline.json` 比、退化超容差即 `exit 1`；纯函数 `recommend_threshold`/`regression_check` 还进了单测。详见上方[可验证性工程](#可验证性工程把口号变成可跑可复现的数)。
- **多模态只当"眼睛"**：视觉模型仅转录图片/扫描件文字，文本层 PDF 用 pymupdf 免费直抽；读出的文字回流到同一条 grounding 链路，作答仍只依据检索法条并核验引用——看图不破坏"不乱编"。
- **引用代码核验**：迁移自 resume-optimizer 的铁律——绝不盲信模型给的引用。
- **降级**：BM25 索引缺失自动退回纯向量；缺 VISION_API_KEY 时扫描文件跳过不炸库；历史写失败静默不阻断主链路。

## 环境变量（节选）

`EMBEDDING_MODEL · CHROMA_PERSIST_DIR/COLLECTION · BM25_INDEX_PATH · VECTOR_TOP_K/BM25_TOP_K/RRF_K/FINAL_TOP_K · REFUSE_MIN_SCORE · DEEPSEEK_API_KEY · VISION_API_KEY/VISION_BASE_URL/VISION_MODEL · PDF_SCANNED_MIN_CHARS_PER_PAGE · APP_PASSWORDS · RATE_LIMIT_ENABLED`（详见 `.env.example`）

## 边界（诚实）

不做跨多部法的综合推理/法律意见——那是下一步接 LangGraph 多跳检索的事。本项目聚焦"准确定位现有法条 + 出处可核对 + 拒答兜底"。

多模态也不是银弹：OCR/视觉模型会读错**手写、复杂多栏排版、密集表格**，而错误转录会原样进检索（garbage-in 照样 garbage-out）；视觉走**独立联网付费**的 provider，多一层 key、延迟与成本；并且答案仍"只依据知识库法条"，所以**只出现在上传附件里、语料里没有的条款，会被判"未覆盖"而拒答**，不是去解读附件本身——对上传文档做跨文档分析是后续增量。

## 迭代路线

Phase 3 完成混合检索 + 评测；Phase 4 完成多模态（提问侧 + 入库侧的图片/PDF/扫描件，视觉模型只当 OCR "眼睛"）；Phase 5 完成**可验证性工程**（评测集扩到 29+8、`threshold_sweep` 把阈值从口头断言变成分布扫描、`run_eval --baseline` 加防退化回归闸门、metrics 纯函数进单测）。下一步：cross-encoder rerank / 更大 embedding（语料变密后语义门交叠会加宽，比继续挪阈值更治本）、查询改写/多跳、对上传附件本身的跨文档分析、评测集再扩到 50 条、公网化（鉴权+限流已在代码里，默认关闭）。
