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

## 输入辅助：让非专业用户也能问出高置信问题

置信度由**问法**主导（"这份合同有什么问题"≈0.55 被拒，"两年合同试用期六个月合法吗"≈0.73 作答），所以前端加了两处引导，都不改变后端检索链路：

- **问题优化**（`POST /api/rewrite`）：规则层零依赖诊断问题质量（笼统/过短/口语化/缺主题），并从 `data/examples.json` 召回同主题、**端到端验证可答**的问法作参考；配了 `DEEPSEEK_API_KEY` 时再由 LLM 把口语问法改写成规范法律问法。prompt 禁止臆造领域/主体/时间/金额，代码层再兜一道：改写里出现原话没有的领域词或数字就拒绝、降级为"诊断 + 参考问法"。无 key、LLM 失败同样降级；结果缓存 60s，避免 rerun 反复烧 token。前端展示诊断与建议，用户点"采用"才回填——**不擅自替用户改问题**。
- **语音输入**：前端用浏览器 Web Speech API 直接识别中文（`zh-CN`），识别结果经 URL 参数回填问题框，零后端依赖、零 key。识别后自动拉起问题优化建议（采用与否仍由用户决定）；长文本截断显示、可中途停止、非 HTTPS/非 localhost 前置提示。语音脚本通过 `st.html(unsafe_allow_javascript=True)` 直接运行在主文档（不用 iframe——真实浏览器实测 iframe sandbox 缺少 `allow-top-navigation`，识别脚本改父页面 URL 会抛 `SecurityError`，回填从未真正生效）；依赖下限 `>=1.56,<2`。
- **登录注册与角色权限**：首次启动按 `.env` 的 `ADMIN_USERNAME/ADMIN_PASSWORD` 幂等创建管理员；注册接口（`POST /api/auth/register`）只能创建普通用户，请求体里塞 `role=admin` 也无效。登录（`POST /api/auth/login`）返回会话 token，前端所有 GET/POST 统一带 `X-Auth-Token`；401 提示重新登录。**管理员**可建库/上传入库（`/api/ingest*`，服务端 `require_admin` 兜底）；**普通用户**可提问、看历史与看板，看不到也调不动知识库管理。旧 `APP_PASSWORDS` 白名单 token 仍兼容为管理员。部署公网前务必改掉默认密码 `admin123`。

**实测结论（2026-11-26）**：`/api/rewrite` 接真实 DeepSeek 跑 5 类问题全部返回，耗时 0.7–1.3s，改写后再诊断全部收敛；清晰问法不调用 LLM。三组问法的改写前后对比：口语问法 `0.531（拒）→ 0.720`、情绪化问法 `0.551（拒）→ 0.709（可答）`、原本可答的 `0.690 → 0.719`。可见改写确实抬高检索置信度，但**检索过关 ≠ 最终作答**：第一条仍被第二道 `insufficient` 拦下（LLM 判定参考法条不足），此时 API 会返回明确 `reason` 并把历史如实记为拒答。常见问法清单已从 10 条扩到 29 条，每条都经过"检索 → 作答 → 引用核验"端到端验证；另有 2 条（年休假报酬、租房押金）虽然检索分过阈值，但 LLM 判定参考法条不足，被主动剔除——避免拿"看着能答、实际答不出"的问法做示范。

## 可验证性工程（把口号变成可跑、可复现的数）

上面表格里"它到底准不准"、以及"拒答阈值怎么定的"这类话，凡是写进 README 的数字，这一层都配一条**能在本仓库复现的命令**和一个**防退化的闸门**——全部零 LLM、离线、可进 CI。三块：

**1. 阈值是数据扫出来的，不是拍脑袋。** `eval/threshold_sweep.py` 对每个评测问题跑检索，取"最高向量余弦相似度"分成「应可答」「库外应拒答」两堆，扫出最优切点（最大化 Youden 指数 J=TPR−FPR，再取间距更大的切点）。语料从 12 条扩到 25 条后重扫，暴露了原来的 `0.55` 已经站不住：库外问题撞到的最近邻最高到 **0.593**，可答置信带下沿 **0.558**，两堆交叠，@0.55 会误答 3/8 库外。sweep 定出 `(0.593, 0.623]` 这段"零库外误答带"，据此把阈值钉到 **0.62**（仅牺牲 1 条极简关键词问）。扩语料后要重跑校准——这正是把口头承诺变成可跑脚本的意义。后又把语料扩到 71 条/7 部法重扫，0.62 仍是"零库外误答带"切点（库外天花板升至 0.618，仅牺牲 1/66 可答），印证阈值随语料更新的设计。**但把 7 部法进一步换成全文（2421 条）后，向量空间急剧变密，库外天花板冲到 0.818，0.62 直接失效（库外误答 4/8）——此时单纯挪阈值救不了（要提到 0.823 才能零误答，却误拒大量可答）。这恰恰证明"阈值不是终点"，引入 cross-encoder rerank 才是治本——该优化现已落地：bge-reranker-v2-m3 本地化（ModelScope 下载 2.2G），对融合后 top-20 重排，置信度改用 rerank 真相关分，库外天花板压到 0.709、gap 从 -0.200 收窄到 -0.048，库外误答率从 0.50 降到 0.125（阈值 0.66、零可答误拒），见下方指标表与关键设计③。**

**2. 评测报告落盘 + 基线回归闸门。** `run_eval.py --save` 把逐条命中/名次/置信度 + 聚合指标写成 JSON；`--baseline <path>` 与钉死的 `eval/baseline.json` 对比，任一项**变差**超容差（recall@k 掉 >0.02、MRR 掉 >0.05、库外误答率升 >0.05）即 `exit 1`。于是"改了分块 / 检索参数 / 阈值会不会偷偷变差"不再靠肉眼看，而是 CI 里一条可跑的断言。（`baseline.json` 提交入库；每次跑生成的 `report.json`/`threshold_report.json` 含时间戳、已进 `.gitignore`。）

**3. 度量函数本身也进单测。** `recommend_threshold`、`regression_check` 是 `eval/metrics.py` 里零依赖纯函数，被 `tests/test_metrics.py` 直接断言（可分/交叠/缺侧/容差内/退化五种情形）——评测的"尺子"本身也被验证，而不是只跑一遍看绿不绿。

当前指标（2656 条法条全文 / 10 部法；评测集 78 条可答 + 8 条库外；已启用本地 cross-encoder rerank）：

| 指标 | 值 | 怎么复现 |
| --- | --- | --- |
| recall@5 | **0.987**（rerank 前 0.955） | `python -m eval.run_eval --k 5` |
| MRR | **0.936**（rerank 前 0.854） | 同上（rerank 把答非所问的近邻条款压到名次后，正确条文更靠前） |
| 库外误答率 | **0.125**（1/8）@阈值 0.66（rerank 前 0.50@0.62） | `python -m eval.threshold_sweep` |
| 阈值哨兵 | **当前配置 FAIL（1/8 误答，属已记录的权衡）**；把阈值上提到 0.714 可 PASS（库外零误答，代价误拒 5 道可答） | `python -m eval.threshold_sweep`；详细分布见 `eval/threshold_report_rerank.json` 的 `sentinel_pass` |
| 回归闸门 | **PASS / 掉点即 FAIL** | `python -m eval.run_eval --baseline eval/baseline.json` |

> 注：第二批语料（+235 条 / +3 部法）与评测集（+12 可答）加入后已**重扫阈值、重钉基线**：78 题 recall@5=0.987、MRR=0.936、库外误答仍 1/8，阈值分布几乎不变（可答下沿 0.6606、库外最高 0.7086、gap=-0.048）。这印证了"扩高频法域不必然导致阈值失效"——前提是评测集同步更新且 rerank 信号稳定。

> 说明：`threshold_sweep` 默认预算是「库外零误答 + 可答误拒率 ≤10%」。当前 rerank 分下 gap=-0.048（可答下沿 0.661、库外最高 0.7086），两类未完全分离，因此 0.66 阈值会有 1 道库外边界题误答，哨兵如实报 FAIL（不是 PASS）。选 0.66 是刻意保「零可答误拒」；要库外零误答就上提 0.71 并接受 5 道误拒。这个取舍是真实的，不掩饰。

> ⚠️ **诚实边界**：导入 7 部法全文（2421 条）后，纯向量余弦门在密度下交叠（gap 曾 -0.200、库外误答 0.50）。治本方案 **cross-encoder rerank** 已落地（bge-reranker-v2-m3 本地化），把 (query,doc) 拼过 BERT 打"真相关"分，拉开两类分布：gap 收窄到 -0.048、库外误答率降到 0.125（默认阈值 0.66、零可答误拒）；若把阈值上提到 **0.714** 可做到**库外零误答**（代价是误拒 5 道本可答的题）。两类分布仍未完美分离，但已从"阈值救命"升级为"rerank 拉开 + 阈值守门"。如需更稳，可换更大 embedding 或扩 rerank 候选 K。

```bash
python -m scripts.build_index --rebuild                 # 先建库（零 LLM）
python -m eval.threshold_sweep --save eval/threshold_report.json   # 扫阈值：分布/最优切点/哨兵
python -m eval.run_eval --k 5 --save eval/report.json   # 出指标 + 落报告
python -m eval.run_eval --k 5 --baseline eval/baseline.json        # 防退化闸门
```

**诚实边界**：两堆分布仍非完美分离（rerank 后 gap=-0.048，库外最高 0.709、可答下沿 0.661）——不存在"既不误答又不误拒"的完美阈值。但相比"纯向量余弦门在全文密度下直接交叠（gap=-0.200、库外误答 0.50）"已根本改善：rerank 把"语义近邻但答非所问"的条款压下去，阈值只负责守门。若要库外零误答可把阈值上提到 0.71（代价误拒 5 道可答）；或换更大 embedding / 扩 rerank 候选 K 进一步拉 gap。这一层的作用不是让数字好看，而是**让数字可信、可追、掉点会被拦**。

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
eval/      dataset(78+8 ground-truth) · metrics(recall@k/MRR/阈值推荐/回归检查) · threshold_sweep(扫阈值) · run_eval(报告+基线闸门) · baseline.json(钉死参照)
api/       main(端点 + 鉴权 + 限流 + 多模态上传)
scripts/   build_index(CLI 建库)
data/corpus 全文法条（民法典含物权/合同/侵权/婚姻/继承，及劳动合同法/劳动法/消费者权益保护法/公司法/刑法/道路交通安全法**全文**，第二批补入行政处罚法/专利法/著作权法，共 2656 条 / 10 部法，抓取自 Wikisource 官方条文并清洗切块；`scripts/fetch_laws.py` 保留清洗逻辑）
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
python -m eval.threshold_sweep       # 扫拒答阈值：可答/库外置信度分布 + 最优切点 + 哨兵退出码（按 rerank 是否启用显示来源）
python -m eval.run_eval --k 5 --baseline eval/baseline.json  # 离线评测 + 防退化闸门（需先建库，检索零 LLM）
```

Docker 部署（后端 8000 + 前端 8501，语料/模型/向量库用卷挂载，改语料不用重建镜像）：
```bash
python -m scripts.download_models    # 首次：下载 2.27G reranker 到 data/models（CI 由 workflow 自动做）
docker compose up -d --build
# 前端 http://localhost:8501 ，后端 http://localhost:8000/health
```

CI：`.github/workflows/ci.yml` 三段并行——lint（ruff）、test（最小依赖跑单测）、
eval-gate（下载模型 + 建库后跑 `run_eval --baseline`，检索掉点即 FAIL）。

## 关键设计（相对基础 RAG 进阶处）

- **结构化分块**：以"条"为检索单元 + 编/章 metadata，替代按字数乱切。
- **混合检索**：向量补语义、BM25 补精确术语/条号，RRF 融合两路排名。
- **拒答置信度=最高 cross-encoder rerank 分（语义门，rerank 不可用时回退最高向量余弦）**：不是归一化 RRF！RRF 对库外查询照样接近 1.0（两路都返回最近邻），拿它当拒答信号会失效——这个坑是**评测台**先抓出来的（库外误答率一度 1.00）。早期用余弦相似度语义门 + `threshold_sweep` 扫定阈值；但在 7 部法全文（2421 条）密度下可答下沿 0.619、库外天花板冲到 0.818，0.62 守不住拒答门（库外误答 4/8，gap=-0.200）。**治本是引入 bge-reranker-v2-m3 本地 cross-encoder 对融合后 top-20 重排**：(query,doc) 拼过 BERT 输出真相关 logits→sigmoid 0~1，比余弦更能区分"近邻但答非所问"。rerank 后库外天花板压到 0.709、可答下沿 0.661、gap 收窄到 -0.048，库外误答率从 0.50 降到 0.125（阈值 0.66、零可答误拒）。rerank 单点切换：上层只看 `confidence`，rerank 不可用时自动回退余弦——服务不崩、零改动受益。
- **每个数字都可复现、掉点会被拦**：README 里的 recall@k/MRR/误答率/阈值都不是口头断言——`threshold_sweep` 复现阈值、`run_eval --save` 落报告、`run_eval --baseline` 与钉死的 `eval/baseline.json` 比、退化超容差即 `exit 1`；纯函数 `recommend_threshold`/`regression_check` 还进了单测。详见上方[可验证性工程](#可验证性工程把口号变成可跑可复现的数)。
- **多模态只当"眼睛"**：视觉模型仅转录图片/扫描件文字，文本层 PDF 用 pymupdf 免费直抽；读出的文字回流到同一条 grounding 链路，作答仍只依据检索法条并核验引用——看图不破坏"不乱编"。
- **引用代码核验**：迁移自 resume-optimizer 的铁律——绝不盲信模型给的引用。
- **降级**：BM25 索引缺失自动退回纯向量；缺 VISION_API_KEY 时扫描文件跳过不炸库；历史写失败静默不阻断主链路。

## 环境变量（节选）

`EMBEDDING_MODEL · CHROMA_PERSIST_DIR/COLLECTION · BM25_INDEX_PATH · VECTOR_TOP_K/BM25_TOP_K/RRF_K/FINAL_TOP_K · RERANK_ENABLED/RERANKER_MODEL/RERANK_CANDIDATE_K · REFUSE_MIN_SCORE/REFUSE_MIN_SCORE_COSINE · DEEPSEEK_API_KEY · VISION_API_KEY/VISION_BASE_URL/VISION_MODEL · PDF_SCANNED_MIN_CHARS_PER_PAGE · ADMIN_USERNAME/ADMIN_PASSWORD/SESSION_TTL_HOURS · APP_PASSWORDS · RATE_LIMIT_ENABLED`（详见 `.env.example`）

## 边界（诚实）

不做跨多部法的综合推理/法律意见——那是下一步接 LangGraph 多跳检索的事。本项目聚焦"准确定位现有法条 + 出处可核对 + 拒答兜底"。

多模态也不是银弹：OCR/视觉模型会读错**手写、复杂多栏排版、密集表格**，而错误转录会原样进检索（garbage-in 照样 garbage-out）；视觉走**独立联网付费**的 provider，多一层 key、延迟与成本；并且答案仍"只依据知识库法条"，所以**只出现在上传附件里、语料里没有的条款，会被判"未覆盖"而拒答**，不是去解读附件本身——对上传文档做跨文档分析是后续增量。

## 迭代路线

Phase 3 完成混合检索 + 评测；Phase 4 完成多模态（提问侧 + 入库侧的图片/PDF/扫描件，视觉模型只当 OCR "眼睛"）；Phase 5 完成**可验证性工程**（`threshold_sweep` 把阈值从口头断言变成分布扫描、`run_eval --baseline` 加防退化回归闸门、metrics 纯函数进单测）；**Phase 6 完成 cross-encoder rerank 治本优化**（bge-reranker-v2-m3 本地化，置信度切换为真相关分，库外误答率 0.50→0.125、recall@5 0.955→0.985、MRR 0.854→0.924）。Phase 7 完成**输入辅助 + 语料扩容**：问题优化建议（规则诊断 + LLM 改写双保险）、浏览器语音输入、补入行政处罚法/专利法/著作权法（7→10 部法、2421→2656 条），评测集同步扩到 78 可答 + 8 库外并重扫阈值/重钉基线。下一步：更大 embedding / 扩 rerank 候选 K、多跳检索、对上传附件本身的跨文档分析、继续补法域（个税/破产/证券/商标）、公网化（鉴权+限流已在代码里，默认关闭）。
