"""集中管理配置：从 .env 读取，避免密钥硬编码。复用 resume-optimizer 的 pydantic-settings 模式。"""

import hashlib
import warnings

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM（文本作答：DeepSeek，OpenAI 兼容）
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    llm_timeout: float = 90.0
    llm_max_retries: int = 2

    # Vision LLM（多模态"眼睛"：读图 / 扫描 PDF OCR）
    # DeepSeek 本身没有视觉模型，故视觉能力单独配一个 OpenAI 兼容 provider。
    # 默认给阿里通义 qwen-vl（国内可直连、便宜）；也可换硅基流动 Qwen2.5-VL 等。
    # 只当"眼睛"用：它把图片/PDF 里的文字读出来，回流到现有检索问答链路，
    # 最终答案仍只在知识库法条里作答、带引用核验——不会因为看图就乱编。
    vision_api_key: str = ""
    vision_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    vision_model: str = "qwen-vl-plus"
    vision_timeout: float = 60.0
    vision_max_retries: int = 2

    # PDF 是否为扫描件：平均每页正文字符数低于此阈值 → 判定为扫描图，走视觉 OCR
    pdf_scanned_min_chars_per_page: int = 10

    # Embedding（本地中文向量模型）
    embedding_model: str = "BAAI/bge-small-zh-v1.5"

    # 向量库
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection: str = "legal_kb"

    # BM25 关键词索引
    bm25_index_path: str = "./data/bm25_index.json"

    # 检索参数
    vector_top_k: int = 8
    bm25_top_k: int = 8
    rrf_k: int = 60
    final_top_k: int = 4

    # —— Cross-encoder 重排（rerank）：治本提升拒答精度 ——
    # 背景：bi-encoder 余弦相似度在全文语料里对库外查询也会撞到"看似相关"的法条，
    # 可答/库外两类置信度严重交叠（baseline 实测 gap=-0.200、库外误答率 0.50）。
    # 引入 bge-reranker-v2-m3 把 (query, doc) 拼过 BERT 打"真相关"分，拉开两类分布。
    rerank_enabled: bool = True
    reranker_model: str = "data/models/bge-reranker-v2-m3"  # 经 ModelScope 下载的本地路径
    rerank_candidate_k: int = 20  # 融合后送入 rerank 的候选上限
    # 权重精度：fp16 把 2.2G 模型压到约 1.1G，是 2G 内存部署的关键；实测分数与 fp32 一致。
    # 可选 fp16 / fp32；误填或非 fp32 一律按 fp16 处理，保证小内存机器安全。
    rerank_dtype: str = "fp16"

    # 置信度阈值按“信号来源”分开配置——两者数值域不同，绝不能共用一个阈值。
    refuse_min_score: float = 0.66  # rerank 源：cross-encoder 真相关分（sigmoid 0~1，可答集中 0.66~0.73）
    refuse_min_score_cosine: float = 0.82  # 降级源：最高向量余弦；全文语料分布上移，需更高阈值（零库外误答下沿）
    # rerank 后置信度语义为 cross-encoder 真相关分（sigmoid 0~1，可答分布集中在 0.66~0.73）。
    # 当前 0.66：库外误答率降到 1/8（仅剩"上市公司新股"一道边界 0.709<0.71），且零可答误拒；
    # 若答辩要求"库外绝对零误答"，可上提到 0.71（代价：误拒 5 道边界可答题，详见
    # eval/threshold_report_rerank.json 的 recommend.threshold）。阈值由 threshold_sweep 扫定，需重跑校准。

    # 输入长度上限
    max_query_chars: int = 2000

    # 历史库
    history_db_path: str = "./data/history.db"

    # 鉴权（多用户历史隔离 + 挡匿名公网；留空=关闭，本地/测试默认）
    app_passwords: str = ""

    # 账号体系：首次启动按这两项幂等创建管理员，之后可在 .env 改密码重启覆盖。
    # 注册接口只能创建普通用户（role=user），无法自助成为管理员。
    admin_username: str = "admin"
    admin_password: str = "admin123"  # 部署到公网前务必修改！
    session_ttl_hours: int = 168  # 登录令牌有效期，默认 7 天

    # 限流（公网防刷爆额度；默认关闭）
    rate_limit_enabled: bool = False
    rate_limit_llm: str = "30/minute"

    @property
    def auth_enabled(self) -> bool:
        return bool(self.app_passwords.strip())

    @property
    def vision_enabled(self) -> bool:
        """配了视觉 key 才启用看图/扫描件 OCR；否则多模态入口优雅降级。"""
        return bool(self.vision_api_key.strip())

    @field_validator("vector_top_k", "bm25_top_k", "final_top_k", "rrf_k", mode="after")
    @classmethod
    def _sanitize_positive_ints(cls, v, info):
        """检索参数必须 ≥ 1，否则 Chroma 会抛 'Number of requested results 0'。

        常见踩坑：PowerShell/系统环境变量把 VECTOR_TOP_K 误设为 0/空，优先级高于 .env，
        导致 uvicorn 一问就 500。这里自动回退默认值并告警，避免服务崩溃。
        """
        name = info.field_name
        defaults = {"vector_top_k": 8, "bm25_top_k": 8, "final_top_k": 4, "rrf_k": 60}
        if not isinstance(v, int) or v <= 0:
            warnings.warn(
                f"[config] {name}={v!r} 非法（检索参数必须 ≥ 1），已回退默认值 {defaults[name]}。"
                f"请检查 .env 或系统/Shell 环境变量 '{name.upper()}' 是否被误设为 0 或空字符串。",
                stacklevel=2,
            )
            return defaults[name]
        return v

    def resolve_owner(self, token):  # 去掉 PEP604 注解，兼容旧 pydantic 解析（返回语义不变）
        """把访问口令映射到 owner 命名空间（服务端派生，客户端不可伪造）。

        未启用 → 'default'；启用且命中白名单 → 'u_'+sha256(token)[:12]；否则 None（401）。
        """
        if not self.auth_enabled:
            # 账号体系常驻后，未启用旧白名单时不再提供匿名 'default' owner；
            # 登录由 storage.users 的会话令牌负责，这里只管旧白名单 token。
            return None
        allowed = {p.strip() for p in self.app_passwords.split(",") if p.strip()}
        if token and token in allowed:
            return "u_" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
        return None


settings = Settings()
