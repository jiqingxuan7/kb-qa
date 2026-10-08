"""集中管理配置：从 .env 读取，避免密钥硬编码。复用 resume-optimizer 的 pydantic-settings 模式。"""

import hashlib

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
    refuse_min_score: float = 0.62  # 最高向量余弦相似度低于此阈值 → 判定知识库未覆盖，拒答
    # 注：0.62 由 eval.threshold_sweep 在（25 条 / 3 部法）语料上扫定——可答置信带下沿
    # 0.558（1 条极简关键词问）、次低 0.623，库外天花板 0.593；(0.593, 0.623] 为"零库外误答"带，
    # 取其上沿 0.62 让库外误答=0、仅牺牲 1/29 短查询。扩语料后请重跑 sweep 校准此值。

    # 输入长度上限
    max_query_chars: int = 2000

    # 历史库
    history_db_path: str = "./data/history.db"

    # 鉴权（多用户历史隔离 + 挡匿名公网；留空=关闭，本地/测试默认）
    app_passwords: str = ""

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

    def resolve_owner(self, token: str | None) -> str | None:
        """把访问口令映射到 owner 命名空间（服务端派生，客户端不可伪造）。

        未启用 → 'default'；启用且命中白名单 → 'u_'+sha256(token)[:12]；否则 None（401）。
        """
        if not self.auth_enabled:
            return "default"
        allowed = {p.strip() for p in self.app_passwords.split(",") if p.strip()}
        if token and token in allowed:
            return "u_" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
        return None


settings = Settings()
