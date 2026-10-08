"""Streamlit 前端：建库按钮 + 问答框 + 引用可信度标注 + 历史侧栏。

注意：这是 Streamlit 脚本，pytest 不覆盖它；改动靠 ast.parse + ruff 验证。
httpx 请求在浏览器侧发起，公网演示时 API_BASE 要指向后端公网域名（同 cpolar 经验）。
"""

import httpx
import streamlit as st

API_BASE = __import__("os").environ.get("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(page_title="法律知识库问答助手", layout="wide")
st.title("⚖️ 法律知识库问答助手")


@st.cache_data(ttl=1)
def _api_get(path: str, params: dict | None = None):
    r = httpx.get(f"{API_BASE}{path}", params=params, timeout=10)
    r.raise_for_status()
    return r.json()


with st.sidebar:
    st.header("🛠️ 知识库")
    corpus_dir = st.text_input("语料目录", value="data/corpus")
    rebuild = st.checkbox("全量重建（先清空向量库）", value=False)
    if st.button("📥 建库 / 增量摄取", use_container_width=True):
        try:
            resp = httpx.post(
                f"{API_BASE}/api/ingest",
                json={"corpus_dir": corpus_dir, "rebuild": rebuild},
                timeout=300,
            )
            resp.raise_for_status()
            st.success(f"建库完成：{resp.json()}")
        except Exception as e:
            st.error(f"建库失败：{e}")

    st.markdown("**上传文档入库**（PDF/扫描件/docx/图片/文本）")
    up_ingest = st.file_uploader(
        "选择要加入知识库的文件", type=["txt", "md", "pdf", "docx", "png", "jpg", "jpeg", "webp", "bmp"],
        key="up_ingest",
    )
    if st.button("⬆️ 上传入库", use_container_width=True):
        if up_ingest is None:
            st.warning("请先选择文件")
        else:
            try:
                resp = httpx.post(
                    f"{API_BASE}/api/ingest/upload",
                    files={"file": (up_ingest.name, up_ingest.getvalue(), up_ingest.type or "application/octet-stream")},
                    data={"corpus_dir": corpus_dir},
                    timeout=300,
                )
                resp.raise_for_status()
                data = resp.json()
                st.success(f"已入库：新增 {data.get('articles')} 条 / 覆盖 {data.get('laws')} 部法律")
                for note in data.get("skipped", []) or []:
                    st.info(f"提示：{note}")
            except Exception as e:
                st.error(f"上传入库失败：{e}")

    st.divider()
    st.header("📚 历史")
    try:
        hist = _api_get("/api/history", {"limit": 20})
        for h in hist:
            tag = "🚫" if h["refused"] else "✅"
            conf = f"{h['confidence']:.2f}" if h["confidence"] is not None else "-"
            if st.button(f"{tag} {h['question'][:24]}  (置信 {conf})", key=h["id"], use_container_width=True):
                st.session_state["replay_id"] = h["id"]
    except Exception:
        st.info("后端未启动或无历史记录")

    try:
        stats = _api_get("/api/stats")
        if stats.get("total"):
            st.divider()
            st.caption(
                f"共 {stats['total']} 次 · 拒答率 {stats['refuse_rate']}% · "
                f"引用可核对率 {stats.get('grounded_rate')}%"
            )
    except Exception:
        pass


if st.session_state.get("replay_id"):
    try:
        rec = _api_get(f"/api/history/{st.session_state['replay_id']}")
        st.info(f"历史回看：{rec['question']}")
        st.markdown("##### 回答")
        st.markdown(rec["answer"])
        for c in rec.get("citations", []):
            badge = "🟢 已核对" if c["status"] == "grounded" else "🟡 未核实"
            st.markdown(f"{badge}　**{c['law']} {c['article']}**　“{c['quote']}”")
        if st.button("🔄 返回提问"):
            st.session_state.pop("replay_id", None)
            st.rerun()
        st.stop()
    except Exception as e:
        st.error(f"读取历史失败：{e}")

st.subheader("提问")
question = st.text_area("请输入法律问题", height=100, placeholder="例如：合同违约金过高能请求减少吗？")
law_filter = st.text_input("限定法名（可选）", value="", placeholder="如：民法典")

st.markdown("**或** 上传合同照片 / 法条截图 / PDF（扫描件会走视觉 OCR，需要 VISION_API_KEY）")
up_ask = st.file_uploader(
    "上传图片或 PDF 提问（可不填文字问题，直接让系统解析附件作答）",
    type=["png", "jpg", "jpeg", "webp", "bmp", "pdf", "docx", "txt", "md"],
    key="up_ask",
)

if st.button("🔎 检索并回答", type="primary", use_container_width=True):
    if not question.strip() and up_ask is None:
        st.warning("请输入问题或上传附件")
    else:
        payload_json = {"question": question, "law_filter": law_filter or None}
        with st.spinner("检索 + 生成中…"):
            try:
                if up_ask is not None:
                    resp = httpx.post(
                        f"{API_BASE}/api/ask/file",
                        files={"file": (up_ask.name, up_ask.getvalue(), up_ask.type or "application/octet-stream")},
                        data={"question": question, "law_filter": law_filter or ""},
                        timeout=180,
                    )
                else:
                    resp = httpx.post(f"{API_BASE}/api/ask", json=payload_json, timeout=120)
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                st.error(f"请求失败：{e}")
                data = None

        if data:
            if data.get("input_source", "text") != "text":
                with st.expander(f"📎 附件由 {data['input_source']} 解析，'眼睛'读到的文字（预览）"):
                    st.text(data.get("extracted_preview", ""))
            st.caption(
                f"检索方式：{data['retrieval_note']} · 置信度 {data['confidence']:.2f} · "
                f"耗时 {data.get('duration_ms')}ms"
            )
            if data["refused"]:
                st.warning(f"⛔ 未作答（知识库未覆盖）。原因：{data.get('reason') or '检索置信度不足'}")
            st.markdown("### 回答")
            st.markdown(data["answer"])

            if data.get("citations"):
                st.markdown("### 依据法条")
                for c in data["citations"]:
                    badge = "🟢 grounded 已核对" if c["status"] == "grounded" else "🟡 unverified 未核实"
                    st.markdown(f"{badge}　**{c['law']} {c['article']}**")
                    st.markdown(f"> {c['quote']}")
                if data.get("grounded_rate") is not None:
                    st.caption(f"本条回答引用可核对率：{data['grounded_rate'] * 100:.0f}%")

            if data.get("retrieved"):
                with st.expander("🔍 召回的法条片段（含向量分/融合名次）"):
                    for r in data["retrieved"]:
                        st.markdown(
                            f"- {r['law']} {r['article']}　向量分 {r['score']:.3f} · 融合归一 {r['norm']:.2f}"
                        )
