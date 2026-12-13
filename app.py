"""Streamlit 前端：建库按钮 + 问答框 + 引用可信度标注 + 历史侧栏 + 常见法律问题。

注意：这是 Streamlit 脚本，pytest 不覆盖它；改动靠 ast.parse + ruff 验证。
httpx 请求在浏览器侧发起，公网演示时 API_BASE 要指向后端公网域名（同 cpolar 经验）。
"""

import httpx
import streamlit as st

API_BASE = __import__("os").environ.get("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(page_title="法律知识库问答助手", layout="wide")
st.title("⚖️ 法律知识库问答助手")

# 移动端适配（不引入任何业务逻辑）：内容限宽居中、触控目标 ≥44px、输入字号 ≥16px。
# 输入 16px 是刻意的——iOS Safari 会在 input 聚焦时对 <16px 的输入框自动放大页面，
# 这是真机演示最常见的"一聚焦就乱跳"问题的根因，不是浏览器 bug。
# 标题是裸 <h1>（无 class），Streamlit 用 emotion 注入 44px，优先级高于普通 CSS，
# 必须用 !important 才能压过；锚点图标在 span[data-testid=stHeaderActionElements] 内。
# 真机实测：不加 !important 时手机标题仍是 44px、挤成两行还带出 🔗 图标。
st.markdown(
    """
    <style>
    .block-container {
      max-width: 720px;
      margin: 0 auto;
      /* Streamlit 顶部工具栏是 position:absolute、高 60px、z-index:999990；
         这里必须留出 ≥60px 上边距，否则标题顶部会被工具栏盖住（真机截图已复现）。 */
      padding-top: 4.5rem;
      padding-bottom: 2rem;
    }
    .stButton > button { min-height: 44px; }
    .stTextArea textarea { font-size: 16px !important; }
    .stTextInput > div > input { font-size: 16px !important; }
    /* 桌面默认：显示语音按钮与说明，隐藏移动端输入法提示 */
    .voice-note-mobile { display: none; }
    @media (max-width: 640px) {
      /* 上边距同样保留 60px+，避开 Streamlit 绝对定位的顶部工具栏 */
      .block-container { padding-left: 0.6rem; padding-right: 0.6rem; padding-top: 4.2rem; }
      /* 标题压到窄屏可读字号；隐藏 Streamlit 自动生成的锚点图标 🔗 */
      h1 { font-size: 1.15rem !important; line-height: 1.35 !important; }
      h1 [data-testid="stHeaderActionElements"] { display: none !important; }
      h2 { font-size: 1.05rem !important; }
      h3 { font-size: 0.95rem !important; }
      .stCaption { font-size: 0.78rem !important; line-height: 1.4 !important; }
      .stButton > button { width: 100%; min-height: 44px; font-size: 0.9rem !important; }
      /* 长问题文本在窄按钮里换行完整显示，不被截断 */
      .stButton > button { white-space: normal !important; word-break: break-word !important; }
      /* 手机端 Web Speech 依赖 Google 语音服务，国内基本不可用：
         隐藏语音按钮与桌面说明，只留一句输入法语音提示，避免用户点了报 aborted。 */
      #voice-wrap, .voice-note-desktop { display: none !important; }
      .voice-note-mobile {
        display: block !important;
        font-size: 0.85rem;
        line-height: 1.5;
        color: #555;
        margin: 0.3rem 0 0.6rem;
      }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 语音识别回填：Web Speech 组件在 iframe 里识别后把文字写进 URL 的 voice_q 参数并刷新，
# 这里在 text_area 实例化之前把它写回问题框——必须在 widget 实例化前处理，否则会抛
# StreamlitWidgetAlreadyInstantiatedError。处理完立即删参数，避免刷新后重复回填。
if "voice_q" in st.query_params:
    _voice_text = st.query_params["voice_q"]
    if _voice_text:
        st.session_state["question"] = _voice_text
        # 语音转出的文字常带口语/不完整表述，自动拉起优化建议；采用与否仍由用户决定。
        st.session_state["rewrite_target"] = _voice_text
    del st.query_params["voice_q"]
    st.rerun()


def _current_token() -> str:
    """当前会话 token；未登录时为空。所有 API 请求统一带 X-Auth-Token。"""
    return (st.session_state.get("auth_token") or "").strip()


def _do_login(username: str, password: str) -> None:
    """登录：成功写入 token 与角色，失败写错误提示。用 on_click 回调避免 widget 冲突。"""
    st.cache_data.clear()
    try:
        resp = httpx.post(
            f"{API_BASE}/api/auth/login",
            json={"username": username, "password": password},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        st.session_state["auth_token"] = data["token"]
        st.session_state["auth_role"] = data["role"]
        st.session_state["auth_username"] = data["username"]
        st.session_state["auth_error"] = ""
    except Exception as e:
        st.session_state["auth_token"] = ""
        st.session_state["auth_role"] = ""
        st.session_state["auth_error"] = f"登录失败：{e}"


def _do_register(username: str, password: str) -> None:
    """注册普通用户：成功后清空错误提示，引导用户登录。"""
    st.cache_data.clear()
    try:
        resp = httpx.post(
            f"{API_BASE}/api/auth/register",
            json={"username": username, "password": password},
            timeout=30,
        )
        resp.raise_for_status()
        st.session_state["auth_notice"] = "注册成功，请切换到登录并输入账号密码"
        st.session_state["auth_error"] = ""
    except Exception as e:
        st.session_state["auth_error"] = f"注册失败：{e}"


def _do_logout() -> None:
    st.cache_data.clear()
    token = _current_token()
    if token:
        try:
            httpx.post(f"{API_BASE}/api/auth/logout", headers={"X-Auth-Token": token}, timeout=10)
        except Exception:
            pass  # 登出失败也要清本地状态
    for k in ("auth_token", "auth_role", "auth_username", "auth_error", "auth_notice", "replay_id"):
        st.session_state.pop(k, None)


def _is_admin() -> bool:
    return st.session_state.get("auth_role") == "admin"


def _auth_headers(token: str | None = None) -> dict[str, str]:
    """统一请求头：后端启用鉴权后所有接口都要求 X-Auth-Token。"""
    value = _current_token() if token is None else token
    return {"X-Auth-Token": value} if value else {}


def _on_token_change() -> None:
    """口令变化后清缓存，避免上一口令的响应被缓存复用。"""
    st.cache_data.clear()


@st.cache_data(ttl=1)
def _api_get(path: str, params: dict | None = None, token: str = ""):
    # token 必须显式进签名：cache_data 按参数做 key，漏掉会让不同口令共享缓存。
    r = httpx.get(f"{API_BASE}{path}", params=params, headers=_auth_headers(token), timeout=10)
    r.raise_for_status()
    return r.json()


def _get(path: str, params: dict | None = None):
    """带当前口令的 GET 快捷入口，调用方不必逐处传 token。"""
    return _api_get(path, params, _current_token())


def _auth_hint(e: Exception) -> str:
    """401 给出可操作提示，而不是让用户对着通用报错猜。"""
    if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 401:
        return "（登录已过期或未登录，请在左侧“🔐 账号”中重新登录）"
    return ""


@st.cache_data(ttl=60, show_spinner=False)
def _rewrite_request(raw: str, token: str = ""):
    """改写结果缓存 60s：语音回填后每次 rerun 都会渲染建议区，不该重复调 LLM。"""
    resp = httpx.post(
        f"{API_BASE}/api/rewrite",
        json={"question": raw},
        headers=_auth_headers(token),
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def _use_example(question: str, law: str) -> None:
    """把推荐问题写回输入框并标记待自动提问（on_click 回调，在 widget 实例化前执行）。

    注意：不能在按钮体内直接改 st.session_state['question']——常见问题区渲染在提问区
    之后，此时 text_area 已实例化，Streamlit 会抛 StreamlitWidgetAlreadyInstantiatedError。
    on_click 回调由框架在重跑脚本前调用，此时改写是安全的。
    """
    st.session_state["question"] = question
    st.session_state["law_filter"] = law
    st.session_state["pending_example"] = question


def _adopt_rewrite(question: str) -> None:
    """采用优化后的问题：回填输入框并关闭建议区（on_click 回调，时机同 _use_example）。"""
    st.session_state["question"] = question
    st.session_state.pop("rewrite_target", None)


def render_voice_input() -> None:
    """浏览器语音输入：Web Speech API 识别中文，写入 URL 参数触发回填。

    零依赖、零 key、不加后端接口。识别在用户浏览器本地发起（Chrome/Edge 需联网调用
    其语音服务），不支持或权限被拒时给出明确提示而非崩溃。仅在 HTTPS 或 localhost
    下可用——这是浏览器对麦克风的安全限制，不是项目缺陷。

    不用 iframe：真实浏览器实测 Streamlit 的 iframe sandbox 不含 allow-top-navigation，
    识别脚本改 parent.location 会抛 SecurityError。改用 st.html 把脚本放进主文档，
    识别成功后由主页面自己导航，回填链路才真正可用。
    """
    voice_html = """
    <div id="voice-wrap" style="font-family:sans-serif;">
      <button id="mic" style="padding:6px 14px;font-size:14px;cursor:pointer;">🎤 点击说话</button>
      <button id="mic-stop" style="padding:6px 10px;font-size:13px;cursor:pointer;display:none;margin-left:6px;">⏹ 停止</button>
      <span id="vstatus" style="margin-left:10px;font-size:13px;color:#888;"></span>
    </div>
    <script>
    (function(){
      var btn = document.getElementById('mic');
      var stopBtn = document.getElementById('mic-stop');
      var status = document.getElementById('vstatus');
      if (!window.isSecureContext) {
        btn.disabled = true;
        status.textContent = '语音输入需 HTTPS 或 localhost 打开页面';
        return;
      }
      var SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR) {
        btn.disabled = true;
        status.textContent = '当前浏览器不支持语音识别，请用 Chrome 或 Edge';
        return;
      }
      var active = false;
      var rec = null;
      btn.onclick = function(){
        if (active) { return; }
        rec = new SR();
        stopBtn.style.display = 'inline-block';
        rec.lang = 'zh-CN';
        rec.continuous = false;
        rec.interimResults = false;
        active = true;
        btn.textContent = '🔴 正在听…';
        status.textContent = '请说出你的法律问题…';
        rec.onresult = function(e){
          var text = e.results[0][0].transcript || '';
          if (!text) { return; }
          var short = text.length > 36 ? text.slice(0, 36) + '…' : text;
          status.textContent = '识别到：' + short + '，正在回填…';
          try {
            var url = new URL(window.location.href);
            url.searchParams.set('voice_q', text);
            window.location.href = url.toString();
          } catch (err) {
            status.textContent = '回填失败，请手动复制：' + text;
          }
        };
        rec.onerror = function(e){
          active = false;
          btn.textContent = '🎤 点击说话';
          var m = { 'not-allowed':'麦克风权限被拒，请在浏览器地址栏允许麦克风',
                    'no-speech':'没听到声音，请再试一次',
                    'network':'语音服务网络错误，请检查网络',
                    'aborted':'已取消语音识别' };
          status.textContent = m[e.error] || ('识别失败：' + e.error);
        };
        rec.onend = function(){
          active = false;
          btn.textContent = '🎤 点击说话';
          stopBtn.style.display = 'none';
          rec = null;
        };
        rec.start();
      };
      stopBtn.onclick = function(){
        if (rec) { try { rec.abort(); } catch (e) {} rec = null; }
        active = false;
        btn.textContent = '🎤 点击说话';
        stopBtn.style.display = 'none';
        status.textContent = '已取消录音';
      };
    })();
    </script>
    """
    # 脚本必须在主文档运行：iframe sandbox 没有 allow-top-navigation，无法回填父页面。
    try:
        st.html(voice_html, unsafe_allow_javascript=True)
    except TypeError:  # pragma: no cover - 极旧版 Streamlit 无此参数
        st.caption("当前 Streamlit 版本过低，语音输入不可用，请手动输入")


def render_rewrite_suggestion(raw: str) -> None:
    """问题优化区：调 /api/rewrite 拿诊断+改写+参考问法，用户确认后回填。"""
    if not raw.strip():
        return
    with st.spinner("分析问题表述…"):
        try:
            result = _rewrite_request(raw, _current_token())
        except Exception as e:
            st.caption(f"问题优化暂不可用（不影响直接提问）：{e}{_auth_hint(e)}")
            return

    if not result.get("needs_improvement"):
        st.caption("✅ 问题表述清晰，可直接提问。")
        return

    with st.container(border=True):
        st.markdown("**💡 问题优化建议**")
        for issue in result.get("issues") or []:
            st.caption(f"• {issue.get('message', '')}")
        rewritten = result.get("rewritten") or ""
        if rewritten:
            st.markdown(f"**建议改为：** {rewritten}")
            st.button(
                "采用这个问法",
                key="adopt_rewrite",
                type="primary",
                on_click=_adopt_rewrite,
                args=(rewritten,),
            )
            st.caption("（改写由大模型生成，请核对事实后再采用）")
        refs = result.get("references") or []
        if refs:
            st.caption("参考同类高置信问法：")
            for i, ref in enumerate(refs):
                st.button(f"↗ {ref}", key=f"rewrite_ref_{i}", on_click=_adopt_rewrite, args=(ref,))


def render_examples() -> None:
    """常见法律问题区块：默认收起，点击展开后按法域分组展示，点任一问题即填入并提问。

    数据来自后端 GET /api/examples（data/examples.json），带置信度与预期命中法条，
    是实测可作答的问题清单。加载失败/空清单都有明确提示，不静默失败。
    用 expander 而非 st.subheader：29 条问题一次铺开会严重挤压手机首屏，
    默认收起、点击查阅是移动端更合适的交互。
    """
    # 注意：expander 默认收起时，其内部 widget 在 Streamlit 中仍会实例化并参与 rerun。
    # 因此加载/错误/空态都放在 expander 内，用户点开即看到完整状态，不静默失败。
    with st.expander("💡 常见法律问题（点击展开查看）", expanded=False):
        st.caption(
            "以下问题均已通过端到端验证（检索命中 → 作答 → 引用核对），点击即可直接提问，"
            "回答会附带可核对的法条引用。"
        )

        # --- 加载状态 ---
        with st.spinner("加载推荐问题…"):
            try:
                payload = _get("/api/examples")
                load_err = None
            except Exception as e:
                payload = None
                load_err = e

        # --- 错误状态 ---
        if load_err is not None:
            st.error(f"加载常见问题失败：{load_err}")
            if st.button("🔄 重试加载", key="ex_retry"):
                st.cache_data.clear()
                st.rerun()
            return

        items = (payload or {}).get("items") or []
        groups = (payload or {}).get("groups") or []

        # --- 空数据状态 ---
        if not items:
            st.info("暂无推荐问题。可能是示例数据文件缺失，可检查 data/examples.json。")
            return

        by_group: dict[str, list[dict]] = {}
        for it in items:
            by_group.setdefault(it.get("group") or "其他", []).append(it)

        updated = (payload or {}).get("updated_at")
        if updated:
            st.caption(f"共 {len(items)} 个问题 · 清单更新于 {updated}")

        # --- 主体：按法域分组，每组一个卡片 ---
        for g in groups:
            rows = by_group.get(g, [])
            if not rows:
                continue
            with st.container(border=True):
                st.markdown(f"**{g}**")
                for it in rows:
                    # 每条问题一行：左主区是可点击的问题，右区是法条与置信度标签。
                    # 窄屏（移动端）Streamlit 会把两栏堆叠成上下，标签落到按钮下方，
                    # 信息不丢失；宽屏保持左右分栏，问题文本空间更充裕。
                    left, right = st.columns([4.4, 1.6], vertical_alignment="center")
                    with left:
                        st.button(
                            it["question"],
                            key=f"ex_{it['id']}",
                            use_container_width=True,
                            type="secondary",
                            on_click=_use_example,
                            args=(it["question"], it.get("law") or ""),
                        )
                    with right:
                        # 标签用 caption 而非 badge：badge 是纯装饰色块，读屏软件只念文字，
                        # caption 的"法名+条号""置信度"能被辅助技术完整读出。
                        st.caption(f"📖 {it.get('law')} {it.get('article')}")
                        st.caption(f"置信度 {it.get('confidence', 0):.2f}")
                        if it.get("verified_answerable"):
                            st.caption("✅ 预计可答")



with st.sidebar:
    st.header("🔐 账号")
    token = _current_token()
    if token:
        role_label = "管理员" if _is_admin() else "普通用户"
        st.success(f"已登录：{st.session_state.get('auth_username', '')}（{role_label}）")
        if st.button("🚪 退出登录", use_container_width=True, on_click=_do_logout):
            st.rerun()
    else:
        tab_login, tab_register = st.tabs(["登录", "注册"])
        with tab_login:
            st.text_input("用户名", key="login_username")
            st.text_input("密码", type="password", key="login_password")
            st.button("🔑 登录", use_container_width=True, on_click=_do_login,
                      args=(st.session_state.get("login_username", ""),
                            st.session_state.get("login_password", "")))
        with tab_register:
            st.text_input("新用户名", key="reg_username")
            st.text_input("新密码（至少 6 位）", type="password", key="reg_password")
            st.button("📝 注册（普通用户）", use_container_width=True, on_click=_do_register,
                      args=(st.session_state.get("reg_username", ""),
                            st.session_state.get("reg_password", "")))
        if st.session_state.get("auth_error"):
            st.error(st.session_state["auth_error"])
        if st.session_state.get("auth_notice"):
            st.info(st.session_state["auth_notice"])

    st.divider()
    # 知识库管理仅管理员可见：普通登录后连入口都看不到，服务端也有 require_admin 兜底。
    if not _is_admin():
        st.caption("知识库管理仅管理员可用。")
    else:
        st.header("🛠️ 知识库")
        corpus_dir = st.text_input("语料目录", value="data/corpus")
        rebuild = st.checkbox("全量重建（先清空向量库）", value=False)
        if st.button("📥 建库 / 增量摄取", use_container_width=True):
            try:
                resp = httpx.post(
                    f"{API_BASE}/api/ingest",
                    json={"corpus_dir": corpus_dir, "rebuild": rebuild},
                    headers=_auth_headers(),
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
                        headers=_auth_headers(),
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
        hist = _get("/api/history", {"limit": 20})
        for h in hist:
            tag = "🚫" if h["refused"] else "✅"
            conf = f"{h['confidence']:.2f}" if h["confidence"] is not None else "-"
            if st.button(f"{tag} {h['question'][:24]}  (置信 {conf})", key=h["id"], use_container_width=True):
                st.session_state["replay_id"] = h["id"]
    except Exception:
        st.info("后端未启动或无历史记录")

    try:
        stats = _get("/api/stats")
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
        rec = _get(f"/api/history/{st.session_state['replay_id']}")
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
question = st.text_area(
    "请输入法律问题",
    height=100,
    placeholder="例如：合同违约金过高能请求减少吗？",
    key="question",
)
render_voice_input()
# 桌面：保留语音按钮的说明；手机：Web Speech 在国内安卓浏览器基本不可用，
# 与其让用户点了报 "识别失败：aborted"，不如直接提示用输入法自带的语音转文字。
# 两段文案靠 CSS class 在 640px 断点切换，不引入任何业务逻辑。
st.markdown(
    '<p class="voice-note-desktop">🎤 语音识别在浏览器本地发起，需 Chrome/Edge 且联网'
    '（localhost 或 HTTPS 下可用）</p>'
    '<p class="voice-note-mobile">🎤 请用手机输入法的语音输入（长按空格说话），'
    '识别出的文字会自动填入上方问题框</p>',
    unsafe_allow_html=True,
)
law_filter = st.text_input(
    "限定法名（可选）", value="", placeholder="如：民法典", key="law_filter"
)

# 问题优化：先存当前输入再 rerun，避免与 text_area 实例化顺序冲突
if st.button("💡 优化我的问题表述", key="ask_rewrite"):
    if not question.strip():
        st.warning("请先输入问题，再点优化")
    else:
        st.session_state["rewrite_target"] = question
        st.rerun()

if st.session_state.get("rewrite_target"):
    render_rewrite_suggestion(st.session_state["rewrite_target"])
    if st.button("关闭建议", key="close_rewrite"):
        st.session_state.pop("rewrite_target", None)
        st.rerun()

st.markdown("**或** 上传合同照片 / 法条截图 / PDF（扫描件会走视觉 OCR，需要 VISION_API_KEY）")
up_ask = st.file_uploader(
    "上传图片或 PDF 提问（可不填文字问题，直接让系统解析附件作答）",
    type=["png", "jpg", "jpeg", "webp", "bmp", "pdf", "docx", "txt", "md"],
    key="up_ask",
)

_manual_clicked = st.button("🔎 检索并回答", type="primary", use_container_width=True)
# 点击常见问题时已把问题写回输入框，这里直接复用同一条提问链路
_pending = st.session_state.pop("pending_example", None)
_auto_triggered = _pending is not None and question.strip() == _pending

if _manual_clicked or _auto_triggered:
    if _auto_triggered:
        st.caption(f"已选择推荐问题：{_pending}")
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
                        headers=_auth_headers(),
                        timeout=180,
                    )
                else:
                    resp = httpx.post(
                        f"{API_BASE}/api/ask",
                        json=payload_json,
                        headers=_auth_headers(),
                        timeout=120,
                    )
                resp.raise_for_status()
                data = resp.json()
            except httpx.HTTPStatusError as e:
                # 把服务端 detail 显示出来：422/415 等错误的真正原因藏在响应体里，
                # 只打印 raise_for_status 的通用文案会让人一头雾水（如图片缺 VISION_API_KEY）。
                try:
                    detail = e.response.json().get("detail", e.response.text)
                except Exception:
                    detail = e.response.text
                if isinstance(detail, list):  # FastAPI 参数校验错误
                    detail = "; ".join(
                        f"{'.'.join(str(x) for x in err.get('loc', []))}: {err.get('msg')}"
                        for err in detail
                    )
                hint = ""
                if e.response.status_code == 422 and "视觉" in str(detail):
                    hint = "\n💡 图片需要视觉模型：请在 .env 配置 VISION_API_KEY 后重启服务，或改传带文字层的 PDF。"
                st.error(f"请求失败（HTTP {e.response.status_code}）：{detail}{hint}{_auth_hint(e)}")
                data = None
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

# --- 下半部分：常见法律问题引导 ---
st.divider()
render_examples()
