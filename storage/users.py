"""用户账号与会话持久化：SQLite + PBKDF2 密码哈希 + 随机 session token。

角色只有两种：admin（可管理知识库）与 user（可提问、看历史，不能改库）。
设计要点：
- 密码永不明文存储，用 pbkdf2_hmac(sha256) + 每用户随机盐，迭代 120000 次。
- token 由 secrets.token_urlsafe(32) 生成，服务端只存哈希——库泄露也反推不出可用 token。
- 首次启动按配置幂等创建/升级初始管理员（用户名已存在时只同步角色与密码）。
- 复用 database 的线程局部连接与同一 SQLite 文件，WAL 配置一致。
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import threading
from datetime import UTC, datetime, timedelta

from core.config import settings

_local = threading.local()

_PBKDF2_ROUNDS = 120_000


def _reset_conn_for_test() -> None:
    """测试专用：丢弃当前线程连接，换库路径后重新初始化。生产不调用。"""
    conn = getattr(_local, "conn", None)
    if conn is not None:
        conn.close()
        del _local.conn


def _get_conn() -> sqlite3.Connection:
    """与 history 共用同一线程的 SQLite 连接（database._local 独立，这里自建但不冲突）。"""
    if not hasattr(_local, "conn"):
        from storage.database import _db_path

        conn = sqlite3.connect(str(_db_path()), timeout=5)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                username      TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                role          TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('admin','user')),
                created_at    TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash    TEXT PRIMARY KEY,
                username      TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,
                created_at    TEXT NOT NULL,
                expires_at    TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions (username);
            """
        )
        conn.commit()
        _local.conn = conn
    return _local.conn


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ROUNDS)
    return f"pbkdf2_sha256${_PBKDF2_ROUNDS}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        scheme, rounds, salt_hex, digest_hex = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(rounds)
        )
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _now() -> datetime:
    return datetime.now(UTC)


def ensure_initial_admin() -> None:
    """按 .env 配置幂等创建/升级初始管理员。调用多次安全。"""
    username = settings.admin_username.strip()
    password = settings.admin_password
    if not username or not password:
        return
    conn = _get_conn()
    pw_hash = _hash_password(password)
    conn.execute(
        "INSERT INTO users (username, password_hash, role, created_at) VALUES (?,?,?,?) "
        "ON CONFLICT(username) DO UPDATE SET password_hash=excluded.password_hash, role='admin'",
        (username, pw_hash, "admin", _now().isoformat()),
    )
    conn.commit()


def create_user(username: str, password: str, role: str = "user") -> bool:
    """注册新用户。用户名已存在返回 False；role 只能为 user/admin（内部用）。"""
    username = (username or "").strip()
    if not username or not password or role not in ("admin", "user"):
        return False
    conn = _get_conn()
    try:
        conn.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?,?,?,?)",
            (username, _hash_password(password), role, _now().isoformat()),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False


def get_user(username: str) -> dict | None:
    row = _get_conn().execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return dict(row) if row else None


def authenticate(username: str, password: str) -> dict | None:
    """校验账号密码，成功返回不含哈希的用户信息。"""
    user = get_user((username or "").strip())
    if not user or not _verify_password(password, user["password_hash"]):
        return None
    return {"username": user["username"], "role": user["role"]}


def issue_token(username: str, ttl_hours: int | None = None) -> str:
    """为已认证用户签发会话 token；服务端只存哈希。"""
    ttl = ttl_hours if ttl_hours is not None else settings.session_ttl_hours
    token = secrets.token_urlsafe(32)
    conn = _get_conn()
    conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (_now().isoformat(),))
    conn.execute(
        "INSERT INTO sessions (token_hash, username, created_at, expires_at) VALUES (?,?,?,?)",
        (
            _hash_token(token),
            username,
            _now().isoformat(),
            (_now() + timedelta(hours=ttl)).isoformat(),
        ),
    )
    conn.commit()
    return token


def resolve_token(token: str | None) -> dict | None:
    """token → {username, role, owner}；过期/无效返回 None。

    owner 沿用旧规则 u_+sha256(username)[:12]，保证登录前后历史归属一致。
    """
    if not token:
        return None
    conn = _get_conn()
    row = conn.execute(
        "SELECT s.username, s.expires_at, u.role FROM sessions s "
        "JOIN users u ON u.username = s.username WHERE s.token_hash = ?",
        (_hash_token(token),),
    ).fetchone()
    if not row or row["expires_at"] <= _now().isoformat():
        return None
    username = row["username"]
    owner = "u_" + hashlib.sha256(username.encode("utf-8")).hexdigest()[:12]
    return {"username": username, "role": row["role"], "owner": owner}


def revoke_token(token: str | None) -> None:
    if not token:
        return
    conn = _get_conn()
    conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))
    conn.commit()


def list_users() -> list[dict]:
    rows = _get_conn().execute(
        "SELECT username, role, created_at FROM users ORDER BY created_at, username"
    ).fetchall()
    return [dict(r) for r in rows]
