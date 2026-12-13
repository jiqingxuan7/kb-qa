"""账号体系单测：密码哈希、注册/登录、token 签发与过期、角色、初始管理员幂等。

全部用临时 SQLite 库，不碰 data/history.db。
"""

import pytest

from core.config import settings
from storage import users


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_db_path", str(tmp_path / "users.db"))
    users._reset_conn_for_test()
    yield
    users._reset_conn_for_test()


def test_password_hash_never_plaintext_and_salted():
    h1 = users._hash_password("secret123")
    h2 = users._hash_password("secret123")
    assert "secret123" not in h1
    assert h1.startswith("pbkdf2_sha256$")
    assert h1 != h2  # 随机盐
    assert users._verify_password("secret123", h1)
    assert not users._verify_password("wrong", h1)


def test_register_and_authenticate():
    assert users.create_user("alice", "pw123456")
    assert not users.create_user("alice", "pw123456")  # 重名失败
    assert users.authenticate("alice", "pw123456") == {"username": "alice", "role": "user"}
    assert users.authenticate("alice", "wrong") is None
    assert users.authenticate("nobody", "pw123456") is None


def test_initial_admin_is_admin_and_idempotent(monkeypatch):
    monkeypatch.setattr(settings, "admin_username", "root")
    monkeypatch.setattr(settings, "admin_password", "s3cret")
    users.ensure_initial_admin()
    users.ensure_initial_admin()  # 幂等，不报错
    assert users.authenticate("root", "s3cret") == {"username": "root", "role": "admin"}
    assert len([u for u in users.list_users() if u["username"] == "root"]) == 1


def test_token_roundtrip_and_role():
    users.create_user("bob", "pw123456")
    token = users.issue_token("bob")
    ident = users.resolve_token(token)
    assert ident["username"] == "bob"
    assert ident["role"] == "user"
    assert ident["owner"].startswith("u_")

    users.revoke_token(token)
    assert users.resolve_token(token) is None
    assert users.resolve_token(None) is None
    assert users.resolve_token("not-a-token") is None


def test_expired_token_rejected(monkeypatch):
    monkeypatch.setattr(settings, "session_ttl_hours", -1)  # 立即过期
    users.create_user("carol", "pw123456")
    token = users.issue_token("carol")
    assert users.resolve_token(token) is None
