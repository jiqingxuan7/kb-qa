"""问答历史持久化：SQLite 单表 + WAL + 每线程连接 + 写失败静默（迁移自 resume-optimizer 范式）。

表 history：一次问答一行，存问题、答案、引用 JSON、检索置信度、拒答标志、耗时、owner。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from core.config import settings

_local = threading.local()


def _db_path() -> Path:
    p = Path(settings.history_db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _get_conn() -> sqlite3.Connection:
    if not hasattr(_local, "conn"):
        conn = sqlite3.connect(str(_db_path()), timeout=5)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS history (
                id          TEXT PRIMARY KEY,
                owner       TEXT NOT NULL DEFAULT 'default',
                question    TEXT NOT NULL,
                question_hash TEXT NOT NULL,
                answer      TEXT,
                refused     INTEGER NOT NULL DEFAULT 0,
                confidence  REAL,
                citations_json TEXT,
                duration_ms INTEGER,
                created_at  TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_history_created ON history (created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_history_owner ON history (owner);
            """
        )
        conn.commit()
        _local.conn = conn
    return _local.conn


def _qhash(question: str) -> str:
    return hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]


def save_history(
    question: str,
    answer: str,
    refused: bool,
    confidence: float | None,
    citations: list[dict],
    duration_ms: int | None = None,
    owner: str = "default",
) -> str:
    """存一条问答历史。异常静默吞掉——存档是锦上添花，不能拖垮主接口。"""
    try:
        conn = _get_conn()
        rid = uuid.uuid4().hex
        conn.execute(
            "INSERT INTO history (id, owner, question, question_hash, answer, refused, "
            "confidence, citations_json, duration_ms, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                rid, owner, question, _qhash(question), answer, 1 if refused else 0,
                confidence, json.dumps(citations, ensure_ascii=False), duration_ms,
                datetime.now(UTC).isoformat(),
            ),
        )
        conn.commit()
        return rid
    except Exception as e:
        print(f"[history] save failed: {e}")
        return ""


def list_history(limit: int = 30, owner: str = "default") -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT id, question, refused, confidence, duration_ms, created_at FROM history "
        "WHERE owner = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
        (owner, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def get_history(hid: str, owner: str = "default") -> dict | None:
    conn = _get_conn()
    row = conn.execute("SELECT * FROM history WHERE id = ? AND owner = ?", (hid, owner)).fetchone()
    if not row:
        return None
    item = dict(row)
    item["citations"] = json.loads(item.pop("citations_json") or "[]")
    return item


def delete_history(hid: str, owner: str = "default") -> bool:
    try:
        conn = _get_conn()
        cur = conn.execute("DELETE FROM history WHERE id = ? AND owner = ?", (hid, owner))
        conn.commit()
        return cur.rowcount > 0
    except Exception:
        return False


def clear_all(owner: str | None = None) -> int:
    conn = _get_conn()
    if owner is None:
        cur = conn.execute("DELETE FROM history")
    else:
        cur = conn.execute("DELETE FROM history WHERE owner = ?", (owner,))
    conn.commit()
    return cur.rowcount


def compute_stats(owner: str = "default") -> dict:
    """量化看板聚合：总问答数、拒答率、平均检索置信度、grounded 引用率、平均/中位耗时。"""
    from statistics import mean, median

    conn = _get_conn()
    rows = conn.execute(
        "SELECT refused, confidence, duration_ms, citations_json FROM history WHERE owner = ?",
        (owner,),
    ).fetchall()
    total = len(rows)
    if total == 0:
        return {"total": 0}
    refused = sum(1 for r in rows if r["refused"])
    confs = [r["confidence"] for r in rows if r["confidence"] is not None]
    durs = [r["duration_ms"] for r in rows if r["duration_ms"] is not None]
    grounded = allg = 0
    for r in rows:
        try:
            for c in json.loads(r["citations_json"] or "[]"):
                allg += 1
                grounded += 1 if c.get("status") == "grounded" else 0
        except Exception:
            pass
    return {
        "total": total,
        "refuse_rate": round(refused / total * 100, 1),
        "avg_confidence": round(mean(confs), 3) if confs else None,
        "grounded_rate": round(grounded / allg * 100, 1) if allg else None,
        "avg_duration_ms": round(mean(durs), 1) if durs else None,
        "p50_duration_ms": round(median(durs), 1) if durs else None,
    }
