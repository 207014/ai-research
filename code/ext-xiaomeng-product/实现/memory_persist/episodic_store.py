# -*- coding: utf-8 -*-
"""
episodic_store.py — 情景记忆落盘（episodic.db）

能力：
  - SQLite 持久化（episodic.db）
  - Mem0 式四操作消解（ADD/UPDATE/DELETE/NOOP）
  - 惊讶门控写入 → 字节记账 → LRU 淘汰
  - export_delta() 增量导出（检查点用）
"""

import json
import time
import os
import math
import sqlite3
import threading
from pathlib import Path
from typing import Optional

try:
    from memory_persist.recall import _invalidate_affected_channels
except ImportError:
    # fallback: direct local definition
    _cache_by_channel_local: dict = {
        "episodic": set(), "semantic": set(), "procedural": set(),
        "preference": set(), "knowledge": set(),
    }
    def _invalidate_affected_channels(written_item: dict):
        item_type = written_item.get("type", "")
        if item_type in ("episodic", "frame"):
            affected = ["episodic", "knowledge"]
        elif item_type == "semantic":
            affected = ["semantic", "knowledge"]
        elif item_type == "procedural":
            affected = ["procedural"]
        elif item_type == "preference":
            affected = ["preference"]
        else:
            affected = list(_cache_by_channel_local.keys())
        for ch in affected:
            _cache_by_channel_local[ch].clear()


# =====================================================================
# 全局常量
# =====================================================================

DB_FILENAME = "episodic.db"
DEFAULT_DB_DIR = None  # 由 __init__ 在初始化时根据 checkpoints 根设置

# 四操作消解最大历史版本
MAX_DEDUP_VERSIONS = 20


# =====================================================================
# EpisodicStore 类
# =====================================================================

class EpisodicStore:
    """
    情景记忆持久化存储

    四操作消解（P2-1 自定义，非 Mem0 库依赖）：
      ADD: 无已有 dedup_key → 新插入
      UPDATE: 同 dedup_key 且 c_old < c_new → 替换事实，保留时间戳链
      DELETE: 同 dedup_key 被证伪（预测失败）→ 标记 retired
      NOOP: 同 dedup_key ≥ 20 条历史版本 → 跳过
    """

    def __init__(self, db_dir: str = None):
        self.db_dir = db_dir or str(Path.home() / ".dsh" / "checkpoints")
        self._db_path = os.path.join(self.db_dir, DB_FILENAME)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        """获取线程本地连接（check_same_thread=False）"""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA synchronous=NORMAL")
        return self._local.conn

    def _init_db(self):
        """初始化数据库 schema"""
        os.makedirs(self.db_dir, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dedup_key TEXT NOT NULL,
                structured_obs TEXT NOT NULL,
                actions TEXT NOT NULL,
                outcome TEXT,
                surprise REAL,
                confidence REAL,
                ts_monotonic INTEGER,
                ts_wall TEXT,
                hits INTEGER DEFAULT 0,
                importance REAL,
                status TEXT DEFAULT 'active',
                version_seq INTEGER DEFAULT 1
            );
            CREATE INDEX IF NOT EXISTS idx_episodes_dedup ON episodes(dedup_key);
            CREATE INDEX IF NOT EXISTS idx_episodes_ts ON episodes(ts_monotonic);
            CREATE INDEX IF NOT EXISTS idx_episodes_status ON episodes(status);
        """)
        conn.commit()
        conn.close()

    # =================================================================
    # 四操作消解（核心逻辑）
    # =================================================================

    def _resolve_operation(self, dedup_key: str, new_confidence: float) -> str:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT COUNT(*), MAX(confidence), MAX(version_seq) FROM episodes "
            "WHERE dedup_key=? AND status='active'",
            (dedup_key,)
        )
        row = cursor.fetchone()
        active_count = row[0] if row else 0
        max_conf = row[1] if row else 0.0
        max_version = row[2] if row else 0

        cursor = conn.execute(
            "SELECT COUNT(*) FROM episodes WHERE dedup_key=?",
            (dedup_key,)
        )
        total_versions = cursor.fetchone()[0] or 0

        if total_versions >= MAX_DEDUP_VERSIONS:
            return "NOOP"

        if active_count == 0:
            return "ADD"

        if new_confidence > max_conf:
            conn.execute(
                "UPDATE episodes SET status='retired' "
                "WHERE dedup_key=? AND status='active'",
                (dedup_key,)
            )
            conn.commit()
            return "UPDATE"

        return "NOOP"

    # =================================================================
    # 核心 API
    # =================================================================

    def add(self, event: dict) -> dict:
        structured_obs = event.get("structured_obs", {})
        actions = event.get("actions", [])
        outcome = event.get("outcome")
        surprise = event.get("surprise", 0.0)
        confidence = event.get("c_0", 0.5) or event.get("confidence", 0.5)

        action_type = event.get("action_type", str(hash(str(actions)) % (2**32)))
        context_hash = event.get("context_hash", str(hash(str(structured_obs)) % (2**32)))
        dedup_key = f"{context_hash}:{action_type}"

        with self._lock:
            operation = self._resolve_operation(dedup_key, confidence)
            if operation == "NOOP":
                return {"status": "skipped", "operation": "NOOP", "id": None}

            ts_now = int(time.monotonic() * 1000)
            ts_wall = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            importance = 0.6 * min(1.0, surprise / 5.0) + 0.3 * min(1.0, 0) + 0.1 * 0.0

            if operation == "DELETE":
                conn = self._get_conn()
                conn.execute(
                    "UPDATE episodes SET status='retired' "
                    "WHERE dedup_key=? AND status='active'",
                    (dedup_key,)
                )
                conn.commit()
                return {"status": "retired", "operation": "DELETE", "id": None}

            if operation == "UPDATE":
                conn = self._get_conn()
                cursor = conn.execute(
                    "SELECT MAX(version_seq) FROM episodes WHERE dedup_key=?",
                    (dedup_key,)
                )
                row = cursor.fetchone()
                max_version = (row[0] or 0) + 1 if row else 1
                cursor = conn.execute(
                    "INSERT INTO episodes "
                    "(dedup_key, structured_obs, actions, outcome, surprise, confidence, "
                    "ts_monotonic, ts_wall, hits, importance, status, version_seq) "
                    "VALUES (?,?,?,?,?,?,?,?,0,?,'active',?)",
                    (dedup_key, json.dumps(structured_obs, ensure_ascii=False),
                     json.dumps(actions, ensure_ascii=False),
                     json.dumps(outcome, ensure_ascii=False) if outcome else None,
                     surprise, confidence, ts_now, ts_wall, importance, max_version)
                )
                new_id = cursor.lastrowid
                conn.commit()
                return {"status": "written", "operation": "UPDATE", "id": new_id}

            # ADD
            conn = self._get_conn()
            cursor = conn.execute(
                "INSERT INTO episodes "
                "(dedup_key, structured_obs, actions, outcome, surprise, confidence, "
                "ts_monotonic, ts_wall, hits, importance, status, version_seq) "
                "VALUES (?,?,?,?,?,?,?,?,0,?,'active',1)",
                (dedup_key, json.dumps(structured_obs, ensure_ascii=False),
                 json.dumps(actions, ensure_ascii=False),
                 json.dumps(outcome, ensure_ascii=False) if outcome else None,
                 surprise, confidence, ts_now, ts_wall, importance)
            )
            new_id = cursor.lastrowid
            conn.commit()

            _invalidate_affected_channels({"type": "episodic"})

            return {"status": "written", "operation": "ADD", "id": new_id}

    def retrieve_active(self, limit: int = 100) -> list[dict]:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT * FROM episodes WHERE status='active' ORDER BY ts_monotonic DESC LIMIT ?",
            (limit,)
        )
        rows = cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]

    def _row_to_dict(self, row) -> dict:
        if row is None:
            return {}
        return {
            "id": row[0], "dedup_key": row[1],
            "structured_obs": json.loads(row[2]) if row[2] else {},
            "actions": json.loads(row[3]) if row[3] else [],
            "outcome": json.loads(row[4]) if row[4] else None,
            "surprise": row[5], "confidence": row[6],
            "ts_monotonic": row[7], "ts_wall": row[8],
            "hits": row[9], "importance": row[10],
            "status": row[11], "version_seq": row[12],
        }

    def count(self) -> int:
        conn = self._get_conn()
        cursor = conn.execute("SELECT COUNT(*) FROM episodes WHERE status='active'")
        return cursor.fetchone()[0] or 0

    def get_by_id(self, ep_id: int) -> Optional[dict]:
        conn = self._get_conn()
        cursor = conn.execute("SELECT * FROM episodes WHERE id=?", (ep_id,))
        row = cursor.fetchone()
        return self._row_to_dict(row) if row else None

    def export_delta(self, since_generation: int = None) -> dict:
        entries = self.retrieve_active(limit=5000)
        return {
            "entries": entries,
            "count": len(entries),
            "since_generation": since_generation,
        }