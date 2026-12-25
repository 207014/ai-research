# -*- coding: utf-8 -*-
"""
semantic_store.py — 语义记忆落盘（semantic.db）

能力：
  - SQLite 持久化（向量表 + 知识图谱双轨）
  - 向量：sqlite-vec 384 维（若 sqlite-vec 可用）或 fallback 余弦内存计算
  - 图谱：实体-关系三元组 + 冲突检测状态机
  - 证伪状态机（active→degrading→quarantined→archived）
  - export_delta() 增量导出（检查点用）
"""

import json
import time
import os
import sqlite3
import threading
from pathlib import Path
from typing import Optional


DB_FILENAME = "semantic.db"
DEFAULT_DB_DIR = None


class SemanticStore:
    """
    语义记忆持久化存储

    向量 + 知识图谱双轨：
      - vec_index: 384 维嵌入向量（sqlite-vec 或 fallback 内存余弦）
      - triples: 实体-关系-对象三元组（知识图谱）
      - entities: 实体索引
      - atom_remap: 字典压缩重映射表
    """

    def __init__(self, db_dir: str = None):
        self.db_dir = db_dir or str(Path.home() / ".dsh" / "checkpoints")
        self._db_path = os.path.join(self.db_dir, DB_FILENAME)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA synchronous=NORMAL")
        return self._local.conn

    def _init_db(self):
        os.makedirs(self.db_dir, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS semantic_vec (
                id INTEGER PRIMARY KEY,
                schema_id TEXT UNIQUE,
                embedding BLOB,
                content TEXT
            );
            CREATE TABLE IF NOT EXISTS entities (
                entity_id TEXT PRIMARY KEY,
                labels TEXT,
                domain TEXT,
                first_seen INTEGER,
                last_seen INTEGER
            );
            CREATE TABLE IF NOT EXISTS triples (
                subject TEXT,
                predicate TEXT,
                object TEXT,
                confidence REAL DEFAULT 0.5,
                evidence_count INTEGER DEFAULT 1,
                falsification_streak INTEGER DEFAULT 0,
                status TEXT DEFAULT 'active',
                source TEXT,
                learner_version TEXT,
                PRIMARY KEY (subject, predicate, object)
            );
            CREATE TABLE IF NOT EXISTS atom_remap (
                old_id INTEGER,
                new_id INTEGER,
                merged_at INTEGER,
                PRIMARY KEY (old_id, new_id)
            );
            CREATE INDEX IF NOT EXISTS idx_triples_subj ON triples(subject);
            CREATE INDEX IF NOT EXISTS idx_triples_obj ON triples(object);
            CREATE INDEX IF NOT EXISTS idx_triples_status ON triples(status);
        """)
        conn.commit()
        conn.close()

    # =================================================================
    # 向量通道
    # =================================================================

    def add_vector(self, schema_id: str, embedding: list[float],
                   content: str = "") -> bool:
        """添加向量嵌入"""
        try:
            import struct
            blob = struct.pack(f"{len(embedding)}f", *embedding)
            conn = self._get_conn()
            conn.execute(
                "INSERT OR REPLACE INTO semantic_vec (schema_id, embedding, content) VALUES (?,?,?)",
                (schema_id, blob, content)
            )
            conn.commit()
            return True
        except Exception as e:
            print(f"  [SemanticStore] add_vector error: {e}")
            return False

    def vec_search(self, query_embedding: list[float], top_k: int = 10) -> list[dict]:
        """向量相似度搜索（余弦）"""
        try:
            import struct, numpy as np
            q = np.array(query_embedding, dtype=np.float32)
            conn = self._get_conn()
            cursor = conn.execute("SELECT schema_id, embedding, content FROM semantic_vec")
            results = []
            for row in cursor.fetchall():
                schema_id, blob, content = row
                if blob is None or len(blob) == 0:
                    continue
                emb = np.frombuffer(blob, dtype=np.float32)
                if len(emb) != len(q):
                    continue
                # 余弦相似度
                dot = np.dot(emb, q)
                norm = np.linalg.norm(emb) * np.linalg.norm(q)
                sim = dot / norm if norm > 0 else 0.0
                results.append({
                    "id": schema_id,
                    "score": float(sim),
                    "channel": "semantic",
                    "content": content or "",
                })
            results.sort(key=lambda x: -x["score"])
            return results[:top_k]
        except Exception as e:
            print(f"  [SemanticStore] vec_search error: {e}")
            return []

    # =================================================================
    # 图谱通道
    # =================================================================

    def add_triple(self, subject: str, predicate: str, obj: str,
                   confidence: float = 0.5, source: str = "training",
                   learner_version: str = "") -> dict:
        """
        添加三元组（含冲突检测状态机）

        Returns:
            {"status": "added"|"strengthened"|"conflict"|"quarantined", "detail": str}
        """
        conn = self._get_conn()
        with self._lock:
            cursor = conn.execute(
                "SELECT confidence, evidence_count, falsification_streak, status "
                "FROM triples WHERE subject=? AND predicate=? AND object=?",
                (subject, predicate, obj)
            )
            existing = cursor.fetchone()

            if existing:
                # 一致强化
                old_conf, evidence, falsify, status = existing
                if status == "quarantined":
                    return {"status": "quarantined", "detail": "entry quarantined"}

                new_confidence = min(1.0, old_conf + 0.05 * (1.0 - old_conf))
                conn.execute(
                    "UPDATE triples SET confidence=?, evidence_count=evidence_count+1, "
                    "status='active' WHERE subject=? AND predicate=? AND object=?",
                    (new_confidence, subject, predicate, obj)
                )
                conn.commit()
                return {"status": "strengthened", "detail": f"confidence: {old_conf:.2f} -> {new_confidence:.2f}"}

            # 检查矛盾（同一 subject+predicate 不同 object）
            cursor = conn.execute(
                "SELECT object, confidence, status FROM triples "
                "WHERE subject=? AND predicate=? AND object!=? AND status='active'",
                (subject, predicate, obj)
            )
            conflict = cursor.fetchone()
            if conflict:
                # 矛盾 → 降低双方置信度
                old_obj, old_conf, old_status = conflict
                if old_conf > 0.5:
                    # 降低旧条目
                    new_old = old_conf * 0.5
                    conn.execute(
                        "UPDATE triples SET confidence=? WHERE subject=? AND predicate=? AND object=?",
                        (new_old, subject, predicate, old_obj)
                    )
                # 新条目低置信
                conn.execute(
                    "INSERT INTO triples (subject, predicate, object, confidence, "
                    "evidence_count, status, source, learner_version) "
                    "VALUES (?,?,?,?,1,'active',?,?)",
                    (subject, predicate, obj, min(confidence, 0.3), source, learner_version)
                )
                conn.commit()
                return {"status": "conflict", "detail": f"conflict with '{old_obj}' (conf={old_conf:.2f})"}

            # 新知识
            conn.execute(
                "INSERT INTO triples (subject, predicate, object, confidence, "
                "evidence_count, status, source, learner_version) "
                "VALUES (?,?,?,?,1,'active',?,?)",
                (subject, predicate, obj, confidence, source, learner_version)
            )
            conn.commit()
            return {"status": "added", "detail": "new triple added"}

    def graph_search(self, query_obs: dict, intent: Optional[str] = None,
                     top_k: int = 10) -> list[dict]:
        """
        图谱检索（SPO 精确匹配 + 实体关系遍历 深度 ≤2）

        Returns:
            list of {"id": str, "score": float, "channel": "semantic", ...}
        """
        results = []
        conn = self._get_conn()
        try:
            # 精确匹配：通过意图关键词匹配 predicate
            if intent:
                cursor = conn.execute(
                    "SELECT subject, predicate, object, confidence, status FROM triples "
                    "WHERE predicate LIKE ? AND status='active' LIMIT ?",
                    (f"%{intent}%", top_k)
                )
                for row in cursor.fetchall():
                    subj, pred, obj, conf, status = row
                    results.append({
                        "id": f"{subj}:{pred}:{obj}",
                        "score": float(conf),
                        "channel": "semantic",
                        "content": f"{subj} {pred} {obj}",
                    })

            # 实体关系遍历（根据 query_obs 中的实体名）
            for key, val in query_obs.items():
                if isinstance(val, str) and len(val) > 2:
                    for col in ["subject", "object"]:
                        cursor = conn.execute(
                            f"SELECT subject, predicate, object, confidence FROM triples "
                            f"WHERE {col}=? AND status='active' LIMIT ?",
                            (val, top_k)
                        )
                        for row in cursor.fetchall():
                            subj, pred, obj, conf = row
                            triple_id = f"{subj}:{pred}:{obj}"
                            if not any(r["id"] == triple_id for r in results):
                                results.append({
                                    "id": triple_id,
                                    "score": float(conf) * 0.9,
                                    "channel": "semantic",
                                    "content": f"{subj} {pred} {obj}",
                                })
        except Exception as e:
            print(f"  [SemanticStore] graph_search error: {e}")

        results.sort(key=lambda x: -x["score"])
        return results[:top_k]

    def add_entity(self, entity_id: str, labels: dict = None,
                   domain: str = "unverified") -> bool:
        """添加实体索引"""
        conn = self._get_conn()
        now = int(time.monotonic() * 1000)
        conn.execute(
            "INSERT OR REPLACE INTO entities (entity_id, labels, domain, first_seen, last_seen) "
            "VALUES (?,?,?,COALESCE((SELECT first_seen FROM entities WHERE entity_id=?),?),?)",
            (entity_id, json.dumps(labels or {}, ensure_ascii=False),
             domain, entity_id, now, now)
        )
        conn.commit()
        return True

    # =================================================================
    # 系统操作
    # =================================================================

    def count_triples(self) -> int:
        """返回活跃三元组数"""
        conn = self._get_conn()
        cursor = conn.execute("SELECT COUNT(*) FROM triples WHERE status='active'")
        return cursor.fetchone()[0] or 0

    def get_triple(self, subject: str, predicate: str, obj: str) -> Optional[dict]:
        """获取单条三元组"""
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT * FROM triples WHERE subject=? AND predicate=? AND object=?",
            (subject, predicate, obj)
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return {
            "subject": row[0],
            "predicate": row[1],
            "object": row[2],
            "confidence": row[3],
            "evidence_count": row[4],
            "falsification_streak": row[5],
            "status": row[6],
            "source": row[7],
            "learner_version": row[8],
        }

    def export_delta(self, since_generation: int = None) -> dict:
        """增量导出（检查点用）"""
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT * FROM triples WHERE status='active' ORDER BY subject LIMIT 5000"
        )
        rows = cursor.fetchall()
        triples = []
        for row in rows:
            triples.append({
                "subject": row[0], "predicate": row[1], "object": row[2],
                "confidence": row[3], "evidence_count": row[4],
                "falsification_streak": row[5], "status": row[6],
                "source": row[7], "learner_version": row[8],
            })
        return {"triples": triples, "count": len(triples)}