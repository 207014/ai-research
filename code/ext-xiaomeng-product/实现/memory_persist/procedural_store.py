# -*- coding: utf-8 -*-
"""
procedural_store.py — 程序记忆落盘（skills.db）

能力：
  - SQLite 持久化（skills.db）
  - 技能生命周期（候选→验收门→active→degrading→forgotten）
  - 运行时间注入指令块
  - 置信度三因子（c_success + c_recency + c_prior）
  - export_delta() 增量导出（检查点用）
"""

import json
import time
import os
import sqlite3
import threading
from pathlib import Path
from typing import Optional


DB_FILENAME = "skills.db"
DEFAULT_DB_DIR = None


class ProceduralStore:
    """
    程序记忆持久化存储

    技能以 SQLite 存储，运行时编译为注入指令块。
    技能生命周期：candidate → verification_gate → active → degrading → forgotten
    """

    def __init__(self, db_dir: str = None):
        self.db_dir = db_dir or str(Path.home() / ".dsh" / "checkpoints")
        self._db_path = os.path.join(self.db_dir, DB_FILENAME)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._injected_block: str = ""  # 运行时注入指令块缓存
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
            CREATE TABLE IF NOT EXISTS skills (
                skill_id TEXT PRIMARY KEY,
                tier TEXT CHECK(tier IN ('atom','combo')),
                trigger_schema TEXT,
                body TEXT,
                postcondition TEXT,
                uses INTEGER DEFAULT 0,
                successes INTEGER DEFAULT 0,
                failures INTEGER DEFAULT 0,
                avg_F_reduction REAL DEFAULT 0.0,
                avg_G_bar REAL DEFAULT 0.0,
                c_success REAL DEFAULT 0.5,
                c_recency REAL DEFAULT 0.5,
                c_prior REAL DEFAULT 0.5,
                confidence REAL DEFAULT 0.5,
                status TEXT DEFAULT 'candidate',
                last_used INTEGER,
                created INTEGER,
                learner_version TEXT,
                sim_only INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_skills_status ON skills(status);
            CREATE INDEX IF NOT EXISTS idx_skills_tier ON skills(tier);
        """)
        conn.commit()
        conn.close()

    # =================================================================
    # 核心 API
    # =================================================================

    def add_skill(self, skill: dict) -> dict:
        """
        添加技能（含生命周期判定）

        Args:
            skill: {\"tier\", \"trigger_schema\", \"body\", \"postcondition\", ...}

        Returns:
            {\"status\": \"added\"|\"updated\"|\"skipped\", \"skill_id\": str}
        """
        skill_id = skill.get("skill_id", f"skill_{int(time.time())}_{os.urandom(2).hex()}")
        tier = skill.get("tier", "atom")
        trigger = json.dumps(skill.get("trigger_schema", {}), ensure_ascii=False)
        body = json.dumps(skill.get("body", []), ensure_ascii=False)
        postcond = json.dumps(skill.get("postcondition", {}), ensure_ascii=False)
        now = int(time.monotonic() * 1000)

        conn = self._get_conn()
        with self._lock:
            cursor = conn.execute("SELECT status FROM skills WHERE skill_id=?", (skill_id,))
            existing = cursor.fetchone()

            if existing:
                if existing[0] in ("active", "degrading"):
                    # 更新已有技能 stats
                    conn.execute(
                        "UPDATE skills SET body=?, postcondition=?, last_used=?, "
                        "status='active' WHERE skill_id=?",
                        (body, postcond, now, skill_id)
                    )
                    conn.commit()
                    self._rebuild_injection()
                    return {"status": "updated", "skill_id": skill_id}
                elif existing[0] == "forgotten":
                    return {"status": "skipped", "skill_id": skill_id}

            # 新技能 → candidate
            conn.execute(
                "INSERT INTO skills (skill_id, tier, trigger_schema, body, postcondition, "
                "uses, successes, failures, confidence, status, last_used, created, learner_version) "
                "VALUES (?,?,?,?,?,0,0,0,0.5,'candidate',?,?,?)",
                (skill_id, tier, trigger, body, postcond, now, now,
                 skill.get("learner_version", ""))
            )
            conn.commit()
            return {"status": "added", "skill_id": skill_id}

    def verify_skill(self, skill_id: str, passed: bool) -> bool:
        """
        技能验收门

        candidate → passed: active / failed: degrading

        Returns:
            bool: 验收是否通过
        """
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT status FROM skills WHERE skill_id=?", (skill_id,)
        )
        row = cursor.fetchone()
        if row is None or row[0] != "candidate":
            return False

        new_status = "active" if passed else "degrading"
        conn.execute(
            "UPDATE skills SET status=? WHERE skill_id=?",
            (new_status, skill_id)
        )
        conn.commit()
        if passed:
            self._rebuild_injection()
        return passed

    def record_use(self, skill_id: str, success: bool, F_reduction: float = 0.0):
        """记录技能使用"""
        conn = self._get_conn()
        now = int(time.monotonic() * 1000)
        conn.execute(
            "UPDATE skills SET uses=uses+1, last_used=?, "
            "successes=successes+?, failures=failures+?, "
            "avg_F_reduction=(avg_F_reduction * (uses-1) + ?) / uses "
            "WHERE skill_id=?",
            (now, 1 if success else 0, 0 if success else 1, F_reduction, skill_id)
        )
        conn.commit()

    def match_by_intent(self, intent: str, threshold: float = 0.3) -> list[dict]:
        """
        按意图匹配技能

        Returns:
            list of dict with skill info + score
        """
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT skill_id, tier, trigger_schema, body, postcondition, "
            "confidence, status, uses, successes, failures "
            "FROM skills WHERE status IN ('active', 'degrading')"
        )
        results = []
        intent_lower = intent.lower()
        intent_words = set(intent_lower.split())

        for row in cursor.fetchall():
            skill_id, tier, trigger_json, body_json, postcond_json, \
                conf, status, uses, successes, failures = row

            trigger = json.loads(trigger_json) if trigger_json else {}
            body = json.loads(body_json) if body_json else []

            # 匹配得分：关键词重叠 + 触发器匹配
            trigger_text = json.dumps(trigger).lower()
            body_text = json.dumps(body).lower()
            combined = trigger_text + body_text

            word_overlap = 0.0
            if intent_words:
                common = sum(1 for w in intent_words if w in combined)
                word_overlap = common / max(len(intent_words), 1)

            score = word_overlap
            if score >= threshold:
                results.append({
                    "skill_id": skill_id,
                    "tier": tier,
                    "trigger": trigger,
                    "body": body,
                    "postcondition": json.loads(postcond_json) if postcond_json else {},
                    "confidence": conf,
                    "status": status,
                    "score": score,
                    "channel": "procedural",
                    "stats": {"uses": uses, "successes": successes, "failures": failures},
                })

        results.sort(key=lambda x: -x["score"])
        return results

    # =================================================================
    # 注入指令块
    # =================================================================

    def _rebuild_injection(self):
        """重建运行时注入指令块"""
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT skill_id, tier, trigger_schema, body, postcondition "
            "FROM skills WHERE status='active'"
        )
        parts = []
        for row in cursor.fetchall():
            skill_id, tier, trigger_json, body_json, postcond_json = row
            trigger = json.loads(trigger_json) if trigger_json else {}
            body = json.loads(body_json) if body_json else []
            postcond = json.loads(postcond_json) if postcond_json else {}

            parts.append(
                f"- {skill_id} ({tier}): trigger={json.dumps(trigger, ensure_ascii=False)}, "
                f"body={json.dumps(body, ensure_ascii=False)}, "
                f"postcondition={json.dumps(postcond, ensure_ascii=False)}"
            )

        if parts:
            self._injected_block = "## 可用技能\n" + "\n".join(parts)
        else:
            self._injected_block = ""

    def get_injection_block(self) -> str:
        """获取运行时注入指令块"""
        if not self._injected_block:
            self._rebuild_injection()
        return self._injected_block

    # =================================================================
    # 系统操作
    # =================================================================

    def count_active(self) -> int:
        """返回活跃技能数"""
        conn = self._get_conn()
        cursor = conn.execute("SELECT COUNT(*) FROM skills WHERE status='active'")
        return cursor.fetchone()[0] or 0

    def get_skill(self, skill_id: str) -> Optional[dict]:
        """按 ID 获取技能"""
        conn = self._get_conn()
        cursor = conn.execute("SELECT * FROM skills WHERE skill_id=?", (skill_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return {
            "skill_id": row[0], "tier": row[1],
            "trigger_schema": json.loads(row[2]) if row[2] else {},
            "body": json.loads(row[3]) if row[3] else [],
            "postcondition": json.loads(row[4]) if row[4] else {},
            "uses": row[5], "successes": row[6], "failures": row[7],
            "avg_F_reduction": row[8], "avg_G_bar": row[9],
            "c_success": row[10], "c_recency": row[11], "c_prior": row[12],
            "confidence": row[13], "status": row[14],
            "last_used": row[15], "created": row[16],
            "learner_version": row[17], "sim_only": row[18],
        }

    def export_delta(self, since_generation: int = None) -> dict:
        """增量导出（检查点用）"""
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT * FROM skills WHERE status IN ('active','degrading') ORDER BY skill_id LIMIT 2000"
        )
        rows = cursor.fetchall()
        skills = []
        for row in rows:
            skills.append({
                "skill_id": row[0], "tier": row[1],
                "trigger_schema": row[2], "body": row[3], "postcondition": row[4],
                "uses": row[5], "successes": row[6], "failures": row[7],
                "avg_F_reduction": row[8], "avg_G_bar": row[9],
                "c_success": row[10], "c_recency": row[11], "c_prior": row[12],
                "confidence": row[13], "status": row[14],
                "last_used": row[15], "created": row[16],
                "learner_version": row[17], "sim_only": row[18],
            })
        return {"skills": skills, "count": len(skills)}