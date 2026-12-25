#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Nex × 小梦融合控制层（只做候选治理，不修改基础 GGUF）。

这个模块把 ``C:\\AI\\xiaomeng成品`` 里可以复用的三条原则落成一个很小的
标准库组件：

* 精确事实留在外部记忆/事件账本，不强行写进模型参数；
* 每个学习候选都带来源、验证状态和内容哈希，模型自己生成的内容不能
  单独晋升为训练真值；
* adapter/model 指针用原子替换，候选失败时继续使用上一代。

它不负责训练、不假装完成蒸馏，也不直接加载 LoRA。训练器和 llama-server
可以把它当作一个 fail-closed 的候选登记簿使用。依赖只有 Python 标准库，
因此不会增加推理显存或 CPU 热路径负担。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import time
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional


DEFAULT_DB = r"C:\aimx\runtime\nex_fusion.sqlite3"
DEFAULT_POINTER = r"C:\aimx\runtime\nex_active_pointer.json"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _now() -> float:
    return time.time()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True)
class Episode:
    """不可变学习候选。

    ``generated_by_model`` 为真时，episode 可以用于反思/负例，但不能直接
    晋升为正向 adapter 数据。``root_source_ids`` 应指向用户、工具或真实
    环境事件；没有根来源的记录保持 ``candidate``。
    """

    episode_id: str
    session_id: str
    input_text: str
    output_text: str
    root_source_ids: tuple[str, ...]
    generated_by_model: bool
    verification: str = "INCONCLUSIVE"
    error_attribution: str = "UNRESOLVED"
    applicability: Mapping[str, Any] = None  # type: ignore[assignment]
    status: str = "candidate"
    created: float = 0.0
    content_sha256: str = ""

    def with_digest(self) -> "Episode":
        payload = {
            "session_id": self.session_id,
            "input_text": self.input_text,
            "output_text": self.output_text,
            "root_source_ids": list(self.root_source_ids),
            "generated_by_model": self.generated_by_model,
            "verification": self.verification,
            "error_attribution": self.error_attribution,
            "applicability": self.applicability or {},
        }
        return Episode(
            **{**asdict(self), "content_sha256": sha256_text(_canonical(payload))}
        )


class FusionLedger:
    """SQLite ledger for verified memory/adapter candidates.

    The hot path only performs one small insert when the gateway finishes a
    request. No model inference, embedding, or training is run here.
    """

    VALID_VERIFICATION = {"VERIFIED", "FAILED", "INCONCLUSIVE", "CANCELLED"}
    VALID_STATUS = {"candidate", "active", "disputed", "quarantined", "archived"}

    def __init__(self, path: str = DEFAULT_DB) -> None:
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._db = sqlite3.connect(self.path, timeout=10.0, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                input_text TEXT NOT NULL,
                output_text TEXT NOT NULL,
                root_source_ids TEXT NOT NULL,
                generated_by_model INTEGER NOT NULL,
                verification TEXT NOT NULL,
                error_attribution TEXT NOT NULL,
                applicability TEXT NOT NULL,
                status TEXT NOT NULL,
                created REAL NOT NULL,
                content_sha256 TEXT NOT NULL UNIQUE
            )
            """
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS episodes_status_created "
            "ON episodes(status, created)"
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def record(
        self,
        *,
        session_id: str,
        input_text: str,
        output_text: str,
        root_source_ids: Iterable[str] = (),
        generated_by_model: bool = True,
        verification: str = "INCONCLUSIVE",
        error_attribution: str = "UNRESOLVED",
        applicability: Optional[Mapping[str, Any]] = None,
        status: str = "candidate",
    ) -> Episode:
        verification = str(verification).upper()
        status = str(status).lower()
        if verification not in self.VALID_VERIFICATION:
            raise ValueError(f"invalid verification: {verification}")
        if status not in self.VALID_STATUS:
            raise ValueError(f"invalid status: {status}")
        source_ids = tuple(sorted({str(x) for x in root_source_ids if str(x)}))
        episode = Episode(
            episode_id="episode_" + uuid.uuid4().hex,
            session_id=str(session_id),
            input_text=str(input_text),
            output_text=str(output_text),
            root_source_ids=source_ids,
            generated_by_model=bool(generated_by_model),
            verification=verification,
            error_attribution=str(error_attribution),
            applicability=dict(applicability or {}),
            status=status,
            created=_now(),
        ).with_digest()
        self._db.execute(
            "INSERT OR IGNORE INTO episodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                episode.episode_id,
                episode.session_id,
                episode.input_text,
                episode.output_text,
                _json(list(episode.root_source_ids)),
                int(episode.generated_by_model),
                episode.verification,
                episode.error_attribution,
                _json(episode.applicability or {}),
                episode.status,
                episode.created,
                episode.content_sha256,
            ),
        )
        self._db.commit()
        return episode

    def get(self, episode_id: str) -> Optional[dict[str, Any]]:
        row = self._db.execute(
            "SELECT * FROM episodes WHERE episode_id = ?", (str(episode_id),)
        ).fetchone()
        return self._decode(row) if row else None

    def list(self, status: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 10000))
        if status is None:
            rows = self._db.execute(
                "SELECT * FROM episodes ORDER BY created DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = self._db.execute(
                "SELECT * FROM episodes WHERE status = ? ORDER BY created DESC LIMIT ?",
                (str(status).lower(), limit),
            ).fetchall()
        return [self._decode(row) for row in rows]

    def promote(self, episode_id: str) -> dict[str, Any]:
        """Promote only a real, verified, non-self-generated episode.

        This is deliberately strict. An operator can still quarantine or archive
        a candidate, but the positive-training path cannot bypass this gate.
        """
        item = self.get(episode_id)
        if item is None:
            raise KeyError(episode_id)
        reasons: list[str] = []
        if item["verification"] != "VERIFIED":
            reasons.append("verification_not_verified")
        if item["generated_by_model"]:
            reasons.append("model_generated_source")
        if not item["root_source_ids"]:
            reasons.append("missing_root_source")
        if item["status"] in {"quarantined", "archived", "disputed"}:
            reasons.append(f"status_{item['status']}")
        if reasons:
            return {"promoted": False, "episode_id": episode_id, "reasons": reasons}
        self._db.execute(
            "UPDATE episodes SET status = 'active' WHERE episode_id = ?", (episode_id,)
        )
        self._db.commit()
        item["status"] = "active"
        return {"promoted": True, "episode": item}

    def set_status(self, episode_id: str, status: str) -> bool:
        status = str(status).lower()
        if status not in self.VALID_STATUS:
            raise ValueError(status)
        cur = self._db.execute(
            "UPDATE episodes SET status = ? WHERE episode_id = ?", (status, episode_id)
        )
        self._db.commit()
        return cur.rowcount == 1

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["root_source_ids"] = json.loads(item["root_source_ids"])
        item["applicability"] = json.loads(item["applicability"])
        item["generated_by_model"] = bool(item["generated_by_model"])
        return item


class AtomicPointer:
    """原子化的模型/adapter 指针，避免服务读到半写文件。"""

    def __init__(self, path: str = DEFAULT_POINTER) -> None:
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def read(self) -> dict[str, Any]:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            return payload if isinstance(payload, dict) else {}
        except (OSError, ValueError, TypeError):
            return {}

    def write(self, payload: Mapping[str, Any]) -> None:
        data = dict(payload)
        data.setdefault("updated", _now())
        directory = os.path.dirname(self.path) or "."
        fd, temp_path = tempfile.mkstemp(prefix=".nex-pointer-", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(temp_path, self.path)
        finally:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass


def candidate_training_rows(ledger: FusionLedger, limit: int = 1000) -> list[dict[str, Any]]:
    """导出已晋升样本给离线 adapter 训练器。

    只导出 ``active``、已验证、具有根来源且不是模型自生成的记录；默认
    返回最小字段，避免把审计字段误当作训练文本。
    """
    rows = ledger.list(status="active", limit=limit)
    return [
        {
            "episode_id": row["episode_id"],
            "input": row["input_text"],
            "output": row["output_text"],
            "applicability": row["applicability"],
            "content_sha256": row["content_sha256"],
        }
        for row in rows
        if row["verification"] == "VERIFIED"
        and not row["generated_by_model"]
        and row["root_source_ids"]
    ]


__all__ = [
    "AtomicPointer",
    "Episode",
    "FusionLedger",
    "candidate_training_rows",
    "sha256_text",
]

