"""Append-only SQLite WAL sidecar for screen teaching evidence."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from cognitive_contracts import LifecycleStatus
from evidence_lifecycle import EvidenceCandidate, EvidenceLifecycle, EvidenceRecord


@dataclass(frozen=True)
class TeachingEpisodeRecord:
    episode_id: str
    action_id: str
    action_code: int
    authorization_verdict: str
    before_frame_ref: str
    after_frame_ref: str
    verification_ref: str
    verification_status: str
    evidence_refs: tuple[str, ...]
    lifecycle_status: str
    created_mono_ns: int
    metadata: dict[str, Any]


class TeachingEpisodeStore:
    """Durable episode catalog; raw media stays in its own artifact store."""

    def __init__(self, path: str | Path, lifecycle: EvidenceLifecycle | None = None):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.lifecycle = lifecycle or EvidenceLifecycle()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS teaching_episodes (
                episode_id TEXT PRIMARY KEY,
                action_id TEXT NOT NULL,
                action_code INTEGER NOT NULL,
                authorization_verdict TEXT NOT NULL,
                before_frame_ref TEXT NOT NULL,
                after_frame_ref TEXT NOT NULL,
                verification_ref TEXT NOT NULL,
                verification_status TEXT NOT NULL,
                evidence_refs_json TEXT NOT NULL,
                lifecycle_status TEXT NOT NULL,
                created_mono_ns INTEGER NOT NULL,
                metadata_json TEXT NOT NULL
            )"""
        )
        self._conn.commit()
        self._restore_lifecycle()

    def append(self, record: TeachingEpisodeRecord, *, candidate_id: str) -> TeachingEpisodeRecord:
        self._validate_record(record)
        with self._lock:
            existing = self.get(record.episode_id)
            if existing is not None:
                if existing != record:
                    raise ValueError("episode_id already exists with different evidence")
                return existing
            candidate = self.lifecycle.restore(candidate_id, (), quarantined=False) if self.lifecycle.get(candidate_id) is None else self.lifecycle.get(candidate_id)
            if record.authorization_verdict == "GRANTED" and record.verification_status == "VERIFIED":
                for ref in record.evidence_refs:
                    candidate = self.lifecycle.record(
                        candidate_id,
                        EvidenceRecord(
                            evidence_ref=ref,
                            episode_id=record.episode_id,
                            action_id=record.action_id,
                            modality="screen_action",
                            mono_ns=record.created_mono_ns,
                        ),
                    )
            assert candidate is not None
            status = candidate.status.value
            persisted = TeachingEpisodeRecord(
                episode_id=record.episode_id,
                action_id=record.action_id,
                action_code=record.action_code,
                authorization_verdict=record.authorization_verdict,
                before_frame_ref=record.before_frame_ref,
                after_frame_ref=record.after_frame_ref,
                verification_ref=record.verification_ref,
                verification_status=record.verification_status,
                evidence_refs=record.evidence_refs,
                lifecycle_status=status,
                created_mono_ns=record.created_mono_ns,
                metadata=dict(record.metadata),
            )
            self._conn.execute(
                "INSERT INTO teaching_episodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    persisted.episode_id,
                    persisted.action_id,
                    persisted.action_code,
                    persisted.authorization_verdict,
                    persisted.before_frame_ref,
                    persisted.after_frame_ref,
                    persisted.verification_ref,
                    persisted.verification_status,
                    json.dumps(persisted.evidence_refs, ensure_ascii=True, separators=(",", ":")),
                    persisted.lifecycle_status,
                    persisted.created_mono_ns,
                    json.dumps(persisted.metadata, ensure_ascii=True, sort_keys=True, separators=(",", ":")),
                ),
            )
            self._conn.commit()
            return persisted

    def get(self, episode_id: str) -> TeachingEpisodeRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT episode_id, action_id, action_code, authorization_verdict, before_frame_ref, after_frame_ref, verification_ref, verification_status, evidence_refs_json, lifecycle_status, created_mono_ns, metadata_json FROM teaching_episodes WHERE episode_id = ?",
                (episode_id,),
            ).fetchone()
        return self._from_row(row) if row else None

    def list(self) -> tuple[TeachingEpisodeRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT episode_id, action_id, action_code, authorization_verdict, before_frame_ref, after_frame_ref, verification_ref, verification_status, evidence_refs_json, lifecycle_status, created_mono_ns, metadata_json FROM teaching_episodes ORDER BY created_mono_ns, episode_id"
            ).fetchall()
        return tuple(self._from_row(row) for row in rows)

    def close(self) -> None:
        with self._lock:
            self._conn.commit()
            self._conn.close()

    def _restore_lifecycle(self) -> None:
        for record in self.list():
            candidate_id = str(record.metadata.get("candidate_id", record.action_id))
            if self.lifecycle.get(candidate_id) is None:
                self.lifecycle.restore(candidate_id, ())
            if record.authorization_verdict == "GRANTED" and record.verification_status == "VERIFIED":
                for ref in record.evidence_refs:
                    self.lifecycle.record(candidate_id, EvidenceRecord(ref, record.episode_id, record.action_id, "screen_action", record.created_mono_ns))

    @staticmethod
    def _from_row(row: tuple[Any, ...]) -> TeachingEpisodeRecord:
        return TeachingEpisodeRecord(
            episode_id=row[0], action_id=row[1], action_code=int(row[2]),
            authorization_verdict=row[3], before_frame_ref=row[4], after_frame_ref=row[5],
            verification_ref=row[6], verification_status=row[7],
            evidence_refs=tuple(json.loads(row[8])), lifecycle_status=row[9],
            created_mono_ns=int(row[10]), metadata=dict(json.loads(row[11])),
        )

    @staticmethod
    def _validate_record(record: TeachingEpisodeRecord) -> None:
        if not isinstance(record.episode_id, str) or not record.episode_id:
            raise ValueError("episode_id cannot be empty")
        if not isinstance(record.action_id, str) or not record.action_id:
            raise ValueError("action_id cannot be empty")
        if not isinstance(record.action_code, int) or isinstance(record.action_code, bool) or record.action_code < 0:
            raise ValueError("action_code must be a non-negative integer")
        for value in (record.before_frame_ref, record.after_frame_ref, record.verification_ref):
            if not isinstance(value, str) or not value:
                raise ValueError("episode evidence references cannot be empty")
        if not record.evidence_refs or any(not isinstance(ref, str) or not ref for ref in record.evidence_refs):
            raise ValueError("episode evidence_refs must be non-empty strings")
        if record.lifecycle_status not in {status.value for status in LifecycleStatus}:
            raise ValueError("invalid lifecycle status")
        if not isinstance(record.created_mono_ns, int) or record.created_mono_ns < 0:
            raise ValueError("created_mono_ns must be non-negative")
