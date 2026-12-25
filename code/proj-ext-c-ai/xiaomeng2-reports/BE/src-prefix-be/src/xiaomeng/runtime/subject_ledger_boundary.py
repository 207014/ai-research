"""Durable cross-environment identity boundary for the one subject.

The P1 ledger remains the lifecycle authority for each environment.  This
boundary only joins those environment ledgers to one durable subject identity
so an issue, settlement, cancellation, or recovery can be followed after a
runtime switch or restart.  It never creates a prediction or changes its
status.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Mapping


SCHEMA = "xiaomeng-subject-ledger-boundary-v1"
IDENTITY_SCHEMA = "xiaomeng-subject-identity-v1"


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


class SubjectLedgerBoundary:
    """Append-only, hash-chained identity index shared by runtime paths."""

    def __init__(self, root: Path, *, subject_id: str | None = None) -> None:
        root = Path(root)
        self.root = root
        self.path = root / "subject" / "prediction-boundary.jsonl"
        self.identity_path = root / "subject" / "identity.json"
        self.subject_id, self.lineage_id = self._load_or_create_identity(subject_id)
        if not self.subject_id.strip():
            raise ValueError("subject_id cannot be empty")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _load_or_create_identity(self, requested: str | None) -> tuple[str, str]:
        """Load installation identity; storage location is not the identity.

        The first boot creates a durable identity manifest.  Later boots use
        that manifest even if the caller changes session or environment.  An
        explicit identity is accepted only when it matches the persisted
        manifest, preventing accidental creation of a second subject in the
        same installation root.
        """
        self.identity_path.parent.mkdir(parents=True, exist_ok=True)
        if self.identity_path.exists():
            payload = json.loads(self.identity_path.read_text(encoding="utf-8"))
            if not isinstance(payload, Mapping) or payload.get("schema") != IDENTITY_SCHEMA:
                raise ValueError("subject identity manifest is invalid")
            stored = str(payload.get("subject_id", "")).strip()
            lineage = str(payload.get("lineage_id", "")).strip()
            if not stored or not lineage:
                raise ValueError("subject identity manifest is incomplete")
            if requested is not None and requested.strip() != stored:
                raise ValueError("requested subject_id does not match persisted identity")
            return stored, lineage
        stored = str(requested).strip() if requested is not None else f"xiaomeng-subject:{uuid.uuid4().hex}"
        if not stored:
            raise ValueError("subject_id cannot be empty")
        lineage = f"xiaomeng-lineage:{uuid.uuid4().hex}"
        payload = {"schema": IDENTITY_SCHEMA, "subject_id": stored, "lineage_id": lineage}
        temporary = self.identity_path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, self.identity_path)
        return stored, lineage

    def prediction_id(self, *, ledger_id: str, prediction_id: str) -> str:
        """Return a stable subject identity for one environment prediction."""
        if not ledger_id.strip() or not prediction_id.strip():
            raise ValueError("ledger_id and prediction_id cannot be empty")
        return "subject-prediction-" + _digest({
            "subject_id": self.subject_id,
            "lineage_id": self.lineage_id,
            "ledger_id": ledger_id,
            "prediction_id": prediction_id,
        })

    def record(
        self,
        *,
        event: str,
        environment_id: str,
        session_id: str,
        generation_id: str,
        ledger_id: str,
        prediction_id: str,
        trace_id: str | None = None,
        lifecycle_state: str,
        ledger_sequence: int | None = None,
        refs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record an already committed lifecycle fact idempotently."""
        values = {
            "schema": SCHEMA,
            "subject_id": self.subject_id,
            "subject_prediction_id": self.prediction_id(
                ledger_id=ledger_id, prediction_id=prediction_id),
            "event": str(event),
            "environment_id": str(environment_id),
            "session_id": str(session_id),
            "generation_id": str(generation_id),
            "ledger_id": str(ledger_id),
            "prediction_id": str(prediction_id),
            "trace_id": None if trace_id is None else str(trace_id),
            "lifecycle_state": str(lifecycle_state),
            "ledger_sequence": ledger_sequence,
            "refs": {} if refs is None else dict(refs),
        }
        if not values["event"].strip() or not values["environment_id"].strip():
            raise ValueError("event and environment_id cannot be empty")
        if not values["session_id"].strip() or not values["generation_id"].strip():
            raise ValueError("session_id and generation_id cannot be empty")
        if not values["lifecycle_state"].strip():
            raise ValueError("lifecycle_state cannot be empty")
        if ledger_sequence is not None and (type(ledger_sequence) is not int or ledger_sequence < 0):
            raise ValueError("ledger_sequence must be a non-negative integer")
        _canonical(values)
        with self._lock:
            records = self._read_locked()
            key = (values["event"], values["ledger_id"], values["prediction_id"],
                   values["ledger_sequence"])
            for existing in records:
                existing_key = (existing["event"], existing["ledger_id"],
                                existing["prediction_id"], existing["ledger_sequence"])
                if existing_key == key:
                    if existing != {**values, "prev_hash": existing["prev_hash"],
                                    "record_hash": existing["record_hash"]}:
                        raise ValueError("subject ledger boundary identity collision")
                    return dict(existing)
            previous = records[-1]["record_hash"] if records else "0" * 64
            body = {**values, "prev_hash": previous}
            entry = {**body, "record_hash": _digest(body)}
            self._append_locked(entry)
            return dict(entry)

    def records(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(self._read_locked())

    def verify(self) -> tuple[dict[str, Any], ...]:
        """Reload and verify the complete chain, raising on tampering."""
        with self._lock:
            records = self._read_locked()
            previous = "0" * 64
            for entry in records:
                if entry.get("schema") != SCHEMA or entry.get("subject_id") != self.subject_id:
                    raise ValueError("subject ledger boundary schema or subject mismatch")
                if entry.get("prev_hash") != previous:
                    raise ValueError("subject ledger boundary chain mismatch")
                body = {key: value for key, value in entry.items() if key != "record_hash"}
                if entry.get("record_hash") != _digest(body):
                    raise ValueError("subject ledger boundary record hash mismatch")
                previous = entry["record_hash"]
            return tuple(records)

    def environment_index(self) -> dict[str, dict[str, Any]]:
        """Read-only verified index of this subject's environment ledgers.

        Returns ``environment_id -> {"ledger_ids": {ledger_id: count},
        "records": n}`` for every environment this boundary has joined to the
        one subject identity.  The chain is verified first (schema, subject,
        hashes), so an index can only describe records that really belong to
        this subject; a foreign or tampered chain raises instead of being
        summarised.
        """
        records = self.verify()
        index: dict[str, dict[str, Any]] = {}
        for record in records:
            environment_id = str(record.get("environment_id", ""))
            entry = index.setdefault(environment_id, {"ledger_ids": {}, "records": 0})
            ledger_id = str(record.get("ledger_id", ""))
            entry["ledger_ids"][ledger_id] = entry["ledger_ids"].get(ledger_id, 0) + 1
            entry["records"] += 1
        return {key: index[key] for key in sorted(index)}

    def _read_locked(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("subject ledger boundary record is not an object")
            records.append(value)
        self._verify_records(records)
        return records

    def _append_locked(self, entry: Mapping[str, Any]) -> None:
        encoded = json.dumps(entry, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")) + "\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())

    @staticmethod
    def _verify_records(records: list[dict[str, Any]]) -> None:
        previous = "0" * 64
        for entry in records:
            if entry.get("prev_hash") != previous:
                raise ValueError("subject ledger boundary chain mismatch")
            digest = entry.get("record_hash")
            body = {key: value for key, value in entry.items() if key != "record_hash"}
            if not isinstance(digest, str) or digest != _digest(body):
                raise ValueError("subject ledger boundary record hash mismatch")
            previous = digest


__all__ = ["SubjectLedgerBoundary", "SCHEMA"]
