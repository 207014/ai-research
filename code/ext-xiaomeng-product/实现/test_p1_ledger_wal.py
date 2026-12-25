from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from p1_ledger_wal import (
    DurableWAL,
    TrustAnchorError,
    TrustAnchorStore,
    WALIOError,
    WALLockError,
    WALPathLock,
    WALRecord,
    WALReceipt,
    WALValidationError,
    canonical_digest,
)

_MAGIC = b"P1WAL001"
_HEADER = struct.Struct(">8sQ")
_TRAILER = struct.Struct(">I32s")


def _event(ledger_id: str, sequence: int = 1, previous: str | None = None) -> dict:
    value = {
        "schema": "p1-ledger-v8",
        "protocol": "p1-ledger-v8",
        "producer": "p1_ledger_core",
        "ledger_id": ledger_id,
        "event_id": f"event-{sequence}",
        "command_id": f"command-{sequence}",
        "operation_id": f"operation-{sequence}",
        "ledger_sequence": sequence,
        "previous_event_sha256": previous,
        "payload": {"sequence": sequence},
    }
    value["payload_sha256"] = canonical_digest(value["payload"])
    value["event_sha256"] = canonical_digest(value)
    return value


def _frame(event: dict) -> bytes:
    body = json.dumps(event, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _HEADER.pack(_MAGIC, len(body)) + body + _TRAILER.pack(
        zlib.crc32(body) & 0xFFFFFFFF, hashlib.sha256(body).digest()
    )


def test_canonical_digest_and_append_scan_reopen(tmp_path):
    path = tmp_path / "ledger.wal"
    event = _event("ledger-a")
    with DurableWAL(path, ledger_id="ledger-a") as wal:
        receipt = wal.append(event)
        assert receipt == WALReceipt.from_dict(receipt.to_dict())
        assert receipt.sequence == 1
        assert wal.last_sequence == 1
        assert wal.last_event_sha256 == event["event_sha256"]
        assert wal.scan()[0] == WALRecord.from_dict(wal.scan()[0].to_dict())
        assert canonical_digest({"b": 2, "a": 1}) == canonical_digest({"a": 1, "b": 2})
    with DurableWAL(path, ledger_id="ledger-a", create=False) as reopened:
        records = reopened.scan()
        assert len(records) == 1
        assert dict(records[0].event) == event


def test_append_requires_strict_event_chain(tmp_path):
    path = tmp_path / "ledger.wal"
    with DurableWAL(path, ledger_id="ledger-a") as wal:
        with pytest.raises(WALValidationError, match="missing"):
            wal.append({})
        bad = _event("ledger-a")
        bad["previous_event_sha256"] = "0" * 64
        bad["event_sha256"] = canonical_digest(bad)
        with pytest.raises(WALValidationError, match="first WAL event"):
            wal.append(bad)
        with pytest.raises(WALValidationError, match="ledger_id"):
            wal.append(_event("ledger-b"))
        with pytest.raises(WALValidationError, match="schema"):
            wrong = _event("ledger-a")
            wrong["schema"] = "p1-ledger-v6"
            wrong["event_sha256"] = canonical_digest(wrong)
            wal.append(wrong)
        wal.append(_event("ledger-a"))
        bad_second = _event("ledger-a", 3, "0" * 64)
        with pytest.raises(WALValidationError, match="contiguous"):
            wal.append(bad_second)
        bad_link = _event("ledger-a", 2, "0" * 64)
        with pytest.raises(WALValidationError, match="link"):
            wal.append(bad_link)


@pytest.mark.parametrize("mutation", ["magic", "length", "crc", "sha", "json"])
def test_corrupt_frame_is_rejected(tmp_path, mutation):
    path = tmp_path / f"{mutation}.wal"
    raw = bytearray(_frame(_event("ledger-a")))
    if mutation == "magic":
        raw[0] ^= 1
    elif mutation == "length":
        raw[8:16] = struct.pack(">Q", 1)
    elif mutation == "crc":
        raw[-36] ^= 1
    elif mutation == "sha":
        raw[-1] ^= 1
    else:
        body_start = _HEADER.size
        raw[body_start] = ord("!")
    if mutation in {"length", "json"}:
        # Rebuild the outer checksums so this reaches the intended semantic layer.
        body_length = struct.unpack(">Q", raw[8:16])[0]
        body = bytes(raw[_HEADER.size:_HEADER.size + body_length])
        if mutation == "json":
            body = bytes([ord("!")]) + body[1:]
            raw[_HEADER.size:_HEADER.size + body_length] = body
        raw[-36:-32] = struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        raw[-32:] = hashlib.sha256(body).digest()
    path.write_bytes(raw)
    with pytest.raises(WALValidationError):
        DurableWAL(path, ledger_id="ledger-a", create=False)


def test_truncated_frame_and_link_corruption_are_rejected(tmp_path):
    path = tmp_path / "truncated.wal"
    raw = _frame(_event("ledger-a"))
    path.write_bytes(raw[:-1])
    with pytest.raises(WALValidationError, match="truncated"):
        DurableWAL(path, ledger_id="ledger-a", create=False)

    linked = tmp_path / "linked.wal"
    first = _event("ledger-a")
    second = _event("ledger-a", 2, first["event_sha256"])
    linked.write_bytes(_frame(first) + _frame(second))
    data = bytearray(linked.read_bytes())
    second_start = len(_frame(first)) + _HEADER.size
    payload_start = second_start
    data[payload_start] ^= 1
    linked.write_bytes(data)
    with pytest.raises(WALValidationError):
        DurableWAL(linked, ledger_id="ledger-a", create=False)


@pytest.mark.parametrize("stage", [
    "before_frame_write", "after_frame_write_before_flush",
    "after_flush_before_fsync", "after_fsync_before_return",
])
def test_failure_stage_is_explicit_and_does_not_allow_blind_append(tmp_path, stage):
    path = tmp_path / f"{stage}.wal"
    def fail(current):
        if current == stage:
            raise RuntimeError(stage)
    wal = DurableWAL(path, ledger_id="ledger-a", failure_injector=fail)
    with pytest.raises(RuntimeError, match=stage):
        wal.append(_event("ledger-a"))
    if stage == "after_fsync_before_return":
        assert wal.scan()[0].sequence == 1
    else:
        with pytest.raises(WALIOError, match="uncertain"):
            wal.append(_event("ledger-a"))
        # An interrupted frame may already be a complete durable record; the
        # required operation is an explicit scan before any further append.
        records = wal.scan()
        assert len(records) in {0, 1}
    wal.close()


def test_lock_is_reentrant_and_second_process_cannot_acquire(tmp_path):
    lock_path = tmp_path / "ledger.lock"
    lock = WALPathLock(lock_path)
    lock.acquire()
    lock.acquire()
    child = subprocess.run([
        sys.executable, "-c",
        "import sys; from p1_ledger_wal import WALPathLock, WALLockError; "
        "p=sys.argv[1]; l=WALPathLock(p); "
        "\ntry: l.acquire()\nexcept WALLockError: raise SystemExit(0)\nraise SystemExit(1)",
        str(lock_path),
    ], capture_output=True, text=True, timeout=10)
    assert child.returncode == 0, child.stderr
    lock.release()
    lock.release()
    lock.release()
    with lock.locked():
        pass


def test_trust_anchor_is_monotonic_and_strict(tmp_path):
    path = tmp_path / "anchor.json"
    store = TrustAnchorStore(path, ledger_id="ledger-a")
    initial = store.anchor
    assert initial.latest_anchored_head_sequence == 0
    assert initial.latest_anchored_head_hash == initial.genesis_commitment
    head = "a" * 64
    updated = store.update(head_sequence=1, head_hash=head)
    assert updated.latest_anchored_head_sequence == 1
    assert updated.anchor_generation == initial.anchor_generation + 1
    assert store.update(head_sequence=1, head_hash=head) == updated
    with pytest.raises(TrustAnchorError, match="backward"):
        store.update(head_sequence=0, head_hash=head)
    with pytest.raises(TrustAnchorError, match="replace"):
        store.update(head_sequence=1, head_hash="b" * 64)
    store.close()
    with TrustAnchorStore(path, ledger_id="ledger-a", create=False) as reopened:
        assert reopened.anchor == updated
    with pytest.raises(TrustAnchorError, match="identity"):
        TrustAnchorStore(path, ledger_id="ledger-b", create=False)


def test_trust_anchor_corruption_and_receipt_strictness(tmp_path):
    path = tmp_path / "anchor.json"
    with TrustAnchorStore(path, ledger_id="ledger-a") as store:
        value = store.anchor.to_dict()
        value["anchor_sha256"] = "0" * 64
        path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(TrustAnchorError, match="anchor_sha256"):
        TrustAnchorStore(path, ledger_id="ledger-a", create=False)
    with pytest.raises(WALValidationError, match="fields"):
        WALReceipt.from_dict({})
    with pytest.raises(WALValidationError, match="fields"):
        WALRecord.from_dict({})


def test_missing_wal_and_closed_objects_fail_cleanly(tmp_path):
    with pytest.raises(WALIOError, match="does not exist"):
        DurableWAL(tmp_path / "missing.wal", ledger_id="ledger-a", create=False)
    wal = DurableWAL(tmp_path / "closed.wal", ledger_id="ledger-a")
    wal.close()
    wal.close()
    with pytest.raises(WALIOError, match="closed"):
        wal.scan()
    store = TrustAnchorStore(tmp_path / "closed-anchor.json", ledger_id="ledger-a")
    store.close()
    store.close()
    with pytest.raises(TrustAnchorError, match="closed"):
        _ = store.anchor


@pytest.mark.parametrize("raw", ["{", "not-json", '{"ledger_id":"ledger-a"} trailing'])
def test_trust_anchor_unreadable_content_is_rejected(tmp_path, raw):
    path = tmp_path / "anchor.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(TrustAnchorError, match="unreadable"):
        TrustAnchorStore(path, ledger_id="ledger-a", create=False)


def test_trust_anchor_directory_sync_failure_is_fail_closed(tmp_path, monkeypatch):
    path = tmp_path / "anchor.json"
    store = TrustAnchorStore(path, ledger_id="ledger-a")
    initial = store.anchor

    monkeypatch.setattr("p1_ledger_wal.fsync_directory", lambda target: False)
    try:
        with pytest.raises(TrustAnchorError, match="atomic write failed"):
            store.update(head_sequence=1, head_hash="a" * 64)
        with pytest.raises(TrustAnchorError, match="closed"):
            _ = store.anchor
    finally:
        store.close()
    with TrustAnchorStore(path, ledger_id="ledger-a", create=False) as reopened:
        assert reopened.anchor.latest_anchored_head_sequence == 1
        assert reopened.anchor.anchor_generation == initial.anchor_generation + 1


def test_trust_anchor_stale_temp_does_not_block_monotonic_update(tmp_path):
    path = tmp_path / "anchor.json"
    stale = tmp_path / ".anchor.json.interrupted.tmp"
    stale.write_text("incomplete", encoding="utf-8")
    with TrustAnchorStore(path, ledger_id="ledger-a") as store:
        updated = store.update(head_sequence=1, head_hash="a" * 64)
        assert updated.latest_anchored_head_sequence == 1
        assert store.anchor == updated
    assert stale.read_text(encoding="utf-8") == "incomplete"
    with TrustAnchorStore(path, ledger_id="ledger-a", create=False) as reopened:
        assert reopened.anchor.latest_anchored_head_sequence == 1


def test_recover_torn_tail_keeps_valid_prefix_and_rejects_middle_damage(tmp_path):
    path = tmp_path / "recover.wal"
    first = _event("ledger-a")
    with DurableWAL(path, ledger_id="ledger-a") as wal:
        wal.append(first)
    valid = path.read_bytes()
    path.write_bytes(valid + valid[:11])
    with pytest.raises(WALValidationError, match="truncated"):
        DurableWAL(path, ledger_id="ledger-a", create=False)
    with DurableWAL(path, ledger_id="ledger-a", create=False, _allow_torn_tail=True) as wal:
        records = wal.recover_torn_tail()
        assert len(records) == 1
        assert records[0].event_sha256 == first["event_sha256"]
        assert wal.last_sequence == 1
    assert path.read_bytes() == valid

    middle = tmp_path / "middle.wal"
    middle.write_bytes(bytearray(valid))
    data = bytearray(middle.read_bytes())
    data[0] ^= 1
    middle.write_bytes(data)
    with pytest.raises(WALValidationError, match="magic"):
        DurableWAL(middle, ledger_id="ledger-a", create=False, _allow_torn_tail=True)
