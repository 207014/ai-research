"""Focused tests for the independent offline governance journal primitive."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any, Callable

import pytest

from dn_memory_governance_journal import (
    CANDIDATE,
    FACT_SOURCE,
    GOVERNANCE_JOURNAL_MAGIC,
    GOVERNANCE_JOURNAL_PRODUCER,
    GOVERNANCE_JOURNAL_PROTOCOL,
    GOVERNANCE_JOURNAL_SCHEMA,
    INFRASTRUCTURE_ONLY,
    JournalReceipt,
    JournalRecord,
    GovernanceJournalError,
    GovernanceJournalIOError,
    GovernanceJournalLockError,
    GovernanceStateJournal,
)

_HEADER = struct.Struct(">8sQ")
_TRAILER = struct.Struct(">I32s")


def canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def make_event(
    *,
    sequence: int = 1,
    previous: str | None = None,
    operation_id: str | None = None,
    revision_before: int = 0,
    revision_after: int = 1,
    event_type: str | None = "state",
    operations: list[dict[str, Any]] | None = None,
    store_id: str = "store-test",
    ledger_id: str = "ledger-test",
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "schema": GOVERNANCE_JOURNAL_SCHEMA,
        "protocol": GOVERNANCE_JOURNAL_PROTOCOL,
        "producer": GOVERNANCE_JOURNAL_PRODUCER,
        "store_id": store_id,
        "ledger_id": ledger_id,
        "journal_sequence": sequence,
        "previous_event_sha256": previous,
        "operation_id": operation_id or f"operation-{sequence}",
        "revision_before": revision_before,
        "revision_after": revision_after,
        "source_ledger_sequence": 0,
        "source_ledger_head": 0,
        "source_ledger_tail_sha256": "a" * 64,
        "operations": operations if operations is not None else [{"kind": "set", "key": "value", "value": sequence}],
        "post_state_sha256": "b" * 64,
    }
    if event_type is not None:
        event["event_type"] = event_type
    event["event_sha256"] = hashlib.sha256(canonical(event)).hexdigest()
    return event


def make_genesis(**kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("revision_before", 0)
    kwargs.setdefault("revision_after", 0)
    kwargs.setdefault("event_type", "genesis")
    return make_event(**kwargs)


def open_journal(path: Path, **kwargs: Any) -> GovernanceStateJournal:
    values: dict[str, Any] = {"store_id": "store-test", "ledger_id": "ledger-test"}
    values.update(kwargs)
    return GovernanceStateJournal(path, **values)


def test_module_status_and_public_dataclasses(tmp_path: Path) -> None:
    assert CANDIDATE is True
    assert INFRASTRUCTURE_ONLY is True
    assert FACT_SOURCE is False
    assert GOVERNANCE_JOURNAL_MAGIC != b"P1WAL001"
    receipt = JournalReceipt(1, "operation-1", "a" * 64, 0, 100, 100)
    assert receipt.durable is True
    record = JournalRecord({"x": [1]}, 0, 3)
    assert record.offset_end == 3
    with pytest.raises(TypeError):
        record.event["x"] = 1  # type: ignore[index]


def test_empty_append_scan_and_receipt(tmp_path: Path) -> None:
    path = tmp_path / "governance.journal"
    journal = open_journal(path)
    assert journal.last_sequence == 0
    assert journal.last_event_sha256 is None
    assert journal.size_bytes == 0
    assert journal.scan() == ()
    receipt = journal.append(make_genesis())
    assert receipt.sequence == 1
    assert receipt.event_id == "operation-1"
    assert receipt.event_sha256 == make_genesis()["event_sha256"]
    assert receipt.bytes_written == receipt.offset_end - receipt.offset_start
    assert receipt.durable is True
    records = journal.scan()
    assert len(records) == 1
    assert records[0].event["operation_id"] == "operation-1"
    assert journal.last_sequence == 1
    assert journal.last_event_sha256 == receipt.event_sha256
    journal.close()
    assert journal.closed is True
    assert journal.needs_reopen is False


def test_hash_previous_and_sequence_chain(tmp_path: Path) -> None:
    path = tmp_path / "chain.journal"
    journal = open_journal(path)
    first = make_genesis()
    receipt = journal.append(first)
    second = make_event(
        sequence=2,
        previous=receipt.event_sha256,
        revision_before=0,
        revision_after=1,
    )
    journal.append(second)
    assert [r.event["journal_sequence"] for r in journal.scan()] == [1, 2]
    bad_sequence = make_event(sequence=4, previous=second["event_sha256"])
    with pytest.raises(GovernanceJournalError):
        journal.append(bad_sequence)
    bad_previous = make_event(sequence=2, previous="c" * 64)
    with pytest.raises(GovernanceJournalError):
        journal.append(bad_previous)
    assert journal.last_sequence == 2
    journal.close()


def test_unknown_missing_mismatch_and_revision_rejections(tmp_path: Path) -> None:
    path = tmp_path / "schema.journal"
    journal = open_journal(path)
    base = make_genesis()
    unknown = dict(base)
    unknown["unknown"] = 1
    with pytest.raises(GovernanceJournalError):
        journal.append(unknown)
    missing = dict(base)
    del missing["operations"]
    with pytest.raises(GovernanceJournalError):
        journal.append(missing)
    for field, value in (
        ("schema", "other"),
        ("protocol", "other"),
        ("producer", "other"),
        ("store_id", "other-store"),
        ("ledger_id", "other-ledger"),
    ):
        bad = dict(base)
        bad[field] = value
        with pytest.raises(GovernanceJournalError):
            journal.append(bad)
    not_genesis = make_event(revision_before=0, revision_after=0)
    with pytest.raises(GovernanceJournalError):
        journal.append(not_genesis)
    bad_revision = make_genesis(revision_before=1, revision_after=3)
    with pytest.raises(GovernanceJournalError):
        journal.append(bad_revision)
    journal.close()


def test_non_finite_operations_and_sensitive_keys_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "strict.journal"
    journal = open_journal(path)
    for key, value in (("nan", float("nan")), ("inf", float("inf")),
                       ("negative-inf", float("-inf"))):
        event = make_genesis(operations=[])
        # The local builder cannot hash non-finite JSON; construct the invalid
        # event with a finite placeholder digest so the journal validates it.
        event["operations"] = [{"kind": "set", "value": value}]
        event["event_sha256"] = "a" * 64
        with pytest.raises(GovernanceJournalError):
            journal.append(event)
    for key in ("action", "observation", "outcome", "delta", "record", "records"):
        event = make_genesis(operations=[{"nested": {key: "sensitive"}}])
        with pytest.raises(GovernanceJournalError):
            journal.append(event)
    with pytest.raises(GovernanceJournalError):
        journal.append(make_genesis(operations={"not": "a-list"}))  # type: ignore[arg-type]
    journal.close()


def test_sha_and_numeric_strictness(tmp_path: Path) -> None:
    path = tmp_path / "types.journal"
    journal = open_journal(path)
    base = make_genesis()
    for field in ("previous_event_sha256", "source_ledger_tail_sha256", "post_state_sha256", "event_sha256"):
        bad = dict(base)
        bad[field] = "A" * 64
        with pytest.raises(GovernanceJournalError):
            journal.append(bad)
    for field in ("journal_sequence", "revision_before", "revision_after", "source_ledger_sequence", "source_ledger_head"):
        bad = dict(base)
        bad[field] = -1
        with pytest.raises(GovernanceJournalError):
            journal.append(bad)
    bad = dict(base)
    bad["journal_sequence"] = True
    with pytest.raises(GovernanceJournalError):
        journal.append(bad)
    journal.close()


def test_oversize_rejects_without_state_or_file_change(tmp_path: Path) -> None:
    path = tmp_path / "size.journal"
    first = make_genesis(operations=[])
    frame_size = _HEADER.size + len(canonical(first)) + _TRAILER.size
    journal = open_journal(path, max_bytes=frame_size)
    receipt = journal.append(first)
    before = path.read_bytes()
    with pytest.raises(GovernanceJournalError):
        journal.append(make_event(sequence=2, previous=receipt.event_sha256, operations=[{"value": "x"}]))
    assert path.read_bytes() == before
    assert journal.last_sequence == 1
    assert journal.last_event_sha256 == receipt.event_sha256
    assert journal.size_bytes == frame_size
    journal.close()


def test_middle_corruption_is_never_recovered(tmp_path: Path) -> None:
    path = tmp_path / "middle.journal"
    journal = open_journal(path)
    first = make_genesis()
    r1 = journal.append(first)
    journal.append(make_event(sequence=2, previous=r1.event_sha256))
    journal.close()
    raw = bytearray(path.read_bytes())
    raw[r1.offset_start + _HEADER.size + 2] ^= 0x01
    path.write_bytes(raw)
    with pytest.raises(GovernanceJournalError):
        open_journal(path)
    # Explicit recovery must reject complete-frame corruption too.
    with pytest.raises(GovernanceJournalError):
        open_journal(path, create=False)


def test_same_size_external_tamper_blocks_append(tmp_path: Path) -> None:
    path = tmp_path / "same-size-tamper.journal"
    journal = open_journal(path)
    first = make_genesis()
    receipt = journal.append(first)
    raw = bytearray(path.read_bytes())
    raw[receipt.offset_start + _HEADER.size + 1] ^= 0x01
    path.write_bytes(raw)
    with pytest.raises(GovernanceJournalError):
        journal.append(make_event(sequence=2, previous=receipt.event_sha256))
    assert journal.needs_reopen is True
    with pytest.raises(GovernanceJournalIOError):
        journal.append(make_event(sequence=2, previous=receipt.event_sha256))
    journal.close()


def test_scan_failure_latches_uncertain_state(tmp_path: Path) -> None:
    path = tmp_path / "scan-failure.journal"
    journal = open_journal(path)
    journal.append(make_genesis())
    raw = bytearray(path.read_bytes())
    raw[_HEADER.size + 1] ^= 0x01
    path.write_bytes(raw)
    with pytest.raises(GovernanceJournalError):
        journal.scan()
    assert journal.needs_reopen is True
    with pytest.raises(GovernanceJournalIOError):
        journal.append(make_genesis())
    journal.close()


def test_explicit_torn_tail_recovery(tmp_path: Path) -> None:
    path = tmp_path / "torn.journal"
    journal = open_journal(path)
    first = make_genesis()
    receipt = journal.append(first)
    journal.close()
    with path.open("ab") as stream:
        stream.write(_HEADER.pack(GOVERNANCE_JOURNAL_MAGIC, 40)[:10])
    reopened = open_journal(path, create=False)
    assert reopened.needs_reopen is True
    with pytest.raises(GovernanceJournalError):
        reopened.scan()
    records = reopened.recover_torn_tail()
    assert len(records) == 1
    assert records[0].event["event_sha256"] == receipt.event_sha256
    assert reopened.size_bytes == receipt.offset_end
    second = make_event(sequence=2, previous=receipt.event_sha256)
    reopened.append(second)
    reopened.close()


def test_failure_stages_mark_uncertain_until_scan(tmp_path: Path) -> None:
    stages = (
        "before_frame_write",
        "after_frame_write_before_flush",
        "after_flush_before_fsync",
        "after_fsync_before_return",
        "before_state_commit",
    )
    for stage in stages:
        path = tmp_path / f"failure-{stage}.journal"
        seen: list[str] = []

        def fail(current: str, *, target: str = stage) -> None:
            seen.append(current)
            if current == target:
                raise RuntimeError(target)

        journal = open_journal(path, failure_injector=fail)
        with pytest.raises(RuntimeError, match=stage):
            journal.append(make_genesis())
        assert journal.needs_reopen is True
        with pytest.raises(GovernanceJournalIOError):
            journal.append(make_genesis())
        if stage == "before_frame_write":
            assert journal.scan() == ()
        else:
            assert len(journal.scan()) == 1
        assert journal.needs_reopen is False
        assert stage in seen
        journal.close()


def test_close_reopen_and_lock(tmp_path: Path) -> None:
    path = tmp_path / "lock.journal"
    first = open_journal(path)
    with pytest.raises(GovernanceJournalLockError):
        open_journal(path)
    first.close()
    second = open_journal(path, create=False)
    receipt = second.append(make_genesis())
    assert receipt.sequence == 1
    second.close()


def test_closed_properties_and_reopen_append(tmp_path: Path) -> None:
    path = tmp_path / "reopen.journal"
    journal = open_journal(path)
    receipt = journal.append(make_genesis())
    journal.close()
    with pytest.raises(GovernanceJournalIOError):
        journal.scan()
    reopened = open_journal(path, create=False)
    second = make_event(sequence=2, previous=receipt.event_sha256)
    assert reopened.append(second).sequence == 2
    reopened.close()
