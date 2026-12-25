from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, cast

import p1_ledger_core

import pytest

from p1_ledger_core import (
    LifecycleState,
    LedgerValidationError,
    OutcomeFact,
    PredictionLifecycleLedger,
)
from p1_ledger_wal import DurableWAL, WALIOError, WALValidationError


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_durable_mode_requires_explicit_identity_and_empty_wal(tmp_path):
    wal = tmp_path / "ledger.wal"
    with pytest.raises(LedgerValidationError, match="explicit"):
        PredictionLifecycleLedger(durable_wal_path=wal)
    ledger = PredictionLifecycleLedger(ledger_id="ledger-a", durable_wal_path=wal)
    ledger.issue_prediction([1.0], action=0, command_id="cmd-a")
    ledger.close()
    with pytest.raises(LedgerValidationError, match="already has"):
        PredictionLifecycleLedger(ledger_id="ledger-a", durable_wal_path=wal)


def test_durable_checkpoint_tail_replay_and_command_idempotency(tmp_path):
    wal_path = tmp_path / "ledger.wal"
    checkpoint = tmp_path / "ledger.json"
    ledger = PredictionLifecycleLedger(ledger_id="ledger-b", durable_wal_path=wal_path)
    first = ledger.issue_prediction([1.0], action=0, command_id="cmd-first")
    ledger.save_checkpoint(checkpoint)
    second = ledger.issue_prediction([2.0], action=0, command_id="cmd-second")
    assert ledger.durable_wal_head == 2
    ledger.close()

    restored = PredictionLifecycleLedger.load_checkpoint(
        checkpoint, durable_wal_path=wal_path
    )
    assert restored.ledger_state.ledger_sequence == 4
    assert second.prediction_id in restored.entries
    before = restored.ledger_state.ledger_sequence
    replayed = restored.issue_prediction([1.0], action=0, command_id="cmd-first")
    assert replayed.to_dict() == first.to_dict()
    assert restored.ledger_state.ledger_sequence == before
    assert restored.durable_wal_head == before
    restored.close()


def test_load_revalidates_wal_after_durable_pending_recovery(tmp_path, monkeypatch):
    wal_path = tmp_path / "recovery-final-check.wal"
    checkpoint = tmp_path / "recovery-final-check.json"
    ledger = PredictionLifecycleLedger(ledger_id="ledger-recovery-final", durable_wal_path=wal_path)
    issued = ledger.issue_prediction([1.0], action=0, command_id="cmd-issue")
    ledger.save_checkpoint(checkpoint)
    ledger.close()
    calls: list[tuple[int | None, tuple[str, ...], int]] = []
    original = PredictionLifecycleLedger._validate_entries_against_wal

    def observe(self, records, *, checkpoint_head=None):
        calls.append((
            checkpoint_head,
            tuple(sorted(entry.lifecycle_state.value for entry in self._state.entries.values())),
            max((record.sequence for record in records), default=0),
        ))
        return original(self, records, checkpoint_head=checkpoint_head)

    monkeypatch.setattr(PredictionLifecycleLedger, "_validate_entries_against_wal", observe)
    restored = PredictionLifecycleLedger.load_checkpoint(checkpoint, durable_wal_path=wal_path)
    try:
        assert restored.entries[issued.prediction_id].lifecycle_state is LifecycleState.INCONCLUSIVE
        assert calls[-1] == (None, ("INCONCLUSIVE",), restored.ledger_state.ledger_sequence)
        assert restored.durable_wal_head == restored.ledger_state.ledger_sequence
        assert restored._durable_wal is not None
        assert restored._durable_wal.last_event_sha256 == restored.ledger_state.journal_tail_hash
    finally:
        restored.close()


def test_durable_wal_terminal_event_precedes_pending_recovery(tmp_path):
    wal_path = tmp_path / "terminal.wal"
    checkpoint = tmp_path / "terminal.json"
    ledger = PredictionLifecycleLedger(ledger_id="ledger-c", durable_wal_path=wal_path)
    issued = ledger.issue_prediction([1.0], action=0, command_id="cmd-issue")
    ledger.save_checkpoint(checkpoint)
    ledger.submit_outcome(
        OutcomeFact("UNKNOWN", prediction_id=issued.prediction_id, trace_id=issued.trace_id),
        command_id="cmd-outcome",
    )
    ledger.close()

    restored = PredictionLifecycleLedger.load_checkpoint(
        checkpoint, durable_wal_path=wal_path
    )
    assert restored.entries[issued.prediction_id].lifecycle_state is LifecycleState.UNKNOWN
    assert not any(
        event["event_type"] == "recovery.interrupted"
        and event["payload"]["entry"]["prediction_id"] == issued.prediction_id
        for event in restored.journal
    )
    restored.close()


def test_durable_replay_does_not_dispatch_subscribers(tmp_path):
    wal_path = tmp_path / "observer.wal"
    checkpoint = tmp_path / "observer.json"
    ledger = PredictionLifecycleLedger(ledger_id="ledger-d", durable_wal_path=wal_path)
    ledger.issue_prediction([1.0], action=0, command_id="cmd-1")
    ledger.save_checkpoint(checkpoint)
    ledger.issue_prediction([2.0], action=0, command_id="cmd-2")
    ledger.close()

    restored = PredictionLifecycleLedger.load_checkpoint(
        checkpoint, durable_wal_path=wal_path
    )
    calls: list[str] = []
    restored.subscribe(lambda event: calls.append(event["event_id"]))
    restored.rebuild_views()
    assert calls == []
    assert restored.get_delivery_errors() == ()
    restored.close()


def test_durable_append_then_state_failure_is_fail_closed(tmp_path):
    wal_path = tmp_path / "failure.wal"
    checkpoint = tmp_path / "failure.json"
    ledger = PredictionLifecycleLedger(ledger_id="ledger-e", durable_wal_path=wal_path)
    ledger.save_checkpoint(checkpoint)

    def fail(stage: str) -> None:
        if stage == "before_state_commit":
            raise RuntimeError("injected state replacement failure")

    # Use a fresh ledger so the injection is active only for the uncertain write.
    ledger.close()
    failing = PredictionLifecycleLedger(
        ledger_id="ledger-e", durable_wal_path=tmp_path / "empty.wal",
        failure_injector=fail,
    )
    with pytest.raises(RuntimeError, match="state replacement"):
        failing.issue_prediction([1.0], action=0, command_id="cmd-fail")
    assert failing.durable_wal_head == 1
    with pytest.raises(LedgerValidationError, match="uncertain|not writable"):
        failing.issue_prediction([2.0], action=0, command_id="cmd-after-fail")
    failing.close()

    # The original empty checkpoint plus the durable WAL is recoverable.
    recovered = PredictionLifecycleLedger.load_checkpoint(
        checkpoint, durable_wal_path=tmp_path / "empty.wal"
    )
    assert recovered.ledger_state.ledger_sequence == 2
    assert len(recovered.entries) == 1
    recovered.close()


def test_durable_wal_corruption_is_rejected_before_partial_load(tmp_path):
    wal_path = tmp_path / "corrupt.wal"
    ledger = PredictionLifecycleLedger(ledger_id="ledger-f", durable_wal_path=wal_path)
    ledger.issue_prediction([1.0], action=0, command_id="cmd-1")
    ledger.close()
    raw = bytearray(wal_path.read_bytes())
    raw[-1] ^= 1
    wal_path.write_bytes(raw)
    with pytest.raises(WALValidationError):
        PredictionLifecycleLedger(ledger_id="ledger-f", durable_wal_path=wal_path)


@pytest.mark.parametrize("kill_stage", [
    "before_frame_write", "after_frame_write_before_flush",
    "after_flush_before_fsync", "after_fsync_before_return",
    "before_state_commit",
])
def test_real_subprocess_exit_at_durable_commit_points_recovers(tmp_path, kill_stage):
    wal_path = tmp_path / f"crash-{kill_stage}.wal"
    checkpoint = tmp_path / f"crash-{kill_stage}.json"
    driver = """
import os, sys
from p1_ledger_core import PredictionLifecycleLedger
wal = sys.argv[1]
cp = sys.argv[2]
kill_stage = sys.argv[3]
def fail(stage):
    if stage == kill_stage:
        os._exit(91)
ledger = PredictionLifecycleLedger(ledger_id='ledger-crash', durable_wal_path=wal,
                                    failure_injector=fail)
ledger.save_checkpoint(cp)
ledger.issue_prediction([3.0], action=0, command_id='cmd-crash')
"""
    child = subprocess.run(
        [sys.executable, "-c", driver, str(wal_path), str(checkpoint), kill_stage],
        cwd=str(Path(__file__).parent),
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent)},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert child.returncode == 91, child.stderr
    if kill_stage == "before_frame_write":
        with DurableWAL(wal_path, ledger_id="ledger-crash", create=False) as wal:
            assert wal.last_sequence == 0
        restored = PredictionLifecycleLedger.load_checkpoint(
            checkpoint, durable_wal_path=wal_path
        )
        assert restored.entries == {}
        restored.close()
        return
    # A kill during frame construction/fsync may leave a torn tail; explicit
    # salvage is required before the core can prove the WAL prefix.
    if kill_stage in {"after_frame_write_before_flush", "after_flush_before_fsync"}:
        with DurableWAL(wal_path, ledger_id="ledger-crash", create=False,
                        _allow_torn_tail=True) as wal:
            wal.recover_torn_tail()
    restored = PredictionLifecycleLedger.load_checkpoint(
        checkpoint, durable_wal_path=wal_path
    )
    assert len(restored.entries) == 1
    entry = next(iter(restored.entries.values()))
    assert entry.lifecycle_state is LifecycleState.INCONCLUSIVE
    assert any(event["event_type"] == "recovery.interrupted" for event in restored.journal)
    restored.close()


def test_trust_anchor_advances_only_on_checkpoint_and_tail_replay_does_not_move_it(tmp_path):
    wal_path = tmp_path / "anchored.wal"
    checkpoint = tmp_path / "anchored.json"
    anchor_path = tmp_path / "external" / "ledger.anchor"
    ledger = PredictionLifecycleLedger(
        ledger_id="ledger-anchor",
        durable_wal_path=wal_path,
        durable_trust_anchor_path=anchor_path,
    )
    first = ledger.issue_prediction([1.0], action=0, command_id="cmd-1")
    assert ledger.trust_anchor_head == 0
    ledger.save_checkpoint(checkpoint)
    assert ledger.trust_anchor_head == 1
    ledger.issue_prediction([2.0], action=0, command_id="cmd-2")
    assert ledger.trust_anchor_head == 1
    ledger.close()

    restored = PredictionLifecycleLedger.load_checkpoint(
        checkpoint,
        durable_wal_path=wal_path,
        durable_trust_anchor_path=anchor_path,
    )
    assert restored.ledger_state.ledger_sequence == 4
    assert restored.trust_anchor_head == 1
    anchor_before = restored.trust_anchor_head
    rebuilt = restored.rebuild_views()
    assert rebuilt["ledger_sequence"] == restored.ledger_state.ledger_sequence
    assert restored.trust_anchor_head == anchor_before
    restored.save_checkpoint(checkpoint)
    assert restored.trust_anchor_head == restored.ledger_state.ledger_sequence
    assert restored.durable_wal_head == restored.trust_anchor_head
    restored.close()


def test_checkpoint_beyond_external_anchor_is_rejected_after_anchor_update_failure(tmp_path):
    wal_path = tmp_path / "unanchored.wal"
    checkpoint = tmp_path / "unanchored.json"
    anchor_path = tmp_path / "external" / "ledger.anchor"
    ledger = PredictionLifecycleLedger(
        ledger_id="ledger-unanchored",
        durable_wal_path=wal_path,
        durable_trust_anchor_path=anchor_path,
    )
    ledger.issue_prediction([1.0], action=0, command_id="cmd-1")
    ledger.save_checkpoint(checkpoint)
    ledger.issue_prediction([2.0], action=0, command_id="cmd-2")
    assert ledger.trust_anchor_head == 1

    def fail_update(**kwargs):
        from p1_ledger_wal import TrustAnchorError
        raise TrustAnchorError("injected anchor update failure")

    anchor = ledger._durable_trust_anchor
    assert anchor is not None
    anchor.update = fail_update
    with pytest.raises(Exception, match="anchor update failure"):
        ledger.save_checkpoint(checkpoint)
    ledger.close()
    with pytest.raises(LedgerValidationError, match="not covered"):
        PredictionLifecycleLedger.load_checkpoint(
            checkpoint,
            durable_wal_path=wal_path,
            durable_trust_anchor_path=anchor_path,
        )


def test_rebuild_and_close_release_explicit_anchor_and_wal_locks(tmp_path):
    wal_path = tmp_path / "locks.wal"
    checkpoint = tmp_path / "locks.json"
    anchor_path = tmp_path / "external" / "locks.anchor"
    ledger = PredictionLifecycleLedger(
        ledger_id="ledger-locks",
        durable_wal_path=wal_path,
        durable_trust_anchor_path=anchor_path,
    )
    ledger.issue_prediction([1.0], action=0, command_id="cmd-1")
    ledger.save_checkpoint(checkpoint)
    assert ledger.trust_anchor_head == 1
    ledger.rebuild_views()
    ledger.close()
    reopened = PredictionLifecycleLedger.load_checkpoint(
        checkpoint,
        durable_wal_path=wal_path,
        durable_trust_anchor_path=anchor_path,
    )
    try:
        assert reopened.trust_anchor_head == 1
    finally:
        reopened.close()


def _checkpoint_digest(payload: dict) -> str:
    unsigned = dict(payload)
    unsigned.pop("snapshot_sha256", None)
    return p1_ledger_core._digest(unsigned)


def _write_resigned_checkpoint(path: Path, payload: dict) -> None:
    payload["snapshot_sha256"] = _checkpoint_digest(payload)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )


def _build_pruned_terminal_durable_ledger(tmp_path: Path):
    wal_path = tmp_path / "pruned.wal"
    checkpoint = tmp_path / "pruned.json"
    ledger = PredictionLifecycleLedger(
        ledger_id="ledger-pruned",
        journal_limit=2,
        durable_wal_path=wal_path,
    )
    entries = []
    for value in (1.0, 2.0, 3.0, 4.0):
        entry = ledger.issue_prediction([value], action=0, command_id=f"issue-{value}").entry
        ledger.submit_outcome(
            OutcomeFact(
                "UNKNOWN", prediction_id=entry.prediction_id, trace_id=entry.trace_id,
            ),
            command_id=f"outcome-{value}",
        )
        entries.append(entry)
    ledger.save_checkpoint(checkpoint)
    ledger.close()
    return wal_path, checkpoint, entries


def test_unanchored_durable_wal_rejects_resigned_pruned_terminal_checkpoint(tmp_path):
    wal_path, checkpoint, entries = _build_pruned_terminal_durable_ledger(tmp_path)
    genuine = PredictionLifecycleLedger.load_checkpoint(checkpoint, durable_wal_path=wal_path)
    try:
        assert genuine.entries[entries[0].prediction_id].lifecycle_state is LifecycleState.UNKNOWN
    finally:
        genuine.close()

    payload = _load(checkpoint)
    prediction_id = entries[0].prediction_id
    entry = next(item for item in payload["entries"] if item["prediction_id"] == prediction_id)
    initial_fact = entry["hashes"]["initial_fact_sha256"]
    entry["lifecycle_state"] = "PENDING"
    base = payload["journal_base"]
    pending_digest = p1_ledger_core._digest({
        "previous": p1_ledger_core._digest({
            "prediction_id": prediction_id,
            "initial_fact_sha256": initial_fact,
            "state": "ABSENT",
        }),
        "event_type": "prediction.issued",
        "lifecycle_path": ["PREDICTED", "PENDING"],
        "initial_fact_sha256": initial_fact,
        "post_state": "PENDING",
    })
    state_digest = p1_ledger_core._digest({
        "prediction_id": prediction_id,
        "initial_fact_sha256": initial_fact,
        "lifecycle_state": "PENDING",
    })
    base["lifecycle_states"][prediction_id] = "PENDING"
    base["lifecycle_digests"][prediction_id] = pending_digest
    base["lifecycle_anchors"][prediction_id] = p1_ledger_core._digest({
        "entry_lifecycle_state_sha256": state_digest,
        "lifecycle_digest": pending_digest,
    })
    del base["terminal_lifecycle_anchors"][prediction_id]
    terminals = [item for item in payload["entries"] if item["lifecycle_state"] != "PENDING"]
    payload["ledger_state"]["terminal_high_watermark"] = max(
        item["prediction_sequence"] for item in terminals
    )
    payload["ledger_state"]["contiguous_terminal_frontier"] = 0
    views = payload["views_metadata"]
    ordered = sorted(payload["entries"], key=lambda item: item["prediction_sequence"])
    views["entries_sha256"] = p1_ledger_core._digest(ordered)
    views["pending_ids"] = [item["prediction_id"] for item in ordered if item["lifecycle_state"] == "PENDING"]
    views["terminal_ids"] = [item["prediction_id"] for item in ordered if item["lifecycle_state"] != "PENDING"]
    views["terminal_sequences"] = [item["prediction_sequence"] for item in ordered if item["lifecycle_state"] != "PENDING"]
    forged = tmp_path / "forged-pruned.json"
    _write_resigned_checkpoint(forged, payload)

    with pytest.raises(LedgerValidationError, match="does not match the durable WAL"):
        PredictionLifecycleLedger.load_checkpoint(forged, durable_wal_path=wal_path)


def test_durable_wal_rejects_checkpoint_state_missing_committed_entry(tmp_path):
    wal_path, checkpoint, entries = _build_pruned_terminal_durable_ledger(tmp_path)
    restored = PredictionLifecycleLedger.load_checkpoint(checkpoint, durable_wal_path=wal_path)
    state = cast(Any, restored._state)
    original_entries = state.entries
    try:
        first = entries[0]
        # LedgerState's own sequence invariant rejects this forged condition
        # earlier in a normal checkpoint load. Bypass it only to exercise the
        # final WAL cross-check's reverse-direction guard directly.
        object.__setattr__(
            state,
            "entries",
            {
                prediction_id: entry
                for prediction_id, entry in original_entries.items()
                if prediction_id != first.prediction_id
            },
        )
        wal = restored._durable_wal
        assert wal is not None
        with pytest.raises(LedgerValidationError, match="missing prediction entries"):
            restored._validate_entries_against_wal(wal.scan())
    finally:
        object.__setattr__(state, "entries", original_entries)
        restored.close()


def test_checkpoint_directory_sync_precedes_anchor_advance(tmp_path, monkeypatch):
    wal_path = tmp_path / "ordered.wal"
    checkpoint = tmp_path / "ordered.json"
    anchor_path = tmp_path / "external" / "ordered.anchor"
    ledger = PredictionLifecycleLedger(
        ledger_id="ledger-ordered", durable_wal_path=wal_path,
        durable_trust_anchor_path=anchor_path,
    )
    ledger.issue_prediction([1.0], action=0, command_id="cmd-1")
    order: list[str] = []
    original_sync = p1_ledger_core.fsync_directory
    anchor = ledger._durable_trust_anchor
    assert anchor is not None
    original_update = anchor.update

    def record_sync(path):
        assert Path(path) == checkpoint
        assert checkpoint.is_file()
        order.append("directory-sync")
        return original_sync(path)

    def record_update(**kwargs):
        assert order == ["directory-sync"]
        order.append("anchor-update")
        return original_update(**kwargs)

    monkeypatch.setattr(p1_ledger_core, "fsync_directory", record_sync)
    monkeypatch.setattr(anchor, "update", record_update)
    try:
        ledger.save_checkpoint(checkpoint)
        assert order == ["directory-sync", "anchor-update"]
    finally:
        ledger.close()


def test_checkpoint_directory_sync_failure_is_not_reported_as_success(tmp_path, monkeypatch):
    wal_path = tmp_path / "sync-failure.wal"
    checkpoint = tmp_path / "sync-failure.json"
    ledger = PredictionLifecycleLedger(ledger_id="ledger-sync-failure", durable_wal_path=wal_path)
    ledger.issue_prediction([1.0], action=0, command_id="cmd-1")

    def unsupported_sync(path):
        return False

    monkeypatch.setattr(p1_ledger_core, "fsync_directory", unsupported_sync)
    try:
        with pytest.raises(WALIOError, match="checkpoint directory fsync failed"):
            ledger.save_checkpoint(checkpoint)
        assert checkpoint.is_file()
        assert ledger.trust_anchor_head is None
    finally:
        ledger.close()


def test_close_waits_for_inflight_durable_append(tmp_path):
    wal_path = tmp_path / "close-linearized.wal"
    ledger = PredictionLifecycleLedger(ledger_id="ledger-close", durable_wal_path=wal_path)
    entered = threading.Event()
    release = threading.Event()
    close_done = threading.Event()
    failures: list[BaseException] = []
    wal = ledger._durable_wal
    assert wal is not None
    original_append = wal.append

    def blocked_append(event):
        entered.set()
        assert release.wait(timeout=10)
        return original_append(event)

    wal.append = blocked_append

    def issue() -> None:
        try:
            ledger.issue_prediction([1.0], action=0, command_id="cmd-close")
        except BaseException as exc:
            failures.append(exc)

    def close() -> None:
        try:
            ledger.close()
        except BaseException as exc:
            failures.append(exc)
        finally:
            close_done.set()

    writer = threading.Thread(target=issue)
    closer = threading.Thread(target=close)
    writer.start()
    assert entered.wait(timeout=10)
    closer.start()
    assert not close_done.wait(timeout=0.1)
    release.set()
    writer.join(timeout=10)
    closer.join(timeout=10)
    assert not writer.is_alive()
    assert not closer.is_alive()
    assert failures == []
    with pytest.raises(LedgerValidationError, match="closed"):
        ledger.issue_prediction([2.0], action=0, command_id="cmd-after-close")


def test_subprocess_exit_after_checkpoint_replace_before_anchor_update_rejects_load(tmp_path):
    wal_path = tmp_path / "replace-window.wal"
    checkpoint = tmp_path / "replace-window.json"
    anchor_path = tmp_path / "external" / "replace-window.anchor"
    driver = """
import os, sys
from p1_ledger_core import PredictionLifecycleLedger
wal, checkpoint, anchor = sys.argv[1:]
ledger = PredictionLifecycleLedger(
    ledger_id='ledger-replace-window', durable_wal_path=wal,
    durable_trust_anchor_path=anchor,
)
ledger.issue_prediction([1.0], action=0, command_id='cmd-first')
ledger.save_checkpoint(checkpoint)
ledger.issue_prediction([2.0], action=0, command_id='cmd-second')
def exit_after_replace(**kwargs):
    os._exit(92)
ledger._durable_trust_anchor.update = exit_after_replace
ledger.save_checkpoint(checkpoint)
"""
    child = subprocess.run(
        [sys.executable, "-c", driver, str(wal_path), str(checkpoint), str(anchor_path)],
        cwd=str(Path(__file__).parent),
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent)},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert child.returncode == 92, child.stderr
    with pytest.raises(LedgerValidationError, match="not covered"):
        PredictionLifecycleLedger.load_checkpoint(
            checkpoint, durable_wal_path=wal_path,
            durable_trust_anchor_path=anchor_path,
        )


def test_subprocess_restart_replays_same_command_id_without_new_wal_fact(tmp_path):
    wal_path = tmp_path / "reissue.wal"
    checkpoint = tmp_path / "reissue.json"
    driver = """
import sys
from p1_ledger_core import PredictionLifecycleLedger
wal, checkpoint = sys.argv[1:]
ledger = PredictionLifecycleLedger(ledger_id='ledger-reissue', durable_wal_path=wal)
ledger.save_checkpoint(checkpoint)
ledger.issue_prediction([1.0], action=0, command_id='cmd-reissue')
"""
    child = subprocess.run(
        [sys.executable, "-c", driver, str(wal_path), str(checkpoint)],
        cwd=str(Path(__file__).parent),
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent)},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert child.returncode == 0, child.stderr
    restored = PredictionLifecycleLedger.load_checkpoint(checkpoint, durable_wal_path=wal_path)
    try:
        before = restored.durable_wal_head
        replayed = restored.issue_prediction([1.0], action=0, command_id="cmd-reissue")
        assert replayed.prediction_id in restored.entries
        assert restored.durable_wal_head == before
    finally:
        restored.close()
