"""P1 ledger core contract tests: module-level L9 rebuild evidence.

The tests prove that a re-signed snapshot cannot forge a truncated PENDING
lifecycle chain: every truncated journal_base entry carries a lifecycle anchor
binding its committed base state and chain digest to the entry's immutable
issue fact, and a truncated PENDING base digest is fully determined by that
entry's issue chain. They also lock the v5/v6 schema boundary (a literal
``p1-ledger-v5`` checkpoint or journal event is rejected by schema/semantic
checks even after every hash is re-signed) and the pruned-terminal boundary:
a hostile full rewrite of an entirely evicted terminal entry lands exactly in
the blind spot the core docstring documents, so the ``known_threat`` test
records its acceptance as a bounded-journal limitation and an L12 durable-WAL
blocker, never as a passing capability.

Scope: these are module-level L9 rebuild / red-team tests for a reconstructable
fact base. They are NOT evidence of a durable WAL, crash recovery, command-id
idempotency, production E2E, open adaptation, a digital body, digital life, or
通用智能. STALE remains a reserved future-only lifecycle state and no test here
requires an ``outcome.stale`` event to pass.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import p1_ledger_replay_cli as replay  # noqa: E402

from p1_ledger_core import (
    Disposition,
    FastStateView,
    LedgerValidationError,
    LifecycleState,
    OutcomeFact,
    PredictionEntry,
    PredictionLifecycleLedger,
    ProbePlan,
    StateEffect,
)


# L9 contract constants
_FAST_STATE_KEYS = frozenset({
    "revision", "ledger_sequence", "observation", "prediction", "error_field",
    "last_status", "state_scope", "simulation_model_overlay",
})
_VIEWS_METADATA_KEYS = frozenset({
    "entries_sha256", "pending_ids", "terminal_ids", "terminal_sequences",
    "fast_state_sha256", "ledger_sequence", "journal_tail_hash",
})
_REBUILD_VIEWS_KEYS = frozenset({"ledger_sequence", "revision", "fast_state", "views_metadata"})


def _plain(value):
    """Recursively convert frozen mappings and tuples to plain JSON values."""
    if hasattr(value, "items"):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _sha256(value):
    """Return the same canonical SHA-256 the core computes for ledger facts."""
    raw = json.dumps(_plain(value), ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _fast_content(view):
    """Return the derived FastState fields without the head binding.

    Every L9 FastStateView is bound to the ledger head it was derived from
    (``ledger_sequence``), so an audit-only commit that advances the head is
    compared by its derived projection content plus an explicit head assertion
    instead of a whole-view equality.
    """
    data = dict(view.to_dict())
    data.pop("ledger_sequence")
    return data


def _assert_deep_frozen(mapping):
    """Assert a rebuild_views result is a deep-frozen read-only mapping."""
    with pytest.raises(TypeError):
        mapping["ledger_sequence"] = 0
    with pytest.raises(TypeError):
        mapping["revision"] = 0
    with pytest.raises(TypeError):
        mapping["views_metadata"] = {}
    with pytest.raises(TypeError):
        mapping["views_metadata"]["pending_ids"] = []
    with pytest.raises(TypeError):
        mapping["views_metadata"]["terminal_ids"][0] = "caller-mutation"
    with pytest.raises(TypeError):
        mapping["fast_state"]["revision"] = 0
    with pytest.raises(TypeError):
        mapping["fast_state"]["simulation_model_overlay"]["0"]["count"] = 0


def _outcome(
    entry: PredictionEntry,
    status: str,
    *,
    values=None,
    source_scope: str = "external",
    sim_only: bool = False,
    evidence=None,
) -> OutcomeFact:
    return OutcomeFact(
        status,
        values=values,
        prediction_id=entry.prediction_id,
        trace_id=entry.trace_id,
        source_scope=source_scope,
        sim_only=sim_only,
        evidence=evidence,
    )


def _checkpoint_hash(payload: dict) -> str:
    unsigned = dict(payload)
    unsigned.pop("snapshot_sha256", None)
    encoded = json.dumps(
        unsigned,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_checkpoint(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_checkpoint(path: Path, payload: dict) -> None:
    payload["snapshot_sha256"] = _checkpoint_hash(payload)
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def _rehash_entry(entry: dict) -> dict:
    """Rebuild a public entry serialization after intentional test tampering."""
    unsigned = dict(entry)
    unsigned["hashes"] = {}
    return PredictionEntry.from_dict(unsigned).to_dict()


def _settled_checkpoint(tmp_path: Path) -> tuple[Path, PredictionLifecycleLedger]:
    ledger = PredictionLifecycleLedger(n_actions=2, journal_limit=8)
    entry = ledger.issue_prediction([1.0], action=1).entry
    ledger.submit_outcome(_outcome(entry, "UNKNOWN", values=[2.0]))
    path = tmp_path / "settled-ledger.json"
    ledger.save_checkpoint(path)
    return path, ledger


class _FaultInjector:
    """Test-only L5 fault injector supplied through the public constructor.

    ``failure_injector`` is a public constructor argument used solely by
    module-level L5 fault injection tests. This callable is armed by setting
    ``fail_on`` to one of the documented candidate stages; while armed it
    raises a fresh RuntimeError from exactly that stage and records every
    stage seen. Disarming restores normal behavior on the same ledger.
    """

    def __init__(self) -> None:
        self.fail_on = None
        self.calls = []

    def __call__(self, stage):
        self.calls.append(stage)
        if stage == self.fail_on:
            raise RuntimeError("injected L5 failure")


def test_read_durable_journal_returns_full_wal_facts_after_reload(tmp_path):
    wal_path = tmp_path / "read-journal.wal"
    checkpoint = tmp_path / "read-journal.json"
    anchor_path = tmp_path / "read-journal.anchor"
    ledger = PredictionLifecycleLedger(
        ledger_id="read-journal",
        journal_limit=1,
        durable_wal_path=wal_path,
        durable_trust_anchor_path=anchor_path,
    )
    entry = ledger.issue_prediction([1.0], action=0, command_id="cmd-issue").entry
    ledger.submit_outcome(
        OutcomeFact(
            "UNKNOWN", prediction_id=entry.prediction_id, trace_id=entry.trace_id
        ),
        command_id="cmd-outcome",
    )
    wal = ledger._durable_wal
    assert wal is not None
    expected = tuple(_plain(record.event) for record in wal.scan())
    assert [event["ledger_sequence"] for event in ledger.journal] == [2]
    ledger.save_checkpoint(checkpoint)
    ledger.close()

    restored = PredictionLifecycleLedger.load_checkpoint(
        checkpoint,
        durable_wal_path=wal_path,
        durable_trust_anchor_path=anchor_path,
    )
    try:
        restored_wal = restored._durable_wal
        assert restored_wal is not None
        delivered = []
        restored.subscribe(lambda event: delivered.append(event["event_id"]))
        before_state = restored.ledger_state
        before_head = restored.durable_wal_head
        before_bytes = restored_wal.size_bytes
        before_anchor = restored.trust_anchor_head
        before_errors = restored.get_delivery_errors()

        facts = restored.read_durable_journal()

        assert isinstance(facts, tuple)
        assert _plain(facts) == list(expected)
        assert [event["ledger_sequence"] for event in facts] == [1, 2]
        with pytest.raises(TypeError):
            facts[0]["payload"]["entry"]["action"] = 99
        assert restored.ledger_state == before_state
        assert restored.durable_wal_head == before_head
        assert restored_wal.size_bytes == before_bytes
        assert restored.trust_anchor_head == before_anchor
        assert restored.get_delivery_errors() == before_errors
        assert delivered == []
    finally:
        restored.close()


@pytest.mark.parametrize("mode", ["no_durable", "closed", "uncertain"])
def test_read_durable_journal_rejects_unavailable_durable_state(tmp_path, mode):
    if mode == "no_durable":
        ledger = PredictionLifecycleLedger()
    elif mode == "closed":
        ledger = PredictionLifecycleLedger(
            ledger_id="read-closed", durable_wal_path=tmp_path / "closed.wal"
        )
        ledger.issue_prediction([1.0], action=0, command_id="cmd-closed")
        ledger.close()
    else:
        def fail(stage: str) -> None:
            if stage == "before_state_commit":
                raise RuntimeError("injected uncertain durable commit")

        ledger = PredictionLifecycleLedger(
            ledger_id="read-uncertain",
            durable_wal_path=tmp_path / "uncertain.wal",
            failure_injector=fail,
        )
        with pytest.raises(RuntimeError, match="uncertain durable commit"):
            ledger.issue_prediction([1.0], action=0, command_id="cmd-uncertain")

    try:
        with pytest.raises(LedgerValidationError):
            ledger.read_durable_journal()
    finally:
        ledger.close()



def test_read_durable_journal_rejects_wal_head_mismatch_without_mutation(tmp_path, monkeypatch):
    ledger = PredictionLifecycleLedger(
        ledger_id="read-head-mismatch", durable_wal_path=tmp_path / "head.wal"
    )
    entry = ledger.issue_prediction([1.0], action=0, command_id="cmd-issue").entry
    ledger.submit_outcome(
        OutcomeFact(
            "UNKNOWN", prediction_id=entry.prediction_id, trace_id=entry.trace_id
        ),
        command_id="cmd-outcome",
    )
    wal = ledger._durable_wal
    assert wal is not None
    original_scan = wal.scan
    monkeypatch.setattr(wal, "scan", lambda: original_scan()[:-1])
    before_state = ledger.ledger_state
    before_head = ledger.durable_wal_head
    before_bytes = wal.size_bytes
    before_anchor = ledger.trust_anchor_head
    before_errors = ledger.get_delivery_errors()

    try:
        with pytest.raises(LedgerValidationError, match="complete WAL head"):
            ledger.read_durable_journal()
        assert ledger.ledger_state == before_state
        assert ledger.durable_wal_head == before_head
        assert wal.size_bytes == before_bytes
        assert ledger.trust_anchor_head == before_anchor
        assert ledger.get_delivery_errors() == before_errors
    finally:
        ledger.close()



def test_read_durable_journal_rejects_wal_tail_mismatch_without_mutation(tmp_path, monkeypatch):
    left = PredictionLifecycleLedger(
        ledger_id="read-tail-left", durable_wal_path=tmp_path / "left.wal"
    )
    right = PredictionLifecycleLedger(
        ledger_id="read-tail-right", durable_wal_path=tmp_path / "right.wal"
    )
    left_entry = left.issue_prediction([1.0], action=0, command_id="cmd-issue").entry
    left.submit_outcome(
        OutcomeFact(
            "UNKNOWN",
            prediction_id=left_entry.prediction_id,
            trace_id=left_entry.trace_id,
        ),
        command_id="cmd-outcome",
    )
    right_entry = right.issue_prediction([1.0], action=0, command_id="cmd-issue").entry
    right.submit_outcome(
        OutcomeFact(
            "UNKNOWN",
            prediction_id=right_entry.prediction_id,
            trace_id=right_entry.trace_id,
        ),
        command_id="cmd-outcome",
    )
    left_wal = left._durable_wal
    right_wal = right._durable_wal
    assert left_wal is not None
    assert right_wal is not None
    right_records = right_wal.scan()
    assert right_records[-1].event["event_sha256"] != left_wal.last_event_sha256
    monkeypatch.setattr(left_wal, "scan", lambda: right_records)
    before_state = left.ledger_state
    before_head = left.durable_wal_head
    before_bytes = left_wal.size_bytes
    before_anchor = left.trust_anchor_head
    before_errors = left.get_delivery_errors()

    try:
        with pytest.raises(LedgerValidationError, match="WAL head or tail"):
            left.read_durable_journal()
        assert left.ledger_state == before_state
        assert left.durable_wal_head == before_head
        assert left_wal.size_bytes == before_bytes
        assert left.trust_anchor_head == before_anchor
        assert left.get_delivery_errors() == before_errors
    finally:
        left.close()
        right.close()


def test_issue_prediction_and_abstain_have_explicit_distinct_contracts():

    ledger = PredictionLifecycleLedger()

    predicted = ledger.issue_prediction([1.0], action=None)
    abstained = ledger.issue_prediction(
        [2.0],
        decision="ABSTAIN",
        abstain_reason="insufficient evidence",
        missing_conditions=("calibration",),
    )

    assert predicted.entry.lifecycle_state is LifecycleState.PENDING
    assert predicted.entry.observation == (1.0,)
    assert predicted.entry.prediction == (1.0,)
    assert predicted.entry.action is None
    assert predicted.entry.prediction_sequence == 1
    assert predicted.prediction_id != str(predicted.entry.prediction_sequence)
    assert predicted.trace_id != str(predicted.entry.prediction_sequence)

    assert abstained.entry.lifecycle_state is LifecycleState.ABSTAINED
    assert abstained.entry.prediction is None
    assert abstained.entry.action is None
    assert abstained.entry.refs == {
        "decision": "ABSTAIN",
        "abstain_reason": "insufficient evidence",
        "missing_conditions": ("calibration",),
    }
    assert abstained.state.last_status == "ABSTAINED"
    assert [entry.prediction_id for entry in ledger.get_pending()] == [predicted.prediction_id]
    assert [entry.prediction_id for entry in ledger.get_terminal()] == [abstained.prediction_id]

    with pytest.raises(LedgerValidationError, match="abstain_reason"):
        ledger.issue_prediction([3.0], decision="ABSTAIN")
    with pytest.raises(LedgerValidationError, match="ABSTAIN cannot carry action"):
        ledger.issue_prediction(
            [3.0],
            action=0,
            decision="ABSTAIN",
            abstain_reason="no action is permitted",
        )


def test_entries_and_journal_are_single_facts_with_derived_frozen_views():
    ledger = PredictionLifecycleLedger()
    pending = ledger.issue_prediction([1.0], action=0).entry
    abstained = ledger.issue_prediction(
        [2.0], decision="ABSTAIN", abstain_reason="not enough evidence"
    ).entry
    settled = ledger.submit_outcome(_outcome(pending, "UNKNOWN", values=[9.0])).entry

    assert set(ledger.entries) == {pending.prediction_id, abstained.prediction_id}
    assert ledger.entries[pending.prediction_id].lifecycle_state is LifecycleState.UNKNOWN
    assert [entry.prediction_id for entry in ledger.get_pending()] == []
    assert [entry.prediction_id for entry in ledger.get_history()] == [
        pending.prediction_id,
        abstained.prediction_id,
    ]
    assert [entry.prediction_id for entry in ledger.get_terminal()] == [
        pending.prediction_id,
        abstained.prediction_id,
    ]
    assert settled.prediction_id == pending.prediction_id

    for event in ledger.journal:
        journal_entry = event["payload"]["entry"]
        if journal_entry is not None:
            fact = ledger.entries[journal_entry["prediction_id"]]
            assert journal_entry["hashes"]["initial_fact_sha256"] == fact.hashes[
                "initial_fact_sha256"
            ]

    with pytest.raises(TypeError):
        ledger.entries["caller-entry"] = pending
    with pytest.raises(TypeError):
        ledger.entries[pending.prediction_id].refs["caller-change"] = True
    with pytest.raises(TypeError):
        ledger.journal[-1]["payload"]["metadata"]["caller-change"] = True
    with pytest.raises(dataclasses.FrozenInstanceError):
        ledger.entries[pending.prediction_id].prediction_sequence = 99

    detached = ledger.ledger_state.to_dict()
    detached["entries"][pending.prediction_id]["lifecycle_state"] = "PENDING"
    detached["simulation_model_overlay"]["0"]["count"] = 100
    assert ledger.entries[pending.prediction_id].lifecycle_state is LifecycleState.UNKNOWN
    assert ledger.get_fast_state().simulation_model_overlay["0"]["count"] == 0


def test_public_serialization_round_trips_and_has_stable_fields():
    ledger = PredictionLifecycleLedger()
    issued = ledger.issue_prediction([1.0], action=0)
    outcome = _outcome(issued.entry, "UNKNOWN", values=[2.0])
    settlement = ledger.submit_outcome(outcome)

    assert PredictionEntry.from_dict(issued.entry.to_dict()) == issued.entry
    assert OutcomeFact.from_any(outcome.to_dict()) == outcome
    assert Disposition.from_dict(settlement.disposition.to_dict()) == settlement.disposition
    assert StateEffect.from_dict(settlement.effect.to_dict()) == settlement.effect

    assert set(issued.entry.to_dict()) == {
        "prediction_id",
        "trace_id",
        "prediction_sequence",
        "observation",
        "prediction",
        "action",
        "generation_id",
        "environment_id",
        "source_scope",
        "lifecycle_state",
        "refs",
        "hashes",
    }
    assert set(outcome.to_dict()) == {
        "raw_status",
        "values",
        "prediction_id",
        "trace_id",
        "source_scope",
        "sim_only",
        "evidence",
    }
    assert set(settlement.to_dict()) == {
        "entry",
        "outcome",
        "disposition",
        "effect",
        "state",
        "ledger_sequence",
    }
    assert set(ledger.get_fast_state().to_dict()) == _FAST_STATE_KEYS
    assert set(ledger.ledger_state.to_dict()) == {
        "prediction_high_watermark",
        "terminal_high_watermark",
        "contiguous_terminal_frontier",
        "ledger_sequence",
        "state_bus_cursor",
        "clock_epoch",
        "revision",
        "journal_hot_start_sequence",
        "journal_hot_start_previous_hash",
        "journal_tail_hash",
        "fast_state_projection",
        "entries",
        "simulation_model_overlay",
        "journal",
        "command_receipts",
    }

    # L9 bound views: every FastStateView carries the committed ledger head it
    # was derived from and round-trips through its strict 8-key JSON form.
    fast = ledger.get_fast_state()
    assert fast.ledger_sequence == ledger.ledger_state.ledger_sequence
    assert FastStateView.from_dict(fast.to_dict()) == fast

    # rebuild_views is the same projection re-derived from entries + bounded
    # journal + replay anchor: its field set is fixed, it round-trips through
    # JSON, it is deterministic, and it is a deep-frozen mapping.
    rebuilt = ledger.rebuild_views()
    assert set(rebuilt) == _REBUILD_VIEWS_KEYS
    assert set(rebuilt["fast_state"]) == _FAST_STATE_KEYS
    assert set(rebuilt["views_metadata"]) == _VIEWS_METADATA_KEYS
    assert rebuilt["ledger_sequence"] == ledger.ledger_state.ledger_sequence
    assert rebuilt["revision"] == ledger.get_fast_state().revision
    assert rebuilt["fast_state"]["ledger_sequence"] == ledger.ledger_state.ledger_sequence
    assert _plain(rebuilt["fast_state"]) == ledger.get_fast_state().to_dict()
    assert FastStateView.from_dict(rebuilt["fast_state"]) == fast
    assert json.loads(json.dumps(_plain(rebuilt), ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":"), allow_nan=False)) == _plain(rebuilt)
    assert rebuilt == ledger.rebuild_views()
    _assert_deep_frozen(rebuilt)


def test_submit_outcome_requires_explicit_opaque_binding_and_rejects_conflicts():
    ledger = PredictionLifecycleLedger()
    first = ledger.issue_prediction([1.0], action=0).entry
    second = ledger.issue_prediction([2.0], action=1).entry
    before = ledger.entries

    with pytest.raises(LedgerValidationError, match="prediction_id or trace_id is required"):
        ledger.submit_outcome({"raw_status": "UNKNOWN"})
    with pytest.raises(LedgerValidationError, match="integer prediction sequence"):
        ledger.submit_outcome(first.prediction_sequence)
    with pytest.raises(LedgerValidationError, match="mapping prediction_id conflicts"):
        ledger.submit_outcome(
            {"raw_status": "UNKNOWN", "prediction_id": first.prediction_id},
            prediction_id=second.prediction_id,
        )
    with pytest.raises(LedgerValidationError, match="prediction_id and trace_id conflict"):
        ledger.submit_outcome(
            {
                "raw_status": "UNKNOWN",
                "prediction_id": first.prediction_id,
                "trace_id": second.trace_id,
            }
        )

    assert ledger.entries == before
    assert [entry.prediction_id for entry in ledger.get_pending()] == [
        first.prediction_id,
        second.prediction_id,
    ]
    assert [event["event_type"] for event in ledger.journal[-4:]] == [
        "command.rejected",
        "command.rejected",
        "command.rejected",
        "command.rejected",
    ]

    settled_second = ledger.submit_outcome(
        {"raw_status": "UNKNOWN", "prediction_id": second.prediction_id}
    )
    settled_first = ledger.submit_outcome(
        OutcomeFact("FAILED", values=[4.0]), trace_id=first.trace_id
    )
    assert settled_second.entry.prediction_id == second.prediction_id
    assert settled_first.entry.prediction_id == first.prediction_id
    assert ledger.get_pending() == ()


def test_repeated_or_conflicting_terminal_outcomes_are_rejections_not_stale_results():
    ledger = PredictionLifecycleLedger()
    entry = ledger.issue_prediction([1.0], action=0).entry
    ledger.submit_outcome(_outcome(entry, "UNKNOWN", values=[2.0]))
    facts_before = ledger.entries
    state_before = ledger.get_fast_state()
    sequence_before = ledger.ledger_state.ledger_sequence

    for status in ("UNKNOWN", "FAILED"):
        with pytest.raises(LedgerValidationError, match="already UNKNOWN"):
            ledger.submit_outcome(_outcome(entry, status, values=[3.0]))

    assert ledger.entries == facts_before
    assert _fast_content(ledger.get_fast_state()) == _fast_content(state_before)
    assert ledger.get_fast_state().ledger_sequence == sequence_before + 2
    assert ledger.ledger_state.ledger_sequence == sequence_before + 2
    assert [event["event_type"] for event in ledger.journal[-2:]] == [
        "command.rejected",
        "command.rejected",
    ]
    assert all(
        event["payload"]["effect"]["effect_kind"] == "REJECTION_AUDIT"
        for event in ledger.journal[-2:]
    )
    assert all(event["event_type"] != "outcome.stale" for event in ledger.journal)


def test_out_of_order_open_results_settle_normally_and_frontier_catches_up():
    ledger = PredictionLifecycleLedger()
    first = ledger.issue_prediction([1.0], action=0).entry
    second = ledger.issue_prediction([2.0], action=0).entry

    second_result = ledger.submit_outcome(_outcome(second, "UNKNOWN", values=[3.0]))
    after_second = ledger.ledger_state
    first_result = ledger.submit_outcome(_outcome(first, "FAILED", values=[4.0]))
    after_first = ledger.ledger_state

    assert second_result.entry.lifecycle_state is LifecycleState.UNKNOWN
    assert first_result.entry.lifecycle_state is LifecycleState.FAILED
    assert second_result.disposition.kind == "AUDIT"
    assert first_result.disposition.kind == "AUDIT"
    assert after_second.terminal_high_watermark == 2
    assert after_second.contiguous_terminal_frontier == 0
    assert after_first.terminal_high_watermark == 2
    assert after_first.contiguous_terminal_frontier == 2
    assert all(event["event_type"] != "outcome.stale" for event in ledger.journal)


@pytest.mark.parametrize(
    ("status", "expected_state"),
    [
        ("UNKNOWN", LifecycleState.UNKNOWN),
        ("FAILED", LifecycleState.FAILED),
        ("INCONCLUSIVE", LifecycleState.INCONCLUSIVE),
        ("CANCELLED", LifecycleState.CANCELLED),
    ],
)
def test_external_outcomes_are_audit_only_terminal_transitions(status, expected_state):
    ledger = PredictionLifecycleLedger()
    entry = ledger.issue_prediction([1.0], action=0).entry
    before = ledger.get_fast_state()

    settlement = ledger.submit_outcome(_outcome(entry, status, values=[9.0]))

    assert settlement.entry.lifecycle_state is expected_state
    assert settlement.outcome.raw_status == status
    assert settlement.effect.effect_kind == "AUDIT_STATUS"
    assert settlement.effect.model_scope == "none"
    assert settlement.effect.credit == 0.0
    # L9 head binding: audit-only commits advance the ledger head, so the
    # derived projection content stays identical while every view is bound to
    # the head it was derived from.
    assert _fast_content(settlement.state) == _fast_content(before)
    assert settlement.state.ledger_sequence == ledger.ledger_state.ledger_sequence
    assert _fast_content(ledger.get_fast_state()) == _fast_content(before)
    assert ledger.get_fast_state().ledger_sequence == 2
    assert ledger.get_runtime_stats().credit == 0.0


def test_only_simulation_inconclusive_with_values_and_action_updates_overlay():
    ledger = PredictionLifecycleLedger(state_dim=2, n_actions=2)
    first = ledger.issue_prediction([1.0, 10.0], action=0).entry
    first_result = ledger.submit_outcome(
        _outcome(
            first,
            "INCONCLUSIVE",
            values=[3.0, 14.0],
            source_scope="simulation",
            sim_only=True,
        )
    )
    second = ledger.issue_prediction([2.0, 20.0], action=0).entry
    second_result = ledger.submit_outcome(
        _outcome(
            second,
            "INCONCLUSIVE",
            values=[6.0, 26.0],
            source_scope="simulation",
            sim_only=True,
        )
    )
    other_action = ledger.issue_prediction([100.0, 200.0], action=1).entry
    ledger.submit_outcome(
        _outcome(
            other_action,
            "INCONCLUSIVE",
            values=[101.0, 203.0],
            source_scope="simulation",
            sim_only=True,
        )
    )

    assert first_result.entry.lifecycle_state is LifecycleState.SETTLED_SIM
    assert first_result.effect.error_field == "residual"
    assert first_result.effect.residual_metric == 6.0
    assert first_result.effect.overlay_delta == (2.0, 4.0)
    assert second_result.effect.residual_metric == 4.0
    assert second_result.effect.overlay_delta == (4.0, 6.0)
    assert first_result.effect.expected_information_gain is None
    assert first_result.effect.realized_information_gain is None
    assert first_result.effect.credit == 0.0

    fast = ledger.get_fast_state()
    assert fast.state_scope == "sim_only"
    assert fast.simulation_model_overlay == {
        "0": {"count": 2, "delta_mean": (3.0, 5.0)},
        "1": {"count": 1, "delta_mean": (1.0, 3.0)},
    }
    assert ledger.get_runtime_stats().credit == 0.0


def test_simulation_without_all_learning_preconditions_is_audit_only():
    actionless = PredictionLifecycleLedger()
    actionless_entry = actionless.issue_prediction([1.0], action=None).entry
    actionless_before = actionless.get_fast_state().simulation_model_overlay
    actionless_result = actionless.submit_outcome(
        _outcome(
            actionless_entry,
            "INCONCLUSIVE",
            values=[2.0],
            source_scope="simulation",
            sim_only=True,
        )
    )
    assert actionless_result.entry.lifecycle_state is LifecycleState.SETTLED_SIM
    assert actionless_result.effect.effect_kind == "AUDIT_STATUS"
    assert actionless.get_fast_state().simulation_model_overlay == actionless_before

    no_values = PredictionLifecycleLedger()
    no_values_entry = no_values.issue_prediction([1.0], action=0).entry
    no_values_before = no_values.get_fast_state()
    no_values_result = no_values.submit_outcome(
        _outcome(
            no_values_entry,
            "INCONCLUSIVE",
            source_scope="simulation",
            sim_only=True,
        )
    )
    assert no_values_result.entry.lifecycle_state is LifecycleState.INCONCLUSIVE
    assert no_values_result.effect.effect_kind == "AUDIT_STATUS"
    assert _fast_content(no_values.get_fast_state()) == _fast_content(no_values_before)
    assert no_values.get_fast_state().ledger_sequence == no_values.ledger_state.ledger_sequence


def _runtime_verified_evidence(entry, *, action_id="runtime-action", parameter_hash="a" * 64):
    body = {
        "action_id": action_id, "prediction_id": entry.prediction_id,
        "execution_status": "VERIFIED", "parameter_hash": parameter_hash,
        "verification_result": {
            "status": "VERIFIED", "verifier_id": "runtime-verifier",
            "verifier_version": "1.0", "evidence_refs": ["evidence-1"],
        },
        "resource_delta": {"observation_values": [2.0]},
    }
    evidence = {
        "task_id": "runtime-task", "outcome_id": "runtime-outcome", "reason": "verified",
        "action_id": action_id, "environment_id": entry.environment_id,
        "environment_version": "1.0", "parameter_hash": parameter_hash,
        "prediction": list(entry.prediction), "action_code": entry.action,
        "action_space_ref": "runtime-actions",
        "action_parameters": {"path": "verified.txt"},
        "verifier_id": "runtime-verifier", "verifier_version": "1.0",
        "evidence_refs": ["evidence-1"], "verified_status": "VERIFIED",
        "body_outcome": body, "body_outcome_sha256": _sha256(body),
    }
    evidence["evidence_sha256"] = _sha256(evidence)
    return evidence


def test_v8_rejects_resigned_v7_checkpoint_without_implicit_migration(tmp_path):
    ledger = PredictionLifecycleLedger()
    ledger.issue_prediction([1.0], action=0)
    path = tmp_path / "v8.json"
    ledger.save_checkpoint(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema"] = "p1-ledger-v7"
    payload["protocol"] = "p1-ledger-v7"
    unsigned = dict(payload)
    unsigned.pop("snapshot_sha256")
    payload["snapshot_sha256"] = _sha256(unsigned)
    legacy = tmp_path / "resigned-v7.json"
    legacy.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(LedgerValidationError, match="schema"):
        PredictionLifecycleLedger.load_checkpoint(legacy)


def test_runtime_verified_requires_full_action_and_body_outcome_binding():
    ledger = PredictionLifecycleLedger(environment_id="runtime-env",
                                       runtime_verifier=lambda entry, evidence: True)
    entry = ledger.issue_prediction(
        [1.0], action=0, source_scope="runtime", action_id="runtime-action",
        action_parameters_hash="a" * 64, environment_version="1.0",
    ).entry
    settlement = ledger.submit_outcome(OutcomeFact(
        "VERIFIED", values=(2.0,), prediction_id=entry.prediction_id,
        trace_id=entry.trace_id, source_scope="runtime",
        evidence=_runtime_verified_evidence(entry),
    ))
    assert settlement.entry.lifecycle_state is LifecycleState.RUNTIME_VERIFIED
    assert settlement.disposition.kind == "RUNTIME_VERIFICATION"
    assert settlement.disposition.eligibility == "ELIGIBLE"


def test_runtime_verified_tampered_binding_is_retained_as_unknown():
    ledger = PredictionLifecycleLedger(environment_id="runtime-env")
    entry = ledger.issue_prediction(
        [1.0], action=0, source_scope="runtime", action_id="runtime-action",
        action_parameters_hash="a" * 64, environment_version="1.0",
    ).entry
    evidence = _runtime_verified_evidence(entry)
    evidence["parameter_hash"] = "b" * 64
    evidence["evidence_sha256"] = _sha256({key: value for key, value in evidence.items()
                                            if key != "evidence_sha256"})
    settlement = ledger.submit_outcome(OutcomeFact(
        "VERIFIED", values=(2.0,), prediction_id=entry.prediction_id,
        trace_id=entry.trace_id, source_scope="runtime", evidence=evidence,
    ))
    assert settlement.entry.lifecycle_state is LifecycleState.UNKNOWN
    assert settlement.disposition.kind == "UNSUPPORTED_VERIFICATION"
    assert settlement.disposition.eligibility == "INELIGIBLE"


def test_external_verified_raw_fact_is_retained_but_effective_status_is_unknown():
    ledger = PredictionLifecycleLedger()
    entry = ledger.issue_prediction([1.0], action=0).entry
    before = ledger.get_fast_state()

    settlement = ledger.submit_outcome(
        _outcome(entry, "VERIFIED", values=[2.0], evidence={"source": "outside"})
    )

    assert settlement.outcome.raw_status == "VERIFIED"
    assert settlement.outcome.evidence == {"source": "outside"}
    assert settlement.entry.lifecycle_state is LifecycleState.UNKNOWN
    assert settlement.disposition.effective_status == "UNKNOWN"
    assert settlement.disposition.kind == "UNSUPPORTED_VERIFICATION"
    assert settlement.disposition.state_scope == "audit_only"
    assert settlement.effect.effect_kind == "AUDIT_STATUS"
    assert settlement.effect.model_scope == "none"
    assert _fast_content(settlement.state) == _fast_content(before)
    assert settlement.state.ledger_sequence == ledger.ledger_state.ledger_sequence


@pytest.mark.parametrize(
    ("method_name", "expected_state", "event_type"),
    [
        ("cancel_prediction", LifecycleState.CANCELLED, "prediction.cancelled"),
        ("expire_prediction", LifecycleState.EXPIRED, "prediction.expired"),
    ],
)
def test_explicit_cancel_and_expire_are_terminal_audit_only(
    method_name, expected_state, event_type
):
    ledger = PredictionLifecycleLedger()
    entry = ledger.issue_prediction([1.0], action=0).entry
    before = ledger.get_fast_state()

    settlement = getattr(ledger, method_name)(entry.prediction_id, reason="operator decision")

    assert settlement.entry.lifecycle_state is expected_state
    assert settlement.outcome.raw_status == expected_state.value
    assert settlement.outcome.evidence == {"reason": "operator decision"}
    assert settlement.disposition.kind == "EXPLICIT_TERMINAL"
    assert settlement.effect.effect_kind == "EXPLICIT_TERMINAL"
    assert settlement.effect.model_scope == "none"
    assert settlement.effect.credit == 0.0
    assert _fast_content(settlement.state) == _fast_content(before)
    assert settlement.state.ledger_sequence == ledger.ledger_state.ledger_sequence
    assert ledger.journal[-1]["event_type"] == event_type


def test_error_field_information_gain_and_probe_plan_remain_diagnostic():
    residual = StateEffect(
        "ISSUE_PROJECTION",
        error_field="residual",
        residual_metric=2.5,
        revision_delta=1,
    )
    error = StateEffect(
        "ISSUE_PROJECTION",
        error_field="error",
        residual_metric=1.0,
        revision_delta=1,
    )
    stale = StateEffect("STALE_AUDIT")
    assert residual.error_field == "residual"
    assert error.error_field == "error"
    assert residual.expected_information_gain is None
    assert residual.realized_information_gain is None
    assert stale.model_scope == "none"
    assert stale.overlay_delta is None
    assert stale.credit == 0.0
    with pytest.raises(LedgerValidationError, match="information gain"):
        StateEffect("ISSUE_PROJECTION", revision_delta=1, expected_information_gain="0.5")
    with pytest.raises(LedgerValidationError, match="information gain"):
        StateEffect("ISSUE_PROJECTION", revision_delta=1, realized_information_gain="measured")

    ledger = PredictionLifecycleLedger()
    before = ledger.ledger_state
    plan = ledger.get_probe_plan()
    assert isinstance(plan, ProbePlan)
    assert plan == ledger.propose_probe()
    assert plan.status == "UNRESOLVED"
    assert plan.diagnostic is True
    assert plan.candidate is True
    assert plan.published is False
    assert plan.reversible is True
    assert plan.risk == "sim_only"
    assert plan.cost == "bounded"
    assert plan.expected_information_gain is None
    assert ledger.ledger_state == before
    with pytest.raises(LedgerValidationError, match="unresolved and diagnostic"):
        ProbePlan(
            "probe",
            ("one", "two"),
            ("observation",),
            status="RESOLVED",
        )


def test_state_bus_notifies_after_commit_and_isolates_callback_failures():
    ledger = PredictionLifecycleLedger(journal_limit=4)
    observed = []
    isolated_copy_checks = []

    def observer(event):
        observed.append(
            (
                event["event_type"],
                event["ledger_sequence"],
                len(ledger.get_pending()),
                len(ledger.get_terminal()),
            )
        )
        event["payload"]["metadata"]["observer_mutation"] = True

    def failing_observer(event):
        isolated_copy_checks.append("observer_mutation" not in event["payload"]["metadata"])
        raise RuntimeError("delivery failure")

    ledger.subscribe(observer)
    ledger.subscribe(failing_observer)
    entry = ledger.issue_prediction([1.0], action=0).entry
    ledger.submit_outcome(_outcome(entry, "UNKNOWN", values=[2.0]))

    assert observed == [
        ("prediction.issued", 1, 1, 0),
        ("outcome.settled", 2, 0, 1),
    ]
    assert isolated_copy_checks == [True, True]
    assert "observer_mutation" not in ledger.state_bus[-1]["payload"]["metadata"]
    assert [error["error_type"] for error in ledger.get_delivery_errors()] == [
        "RuntimeError",
        "RuntimeError",
    ]
    with pytest.raises(TypeError):
        ledger.get_delivery_errors()[0]["caller_mutation"] = True
    assert ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.UNKNOWN


def test_state_bus_reentrancy_preserves_event_order_and_command_return_value():
    ledger = PredictionLifecycleLedger(journal_limit=4)
    delivered = []
    nested_results = []

    def reentrant(event):
        delivered.append((event["ledger_sequence"], event["event_type"]))
        if event["ledger_sequence"] == 1:
            nested_results.append(ledger.issue_prediction([2.0], action=0))

    ledger.subscribe(reentrant)
    outer = ledger.issue_prediction([1.0], action=0)

    assert outer.entry.prediction_sequence == 1
    assert outer.state.revision == 1
    assert len(nested_results) == 1
    assert nested_results[0].entry.prediction_sequence == 2
    assert nested_results[0].state.revision == 2
    assert delivered == [
        (1, "prediction.issued"),
        (2, "prediction.issued"),
    ]
    assert [event["ledger_sequence"] for event in ledger.state_bus] == [1, 2]
    assert ledger.get_fast_state().revision == 2


def test_journal_and_state_bus_are_bounded_deep_frozen_notifications():
    ledger = PredictionLifecycleLedger(journal_limit=3)
    for value in range(3):
        entry = ledger.issue_prediction([float(value)], action=0).entry
        ledger.submit_outcome(_outcome(entry, "UNKNOWN", values=[float(value)]))

    journal = ledger.journal
    bus = ledger.state_bus
    state = ledger.ledger_state
    assert journal == bus
    assert journal is not bus
    assert len(journal) == len(bus) == 3
    assert len(journal) == ledger.get_runtime_stats().journal_limit
    assert [event["ledger_sequence"] for event in journal] == [4, 5, 6]
    assert state.journal_hot_start_sequence == 4
    assert state.journal_hot_start_previous_hash is not None
    with pytest.raises(TypeError):
        journal[-1]["payload"]["metadata"]["caller_mutation"] = True
    assert "caller_mutation" not in ledger.journal[-1]["payload"]["metadata"]


def test_checkpoint_round_trip_preserves_a_closed_public_ledger(tmp_path):
    ledger = PredictionLifecycleLedger(
        state_dim=2,
        n_actions=2,
        journal_limit=8,
        generation_id="generation-test",
        environment_id="environment-test",
    )
    entry = ledger.issue_prediction([1.0, 2.0], action=1).entry
    ledger.submit_outcome(
        _outcome(
            entry,
            "INCONCLUSIVE",
            values=[2.0, 4.0],
            source_scope="simulation",
            sim_only=True,
        )
    )
    ledger.issue_prediction(
        [3.0, 4.0], decision="ABSTAIN", abstain_reason="insufficient context"
    )
    path = tmp_path / "closed-ledger.json"
    ledger.save_checkpoint(path)

    restored = PredictionLifecycleLedger.load_checkpoint(path)

    assert restored.entries == ledger.entries
    assert restored.journal == ledger.journal
    assert restored.state_bus == ledger.state_bus
    assert restored.ledger_state == ledger.ledger_state
    assert restored.get_fast_state() == ledger.get_fast_state()
    assert restored.get_runtime_stats() == ledger.get_runtime_stats()
    assert restored.get_probe_plan() == ledger.get_probe_plan()


def test_checkpoint_load_recovers_pending_as_inconclusive_in_a_new_clock_epoch(tmp_path):
    ledger = PredictionLifecycleLedger()
    entry = ledger.issue_prediction([1.0], action=0).entry
    saved_epoch = ledger.ledger_state.clock_epoch
    saved_sequence = ledger.ledger_state.ledger_sequence
    path = tmp_path / "pending-ledger.json"
    ledger.save_checkpoint(path)

    restored = PredictionLifecycleLedger.load_checkpoint(path)
    recovered = restored.entries[entry.prediction_id]
    recovery_event = restored.state_bus[-1]

    assert ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.PENDING
    assert recovered.lifecycle_state is LifecycleState.INCONCLUSIVE
    assert recovered.refs == entry.refs
    assert restored.get_pending() == ()
    assert [item.prediction_id for item in restored.get_terminal()] == [entry.prediction_id]
    assert restored.ledger_state.clock_epoch == saved_epoch + 1
    assert restored.ledger_state.ledger_sequence == saved_sequence + 1
    assert recovery_event["event_type"] == "recovery.interrupted"
    assert recovery_event["clock_epoch"] == restored.ledger_state.clock_epoch
    assert recovery_event["payload"]["outcome"] is None
    assert recovery_event["payload"]["disposition"]["kind"] == "RECOVERY_INTERRUPTED"
    assert recovery_event["payload"]["effect"]["effect_kind"] == "RECOVERY_INTERRUPTED"
    assert restored.get_fast_state().last_status == "INCONCLUSIVE"
    assert restored.get_fast_state().state_scope == "audit_only"


@pytest.mark.parametrize(
    "tamper_kind",
    [
        "schema",
        "snapshot_hash",
        "entry",
        "journal",
        "semantic_projection",
        "sequence",
        "frontier",
        "dimension",
        "action",
    ],
)
def test_checkpoint_rejects_schema_hash_and_cross_field_tampering(tmp_path, tamper_kind):
    source, _ = _settled_checkpoint(tmp_path)
    payload = _load_checkpoint(source)

    if tamper_kind == "schema":
        payload["schema"] = "other-schema"
        _write_checkpoint(tmp_path / "schema.json", payload)
    elif tamper_kind == "snapshot_hash":
        payload["snapshot_sha256"] = "0" * 64
        (tmp_path / "snapshot-hash.json").write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
    elif tamper_kind == "entry":
        payload["entries"][0]["observation"] = [99.0]
        _write_checkpoint(tmp_path / "entry.json", payload)
    elif tamper_kind == "journal":
        payload["journal_hot"][1]["payload"]["metadata"]["binding"]["prediction_id"] = "wrong"
        _write_checkpoint(tmp_path / "journal.json", payload)
    elif tamper_kind == "semantic_projection":
        payload["views_metadata"]["terminal_ids"] = []
        _write_checkpoint(tmp_path / "semantic.json", payload)
    elif tamper_kind == "sequence":
        payload["ledger_state"]["prediction_high_watermark"] = 2
        _write_checkpoint(tmp_path / "sequence.json", payload)
    elif tamper_kind == "frontier":
        payload["ledger_state"]["contiguous_terminal_frontier"] = 0
        _write_checkpoint(tmp_path / "frontier.json", payload)
    elif tamper_kind == "dimension":
        payload["config"]["state_dim"] = 2
        _write_checkpoint(tmp_path / "dimension.json", payload)
    else:
        payload["entries"][0]["action"] = 2
        payload["entries"][0] = _rehash_entry(payload["entries"][0])
        _write_checkpoint(tmp_path / "action.json", payload)

    target = {
        "schema": tmp_path / "schema.json",
        "snapshot_hash": tmp_path / "snapshot-hash.json",
        "entry": tmp_path / "entry.json",
        "journal": tmp_path / "journal.json",
        "semantic_projection": tmp_path / "semantic.json",
        "sequence": tmp_path / "sequence.json",
        "frontier": tmp_path / "frontier.json",
        "dimension": tmp_path / "dimension.json",
        "action": tmp_path / "action.json",
    }[tamper_kind]
    with pytest.raises(LedgerValidationError):
        PredictionLifecycleLedger.load_checkpoint(target)


def test_operations_are_deterministic_and_resource_bounds_remain_finite():
    def run() -> tuple:
        ledger = PredictionLifecycleLedger(state_dim=2, n_actions=2, journal_limit=4)
        first = ledger.issue_prediction([1.0, 2.0], action=0).entry
        second = ledger.issue_prediction([3.0, 4.0], action=1).entry
        ledger.submit_outcome(_outcome(second, "UNKNOWN", values=[3.0, 4.0]))
        ledger.submit_outcome(
            _outcome(
                first,
                "INCONCLUSIVE",
                values=[2.0, 4.0],
                source_scope="simulation",
                sim_only=True,
            )
        )
        return (
            ledger.entries,
            ledger.journal,
            ledger.ledger_state,
            ledger.get_fast_state(),
            ledger.get_runtime_stats(),
        )

    assert run() == run()
    for keyword in ("state_dim", "n_actions", "journal_limit"):
        with pytest.raises(LedgerValidationError):
            PredictionLifecycleLedger(**{keyword: 0})

    ledger = PredictionLifecycleLedger(journal_limit=2)
    for value in (1_000_001.0, float("inf"), float("nan")):
        with pytest.raises(LedgerValidationError):
            ledger.issue_prediction([value])
    for value in range(3):
        entry = ledger.issue_prediction([float(value)], action=0).entry
        ledger.submit_outcome(_outcome(entry, "UNKNOWN", values=[float(value)]))
    assert len(ledger.journal) == 2
    assert len(ledger.state_bus) == 2
    assert ledger.get_runtime_stats().journal_count == 2
    assert ledger.get_runtime_stats().credit == 0.0


def test_public_views_are_frozen_and_fast_state_is_defensive():
    ledger = PredictionLifecycleLedger()
    ledger.issue_prediction([1.0], action=0)
    state = ledger.get_fast_state()

    assert isinstance(state, FastStateView)
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.revision = 100
    with pytest.raises(TypeError):
        state.simulation_model_overlay["0"]["caller_mutation"] = True
    assert "caller_mutation" not in ledger.get_fast_state().simulation_model_overlay["0"]


def test_checkpoint_rejects_resigned_overlay_projection_tampering(tmp_path):
    ledger = PredictionLifecycleLedger(journal_limit=8)
    entry = ledger.issue_prediction([1.0], action=0).entry
    ledger.submit_outcome(
        _outcome(
            entry,
            "INCONCLUSIVE",
            values=[2.0],
            source_scope="simulation",
            sim_only=True,
        )
    )
    source = tmp_path / "source.json"
    ledger.save_checkpoint(source)
    payload = _load_checkpoint(source)
    payload["model_overlay"]["0"]["count"] = 999
    payload["model_overlay"]["0"]["delta_mean"] = [123.0]
    payload["fast_state"]["simulation_model_overlay"] = payload["model_overlay"]
    target = tmp_path / "resigned-overlay.json"
    _write_checkpoint(target, payload)

    with pytest.raises(LedgerValidationError):
        PredictionLifecycleLedger.load_checkpoint(target)


def test_checkpoint_rejects_resigned_lifecycle_state_tampering(tmp_path):
    source, _ = _settled_checkpoint(tmp_path)
    payload = _load_checkpoint(source)
    payload["entries"][0]["lifecycle_state"] = "FAILED"
    payload["entries"][0] = _rehash_entry(payload["entries"][0])
    target = tmp_path / "resigned-lifecycle.json"
    _write_checkpoint(target, payload)

    with pytest.raises(LedgerValidationError):
        PredictionLifecycleLedger.load_checkpoint(target)


def test_truncated_journal_replays_from_anchor_and_rejects_resigned_overlay(tmp_path):
    ledger = PredictionLifecycleLedger(journal_limit=2)
    for value in (1.0, 2.0, 3.0):
        entry = ledger.issue_prediction([value], action=0).entry
        ledger.submit_outcome(
            _outcome(
                entry,
                "INCONCLUSIVE",
                values=[value + 1.0],
                source_scope="simulation",
                sim_only=True,
            )
        )
    source = tmp_path / "truncated.json"
    ledger.save_checkpoint(source)

    restored = PredictionLifecycleLedger.load_checkpoint(source)
    assert restored.entries == ledger.entries
    assert restored.get_fast_state() == ledger.get_fast_state()
    assert restored.ledger_state.journal_hot_start_sequence > 1

    payload = _load_checkpoint(source)
    payload["model_overlay"]["0"]["count"] += 1
    payload["fast_state"]["simulation_model_overlay"] = payload["model_overlay"]
    target = tmp_path / "truncated-tampered.json"
    _write_checkpoint(target, payload)
    with pytest.raises(LedgerValidationError):
        PredictionLifecycleLedger.load_checkpoint(target)


def test_state_bus_contains_baseexception_observer_failures_without_command_failure():
    ledger = PredictionLifecycleLedger(journal_limit=4)

    class ObserverAbort(BaseException):
        pass

    def aborting_observer(_event):
        raise ObserverAbort("observer failure")

    ledger.subscribe(aborting_observer)
    entry = ledger.issue_prediction([1.0], action=0).entry
    settled = ledger.submit_outcome(_outcome(entry, "UNKNOWN", values=[2.0]))

    assert settled.entry.lifecycle_state is LifecycleState.UNKNOWN
    assert ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.UNKNOWN
    assert [error["error_type"] for error in ledger.get_delivery_errors()] == [
        "ObserverAbort",
        "ObserverAbort",
    ]


@pytest.mark.parametrize("stage", ["before_candidate", "before_event", "before_state_commit"])
def test_l5_injected_issue_failure_leaves_all_public_surfaces_unchanged(stage):
    injector = _FaultInjector()
    ledger = PredictionLifecycleLedger(
        state_dim=2, n_actions=2, journal_limit=8, failure_injector=injector
    )
    warm = ledger.issue_prediction([1.0, 2.0], action=0).entry
    ledger.submit_outcome(_outcome(warm, "UNKNOWN", values=[1.0, 2.0]))

    before_sequence = ledger.ledger_state.ledger_sequence
    before_revision = ledger.ledger_state.revision
    before_high_watermark = ledger.ledger_state.prediction_high_watermark
    before = {
        "entries": ledger.entries,
        "journal": ledger.journal,
        "ledger_state": ledger.ledger_state,
        "fast_state": ledger.get_fast_state(),
        "state_bus": ledger.state_bus,
        "pending": ledger.get_pending(),
        "stats": ledger.get_runtime_stats(),
        "delivery_errors": ledger.get_delivery_errors(),
        "probe_plan": ledger.get_probe_plan(),
    }

    injector.fail_on = stage
    with pytest.raises(RuntimeError, match="injected L5 failure"):
        ledger.issue_prediction([2.0, 3.0], action=0)
    assert injector.calls[-1] == stage

    assert ledger.entries == before["entries"]
    assert ledger.journal == before["journal"]
    assert ledger.ledger_state == before["ledger_state"]
    assert ledger.get_fast_state() == before["fast_state"]
    assert ledger.state_bus == before["state_bus"]
    assert ledger.get_pending() == before["pending"]
    assert ledger.get_runtime_stats() == before["stats"]
    assert ledger.get_delivery_errors() == before["delivery_errors"]
    assert ledger.get_probe_plan() == before["probe_plan"]
    assert [event["event_type"] for event in ledger.journal] == [
        "prediction.issued",
        "outcome.settled",
    ]
    assert all(event["event_type"] != "command.rejected" for event in ledger.journal)
    assert all(
        event["payload"]["effect"]["effect_kind"] != "REJECTION_AUDIT"
        for event in ledger.journal
    )

    injector.fail_on = None
    issued = ledger.issue_prediction([2.0, 3.0], action=0)
    assert issued.entry.prediction_sequence == before_high_watermark + 1
    assert ledger.ledger_state.prediction_high_watermark == before_high_watermark + 1
    assert ledger.ledger_state.ledger_sequence == before_sequence + 1
    assert ledger.ledger_state.revision == before_revision + 1
    assert ledger.get_fast_state().revision == before_revision + 1
    assert issued.state.revision == before_revision + 1
    assert [event["event_type"] for event in ledger.journal] == [
        "prediction.issued",
        "outcome.settled",
        "prediction.issued",
    ]
    assert [entry.prediction_sequence for entry in ledger.get_history()] == [1]
    assert [entry.prediction_sequence for entry in ledger.get_pending()] == [2]


@pytest.mark.parametrize("stage", ["before_event", "before_state_commit"])
def test_l5_injected_overflow_commit_preserves_bounded_anchor(tmp_path, stage):
    injector = _FaultInjector()
    ledger = PredictionLifecycleLedger(
        state_dim=1, n_actions=2, journal_limit=2, failure_injector=injector
    )
    first = ledger.issue_prediction([1.0], action=0).entry
    ledger.submit_outcome(_outcome(first, "UNKNOWN", values=[2.0]))
    second = ledger.issue_prediction([2.0], action=0).entry
    ledger.submit_outcome(_outcome(second, "UNKNOWN", values=[3.0]))
    third = ledger.issue_prediction([3.0], action=0).entry

    before_journal = ledger.journal
    before_entries = ledger.entries
    before_ledger_state = ledger.ledger_state
    before_fast = ledger.get_fast_state()
    path_before = tmp_path / "before.json"
    ledger.save_checkpoint(path_before)
    before_payload = _load_checkpoint(path_before)

    assert before_ledger_state.ledger_sequence == 5
    assert before_ledger_state.journal_hot_start_sequence == 4
    assert [event["ledger_sequence"] for event in before_journal] == [4, 5]
    assert before_payload["journal_base"]["sequence"] == 3
    assert before_payload["journal_base"]["revision"] == 2

    injector.fail_on = stage
    with pytest.raises(RuntimeError, match="injected L5 failure"):
        ledger.submit_outcome(_outcome(third, "UNKNOWN", values=[4.0]))

    assert ledger.journal == before_journal
    assert ledger.entries == before_entries
    assert ledger.ledger_state == before_ledger_state
    assert ledger.get_fast_state() == before_fast
    assert [event["ledger_sequence"] for event in ledger.journal] == [4, 5]
    assert all(event["event_type"] != "command.rejected" for event in ledger.journal)

    path_after = tmp_path / "after.json"
    ledger.save_checkpoint(path_after)
    after_payload = _load_checkpoint(path_after)
    assert after_payload["journal_base"] == before_payload["journal_base"]
    assert after_payload == before_payload
    assert after_payload["ledger_state"]["journal_hot_start_sequence"] == 4
    assert after_payload["ledger_state"]["revision"] == 3

    injector.fail_on = None
    settled = ledger.submit_outcome(_outcome(third, "UNKNOWN", values=[4.0]))
    assert settled.entry.lifecycle_state is LifecycleState.UNKNOWN

    assert ledger.ledger_state.ledger_sequence == 6
    assert ledger.ledger_state.journal_hot_start_sequence == 5
    assert [event["ledger_sequence"] for event in ledger.journal] == [5, 6]
    assert ledger.get_runtime_stats().pending_count == 0

    path_final = tmp_path / "final.json"
    ledger.save_checkpoint(path_final)
    final_payload = _load_checkpoint(path_final)
    assert final_payload["journal_base"]["sequence"] == before_payload["journal_base"]["sequence"] + 1
    assert final_payload["journal_base"]["revision"] == before_payload["journal_base"]["revision"]
    assert final_payload["ledger_state"]["journal_hot_start_sequence"] == before_payload["ledger_state"]["journal_hot_start_sequence"] + 1

    restored = PredictionLifecycleLedger.load_checkpoint(path_final)
    assert restored.entries == ledger.entries
    assert restored.journal == ledger.journal
    assert restored.ledger_state == ledger.ledger_state
    assert restored.get_fast_state() == ledger.get_fast_state()


@pytest.mark.parametrize("stage", ["before_candidate", "before_event", "before_state_commit"])
def test_l5_injected_failure_never_notifies_and_callback_abort_stays_isolated(stage):
    injector = _FaultInjector()
    ledger = PredictionLifecycleLedger(
        n_actions=2, journal_limit=4, failure_injector=injector
    )
    notified = []

    class CallbackAbort(BaseException):
        pass

    def recorder(event):
        notified.append(
            (
                event["event_type"],
                ledger.ledger_state.ledger_sequence,
                len(ledger.get_pending()),
            )
        )

    def aborting(_event):
        raise CallbackAbort("observer abort")

    ledger.subscribe(recorder)
    ledger.subscribe(aborting)

    injector.fail_on = stage
    with pytest.raises(RuntimeError, match="injected L5 failure"):
        ledger.issue_prediction([1.0], action=0)
    assert notified == []
    assert ledger.get_delivery_errors() == ()
    assert ledger.journal == ()
    assert ledger.ledger_state.ledger_sequence == 0

    injector.fail_on = None
    result = ledger.issue_prediction([1.0], action=0)
    assert result.entry.lifecycle_state is LifecycleState.PENDING
    assert notified == [("prediction.issued", 1, 1)]
    assert [error["error_type"] for error in ledger.get_delivery_errors()] == [
        "CallbackAbort",
    ]
    assert ledger.get_runtime_stats().delivery_error_count == 1
    assert ledger.ledger_state.ledger_sequence == 1


# =====================================================================
# L6: module-level single-writer head-CAS (expected_ledger_sequence).
#
# The four public write commands accept a keyword-only
# ``expected_ledger_sequence``. When not None it must be a strict int >= 0;
# the check runs inside the same-instance command lock before any candidate
# construction, and a non-matching head writes exactly one
# ``command.rejected`` HEAD_CAS_MISMATCH audit and advances the head. None
# keeps the legacy no-check path. This is same-process single-writer
# serializable checking only, not command_id idempotency and not a WAL.
# =====================================================================


_L6_COMMANDS = (
    "issue_prediction",
    "submit_outcome",
    "cancel_prediction",
    "expire_prediction",
)


def _invoke_command(ledger, command, entry, expected):
    """Invoke one of the four public write commands behind an optional head."""
    if command == "issue_prediction":
        return ledger.issue_prediction(
            [2.0], action=1, expected_ledger_sequence=expected
        )
    if command == "submit_outcome":
        return ledger.submit_outcome(
            _outcome(entry, "UNKNOWN", values=[3.0]),
            expected_ledger_sequence=expected,
        )
    if command == "cancel_prediction":
        return ledger.cancel_prediction(
            entry.prediction_id, reason="l6-cancel", expected_ledger_sequence=expected
        )
    if command == "expire_prediction":
        return ledger.expire_prediction(
            entry.prediction_id, reason="l6-expire", expected_ledger_sequence=expected
        )
    raise AssertionError(f"unknown command {command}")


def _business_event(command) -> str:
    return {
        "issue_prediction": "prediction.issued",
        "submit_outcome": "outcome.settled",
        "cancel_prediction": "prediction.cancelled",
        "expire_prediction": "prediction.expired",
    }[command]


def _terminal_state(command) -> LifecycleState:
    return {
        "submit_outcome": LifecycleState.UNKNOWN,
        "cancel_prediction": LifecycleState.CANCELLED,
        "expire_prediction": LifecycleState.EXPIRED,
    }[command]


@pytest.mark.parametrize("command", _L6_COMMANDS)
def test_l6_stale_expected_head_writes_single_exact_cas_audit_and_retry_succeeds(command):
    ledger = PredictionLifecycleLedger(n_actions=2, journal_limit=8)
    entry = ledger.issue_prediction([1.0], action=0).entry
    assert ledger.ledger_state.ledger_sequence == 1

    base_entries = ledger.entries
    base_fast = ledger.get_fast_state()
    base_pending = ledger.get_pending()
    base_terminal = ledger.get_terminal()
    base_journal = ledger.journal
    base_head = ledger.ledger_state.ledger_sequence
    base_stats = ledger.get_runtime_stats()
    base_head_state = ledger.ledger_state

    with pytest.raises(LedgerValidationError, match="head-CAS mismatch"):
        _invoke_command(ledger, command, entry, 0)

    # Business surfaces are untouched: entries, lifecycle, overlay, FastState
    # projection, derived views.
    assert ledger.entries == base_entries
    assert ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.PENDING
    assert _fast_content(ledger.get_fast_state()) == _fast_content(base_fast)
    assert ledger.get_fast_state().ledger_sequence == base_head + 1
    assert ledger.get_fast_state().simulation_model_overlay == base_fast.simulation_model_overlay
    assert ledger.get_pending() == base_pending
    assert ledger.get_terminal() == base_terminal
    assert ledger.ledger_state.simulation_model_overlay == base_head_state.simulation_model_overlay
    assert ledger.ledger_state.fast_state_projection == base_head_state.fast_state_projection
    assert ledger.ledger_state.revision == base_fast.revision
    assert ledger.get_runtime_stats().pending_count == base_stats.pending_count
    assert ledger.get_runtime_stats().terminal_count == base_stats.terminal_count

    # The hot journal grows by exactly one new event, a command.rejected audit,
    # and the pre-existing events are byte-for-byte identical.
    assert len(ledger.journal) == len(base_journal) + 1
    assert ledger.journal[:-1] == base_journal
    assert all(e["event_type"] != "command.rejected" for e in base_journal)
    assert ledger.get_runtime_stats().journal_count == base_stats.journal_count + 1
    rejection = ledger.journal[-1]
    assert rejection["event_type"] == "command.rejected"
    assert rejection["payload"]["disposition"]["kind"] == "REJECTION"
    assert rejection["payload"]["disposition"]["state_scope"] == "audit_only"
    assert rejection["payload"]["disposition"]["eligibility"] == "REJECTED"
    assert rejection["payload"]["effect"]["effect_kind"] == "REJECTION_AUDIT"
    assert rejection["payload"]["entry"] is None
    assert rejection["payload"]["outcome"] is None
    assert rejection["payload"]["metadata"]["reason"].startswith("head-CAS mismatch")
    assert rejection["payload"]["metadata"]["command"] == command
    assert rejection["payload"]["metadata"]["head_cas"] == {
        "expected_head": 0,
        "current_head": 1,
        "reason": "HEAD_CAS_MISMATCH",
    }
    assert rejection["payload"]["metadata"]["from_state"] is None
    assert rejection["payload"]["metadata"]["to_state"] is None

    # The head advanced only because of that single rejection audit.
    assert ledger.ledger_state.ledger_sequence == base_head + 1

    # Retrying with the freshly observed head commits and cannot duplicate the
    # business effect: exactly one business event is appended on top of the
    # baseline, and still exactly one CAS audit total.
    fresh = ledger.ledger_state.ledger_sequence
    result = _invoke_command(ledger, command, entry, fresh)
    assert ledger.ledger_state.ledger_sequence == fresh + 1
    if command == "issue_prediction":
        assert result.entry.prediction_sequence == 2
        assert result.entry.prediction_id != entry.prediction_id
        assert result.entry.lifecycle_state is LifecycleState.PENDING
        assert len(ledger.get_pending()) == 2
    else:
        expected_state = _terminal_state(command)
        assert result.entry.prediction_id == entry.prediction_id
        assert result.entry.lifecycle_state is expected_state
        assert ledger.entries[entry.prediction_id].lifecycle_state is expected_state
        assert ledger.get_pending() == ()
        assert isinstance(result.ledger_sequence, int)
        assert result.ledger_sequence == fresh + 1
    assert ledger.journal[-1]["event_type"] == _business_event(command)
    assert sum(e["event_type"] == _business_event(command) for e in ledger.journal) == (
        2 if command == "issue_prediction" else 1
    )
    assert sum(
        e["event_type"] == "command.rejected" for e in ledger.journal[len(base_journal):]
    ) == 1


@pytest.mark.parametrize("command", _L6_COMMANDS)
def test_l6_valid_expected_head_commits_without_rejection(command):
    ledger = PredictionLifecycleLedger(n_actions=2, journal_limit=8)
    entry = ledger.issue_prediction([1.0], action=0).entry
    head = ledger.ledger_state.ledger_sequence
    assert head == 1
    base_len = len(ledger.journal)

    result = _invoke_command(ledger, command, entry, head)

    assert ledger.ledger_state.ledger_sequence == head + 1
    assert len(ledger.journal) == base_len + 1
    assert all(e["event_type"] != "command.rejected" for e in ledger.journal)
    assert "head_cas" not in ledger.journal[-1]["payload"]["metadata"]
    assert ledger.journal[-1]["event_type"] == _business_event(command)
    if command == "issue_prediction":
        assert result.entry.prediction_sequence == 2
        assert result.entry.lifecycle_state is LifecycleState.PENDING
        assert len(ledger.get_pending()) == 2
    else:
        expected_state = _terminal_state(command)
        assert ledger.entries[entry.prediction_id].lifecycle_state is expected_state
        assert result.entry.lifecycle_state is expected_state
        assert ledger.get_pending() == ()


@pytest.mark.parametrize("command", _L6_COMMANDS)
@pytest.mark.parametrize(
    "bad", [-1, True, 1.0, "1", {"bad": 1}], ids=lambda value: repr(value)
)
def test_l6_expected_sequence_must_be_strict_int_and_records_stable_rejection(command, bad):
    ledger = PredictionLifecycleLedger(n_actions=2, journal_limit=8)
    entry = ledger.issue_prediction([1.0], action=0).entry
    base_head = ledger.ledger_state.ledger_sequence
    base_journal = ledger.journal
    base_entries = ledger.entries
    base_pending = ledger.get_pending()
    base_fast = ledger.get_fast_state()

    with pytest.raises(
        LedgerValidationError, match="expected_ledger_sequence must be an integer >= 0"
    ):
        _invoke_command(ledger, command, entry, bad)

    # One stable rejection audit; the head advances by exactly one.
    assert ledger.ledger_state.ledger_sequence == base_head + 1
    assert len(ledger.journal) == len(base_journal) + 1
    assert ledger.journal[:-1] == base_journal
    rejection = ledger.journal[-1]
    assert rejection["event_type"] == "command.rejected"
    assert rejection["payload"]["disposition"]["kind"] == "REJECTION"
    assert rejection["payload"]["effect"]["effect_kind"] == "REJECTION_AUDIT"
    assert rejection["payload"]["entry"] is None
    assert rejection["payload"]["outcome"] is None
    metadata = rejection["payload"]["metadata"]
    assert "expected_ledger_sequence must be an integer >= 0" in metadata["reason"]
    assert "head_cas" not in metadata
    # issue and submit rejections carry the public command name; the
    # terminal commands record their status marker, the same as every other
    # non-CAS rejection in the terminal-command path.
    expected_marker = {
        "issue_prediction": "issue_prediction",
        "submit_outcome": "submit_outcome",
        "cancel_prediction": "CANCELLED",
        "expire_prediction": "EXPIRED",
    }[command]
    assert metadata["command"] == expected_marker

    # No prediction, result, cancel, or expiry business fact was produced.
    assert ledger.entries == base_entries
    assert ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.PENDING
    assert ledger.get_pending() == base_pending
    assert _fast_content(ledger.get_fast_state()) == _fast_content(base_fast)
    assert ledger.get_fast_state().ledger_sequence == base_head + 1
    assert ledger.get_runtime_stats().pending_count == 1
    assert ledger.get_runtime_stats().journal_count == 2


def test_l6_head_cas_check_precedes_candidate_construction_and_business_validation():
    ledger = PredictionLifecycleLedger(n_actions=2, journal_limit=8)
    entry = ledger.issue_prediction([1.0], action=0).entry
    ledger.submit_outcome(_outcome(entry, "UNKNOWN", values=[2.0]))
    assert ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.UNKNOWN
    assert ledger.ledger_state.ledger_sequence == 2

    # The entry is already UNKNOWN, so a submit would normally be rejected as
    # "prediction is already UNKNOWN". The head check runs first and claims the
    # rejection: the caller sees a head-CAS error, not a business validation.
    with pytest.raises(LedgerValidationError, match="head-CAS mismatch"):
        ledger.submit_outcome(
            _outcome(entry, "FAILED", values=[3.0]),
            expected_ledger_sequence=0,
        )
    meta = ledger.journal[-1]["payload"]["metadata"]
    assert meta["command"] == "submit_outcome"
    assert meta["head_cas"] == {
        "expected_head": 0,
        "current_head": 2,
        "reason": "HEAD_CAS_MISMATCH",
    }
    assert "already" not in meta["reason"]
    assert ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.UNKNOWN

    # The same ordering holds for the terminal commands.
    with pytest.raises(LedgerValidationError, match="head-CAS mismatch"):
        ledger.cancel_prediction(entry.prediction_id, expected_ledger_sequence=1)
    meta = ledger.journal[-1]["payload"]["metadata"]
    assert meta["command"] == "cancel_prediction"
    assert meta["head_cas"] == {
        "expected_head": 1,
        "current_head": 3,
        "reason": "HEAD_CAS_MISMATCH",
    }
    assert ledger.ledger_state.ledger_sequence == 4
    assert ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.UNKNOWN


def test_l6_only_exact_current_head_counts_not_stale_identifier_tokens():
    ledger = PredictionLifecycleLedger(n_actions=2, journal_limit=8)
    first = ledger.issue_prediction([1.0], action=0).entry
    second = ledger.issue_prediction([2.0], action=1).entry
    ledger.submit_outcome(_outcome(first, "FAILED", values=[9.0]))
    assert ledger.ledger_state.ledger_sequence == 3

    # A stale prediction_sequence number is not a head token.
    with pytest.raises(LedgerValidationError, match="head-CAS mismatch"):
        ledger.issue_prediction(
            [3.0], action=0, expected_ledger_sequence=first.prediction_sequence
        )
    assert ledger.journal[-1]["payload"]["metadata"]["head_cas"] == {
        "expected_head": first.prediction_sequence,
        "current_head": 3,
        "reason": "HEAD_CAS_MISMATCH",
    }

    # An opaque trace id (string) cannot be a head token either.
    with pytest.raises(
        LedgerValidationError, match="expected_ledger_sequence must be an integer >= 0"
    ):
        ledger.issue_prediction([3.0], action=0, expected_ledger_sequence=second.trace_id)
    meta = ledger.journal[-1]["payload"]["metadata"]
    assert meta["command"] == "issue_prediction"
    assert "head_cas" not in meta

    # Only the exact current head commits.
    fresh = ledger.ledger_state.ledger_sequence
    assert fresh == 5
    issued = ledger.issue_prediction([3.0], action=0, expected_ledger_sequence=fresh)
    assert issued.entry.prediction_sequence == 3
    assert ledger.ledger_state.ledger_sequence == fresh + 1
    assert [e["event_type"] for e in ledger.journal[-3:]] == [
        "command.rejected",
        "command.rejected",
        "prediction.issued",
    ]


@pytest.mark.parametrize("journal_limit", [1, 2, 3])
def test_l6_consecutive_stale_cas_writes_one_audit_each_and_hot_journal_stays_bounded(
    journal_limit,
):
    ledger = PredictionLifecycleLedger(n_actions=2, journal_limit=journal_limit)
    seed = ledger.issue_prediction([1.0], action=0).entry
    ledger.submit_outcome(_outcome(seed, "UNKNOWN", values=[2.0]))
    entry = ledger.issue_prediction([2.0], action=1).entry  # pending target
    baseline_head = ledger.ledger_state.ledger_sequence
    assert baseline_head == 3
    base_entries = ledger.entries
    base_fast = ledger.get_fast_state()

    requests = 6
    for index in range(requests):
        with pytest.raises(LedgerValidationError, match="head-CAS mismatch"):
            ledger.expire_prediction(
                entry.prediction_id, expected_ledger_sequence=0
            )
        # Every single call appends exactly one rejection audit (the head
        # advances by one) and the business state never moves.
        assert ledger.ledger_state.ledger_sequence == baseline_head + index + 1
        assert ledger.journal[-1]["event_type"] == "command.rejected"
        assert ledger.journal[-1]["payload"]["metadata"]["command"] == "expire_prediction"
        assert ledger.journal[-1]["payload"]["metadata"]["head_cas"]["reason"] == (
            "HEAD_CAS_MISMATCH"
        )
        assert len(ledger.journal) <= journal_limit
        assert ledger.entries == base_entries
        assert _fast_content(ledger.get_fast_state()) == _fast_content(base_fast)
        assert ledger.get_fast_state().ledger_sequence == baseline_head + index + 1
        assert (
            ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.PENDING
        )

    # The hot journal is bounded and the window exactly covers the tail.
    assert len(ledger.journal) == journal_limit
    assert ledger.ledger_state.ledger_sequence == baseline_head + requests
    assert (
        ledger.ledger_state.journal_hot_start_sequence
        == baseline_head + requests - journal_limit + 1
    )
    assert all(e["event_type"] == "command.rejected" for e in ledger.journal)

    # Re-taken latest head is the only successful retry.
    fresh = ledger.ledger_state.ledger_sequence
    result = ledger.expire_prediction(entry.prediction_id, expected_ledger_sequence=fresh)
    assert result.entry.lifecycle_state is LifecycleState.EXPIRED
    assert ledger.ledger_state.ledger_sequence == fresh + 1


@pytest.mark.parametrize("command", _L6_COMMANDS)
@pytest.mark.parametrize(
    "stage", ["before_candidate", "before_event", "before_state_commit"]
)
def test_l6_valid_expected_head_with_armed_injector_never_persists_or_notifies(command, stage):
    injector = _FaultInjector()
    ledger = PredictionLifecycleLedger(
        n_actions=2, journal_limit=8, failure_injector=injector
    )
    entry = ledger.issue_prediction([1.0], action=0).entry
    head = ledger.ledger_state.ledger_sequence
    base_journal = ledger.journal
    base_entries = ledger.entries
    base_fast = ledger.get_fast_state()
    base_pending = ledger.get_pending()

    injector.fail_on = stage
    with pytest.raises(RuntimeError, match="injected L5 failure"):
        _invoke_command(ledger, command, entry, head)
    assert injector.calls[-1] == stage

    # Atomic clean abort: not a single field, view, or notification changed and
    # no rejection audit exists.
    assert ledger.journal == base_journal
    assert ledger.entries == base_entries
    assert ledger.get_fast_state() == base_fast
    assert ledger.get_pending() == base_pending
    assert ledger.ledger_state.ledger_sequence == head
    assert ledger.state_bus == base_journal
    assert ledger.get_delivery_errors() == ()
    assert all(e["event_type"] != "command.rejected" for e in ledger.journal)
    assert all(
        e["payload"]["effect"]["effect_kind"] != "REJECTION_AUDIT"
        for e in ledger.journal
    )

    # Nothing was committed, so the same expected head is still valid after
    # disarming the injector.
    injector.fail_on = None
    result = _invoke_command(ledger, command, entry, head)
    assert ledger.ledger_state.ledger_sequence == head + 1
    if command == "issue_prediction":
        assert result.entry.prediction_sequence == 2
        assert result.entry.lifecycle_state is LifecycleState.PENDING
        assert len(ledger.get_pending()) == 2
    else:
        assert ledger.entries[entry.prediction_id].lifecycle_state is _terminal_state(
            command
        )
        assert ledger.get_pending() == ()
    assert ledger.journal[-1]["event_type"] == _business_event(command)


@pytest.mark.parametrize("command", _L6_COMMANDS)
@pytest.mark.parametrize(
    "stage", ["before_candidate", "before_event", "before_state_commit"]
)
def test_l6_stale_expected_head_with_armed_injector_aborts_atomically(command, stage):
    injector = _FaultInjector()
    ledger = PredictionLifecycleLedger(
        n_actions=2, journal_limit=8, failure_injector=injector
    )
    entry = ledger.issue_prediction([1.0], action=0).entry
    head = ledger.ledger_state.ledger_sequence
    assert head == 1
    base_journal = ledger.journal
    base_entries = ledger.entries
    base_fast = ledger.get_fast_state()

    injector.fail_on = stage
    with pytest.raises(RuntimeError, match="injected L5 failure"):
        _invoke_command(ledger, command, entry, 0)  # stale head
    assert injector.calls[-1] == stage

    # The stale head raises first, and the CAS-rejection audit attempt itself
    # hits the injected failure before any persistence: a clean abort with no
    # half-commit, no rejection, and no head advance.
    assert ledger.journal == base_journal
    assert ledger.entries == base_entries
    assert ledger.get_fast_state() == base_fast
    assert ledger.ledger_state.ledger_sequence == head
    assert all(e["event_type"] != "command.rejected" for e in ledger.journal)

    # With the injector disarmed the same stale call produces the normal,
    # stable CAS rejection.
    injector.fail_on = None
    with pytest.raises(LedgerValidationError, match="head-CAS mismatch"):
        _invoke_command(ledger, command, entry, 0)
    assert ledger.ledger_state.ledger_sequence == head + 1
    assert ledger.journal[-1]["event_type"] == "command.rejected"
    assert ledger.journal[-1]["payload"]["metadata"]["command"] == command
    assert ledger.journal[-1]["payload"]["metadata"]["head_cas"] == {
        "expected_head": 0,
        "current_head": head,
        "reason": "HEAD_CAS_MISMATCH",
    }
    assert ledger.entries == base_entries
    assert _fast_content(ledger.get_fast_state()) == _fast_content(base_fast)
    assert ledger.get_fast_state().ledger_sequence == head + 1


def test_l6_head_cas_serializes_concurrent_writers_with_same_expected_head():
    ledger = PredictionLifecycleLedger(n_actions=2, journal_limit=8)
    entry = ledger.issue_prediction([1.0], action=0).entry
    head = ledger.ledger_state.ledger_sequence
    assert head == 1

    barrier = threading.Barrier(2)
    guard = threading.Lock()
    results = []

    def worker():
        try:
            barrier.wait(timeout=10)
            settlement = ledger.submit_outcome(
                _outcome(entry, "UNKNOWN", values=[2.0]),
                expected_ledger_sequence=head,
            )
            with guard:
                results.append(("SUCCESS", settlement.entry.lifecycle_state.value))
        except LedgerValidationError as exc:
            with guard:
                results.append(("REJECTED", str(exc)))
        except BaseException as exc:  # pragma: no cover - defensive only
            with guard:
                results.append(("OTHER", type(exc).__name__, str(exc)))

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)

    # At most one business commit succeeds; the other writer must observe the
    # head-CAS rejection. No double-write is possible.
    kinds = sorted(row[0] for row in results)
    assert kinds == ["REJECTED", "SUCCESS"]
    rejected = [row for row in results if row[0] == "REJECTED"]
    assert "head-CAS mismatch" in rejected[0][1]
    assert ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.UNKNOWN
    assert ledger.get_pending() == ()
    assert [e["event_type"] for e in ledger.journal] == [
        "prediction.issued",
        "outcome.settled",
        "command.rejected",
    ]
    assert ledger.journal[-1]["payload"]["metadata"]["command"] == "submit_outcome"
    assert ledger.journal[-1]["payload"]["metadata"]["head_cas"] == {
        "expected_head": head,
        "current_head": head + 1,
        "reason": "HEAD_CAS_MISMATCH",
    }
    assert ledger.ledger_state.ledger_sequence == head + 2


def test_l6_checkpoint_preserves_cas_audit_metadata_and_restores_head_guards(tmp_path):
    ledger = PredictionLifecycleLedger(n_actions=2, journal_limit=8)
    entry = ledger.issue_prediction([1.0], action=0).entry
    ledger.submit_outcome(_outcome(entry, "UNKNOWN", values=[2.0]))
    for _ in range(2):
        with pytest.raises(LedgerValidationError, match="head-CAS mismatch"):
            ledger.submit_outcome(
                _outcome(entry, "FAILED", values=[3.0]),
                expected_ledger_sequence=0,
            )
    assert ledger.ledger_state.ledger_sequence == 4
    assert [e["event_type"] for e in ledger.journal] == [
        "prediction.issued",
        "outcome.settled",
        "command.rejected",
        "command.rejected",
    ]

    # The checkpoint JSON carries the exact CAS audit metadata.
    path = tmp_path / "cas-audit.json"
    ledger.save_checkpoint(path)
    payload = _load_checkpoint(path)
    assert payload["ledger_state"]["ledger_sequence"] == 4
    hot = payload["journal_hot"]
    assert [e["event_type"] for e in hot] == [
        "prediction.issued",
        "outcome.settled",
        "command.rejected",
        "command.rejected",
    ]
    last_meta = hot[-1]["payload"]["metadata"]
    assert last_meta["command"] == "submit_outcome"
    assert last_meta["head_cas"] == {
        "expected_head": 0,
        "current_head": 3,
        "reason": "HEAD_CAS_MISMATCH",
    }

    restored = PredictionLifecycleLedger.load_checkpoint(path)
    assert restored.ledger_state == ledger.ledger_state
    assert restored.journal == ledger.journal
    assert restored.entries == ledger.entries
    assert restored.get_fast_state() == ledger.get_fast_state()

    # A restored instance keeps enforcing the single-writer head-CAS rule.
    with pytest.raises(LedgerValidationError, match="head-CAS mismatch"):
        restored.cancel_prediction(entry.prediction_id, expected_ledger_sequence=2)
    assert restored.ledger_state.ledger_sequence == 5
    assert restored.journal[-1]["payload"]["metadata"]["head_cas"] == {
        "expected_head": 2,
        "current_head": 4,
        "reason": "HEAD_CAS_MISMATCH",
    }
    assert restored.entries[entry.prediction_id].lifecycle_state is LifecycleState.UNKNOWN
# =====================================================================
# L9: deterministic rebuild from the single ledger fact + replay anchor.
#
# FastStateView now carries exactly 8 fields and binds every view to the
# committed ledger head it was derived from (ledger_sequence). views_metadata
# is recomputed from the committed LedgerState and carries entries_sha256,
# pending_ids, terminal_ids, terminal_sequences, fast_state_sha256,
# ledger_sequence and journal_tail_hash. rebuild_views() re-derives the same
# projection through exactly the load/checkpoint validation path (bounded hot
# journal + journal_base replay anchor) without mutating the ledger and
# without dispatching any notification. The only claim proven here is that
# state/prediction/result/error can be deterministically rebuilt from the
# unique ledger fact and one replay anchor; this is not durable Event v2, a
# verifier, open adaptation, a digital body, digital life, or 通用智能.
# =====================================================================


def _closed_ledger():
    """Build a fully terminal (closed) ledger across every terminal family."""
    ledger = PredictionLifecycleLedger(state_dim=1, n_actions=2, journal_limit=16)
    unknown = ledger.issue_prediction([1.0], action=0).entry
    ledger.submit_outcome(_outcome(unknown, "UNKNOWN", values=[2.0]))
    failed = ledger.issue_prediction([2.0], action=0).entry
    ledger.submit_outcome(_outcome(failed, "FAILED", values=[3.0]))
    inconclusive = ledger.issue_prediction([3.0], action=0).entry
    ledger.submit_outcome(_outcome(inconclusive, "INCONCLUSIVE", values=[4.0]))
    cancelled = ledger.issue_prediction([4.0], action=0).entry
    ledger.cancel_prediction(cancelled.prediction_id, reason="l9-cancel")
    expired = ledger.issue_prediction([5.0], action=0).entry
    ledger.expire_prediction(expired.prediction_id, reason="l9-expire")
    ledger.issue_prediction([6.0], decision="ABSTAIN", abstain_reason="l9-abstain")
    simulated = ledger.issue_prediction([7.0], action=1).entry
    ledger.submit_outcome(
        _outcome(
            simulated,
            "INCONCLUSIVE",
            values=[8.0],
            source_scope="simulation",
            sim_only=True,
        )
    )
    return ledger


def test_l9_rebuild_views_on_closed_ledger_matches_public_state_and_commits_nothing():
    ledger = _closed_ledger()
    assert ledger.get_pending() == ()
    assert sorted({e.lifecycle_state.value for e in ledger.entries.values()}) == [
        "ABSTAINED",
        "CANCELLED",
        "EXPIRED",
        "FAILED",
        "INCONCLUSIVE",
        "SETTLED_SIM",
        "UNKNOWN",
    ]

    snapshot = {
        "entries": ledger.entries,
        "journal": ledger.journal,
        "ledger_state": ledger.ledger_state,
        "fast_state": ledger.get_fast_state(),
        "state_bus": ledger.state_bus,
        "pending": ledger.get_pending(),
        "history": ledger.get_history(),
        "terminal": ledger.get_terminal(),
        "cancelled": ledger.get_cancelled(),
        "expired": ledger.get_expired(),
        "stats": ledger.get_runtime_stats(),
        "delivery_errors": ledger.get_delivery_errors(),
        "probe_plan": ledger.get_probe_plan(),
    }
    notified = []
    ledger.subscribe(lambda event: notified.append(event["ledger_sequence"]))
    journal_length = len(ledger.journal)

    rebuilt = ledger.rebuild_views()
    rebuilt_again = ledger.rebuild_views()

    # The rebuilt head/fast_state/views agree with the live public state.
    assert rebuilt["ledger_sequence"] == ledger.ledger_state.ledger_sequence
    assert rebuilt["revision"] == ledger.get_fast_state().revision
    assert rebuilt["fast_state"]["ledger_sequence"] == ledger.ledger_state.ledger_sequence
    assert _plain(rebuilt["fast_state"]) == ledger.get_fast_state().to_dict()
    views_metadata = _plain(rebuilt["views_metadata"])
    assert views_metadata["ledger_sequence"] == ledger.ledger_state.ledger_sequence
    assert views_metadata["journal_tail_hash"] == ledger.ledger_state.journal_tail_hash
    assert views_metadata["pending_ids"] == [e.prediction_id for e in ledger.get_pending()] == []
    assert views_metadata["terminal_ids"] == [e.prediction_id for e in ledger.get_terminal()]
    assert views_metadata["terminal_sequences"] == [
        e.prediction_sequence for e in ledger.get_terminal()
    ]
    assert views_metadata["entries_sha256"] == _sha256([
        e.to_dict()
        for e in sorted(ledger.entries.values(), key=lambda e: e.prediction_sequence)
    ])
    assert views_metadata["fast_state_sha256"] == _sha256(rebuilt["fast_state"])

    # Pure function: deterministic and deep-frozen.
    assert rebuilt == rebuilt_again
    _assert_deep_frozen(rebuilt)

    # Calling it commits nothing: every public surface is unchanged, the hot
    # journal did not grow, and no callback fired.
    assert ledger.entries == snapshot["entries"]
    assert ledger.journal == snapshot["journal"]
    assert ledger.ledger_state == snapshot["ledger_state"]
    assert ledger.get_fast_state() == snapshot["fast_state"]
    assert ledger.state_bus == snapshot["state_bus"]
    assert ledger.get_pending() == snapshot["pending"]
    assert ledger.get_history() == snapshot["history"]
    assert ledger.get_terminal() == snapshot["terminal"]
    assert ledger.get_cancelled() == snapshot["cancelled"]
    assert ledger.get_expired() == snapshot["expired"]
    assert ledger.get_runtime_stats() == snapshot["stats"]
    assert ledger.get_delivery_errors() == snapshot["delivery_errors"]
    assert ledger.get_probe_plan() == snapshot["probe_plan"]
    assert notified == []
    assert len(ledger.journal) == journal_length == snapshot["stats"].journal_count


def test_l9_truncated_hot_journal_rebuild_save_load_consistency(tmp_path):
    ledger = PredictionLifecycleLedger(state_dim=1, n_actions=2, journal_limit=2)
    for value in (1.0, 2.0, 3.0, 4.0, 5.0):
        entry = ledger.issue_prediction([value], action=1).entry
        ledger.submit_outcome(
            _outcome(
                entry,
                "INCONCLUSIVE",
                values=[value + 1.0],
                source_scope="simulation",
                sim_only=True,
            )
        )
    head = ledger.ledger_state.ledger_sequence
    assert head == 10
    assert len(ledger.journal) == 2
    assert len(ledger.state_bus) == 2
    assert ledger.ledger_state.journal_hot_start_sequence == 9
    assert [e.prediction_sequence for e in ledger.entries.values()] == [1, 2, 3, 4, 5]
    assert ledger.get_fast_state().simulation_model_overlay["1"]["count"] == 5
    assert [e.prediction_sequence for e in ledger.get_history()] == [1, 2, 3, 4, 5]
    assert [e.prediction_sequence for e in ledger.get_terminal()] == [1, 2, 3, 4, 5]

    views = ledger.rebuild_views()
    assert views["ledger_sequence"] == head
    assert views["revision"] == ledger.get_fast_state().revision
    assert _plain(views["fast_state"]) == ledger.get_fast_state().to_dict()
    assert _plain(views["fast_state"])["simulation_model_overlay"] == _plain(
        ledger.get_fast_state().simulation_model_overlay
    )
    view_meta = _plain(views["views_metadata"])
    assert view_meta["ledger_sequence"] == head
    assert view_meta["journal_tail_hash"] == ledger.ledger_state.journal_tail_hash
    assert view_meta["pending_ids"] == []
    assert view_meta["terminal_sequences"] == [1, 2, 3, 4, 5]
    assert _sha256(
        [e.to_dict() for e in sorted(ledger.entries.values(), key=lambda e: e.prediction_sequence)]
    ) == view_meta["entries_sha256"]

    # The checkpoint carries the explicit replay anchor right before the hot
    # window and the exact head/tail of the live ledger.
    path = tmp_path / "truncated-l9.json"
    ledger.save_checkpoint(path)
    payload = _load_checkpoint(path)
    assert payload["journal_base"]["sequence"] == head - 2
    assert payload["ledger_state"]["journal_hot_start_sequence"] == 9
    assert payload["ledger_state"]["ledger_sequence"] == head
    assert payload["ledger_state"]["journal_tail_hash"] == view_meta["journal_tail_hash"]
    assert payload["fast_state"]["ledger_sequence"] == head
    assert payload["views_metadata"]["ledger_sequence"] == head
    assert payload["views_metadata"]["journal_tail_hash"] == view_meta["journal_tail_hash"]

    restored = PredictionLifecycleLedger.load_checkpoint(path)
    assert restored.entries == ledger.entries
    assert restored.journal == ledger.journal
    assert restored.state_bus == ledger.state_bus
    assert restored.ledger_state == ledger.ledger_state
    assert restored.get_fast_state() == ledger.get_fast_state()
    assert restored.get_fast_state().simulation_model_overlay == (
        ledger.get_fast_state().simulation_model_overlay
    )
    assert restored.get_pending() == ledger.get_pending()
    assert restored.get_history() == ledger.get_history()
    assert restored.get_terminal() == ledger.get_terminal()
    assert restored.get_runtime_stats() == ledger.get_runtime_stats()
    assert restored.ledger_state.journal_hot_start_sequence == 9
    assert restored.ledger_state.ledger_sequence == head
    assert restored.rebuild_views() == views
    assert len(restored.journal) <= ledger.journal_limit
    assert len(restored.state_bus) <= ledger.journal_limit


def test_l9_cli_output_and_checkpoint_path_rebuild_are_deterministic(tmp_path, capsys):
    argv = [
        "--observation", "-1.0,-2.0",
        "--observation", "3.0,4.0",
        "--state-dim", "2",
        "--n-actions", "2",
        "--action", "0",
        "--action", "1",
        "--seed", "7",
    ]

    # Public v2 CLI: identical argv -> identical canonical JSON and replay_hash.
    first_out = tmp_path / "replay-first.json"
    rc = replay.main(argv + ["--output", str(first_out)])
    first = capsys.readouterr()
    assert rc == 0
    payload = json.loads(first.out)
    assert len(payload["replay_hash"]) == 64
    summary = payload["ledger_summary"]
    assert summary["fast_state"]["ledger_sequence"] == summary["ledger_state"]["ledger_sequence"]

    second_out = tmp_path / "replay-second.json"
    rc = replay.main(argv + ["--output", str(second_out)])
    second = capsys.readouterr()
    assert rc == 0
    assert json.loads(second.out) == payload
    assert first_out.read_text(encoding="utf-8") == second_out.read_text(encoding="utf-8")

    # Reproduce the same ledger through the public core API only, persist a
    # checkpoint, and verify the reloaded ledger deterministically rebuilds the
    # same summary the CLI printed.
    ledger = PredictionLifecycleLedger(state_dim=2, n_actions=2)
    for obs, action in (([-1.0, -2.0], 0), ([3.0, 4.0], 1)):
        issued = ledger.issue_prediction(obs, action=action)
        values = [value + (action + 1) for value in obs]
        ledger.submit_outcome(
            _outcome(
                issued.entry,
                "INCONCLUSIVE",
                values=values,
                source_scope="simulation",
                sim_only=True,
            )
        )
    assert ledger.get_fast_state().to_dict() == summary["fast_state"]
    assert ledger.ledger_state.to_dict() == summary["ledger_state"]
    assert [e.to_dict() for e in sorted(ledger.entries.values(), key=lambda e: e.prediction_sequence)] == (
        summary["entries"]
    )
    assert _plain(ledger.rebuild_views()["fast_state"]) == summary["fast_state"]
    assert ledger.rebuild_views()["ledger_sequence"] == summary["fast_state"]["ledger_sequence"]

    checkpoint = tmp_path / "replay-checkpoint.json"
    ledger.save_checkpoint(checkpoint)
    restored = PredictionLifecycleLedger.load_checkpoint(checkpoint)
    assert restored.ledger_state == ledger.ledger_state
    assert _plain(restored.rebuild_views()["fast_state"]) == summary["fast_state"]
    assert restored.rebuild_views()["ledger_sequence"] == ledger.rebuild_views()["ledger_sequence"]


@pytest.mark.parametrize(
    "tamper_kind",
    [
        "ledger_head",
        "ledger_tail",
        "fast_head",
        "views_head",
        "views_tail",
        "claimed_fast_state",
        "claimed_projection",
    ],
)
def test_l9_resigned_head_and_view_tampering_is_rejected(tmp_path, tamper_kind):
    source, _ = _settled_checkpoint(tmp_path)
    payload = _load_checkpoint(source)
    if tamper_kind == "ledger_head":
        payload["ledger_state"]["ledger_sequence"] += 1
    elif tamper_kind == "ledger_tail":
        payload["ledger_state"]["journal_tail_hash"] = "0" * 64
    elif tamper_kind == "fast_head":
        payload["fast_state"]["ledger_sequence"] += 1
    elif tamper_kind == "views_head":
        payload["views_metadata"]["ledger_sequence"] += 1
    elif tamper_kind == "views_tail":
        payload["views_metadata"]["journal_tail_hash"] = "0" * 64
    elif tamper_kind == "claimed_fast_state":
        payload["fast_state"]["last_status"] = "FAILED"
    else:
        payload["ledger_state"]["fast_state_projection"]["observation"] = [99.0]
    target = tmp_path / f"tamper-{tamper_kind}.json"
    _write_checkpoint(target, payload)

    # The snapshot SHA is re-signed over the tampered payload, so rejection
    # must come from the head/tail/cross-field semantic checks, not from a
    # stale outer hash.
    with pytest.raises(LedgerValidationError):
        PredictionLifecycleLedger.load_checkpoint(target)


@pytest.mark.parametrize(
    "tamper_kind",
    [
        "base_sequence",
        "base_revision",
        "base_lifecycle_digests",
        "base_terminal_anchors",
    ],
)
def test_l9_resigned_journal_base_replay_anchor_tampering_is_rejected(tmp_path, tamper_kind):
    ledger = PredictionLifecycleLedger(state_dim=1, n_actions=2, journal_limit=2)
    for value in (1.0, 2.0, 3.0, 4.0):
        entry = ledger.issue_prediction([value], action=0).entry
        ledger.submit_outcome(
            _outcome(
                entry,
                "INCONCLUSIVE",
                values=[value + 1.0],
                source_scope="simulation",
                sim_only=True,
            )
        )
    source = tmp_path / "base.json"
    ledger.save_checkpoint(source)
    payload = _load_checkpoint(source)
    base = payload["journal_base"]
    assert base["sequence"] == 6  # non-genesis anchor before hot window [7, 8]
    assert base["terminal_lifecycle_anchors"]
    if tamper_kind == "base_sequence":
        base["sequence"] += 1
    elif tamper_kind == "base_revision":
        base["revision"] += 1
    elif tamper_kind == "base_lifecycle_digests":
        key = sorted(base["lifecycle_digests"])[0]
        base["lifecycle_digests"][key] = "0" * 64
    else:
        key = sorted(base["terminal_lifecycle_anchors"])[0]
        base["terminal_lifecycle_anchors"][key] = "0" * 64
    target = tmp_path / f"tamper-{tamper_kind}.json"
    _write_checkpoint(target, payload)

    # Re-signed snapshot SHA cannot protect a forged replay anchor: the
    # checkpoint must still reject it through the anchor/replay validation.
    with pytest.raises(LedgerValidationError):
        PredictionLifecycleLedger.load_checkpoint(target)


def test_l9_state_bus_is_a_notification_window_not_a_state_store():
    ledger = PredictionLifecycleLedger(journal_limit=4)
    mutated = []

    def observer(event):
        # Observer code only ever sees a detached notification copy; the
        # mutation must never leak into the ledger or its views.
        event["payload"]["metadata"]["observer_mutation"] = True
        mutated.append(event["ledger_sequence"])

    ledger.subscribe(observer)
    entry = ledger.issue_prediction([1.0], action=0).entry
    ledger.submit_outcome(_outcome(entry, "UNKNOWN", values=[2.0]))
    assert mutated == [1, 2]
    views_before = ledger.rebuild_views()

    # Returned journal/state_bus/entries copies cannot be mutated or cleared.
    journal = ledger.journal
    with pytest.raises(TypeError):
        journal[-1]["payload"]["metadata"]["caller_mutation"] = True
    with pytest.raises(TypeError):
        journal[0] = journal[0]
    with pytest.raises(TypeError):
        del journal[:]
    with pytest.raises(TypeError):
        ledger.state_bus[-1]["payload"]["metadata"]["caller_mutation"] = True
    with pytest.raises(TypeError):
        ledger.entries[entry.prediction_id].refs["caller_mutation"] = True
    assert "observer_mutation" not in ledger.state_bus[-1]["payload"]["metadata"]
    assert "observer_mutation" not in ledger.journal[-1]["payload"]["metadata"]

    # Clearing a detached copy the test owns changes nothing authoritative.
    detached = json.loads(json.dumps(_plain(ledger.state_bus)))
    detached.clear()
    assert ledger.state_bus == ledger.journal
    assert len(ledger.state_bus) == 2

    assert ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.UNKNOWN
    assert ledger.rebuild_views() == views_before
    assert _plain(ledger.rebuild_views()["fast_state"]) == ledger.get_fast_state().to_dict()


def test_l9_rebuild_views_is_read_only_and_head_cas_continues_after_reload(tmp_path):
    ledger = PredictionLifecycleLedger(n_actions=2, journal_limit=8)
    entry = ledger.issue_prediction([1.0], action=0).entry
    head = ledger.ledger_state.ledger_sequence
    assert head == 1

    ledger.rebuild_views()
    ledger.rebuild_views()
    assert ledger.ledger_state.ledger_sequence == head

    # rebuild_views cannot consume or advance the head: the exact current head
    # still commits immediately after a rebuild.
    ledger.submit_outcome(
        _outcome(entry, "UNKNOWN", values=[2.0]), expected_ledger_sequence=head
    )
    assert ledger.ledger_state.ledger_sequence == head + 1

    ledger.issue_prediction([2.0], action=0)
    pending_view = ledger.rebuild_views()
    assert _plain(pending_view["views_metadata"])["pending_ids"] == [
        ledger.get_pending()[0].prediction_id
    ]

    # Close the ledger so that a reload performs a pure rebuild without
    # recovery events and therefore without changing the head.
    pending_entry = ledger.get_pending()[0]
    ledger.submit_outcome(_outcome(pending_entry, "INCONCLUSIVE", values=[3.0]))
    head_closed = ledger.ledger_state.ledger_sequence
    assert head_closed == head + 3

    path = tmp_path / "l9-cas.json"
    ledger.save_checkpoint(path)
    restored = PredictionLifecycleLedger.load_checkpoint(path)
    assert restored.ledger_state == ledger.ledger_state
    assert restored.ledger_state.ledger_sequence == head_closed
    assert restored.rebuild_views()["ledger_sequence"] == head_closed
    assert _plain(restored.rebuild_views()["fast_state"]) == ledger.get_fast_state().to_dict()

    # After reload a rebuilt stale head is rejected with the exact single CAS
    # audit while the fresh head keeps writing.
    with pytest.raises(LedgerValidationError, match="head-CAS mismatch"):
        restored.expire_prediction(entry.prediction_id, expected_ledger_sequence=head)
    assert restored.ledger_state.ledger_sequence == head_closed + 1
    assert restored.journal[-1]["payload"]["metadata"]["head_cas"] == {
        "expected_head": head,
        "current_head": head_closed,
        "reason": "HEAD_CAS_MISMATCH",
    }
    issued = restored.issue_prediction(
        [3.0], action=0, expected_ledger_sequence=head_closed + 1
    )
    assert issued.entry.prediction_sequence == 3
    assert restored.ledger_state.ledger_sequence == head_closed + 2


def test_l9_stale_is_reserved_future_only_and_never_reachable_in_this_suite():
    """STALE is a reserved future-only lifecycle state in this version.

    No implicit wall-clock rule generates STALE here, terminal duplicates are
    rejected, and STALE is not even a strict OutcomeStatus input: a STALE raw
    status is rejected up-front as a value-domain error. No assertion in this
    module requires an ``outcome.stale`` event or a STALE settlement to pass.
    """
    ledger = PredictionLifecycleLedger(n_actions=2)
    entry = ledger.issue_prediction([1.0], action=0).entry
    before = ledger.journal

    with pytest.raises(LedgerValidationError, match="raw_status must be a strict"):
        ledger.submit_outcome(
            {
                "raw_status": "STALE",
                "prediction_id": entry.prediction_id,
                "values": [2.0],
            }
        )

    # The domain rejection is recorded as exactly one rejection audit and no
    # fact moved; no outcome.stale or STALE_AUDIT event is ever produced.
    assert ledger.entries[entry.prediction_id].lifecycle_state is LifecycleState.PENDING
    assert ledger.journal[:-1] == before
    assert ledger.journal[-1]["event_type"] == "command.rejected"
    assert all(e["event_type"] != "outcome.stale" for e in ledger.journal)
    assert all(e["payload"]["effect"]["effect_kind"] != "STALE_AUDIT" for e in ledger.journal)


def test_l9_rebuild_views_never_dispatches_notifications_or_grows_the_journal():
    ledger = PredictionLifecycleLedger(journal_limit=3)
    notified = []
    ledger.subscribe(lambda event: notified.append(event["ledger_sequence"]))
    for value in (1.0, 2.0, 3.0):
        entry = ledger.issue_prediction([value], action=0).entry
        ledger.submit_outcome(_outcome(entry, "UNKNOWN", values=[value + 1.0]))
    assert notified == [1, 2, 3, 4, 5, 6]
    assert len(ledger.journal) == ledger.journal_limit == 3

    for _ in range(3):
        ledger.rebuild_views()

    assert notified == [1, 2, 3, 4, 5, 6]  # no rebuild notification
    assert len(ledger.journal) <= ledger.journal_limit
    assert len(ledger.state_bus) <= ledger.journal_limit
    assert ledger.journal == ledger.state_bus
    assert ledger.get_runtime_stats().journal_count == 3
    assert ledger.get_runtime_stats().delivery_error_count == 0
    assert ledger.get_delivery_errors() == ()


# =====================================================================
# journal_base lifecycle anchor: re-signing cannot forge a truncated
# PENDING lifecycle chain.
#
# With journal_limit=2 and three kept-pending issues, the first issue event
# is evicted from the hot journal and becomes the single journal_base entry.
# Its committed base state is forced to PENDING and its committed chain
# digest is forced to the one deterministic post-issue digest reachable from
# that entry's immutable issue fact, so any re-signed one-point tamper --
# digest-only, digest plus a synchronized anchor, or a claimed base-state
# change with synchronized anchors -- must be rejected by the semantic
# anchor / PENDING-digest validation, never by a stale outer snapshot hash.
# This is replay-anchor integrity protection, NOT crash-safe/WAL evidence:
# a hostile full rewrite of an entirely pruned terminal entry stays out of
# scope for a bounded journal. STALE remains a reserved future-only state
# and no test here requires an outcome.stale/STALE event to pass.
# =====================================================================


def _canonical_lifecycle_state_digest(prediction_id, initial_fact_sha256, lifecycle_state) -> str:
    """Canonical per-entry lifecycle-state commitment mirrored from the core.

    Recomputed from checkpoint JSON data with the same canonical SHA-256 the
    core uses, so the assertions never read core private fields.
    """
    return _sha256({
        "prediction_id": prediction_id,
        "initial_fact_sha256": initial_fact_sha256,
        "lifecycle_state": lifecycle_state,
    })


def _canonical_lifecycle_anchor(prediction_id, initial_fact_sha256, lifecycle_state, lifecycle_digest) -> str:
    """Canonical truncated-entry anchor binding base state and digest to the fact."""
    return _sha256({
        "entry_lifecycle_state_sha256": _canonical_lifecycle_state_digest(
            prediction_id, initial_fact_sha256, lifecycle_state
        ),
        "lifecycle_digest": lifecycle_digest,
    })


def _canonical_pending_digest(prediction_id, initial_fact_sha256) -> str:
    """The only chain digest a truncated PENDING journal_base entry can hold."""
    absolute = _sha256({
        "prediction_id": prediction_id,
        "initial_fact_sha256": initial_fact_sha256,
        "state": "ABSENT",
    })
    return _sha256({
        "previous": absolute,
        "event_type": "prediction.issued",
        "lifecycle_path": ["PREDICTED", "PENDING"],
        "initial_fact_sha256": initial_fact_sha256,
        "post_state": "PENDING",
    })


def _truncated_pending_base(payload, pid):
    """Return the journal_base commitment mirror for one truncated PENDING entry."""
    initial = next(
        entry["hashes"]["initial_fact_sha256"]
        for entry in payload["entries"]
        if entry["prediction_id"] == pid
    )
    return payload["journal_base"], initial


def test_l9_truncated_pending_journal_base_round_trip_recovers_and_rebuilds(tmp_path):
    """Honest truncated-PENDING checkpoint round-trips, recovers, and rebuilds.

    The first issue is evicted into journal_base as the single PENDING base
    entry whose stored digest is exactly the deterministic post-issue digest;
    the checkpoint loads, the pending facts recover to INCONCLUSIVE with a new
    clock epoch and head, and rebuild_views() agrees with the restored public
    state without ever treating the tampered copy as fact.
    """
    ledger = PredictionLifecycleLedger(journal_limit=2)
    first = ledger.issue_prediction([1.0], action=0).entry
    second = ledger.issue_prediction([2.0], action=0).entry
    third = ledger.issue_prediction([3.0], action=0).entry
    saved_epoch = ledger.ledger_state.clock_epoch
    saved_head = ledger.ledger_state.ledger_sequence
    assert saved_head == 3
    assert ledger.ledger_state.journal_hot_start_sequence == 2
    assert [event["ledger_sequence"] for event in ledger.journal] == [2, 3]

    path = tmp_path / "truncated-pending.json"
    ledger.save_checkpoint(path)
    payload = _load_checkpoint(path)
    assert payload["ledger_state"]["ledger_sequence"] == 3
    base, initial = _truncated_pending_base(payload, first.prediction_id)
    assert base["sequence"] == 1
    assert base["lifecycle_states"] == {first.prediction_id: "PENDING"}
    assert base["terminal_lifecycle_anchors"] == {}
    assert base["lifecycle_digests"][first.prediction_id] == _canonical_pending_digest(
        first.prediction_id, initial
    )
    assert base["lifecycle_anchors"][first.prediction_id] == _canonical_lifecycle_anchor(
        first.prediction_id, initial, "PENDING", base["lifecycle_digests"][first.prediction_id]
    )

    restored = PredictionLifecycleLedger.load_checkpoint(path)
    assert restored.get_pending() == ()
    assert [entry.prediction_sequence for entry in restored.get_terminal()] == [1, 2, 3]
    for prediction_id in (first.prediction_id, second.prediction_id, third.prediction_id):
        assert restored.entries[prediction_id].lifecycle_state is LifecycleState.INCONCLUSIVE
    assert restored.ledger_state.clock_epoch == saved_epoch + 1
    assert restored.ledger_state.ledger_sequence == saved_head + 3
    assert restored.ledger_state.journal_hot_start_sequence == saved_head + 2
    assert [event["event_type"] for event in restored.journal] == [
        "recovery.interrupted",
        "recovery.interrupted",
    ]

    rebuilt = restored.rebuild_views()
    assert rebuilt["ledger_sequence"] == restored.ledger_state.ledger_sequence
    assert rebuilt["revision"] == restored.get_fast_state().revision
    assert _plain(rebuilt["fast_state"]) == restored.get_fast_state().to_dict()
    views_metadata = _plain(rebuilt["views_metadata"])
    assert views_metadata["pending_ids"] == []
    assert views_metadata["terminal_sequences"] == [1, 2, 3]
    assert views_metadata["journal_tail_hash"] == restored.ledger_state.journal_tail_hash
    assert rebuilt == restored.rebuild_views()

    # The untouched in-memory ledger still rebuilds the same public projection.
    assert _plain(ledger.rebuild_views()["fast_state"]) == ledger.get_fast_state().to_dict()
    assert ledger.rebuild_views()["ledger_sequence"] == saved_head

    # Saving the recovered ledger and reloading is stable with no extra head.
    re_saved = tmp_path / "truncated-pending-restored.json"
    restored.save_checkpoint(re_saved)
    reloaded = PredictionLifecycleLedger.load_checkpoint(re_saved)
    assert reloaded.ledger_state == restored.ledger_state
    assert reloaded.entries == restored.entries
    assert reloaded.rebuild_views() == rebuilt


@pytest.mark.parametrize(
    "tamper_kind, expected_semantic_reason",
    [
        ("digest_only", "journal_base lifecycle anchor is invalid"),
        ("digest_and_synced_anchor", "PENDING lifecycle digest is invalid"),
        ("base_state_and_synced_surfaces", "terminal anchor does not match entry"),
    ],
)
def test_l9_resigned_truncated_pending_journal_base_tampering_is_rejected(
    tmp_path, tamper_kind, expected_semantic_reason
):
    """A re-signed snapshot cannot forge a truncated PENDING lifecycle chain.

    The first issue is truncated into journal_base as a PENDING entry and each
    one-point re-sign of that entry's digest, anchor, or claimed base state is
    re-signed with the canonical snapshot hash helper, so rejection must come
    from the semantic anchor / PENDING-digest validation -- never from a stale
    outer hash. Rebuilding/loading never adopts the forged checkpoint as fact.
    STALE stays future-only: no assertion here needs an outcome.stale event.
    """
    ledger = PredictionLifecycleLedger(journal_limit=2)
    first = ledger.issue_prediction([1.0], action=0).entry
    ledger.issue_prediction([2.0], action=0)
    ledger.issue_prediction([3.0], action=0)
    assert ledger.ledger_state.ledger_sequence == 3
    assert ledger.ledger_state.journal_hot_start_sequence == 2
    views_before = ledger.rebuild_views()

    source = tmp_path / "truncated-pending.json"
    ledger.save_checkpoint(source)
    payload = _load_checkpoint(source)
    base, initial = _truncated_pending_base(payload, first.prediction_id)
    pid = first.prediction_id
    assert base["sequence"] == 1
    assert base["lifecycle_states"] == {pid: "PENDING"}
    assert base["terminal_lifecycle_anchors"] == {}

    if tamper_kind == "digest_only":
        forged = _sha256({"forged_digest": pid, "kind": tamper_kind})
        assert forged != base["lifecycle_digests"][pid]
        base["lifecycle_digests"][pid] = forged
    elif tamper_kind == "digest_and_synced_anchor":
        forged = _sha256({"forged_digest": pid, "kind": tamper_kind})
        assert forged != base["lifecycle_digests"][pid]
        base["lifecycle_digests"][pid] = forged
        base["lifecycle_anchors"][pid] = _canonical_lifecycle_anchor(
            pid, initial, "PENDING", forged
        )
    else:
        base["lifecycle_states"][pid] = "FAILED"
        base["lifecycle_anchors"][pid] = _canonical_lifecycle_anchor(
            pid, initial, "FAILED", base["lifecycle_digests"][pid]
        )
        base["terminal_lifecycle_anchors"][pid] = base["lifecycle_anchors"][pid]

    target = tmp_path / f"tamper-{tamper_kind}.json"
    _write_checkpoint(target, payload)

    with pytest.raises(LedgerValidationError) as excinfo:
        PredictionLifecycleLedger.load_checkpoint(target)
    message = str(excinfo.value)
    # The snapshot SHA is re-signed here, so the rejection must originate in
    # the semantic anchor / PENDING-digest commitment and not the outer hash.
    assert "snapshot hash mismatch" not in message
    assert expected_semantic_reason in message

    # Tampering never becomes fact: the forged file is rejected while the
    # genuine checkpoint in the same directory still loads, and the live
    # ledger keeps rebuilding the exact pre-tamper views.
    assert ledger.rebuild_views() == views_before
    genuine = PredictionLifecycleLedger.load_checkpoint(source)
    assert genuine.rebuild_views()["views_metadata"]["ledger_sequence"] == (
        genuine.ledger_state.ledger_sequence
    )


# =====================================================================
# L9 v5 reconciliation red: literal p1-ledger-v5 facts are rejected.
#
# p1-ledger-v6 is documented as a breaking successor to p1-ledger-v5 (the
# checkpoint journal_base now requires lifecycle_anchors with its terminal
# subset, and FastStateView/views carry the committed ledger_sequence). A
# literal 'p1-ledger-v5' value in the checkpoint schema/protocol or inside a
# journal event must therefore be rejected strictly at load, with both the
# snapshot hash and the event-chain hashes legitimately re-signed so the
# rejection is proven to come from the schema/version semantics, never from a
# stale outer hash. There is no automatic v5->v6 migration path and no
# dual-version compatibility branch in the implementation; old snapshots must
# be explicitly migrated by their owner or rejected before this implementation
# can read them.
# =====================================================================


def test_l9_literal_v5_checkpoint_schema_is_rejected_semantically_not_by_hash(tmp_path):
    """A literal p1-ledger-v5 checkpoint is rejected at the schema check.

    The checkpoint is produced by the current v6 ledger through its public
    API, then its top-level ``schema`` and ``protocol`` are changed to the
    literal ``p1-ledger-v5`` and the canonical ``snapshot_sha256`` is re-signed
    with the same canonical checkpoint-hash helper the honest checkpoint uses.
    Rejection must therefore originate in the version check (``checkpoint
    schema or fields are invalid``) and never in a stale snapshot hash: this is
    a version-conflict red, not a hash red. No core schema is touched and no
    v5 compatibility is added.
    """
    source, _ = _settled_checkpoint(tmp_path)
    payload = _load_checkpoint(source)
    assert payload["schema"] == "p1-ledger-v8"
    assert payload["protocol"] == "p1-ledger-v8"
    payload["schema"] = "p1-ledger-v5"
    payload["protocol"] = "p1-ledger-v5"
    target = tmp_path / "literal-v5-checkpoint.json"
    _write_checkpoint(target, payload)  # canonical snapshot_sha256 re-signed

    with pytest.raises(LedgerValidationError) as excinfo:
        PredictionLifecycleLedger.load_checkpoint(target)
    message = str(excinfo.value)
    assert "snapshot hash mismatch" not in message
    assert "checkpoint schema or fields are invalid" in message


def test_l9_literal_v5_journal_event_is_rejected_after_resigning_the_chain(tmp_path):
    """A literal p1-ledger-v5 journal event is rejected by protocol metadata.

    The same literal-v5 idea is applied to one v6 journal event inside a fully
    valid, non-truncated checkpoint: the event's ``schema``/``protocol`` become
    the literal ``p1-ledger-v5``, its ``event_sha256`` is recomputed with the
    same canonical hash the core computes for an event (SHA-256 of the event
    without ``event_sha256``, from the checkpoint JSON alone), and the
    checkpoint tail hash in ``ledger_state`` and ``views_metadata`` is re-signed
    so the event chain and view tail stay self-consistent. The outer snapshot
    hash is re-signed too, so the rejection must come from the journal protocol
    check (``journal protocol metadata is invalid``), not the snapshot hash and
    not a stale chain link.
    """
    source, _ = _settled_checkpoint(tmp_path)
    payload = _load_checkpoint(source)
    event = payload["journal_hot"][-1]
    assert event["schema"] == "p1-ledger-v8"
    event["schema"] = "p1-ledger-v5"
    event["protocol"] = "p1-ledger-v5"
    unsigned = dict(event)
    unsigned.pop("event_sha256")  # recomputed, exactly as the core hashes events
    event["event_sha256"] = _sha256(unsigned)
    payload["ledger_state"]["journal_tail_hash"] = event["event_sha256"]
    payload["views_metadata"]["journal_tail_hash"] = event["event_sha256"]
    target = tmp_path / "literal-v5-journal-event.json"
    _write_checkpoint(target, payload)

    with pytest.raises(LedgerValidationError) as excinfo:
        PredictionLifecycleLedger.load_checkpoint(target)
    message = str(excinfo.value)
    assert "snapshot hash mismatch" not in message
    assert "journal protocol metadata is invalid" in message


# =====================================================================
# L9 pruned-terminal boundary: an entirely evicted terminal lifecycle chain
# is unauthenticatable by design -- and that is locked in, not hidden.
#
# With journal_limit=2 the first prediction's full PENDING->terminal chain is
# evicted from the hot journal; journal_base only still points at it through
# the per-entry lifecycle anchor, and any PENDING base claim is forced to the
# one deterministic post-issue digest. The control test proves a genuine
# pruned checkpoint loads and rebuilds with the terminal fact intact. The
# known-threat test then performs a hostile full rewrite of the pruned
# terminal entry (claiming PENDING with a re-signed deterministic digest and
# synchronized anchors, terminal watermarks and views metadata, plus a
# re-signed outer snapshot hash) and records -- exactly as the core docstring
# states -- that a bounded journal cannot authenticate it: the checkpoint is
# accepted and the forged claim is 'recovered'. That acceptance is the
# documented bounded-journal boundary and an L12 durable-WAL blocker, NOT a
# normal functional pass and NOT crash-recovery or verifier evidence. The
# tests below use only the public API and checkpoint JSON; the only exception
# branch is a narrow ``try/except LedgerValidationError`` around
# ``load_checkpoint`` mapped to an explicit boolean so other failures fail the
# test rather than turning red into green.
# =====================================================================

_TERMINAL_LIFE_STATES = frozenset({
    "ABSTAINED", "SETTLED_SIM", "UNKNOWN", "FAILED", "INCONCLUSIVE",
    "CANCELLED", "EXPIRED", "STALE",
})

KNOWN_THREAT_TERMINAL_FULL_REWRITE = (
    "known bounded-journal threat: a hostile full rewrite of an entirely "
    "pruned terminal entry cannot be authenticated without the retained "
    "chain; this is an L12 durable-WAL blocker, not a functional pass."
)


def _pruned_terminal_ledger():
    """Build a ledger whose first prediction's whole lifecycle chain is pruned.

    Four issue+settle pairs produce eight events and a two-slot hot window; the
    first prediction's ``prediction.issued`` and ``outcome.settled`` events are
    both evicted, so only the journal_base replay anchor still points at it.
    Returns the live ledger and its entries in issue order.
    """
    ledger = PredictionLifecycleLedger(state_dim=1, n_actions=2, journal_limit=2)
    entries = []
    for value in (1.0, 2.0, 3.0, 4.0):
        entry = ledger.issue_prediction([float(value)], action=0).entry
        ledger.submit_outcome(
            _outcome(entry, "UNKNOWN", values=[float(value) + 1.0])
        )
        entries.append(entry)
    return ledger, entries


def _checkpoint_initial_fact(payload, prediction_id):
    """Return the immutable initial_fact_sha256 stored for one checkpoint entry."""
    return next(
        entry["hashes"]["initial_fact_sha256"]
        for entry in payload["entries"]
        if entry["prediction_id"] == prediction_id
    )


def _terminal_watermarks(entries):
    """Recompute (terminal_high_watermark, contiguous_terminal_frontier)."""
    terminal_sequences = {
        entry["prediction_sequence"]
        for entry in entries
        if entry["lifecycle_state"] in _TERMINAL_LIFE_STATES
    }
    terminal_high = max(terminal_sequences, default=0)
    frontier = 0
    while frontier + 1 in terminal_sequences:
        frontier += 1
    return terminal_high, frontier


def test_l9_pruned_terminal_checkpoint_loads_and_rebuilds_without_recovery(tmp_path):
    """Genuine pruned-terminal checkpoint: the terminal fact survives pruning.

    The first prediction's two lifecycle events are both outside the hot
    window; its journal_base anchor retains the committed terminal state and
    every derived view. The checkpoint loads with the UNKNOWN fact intact,
    rebuilds the same projection, and produces no recovery event because
    nothing is PENDING.
    """
    ledger, entries = _pruned_terminal_ledger()
    first = entries[0]
    head = ledger.ledger_state.ledger_sequence
    assert head == 8
    assert ledger.ledger_state.journal_hot_start_sequence == 7
    assert [event["ledger_sequence"] for event in ledger.journal] == [7, 8]
    assert ledger.ledger_state.journal_hot_start_sequence > first.prediction_sequence + 1

    path = tmp_path / "pruned-terminal.json"
    ledger.save_checkpoint(path)
    payload = _load_checkpoint(path)
    assert payload["ledger_state"]["ledger_sequence"] == 8
    base = payload["journal_base"]
    assert base["sequence"] == 6
    assert base["lifecycle_states"] == {
        entry.prediction_id: "UNKNOWN" for entry in entries[:3]
    }
    assert set(base["terminal_lifecycle_anchors"]) == {
        entry.prediction_id for entry in entries[:3]
    }

    restored = PredictionLifecycleLedger.load_checkpoint(path)
    assert restored.entries[first.prediction_id].lifecycle_state is LifecycleState.UNKNOWN
    assert restored.get_pending() == ()
    assert [entry.prediction_sequence for entry in restored.get_terminal()] == [1, 2, 3, 4]
    assert restored.ledger_state.clock_epoch == ledger.ledger_state.clock_epoch
    assert restored.ledger_state.ledger_sequence == head
    assert all(event["event_type"] != "recovery.interrupted" for event in restored.journal)
    rebuilt = restored.rebuild_views()
    assert rebuilt["ledger_sequence"] == restored.ledger_state.ledger_sequence
    assert _plain(rebuilt["fast_state"]) == restored.get_fast_state().to_dict()
    assert _plain(rebuilt["views_metadata"])["terminal_sequences"] == [1, 2, 3, 4]
    assert rebuilt == restored.rebuild_views()


def test_l9_known_threat_pruned_terminal_full_rewrite_is_accepted_and_locked_as_boundary(tmp_path):
    """KNOWN THREAT boundary, not a feature pass: a fully pruned terminal entry
    cannot be authenticated against a hostile full rewrite.

    The threat payload changes the pruned terminal entry's lifecycle_state back
    to PENDING and re-signs every field the implementation derives from it --
    the entry's lifecycle_state (its immutable initial_fact_sha256 is not
    touched), the journal_base lifecycle_states/digests/lifecycle_anchors plus
    the terminal-anchor subset (using the deterministic PENDING digest), the
    derived terminal watermarks and views metadata, and finally the outer
    snapshot hash -- so the payload is semantically self-consistent under
    ``load_checkpoint`` using only public API + checkpoint JSON.

    The current v6 implementation accepts it: the forged PENDING claim is
    treated as a genuine truncated entry and 'recovered' to INCONCLUSIVE. This
    test locks that fact in as the documented bounded-journal boundary. The
    retained chain that would authenticate the terminal outcome was evicted, so
    the checkpoint cannot reject what it cannot verify. Acceptance here is
    explicitly a known bounded-journal threat and an L12 durable-WAL blocker,
    not a passing capability and not crash-recovery or verifier evidence.
    """
    ledger, entries = _pruned_terminal_ledger()
    first = entries[0]
    source = tmp_path / "pruned-terminal.json"
    ledger.save_checkpoint(source)
    genuine = PredictionLifecycleLedger.load_checkpoint(source)
    assert genuine.entries[first.prediction_id].lifecycle_state is LifecycleState.UNKNOWN

    payload = _load_checkpoint(source)
    pid = first.prediction_id
    initial = _checkpoint_initial_fact(payload, pid)

    # -- hostile full rewrite of the pruned terminal entry --
    for entry in payload["entries"]:
        if entry["prediction_id"] == pid:
            entry["lifecycle_state"] = "PENDING"  # initial_fact_sha256 untouched
    base = payload["journal_base"]
    pending_digest = _canonical_pending_digest(pid, initial)
    base["lifecycle_states"][pid] = "PENDING"
    base["lifecycle_digests"][pid] = pending_digest
    base["lifecycle_anchors"][pid] = _canonical_lifecycle_anchor(
        pid, initial, "PENDING", pending_digest
    )
    del base["terminal_lifecycle_anchors"][pid]
    (
        payload["ledger_state"]["terminal_high_watermark"],
        payload["ledger_state"]["contiguous_terminal_frontier"],
    ) = _terminal_watermarks(payload["entries"])
    views_metadata = payload["views_metadata"]
    ordered = sorted(payload["entries"], key=lambda entry: entry["prediction_sequence"])
    terminal = [e for e in ordered if e["lifecycle_state"] in _TERMINAL_LIFE_STATES]
    views_metadata["entries_sha256"] = _sha256(ordered)
    views_metadata["pending_ids"] = [
        e["prediction_id"] for e in ordered if e["lifecycle_state"] == "PENDING"
    ]
    views_metadata["terminal_ids"] = [e["prediction_id"] for e in terminal]
    views_metadata["terminal_sequences"] = [
        e["prediction_sequence"] for e in terminal
    ]
    target = tmp_path / "hostile-pruned-terminal.json"
    _write_checkpoint(target, payload)

    # Only LedgerValidationError from load_checkpoint is mapped to a boolean;
    # any other exception (structure, hashing, programming error) propagates
    # and fails the test instead of being swallowed into green.
    accepted = False
    restored = None
    load_error = None
    try:
        restored = PredictionLifecycleLedger.load_checkpoint(target)
        accepted = True
    except LedgerValidationError as exc:
        load_error = str(exc)

    # Current v6 accepts the hostile rewrite, matching the core docstring's
    # stated bounded-journal boundary. Record it as an accepted known threat,
    # not as a passing capability.
    assert accepted is True, (
        "expected the documented bounded-journal acceptance of the hostile "
        f"pruned-terminal rewrite, but load_checkpoint rejected it: {load_error}"
    )
    assert load_error is None
    assert restored is not None
    forged = restored.entries[pid]
    assert forged.lifecycle_state is LifecycleState.INCONCLUSIVE
    assert forged.refs == first.refs
    assert restored.journal[-1]["event_type"] == "recovery.interrupted"
    assert restored.ledger_state.clock_epoch == ledger.ledger_state.clock_epoch + 1
    # Marker: the closed terminal outcome of 'first' is no longer provable, so
    # this payload is a WAL/verifier rejection target, never a pass.
    marker = KNOWN_THREAT_TERMINAL_FULL_REWRITE
    assert marker.startswith("known bounded-journal threat")
    assert restored.entries[pid].refs["decision"] == "PREDICT"
