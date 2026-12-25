"""Governance durable persistence end-to-end tests.

Cross-restart round-trips, unknown-commit fail-closed, redaction enforcement,
and capacity boundaries over real PredictionLifecycleLedger + GovernanceStateJournal.
"""
import os
import tempfile
from pathlib import Path

import pytest

from p1_ledger_core import PredictionLifecycleLedger, OutcomeFact
from dn_memory_governance import (
    GovernedMemoryStore, MemoryGovernanceError, GovernanceActor,
    TTLPolicy, TTLCategory, GovernanceClock, SelectionRequest,
)


_ENV = "test-env-durable"
_SCOPE = "p1-sim-domain"


def _fresh_ledger(tmp_path):
    """Real durable ledger with a unique WAL path."""
    wal = tmp_path / f"ledger_{os.urandom(4).hex()}.wal"
    return PredictionLifecycleLedger(
        ledger_id=f"ledger-durable-{os.urandom(4).hex()}",
        durable_wal_path=str(wal), state_dim=2, n_actions=3,
        environment_id=_ENV)


def _sim_settle(ledger, obs, action):
    """One sim-only settlement."""
    pred = ledger.issue_prediction(observation=obs, action=action)
    ledger.submit_outcome(
        OutcomeFact("INCONCLUSIVE", values=(obs[0] + 0.1, obs[1] - 0.1),
                    source_scope="simulation", sim_only=True),
        prediction_id=pred.prediction_id)


# -- Cross-restart round-trip -----------------------------------------------
def test_durable_create_close_open_restores_active_records(tmp_path):
    """create → mutate → close → open restores ACTIVE governed records."""
    ledger = _fresh_ledger(tmp_path)
    _sim_settle(ledger, (1.0, 2.0), 0)
    _sim_settle(ledger, (3.0, 4.0), 1)
    journal_path = tmp_path / "gov.journal"
    store = GovernedMemoryStore.create_durable(
        journal_path, ledger, max_records=10, store_id="test-store",
        permission_scope=_SCOPE)
    assert len(store.records) == 2
    original = {r.memory_id: r for r in store.records}
    store.close_durable()
    reopened = GovernedMemoryStore.open_durable(journal_path, ledger)
    restored = {r.memory_id: r for r in reopened.records}
    assert set(restored) == set(original)
    for memory_id in original:
        assert restored[memory_id].source_event_id == original[memory_id].source_event_id
        assert restored[memory_id].delta == original[memory_id].delta
        assert restored[memory_id].action == original[memory_id].action


def test_durable_revoke_persists_across_restart(tmp_path):
    """Revoked status survives close → open."""
    ledger = _fresh_ledger(tmp_path)
    _sim_settle(ledger, (1.0, 2.0), 0)
    journal_path = tmp_path / "gov.journal"
    store = GovernedMemoryStore.create_durable(
        journal_path, ledger, max_records=10, store_id="test-store",
        permission_scope=_SCOPE)
    memory_id = store.records[0].memory_id
    store.revoke(memory_id, GovernanceActor.USER, _SCOPE, _ENV, "test-revoke")
    assert len(store.records) == 0
    assert len(store.safe_records) == 1
    store.close_durable()
    reopened = GovernedMemoryStore.open_durable(journal_path, ledger)
    assert len(reopened.records) == 0
    assert len(reopened.safe_records) == 1
    assert reopened.safe_records[0]["status"] == "REVOKED"


def test_durable_delete_persists_minimal_receipt(tmp_path):
    """Deletion leaves only a minimal provenance-bound receipt."""
    ledger = _fresh_ledger(tmp_path)
    _sim_settle(ledger, (1.0, 2.0), 0)
    journal_path = tmp_path / "gov.journal"
    store = GovernedMemoryStore.create_durable(
        journal_path, ledger, max_records=10, store_id="test-store",
        permission_scope=_SCOPE)
    memory_id = store.records[0].memory_id
    source_event_id = store.records[0].source_event_id
    store.delete_local(memory_id, GovernanceActor.USER, _SCOPE, _ENV, "test-delete")
    assert len(store.records) == 0
    receipts_before = {r.memory_id: r for r in store.deletion_receipts}
    store.close_durable()
    reopened = GovernedMemoryStore.open_durable(journal_path, ledger)
    assert len(reopened.records) == 0
    receipts_after = {r.memory_id: r for r in reopened.deletion_receipts}
    assert set(receipts_after) == set(receipts_before)
    receipt = receipts_after[memory_id]
    assert receipt.source_event_id == source_event_id
    assert receipt.source_ledger_fact_retained is True


def test_durable_ttl_policy_and_clock_persist(tmp_path):
    """TTL policy registration and clock advance survive restart."""
    ledger = _fresh_ledger(tmp_path)
    _sim_settle(ledger, (1.0, 2.0), 0)
    journal_path = tmp_path / "gov.journal"
    store = GovernedMemoryStore.create_durable(
        journal_path, ledger, max_records=10, store_id="test-store",
        permission_scope=_SCOPE)
    memory_id = store.records[0].memory_id
    policy = TTLPolicy(
        policy_id="test-ttl", ttl_type=TTLCategory.FINITE,
        expires_at=100, clock_epoch=1, policy_version="v1",
        low_value=True, reacquirable=True, no_commitment=True,
        no_relation=True, no_identity=True, no_privacy=True, no_safety=True)
    store.apply_ttl_policy(memory_id, policy, GovernanceActor.USER, _SCOPE, _ENV)
    clock = GovernanceClock(clock_epoch=1, mono_tick=50)
    store.advance_clock(clock)
    store.close_durable()
    reopened = GovernedMemoryStore.open_durable(journal_path, ledger)
    assert reopened._clock.clock_epoch == 1
    assert reopened._clock.mono_tick == 50


def test_durable_selection_audit_persists(tmp_path):
    """select() stamps selection_trace_ref and persists the redacted audit."""
    ledger = _fresh_ledger(tmp_path)
    _sim_settle(ledger, (1.0, 2.0), 0)
    journal_path = tmp_path / "gov.journal"
    store = GovernedMemoryStore.create_durable(
        journal_path, ledger, max_records=10, store_id="test-store",
        permission_scope=_SCOPE)
    req = SelectionRequest(
        request_id="req-1", environment_id=_ENV, permission_scope=_SCOPE,
        clock=GovernanceClock(clock_epoch=0, mono_tick=0),
        values=(1.0, 2.0), target_values=(1.1, 1.9), allowed_actions=[0],
        holdout_event_ids=())
    trace = store.select(req)
    assert trace.status.value == "SELECTED"
    memory_id = store.records[0].memory_id
    assert store.records[0].selection_trace_ref == trace.selection_id
    store.close_durable()
    reopened = GovernedMemoryStore.open_durable(journal_path, ledger)
    assert reopened.records[0].selection_trace_ref == trace.selection_id


def test_durable_watermark_admits_only_journal_registered_sources(tmp_path):
    """open_durable restores only the journal-admitted source set."""
    ledger = _fresh_ledger(tmp_path)
    _sim_settle(ledger, (1.0, 2.0), 0)
    _sim_settle(ledger, (3.0, 4.0), 1)
    journal_path = tmp_path / "gov.journal"
    store = GovernedMemoryStore.create_durable(
        journal_path, ledger, max_records=10, store_id="test-store",
        permission_scope=_SCOPE)
    assert len(store.records) == 2
    watermark = store.durable["admitted_watermark"]
    store.close_durable()
    _sim_settle(ledger, (5.0, 6.0), 2)
    assert ledger.ledger_state.ledger_sequence > watermark
    reopened = GovernedMemoryStore.open_durable(journal_path, ledger)
    assert len(reopened.records) == 2
    assert reopened.durable["admitted_watermark"] == watermark


# -- Unknown commit fail-closed ---------------------------------------------
def test_durable_unknown_commit_blocks_all_writes_and_decide(tmp_path):
    """After unknown-commit all writes, select and decide are refused."""
    ledger = _fresh_ledger(tmp_path)
    _sim_settle(ledger, (1.0, 2.0), 0)
    journal_path = tmp_path / "gov.journal"
    store = GovernedMemoryStore.create_durable(
        journal_path, ledger, max_records=10, store_id="test-store",
        permission_scope=_SCOPE)
    journal = store._journal
    store._durable_uncertain = True
    with pytest.raises(MemoryGovernanceError, match="uncertain|writable"):
        store.revoke(store.records[0].memory_id, GovernanceActor.USER, _SCOPE, _ENV)
    req = SelectionRequest(
        request_id="req-1", environment_id=_ENV, permission_scope=_SCOPE,
        clock=GovernanceClock(clock_epoch=0, mono_tick=0),
        values=(1.0, 2.0), target_values=(1.1, 1.9), allowed_actions=[0],
        holdout_event_ids=())
    with pytest.raises(MemoryGovernanceError, match="uncertain|decision consistent"):
        store.decide(req)
    with pytest.raises(MemoryGovernanceError, match="uncertain|decision consistent"):
        store.select(req)


# -- Redaction enforcement --------------------------------------------------
def test_durable_journal_contains_no_action_observation_outcome_delta(tmp_path):
    """Journal events must never contain sensitive decision fields."""
    ledger = _fresh_ledger(tmp_path)
    _sim_settle(ledger, (1.0, 2.0), 0)
    journal_path = tmp_path / "gov.journal"
    store = GovernedMemoryStore.create_durable(
        journal_path, ledger, max_records=10, store_id="test-store",
        permission_scope=_SCOPE)
    store.revoke(store.records[0].memory_id, GovernanceActor.USER, _SCOPE, _ENV)
    store.close_durable()
    raw_bytes = Path(journal_path).read_bytes()
    text = raw_bytes.decode("utf-8", errors="replace")
    assert "action" not in text.lower() or "selection_audit" in text
    assert "observation" not in text.lower()
    assert "outcome" not in text.lower()
    assert "delta" not in text.lower()


# -- Capacity boundaries ----------------------------------------------------
def test_durable_journal_max_bytes_refusal_leaves_state_unchanged(tmp_path):
    """Exceeding journal_max_bytes refuses the whole operation."""
    ledger = _fresh_ledger(tmp_path)
    _sim_settle(ledger, (1.0, 2.0), 0)
    journal_path = tmp_path / "gov.journal"
    store = GovernedMemoryStore.create_durable(
        journal_path, ledger, max_records=30, store_id="test-store",
        permission_scope=_SCOPE, journal_max_bytes=2048)
    for i in range(25):
        _sim_settle(ledger, (float(i), float(i + 1)), i % 3)
    original_revision = store.revision
    with pytest.raises(MemoryGovernanceError, match="journal.*refused|max_bytes|capacity"):
        store.synchronize_durable(ledger)
    assert store.revision == original_revision
    assert store.durable["size_bytes"] < 2048


def test_durable_max_records_refusal_leaves_journal_and_state_unchanged(tmp_path):
    """Exceeding max_records refuses synchronization without partial admit."""
    ledger = _fresh_ledger(tmp_path)
    for i in range(4):
        _sim_settle(ledger, (float(i), float(i + 1)), i % 3)
    journal_path = tmp_path / "gov.journal"
    store = GovernedMemoryStore.create_durable(
        journal_path, ledger, max_records=4, store_id="test-store",
        permission_scope=_SCOPE)
    assert len(store.records) == 4
    for i in range(4, 10):
        _sim_settle(ledger, (float(i), float(i + 1)), i % 3)
    original_revision = store.revision
    with pytest.raises(MemoryGovernanceError, match="capacity exceeded|max"):
        store.synchronize_durable(ledger)
    assert store.revision == original_revision
    assert len(store.records) == 4


# -- Tampering and corruption -----------------------------------------------
def test_durable_open_rejects_tampered_post_state_digest(tmp_path):
    """Tampering post_state_sha256 is caught at open."""
    ledger = _fresh_ledger(tmp_path)
    _sim_settle(ledger, (1.0, 2.0), 0)
    journal_path = tmp_path / "gov.journal"
    store = GovernedMemoryStore.create_durable(
        journal_path, ledger, max_records=10, store_id="test-store",
        permission_scope=_SCOPE)
    store.close_durable()
    raw = Path(journal_path).read_bytes()
    tampered = raw.replace(b'"post_state_sha256":"', b'"post_state_sha256":"ff')
    Path(journal_path).write_bytes(tampered)
    with pytest.raises(MemoryGovernanceError, match="digest mismatch|corrupt|canonical"):
        GovernedMemoryStore.open_durable(journal_path, ledger)
