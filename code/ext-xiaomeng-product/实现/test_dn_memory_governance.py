"""DN-Growth ledger-bound memory governance (``dn_memory_governance``) contract tests.

Scope: this batch proves a FINITE, deterministic, offline, local CANDIDATE /
INFRASTRUCTURE_ONLY simulation-only memory-governance slice -- per-record
governance status, caller-supplied ``GovernanceClock``/``TTLPolicy`` with a
``NO_TTL`` default and fail-closed epoch/tick discontinuity handling,
``USER``/``VERIFIER``-only revocation and local deletion with minimal receipts,
an open-conflict rule that refuses to average or vote, and a fixed
``governed-experience-selection-v1`` funnel.  It is NOT production E2E, NOT a
real body, NOT digital life, NOT consciousness, NOT personality transfer and
NOT 通用智能 evidence.  Every governed record is derived exclusively from a real
``PredictionLifecycleLedger`` instance's committed journal through the public
``LedgerBoundMemoryConsumer`` surface and the public ``issue_prediction`` /
``submit_outcome`` API; arbitrary mappings are never ingested as a success
source.  ``synchronize`` is never called with anything that is not a real
``PredictionLifecycleLedger`` (the only controlled exception is a test double
subclass that overrides ONLY the read-only ``.journal`` property with
deep-copied, optionally re-signed, tampered versions of the real ledger
journal while ``.ledger_id``/``.ledger_state`` still come from the real base;
a couple of ``monkeypatch`` cases inject bad read-only ``journal`` /
``ledger_state`` views of a real ledger).  All values are fixed and
deterministic: no randomness, no wall clocks, no UUIDs, no seeds, no
``main``, no legacy memory/recall/working-memory/experience-index/experience-
store, no model, no training, no tools, no action gate and no screen ops.

Coverage index (each numbered section matches the task batch):
  1  frozen/serialization: every public frozen object to_dict/from_dict
     round trip, deep-frozen mutation rejection, unknown/missing fields,
     illegal enums, NaN/Inf, dimension mistakes, duplicate action/holdout,
     illegal ids/hashes; GovernedDecision.from_dict is required to REJECT
     non-mapping/illegal members inside ``uses`` instead of silently dropping
     them (any mismatch is reported as a production finding).
  2  GovernanceClock / TTLPolicy: NO_TTL default; FINITE requires explicit
     expires_at/clock_epoch/policy_version and every proved risk constraint;
     same-epoch expiry flips to EXPIRED and stops influencing decide; epoch
     change or same-epoch tick rollback only QUARANTINE (fail-closed, never
     auto-expire); NO_TTL is clock-independent; AGENT cannot change TTL.
  3  real-ledger positive chain: real P1 sim-only settlements ->
     GovernedMemoryStore.synchronize -> GovernedMemoryRecord with source
     event id/sequence/SHA, ledger identity, evidence/content hash,
     simulation/INCONCLUSIVE and delta; decide/select determinism with uses
     pointing at real events; repeat sync/select/decide revision/id/replay
     semantics.
  4  behavioral counterfactual: empty / unsynced / disabled / wrong
     environment / wrong permission / unsupported action / holdout return a
     structured ABSTAIN with no chosen/predictions/scores/uses; with support
     the funnel uses the action delta mean, the L1 target score and the
     lowest-action tie-break.
  5  source/integrity negatives: wrong ledger type/id, truncated/prefix/
     reordered/previous-hash/payload-SHA/event-SHA/tail tampering, arbitrary
     mapping ingestion and external/VERIFIED/FAILED/UNKNOWN/CANCELLED/STALE/
     no-effect journals never produce a governed record; a failed sync leaves
     records/receipts/revision/consumer state unchanged.
  6  permissions/deletion: USER/VERIFIER may revoke/delete_local; AGENT is
     rejected with state/revision/ledger journal unchanged; revocation ->
     ABSTAIN; delete_local -> read_record None, minimal status/receipt with
     only scope/evidence hashes, never action/observation/outcome/delta/
     content, and the original ledger journal is retained unchanged.
  7  conflicts: two real independent sim settlements with strictly opposite
     same-domain deltas are both retained as CONFLICT_OPEN, decide ABSTAINs,
     the trace keeps both source event ids/SHAs and never averages or votes;
     deleting one side behaves per the module contract (survivor stays
     CONFLICT_OPEN and remains the single conflict source).
  8  selection funnel: holdout never leaks into uses; funnel_version fixed
     to governed-experience-selection-v1; identical request/clock/holdout
     produce byte-identical to_dict/replay_hash/ids; snapshot round trip
     preserves behavior; capacity overflow rejects the whole operation
     without evicting and without changing state.
  9  isolation: dn_memory_governance.__dict__ has no banned names (order of
     sys.modules is never used as evidence) and the module source's
     import/from-import statements never reference banned modules;
     experience_index and experience_store are also banned.
"""

from __future__ import annotations

import hashlib
import json
import sys
from enum import Enum
from pathlib import Path
from typing import Any, cast

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dn_memory_governance as governance  # noqa: E402
import dn_memory_consumer as memory_consumer  # noqa: E402
from dn_memory_governance import (  # noqa: E402
    ABSTAIN_REASON_CONFLICT_OPEN,
    ABSTAIN_REASON_ENVIRONMENT_MISMATCH,
    ABSTAIN_REASON_HOLDOUT_BLOCKED,
    ABSTAIN_REASON_MEMORY_DISABLED,
    ABSTAIN_REASON_NO_ACTIVE_MEMORY,
    ABSTAIN_REASON_PERMISSION_SCOPE_MISMATCH,
    ABSTAIN_REASON_TTL_NOT_CONSUMABLE,
    ABSTAIN_REASON_UNSUPPORTED_ACTION,
    ConflictSource,
    DecisionStatus,
    DeletionReceipt,
    GovernanceActor,
    GovernanceClock,
    GovernedDecision,
    GovernedMemoryRecord,
    GovernedMemoryStore,
    MemoryGovernanceError,
    MemoryGovernanceStatus,
    MemUse,
    SelectionRequest,
    SelectionStatus,
    SelectionTrace,
    TTLCategory,
    TTLPolicy,
)
from p1_ledger_core import (  # noqa: E402
    OutcomeFact,
    PredictionLifecycleLedger,
)

_ENV = "env-gov-sim"
_LEDGER_PREFIX = "tl-dn-memory-governance-"
_SCOPE = "p1-sim-domain"


# ---------------------------------------------------------------------------
# Canonical digest / journal copy helpers (test-side independent re-signing)
# ---------------------------------------------------------------------------
def _canon(value):
    """Canonical SHA-256 over a nested JSON-like value (tuples/proxies thawed)."""

    def _jsonlike(v):
        if isinstance(v, Enum):
            return _jsonlike(v.value)
        if hasattr(v, "items"):
            return {k: _jsonlike(val) for k, val in v.items()}
        if isinstance(v, (list, tuple)):
            return [_jsonlike(val) for val in v]
        return v

    raw = json.dumps(_jsonlike(value), ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _thaw_events(journal):
    """Return a list of plain editable dicts deep-copied from ledger.journal."""
    out = []
    for event in journal:
        plain = {}
        for key, value in event.items():
            plain[key] = _plain_copy(value)
        out.append(plain)
    return out


def _plain_copy(value):
    if hasattr(value, "items"):
        return {str(k): _plain_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_copy(v) for v in value]
    return value


def _resign(events):
    """Re-sign one complete chain so every internal digest/prev-hash check passes."""
    signed = []
    previous = None
    for event in events:
        ev = dict(event)
        ev["payload_sha256"] = _canon(ev["payload"])
        unsigned = dict(ev)
        unsigned.pop("event_sha256", None)
        ev["event_sha256"] = _canon(unsigned)
        ev["previous_event_sha256"] = previous
        signed.append(ev)
        previous = ev["event_sha256"]
    return tuple(signed)


# ---------------------------------------------------------------------------
# Deterministic ledger builders
# ---------------------------------------------------------------------------
def _fresh_ledger(ledger_id):
    return PredictionLifecycleLedger(
        state_dim=1, n_actions=2, environment_id=_ENV,
        generation_id="p1-baseline", journal_limit=256, ledger_id=ledger_id)


def _sim_settle(ledger, *, action, value, obs=(0.0,)):
    """One deterministic simulation + sim_only + INCONCLUSIVE settlement."""
    view = ledger.issue_prediction(observation=obs, action=action)
    ledger.submit_outcome(
        OutcomeFact("INCONCLUSIVE", values=(value,), source_scope="simulation",
                    sim_only=True), prediction_id=view.prediction_id)
    return view


def _dual_ledger(ledger_id):
    """Real ledger: action0 delta 1, action1 delta 2 (4 events)."""
    ledger = _fresh_ledger(ledger_id)
    _sim_settle(ledger, action=0, value=1.0)
    _sim_settle(ledger, action=1, value=2.0)
    return ledger


def _request(request_id="gov-request-1", environment_id=_ENV, values=(0.0,),
             target=(2.0,), allowed=(0, 1), scope=_SCOPE, holdout=(),
             clock=None):
    return SelectionRequest(request_id, environment_id, values, target,
                            tuple(allowed), scope, tuple(holdout),
                            clock if clock is not None else GovernanceClock(0, 0))


def _store(ledger_id, **kwargs):
    return GovernedMemoryStore(ledger_id=ledger_id, permission_scope=_SCOPE,
                               **kwargs)


def _synced_store(ledger_id, ledger=None, **kwargs):
    if ledger is None:
        ledger = _dual_ledger(ledger_id)
    store = _store(ledger_id, **kwargs)
    store.synchronize(ledger)
    return store, ledger


def _assert_abstain_decision(decision, reason):
    assert decision.status is DecisionStatus.ABSTAIN
    assert decision.reason == reason
    assert decision.chosen_action is None
    assert dict(decision.predictions_by_action) == {}
    assert dict(decision.scores_by_action) == {}
    assert decision.uses == ()


def _required_record(store, memory_id):
    record = store.read_record(memory_id)
    assert record is not None
    return record


def _retained_records(store):
    """Test-only audit view; the public records property exposes ACTIVE only."""
    return tuple(sorted(store._records.values(),
                        key=lambda record: (record.source_ledger_sequence,
                                            record.memory_id)))


class _TamperLedger(PredictionLifecycleLedger):
    """Controlled test double: overrides ONLY the read-only ``journal`` property.

    The base state is a real ``PredictionLifecycleLedger``; ``ledger_id`` and
    ``ledger_state`` are inherited unchanged. ``journal`` returns a
    deep-copied (and, where intended, consistently re-signed) tampered version
    of the real hash-verified journal, so ``synchronize`` still exercises the
    real type check and the real ledger read path.
    """

    def __init__(self, *, tamper=None, **kwargs):
        super().__init__(**kwargs)
        self._tamper = tamper

    @property
    def journal(self):
        real = _thaw_events(super().journal)
        if self._tamper is None:
            return tuple(real)
        return self._tamper(real)


def _tamper_builder(kind):
    """Return a tamper function over a thawed thread of the real journal."""

    def apply(events):
        evs = [dict(e) for e in events]
        if kind == "swap_order":
            evs[1], evs[2] = evs[2], evs[1]
            return tuple(evs)
        if kind == "sequence_gap":
            evs[1] = dict(evs[1])
            evs[1]["ledger_sequence"] = 3
            return _resign(evs)
        if kind == "previous_hash_first":
            evs[0] = dict(evs[0])
            evs[0]["previous_event_sha256"] = "9" * 64
            return tuple(evs)
        if kind == "payload_sha":
            evs[2] = dict(evs[2])
            evs[2]["payload_sha256"] = "7" * 64
            return tuple(evs)
        if kind == "event_sha":
            evs[1] = dict(evs[1])
            evs[1]["event_sha256"] = "6" * 64
            return tuple(evs)
        if kind == "duplicate_event_id":
            evs[3] = dict(evs[3])
            evs[3]["event_id"] = evs[0]["event_id"]
            return tuple(evs)
        if kind == "duplicate_event_sha":
            evs[3] = dict(evs[3])
            evs[3]["event_sha256"] = evs[1]["event_sha256"]
            return tuple(evs)
        if kind == "tail_mismatch":
            evs[3] = dict(evs[3])
            evs[3]["payload"] = dict(evs[3]["payload"])
            evs[3]["payload"]["metadata"] = dict(evs[3]["payload"]["metadata"])
            evs[3]["payload"]["metadata"]["tamper_tag"] = "tail-x"
            return _resign(evs)
        if kind == "truncated_prefix":
            return tuple(evs[:3])
        if kind == "dropped_middle":
            return tuple([evs[0], evs[2], evs[3]])
        if kind == "wrong_ledger_id":
            for i in range(len(evs)):
                evs[i] = dict(evs[i])
                evs[i]["ledger_id"] = "some-other-ledger"
            return tuple(evs)
        raise AssertionError(f"unknown tamper kind {kind}")

    return apply


def _dual_tamper_ledger(kind, ledger_id):
    ledger = _TamperLedger(tamper=_tamper_builder(kind), state_dim=1, n_actions=2,
                           environment_id=_ENV, generation_id="p1-baseline",
                           journal_limit=64, ledger_id=ledger_id)
    _sim_settle(ledger, action=0, value=1.0)
    _sim_settle(ledger, action=1, value=2.0)
    return ledger


# ---------------------------------------------------------------------------
# 1. Frozen / serialization contracts
# ---------------------------------------------------------------------------
class TestFrozenSerialization:
    def _real_record_dict(self, ledger_id=_LEDGER_PREFIX + "record"):
        store, ledger = _synced_store(ledger_id)
        return store.records[0].to_dict()

    def test_governed_memory_record_round_trip_and_strict_rejection(self):
        data = self._real_record_dict()
        restored = GovernedMemoryRecord.from_dict(data)
        assert restored.to_dict() == data
        assert restored.delta == tuple(
            a - b for a, b in zip(restored.outcome, restored.observation))
        # unknown / missing field closure.
        for bad in ({**data, "extra": 1},
                    {k: v for k, v in data.items() if k != "memory_id"},
                    {**data, "status": "LIVE"},
                    {**data, "source_scope": "external"},
                    {**data, "verification_status": "VERIFIED"},
                    {**data, "memory_id": ""},
                    {**data, "source_event_sha256": "abc"},
                    {**data, "source_event_sha256": "z" * 64},
                    {**data, "source_ledger_sequence": 0}):
            with pytest.raises(MemoryGovernanceError):
                GovernedMemoryRecord.from_dict(bad)
        # NaN/Inf and dimension errors.
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryRecord.from_dict({**data, "observation": [float("nan")]})
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryRecord.from_dict({**data, "outcome": [float("inf")]})
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryRecord.from_dict({**data, "outcome": [1.0, 2.0]})
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryRecord.from_dict({**data, "observation": []})
        # delta must equal outcome - observation.
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryRecord.from_dict({**data, "delta": [0.0]})
        # content/evidence hashes are committed digests, not arbitrary.
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryRecord.from_dict({**data, "content_hash": "0" * 64})
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryRecord.from_dict({**data, "evidence_chain_ref": "0" * 64})
        # delta property derivation check.
        forged = dict(data)
        forged["observation"] = [0.0]
        forged["outcome"] = [5.0]
        forged["delta"] = [5.0]
        forged["content_hash"] = _canon({
            "action": forged["action"], "observation": [0.0],
            "outcome": [5.0], "delta": [5.0]})
        assert GovernedMemoryRecord.from_dict(forged).delta == (5.0,)

    def test_governed_memory_record_delta_boundary_is_max_abs(self):
        # The legal boundary |delta| == _MAX_ABS (1_000_000.0) is accepted.
        data = self._real_record_dict()
        data["observation"] = [0.0]
        data["outcome"] = [1000000.0]
        data["delta"] = [1000000.0]
        data["content_hash"] = _canon({
            "action": data["action"], "observation": [0.0],
            "outcome": [1000000.0], "delta": [1000000.0]})
        record = GovernedMemoryRecord.from_dict(data)
        assert record.delta == (1000000.0,)
        # Beyond the bound is rejected.
        data["outcome"] = [1000001.0]
        data["delta"] = [1000001.0]
        data["content_hash"] = _canon({
            "action": data["action"], "observation": [0.0],
            "outcome": [1000001.0], "delta": [1000001.0]})
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryRecord.from_dict(data)

    def test_mem_use_round_trip_and_validation(self):
        use = MemUse(memory_id="mem-1", source_event_id="event-2",
                     source_event_sha256="a" * 64, action=0, delta=(1.0,))
        assert MemUse.from_dict(use.to_dict()) == use
        with pytest.raises(MemoryGovernanceError):
            MemUse.from_dict({**use.to_dict(), "extra": 1})
        with pytest.raises(MemoryGovernanceError):
            MemUse.from_dict({**use.to_dict(), "delta": [float("nan")]})
        with pytest.raises(MemoryGovernanceError):
            MemUse.from_dict({**use.to_dict(), "action": -1})
        with pytest.raises(MemoryGovernanceError):
            MemUse.from_dict({**use.to_dict(), "source_event_sha256": "short"})
        with pytest.raises(MemoryGovernanceError):
            MemUse.from_dict(cast(Any, "not-a-mapping"))

    def test_conflict_source_is_provenance_only(self):
        source = ConflictSource(memory_id="mem-1", source_event_id="event-2",
                                source_event_sha256="a" * 64)
        assert ConflictSource.from_dict(source.to_dict()) == source
        assert set(source.to_dict()) == {
            "memory_id", "source_event_id", "source_event_sha256"}
        with pytest.raises(MemoryGovernanceError):
            ConflictSource.from_dict({**source.to_dict(), "delta": [1.0]})
        with pytest.raises(MemoryGovernanceError):
            ConflictSource.from_dict({**source.to_dict(), "source_event_sha256": "x"})

    def test_deletion_receipt_round_trip_and_actor_rules(self):
        receipt = DeletionReceipt(
            receipt_id="del-1", memory_id="mem-1", source_event_id="event-1",
            source_ledger_sequence=1, scope_hash="b" * 64,
            deleted_layers=("records", "caches", "selections"),
            source_ledger_fact_retained=True, reason="deleted",
            actor=GovernanceActor.USER, evidence_ref="c" * 64)
        data = receipt.to_dict()
        assert DeletionReceipt.from_dict(data) == receipt
        assert DeletionReceipt.from_dict(data).source_ledger_fact_retained is True
        # The ledger fact is never deleted: retained must be True.
        with pytest.raises(MemoryGovernanceError):
            DeletionReceipt.from_dict({**data, "source_ledger_fact_retained": False})
        # AGENT is not a valid deletion authority.
        with pytest.raises(MemoryGovernanceError):
            DeletionReceipt.from_dict({**data, "actor": "AGENT"})
        with pytest.raises(MemoryGovernanceError):
            DeletionReceipt(
                receipt_id="del-2", memory_id="mem-1", source_event_id="event-1",
                source_ledger_sequence=1, scope_hash="b" * 64,
                deleted_layers=(), source_ledger_fact_retained=True,
                reason="x", actor=GovernanceActor.VERIFIER,
                evidence_ref="c" * 64)
        for bad in ({**data, "extra": 1},
                    {**data, "scope_hash": "zz"},
                    {**data, "deleted_layers": []},
                    {**data, "reason": ""}):
            with pytest.raises(MemoryGovernanceError):
                DeletionReceipt.from_dict(bad)

    def test_governance_clock_validation_and_freeze(self):
        clock = GovernanceClock(0, 5)
        assert clock.to_dict() == {"clock_epoch": 0, "mono_tick": 5}
        assert GovernanceClock.from_dict(clock.to_dict()) == clock
        for bad in ({"clock_epoch": 0}, {"mono_tick": 5},
                    {**clock.to_dict(), "extra": 1},
                    {"clock_epoch": 0, "mono_tick": -1},
                    {"clock_epoch": -1, "mono_tick": 0},
                    "clock"):
            with pytest.raises(MemoryGovernanceError):
                GovernanceClock.from_dict(cast(Any, bad))
        with pytest.raises(MemoryGovernanceError):
            GovernanceClock(-1, 0)
        with pytest.raises(MemoryGovernanceError):
            GovernanceClock(0, -1)
        with pytest.raises(AttributeError):
            cast(Any, clock).clock_epoch = 9

    def test_ttl_policy_default_and_finite_validation(self):
        default = TTLPolicy.default_no_ttl()
        assert default.policy_id == "ttl:no_ttl"
        assert default.ttl_type is TTLCategory.NO_TTL
        assert default.expires_at is None
        assert default.clock_epoch is None
        assert default.constraints == (False,) * 7
        assert not default.is_finite
        assert TTLPolicy.from_dict(default.to_dict()) == default

        proven = {"low_value": True, "reacquirable": True, "no_commitment": True,
                  "no_relation": True, "no_identity": True, "no_privacy": True,
                  "no_safety": True}
        # NO_TTL cannot carry a clock or risk-justification constraints.
        with pytest.raises(MemoryGovernanceError):
            TTLPolicy(policy_id="p", ttl_type=TTLCategory.NO_TTL, expires_at=None,
                      clock_epoch=None, policy_version="v", low_value=True)
        with pytest.raises(MemoryGovernanceError):
            TTLPolicy(policy_id="p", ttl_type=TTLCategory.NO_TTL, expires_at=5,
                      clock_epoch=0, policy_version="v")
        # FINITE requires explicit expires_at/clock_epoch/policy_version.
        with pytest.raises(MemoryGovernanceError):
            TTLPolicy(policy_id="p", ttl_type=TTLCategory.FINITE, expires_at=None,
                      clock_epoch=0, policy_version="v", **proven)
        with pytest.raises(MemoryGovernanceError):
            TTLPolicy(policy_id="p", ttl_type=TTLCategory.FINITE, expires_at=5,
                      clock_epoch=None, policy_version="v", **proven)
        with pytest.raises(MemoryGovernanceError):
            TTLPolicy(policy_id="p", ttl_type=TTLCategory.FINITE, expires_at=5,
                      clock_epoch=0, policy_version="", **proven)
        # FINITE requires every risk constraint to be proven.
        partial = dict(proven)
        partial["no_safety"] = False
        with pytest.raises(MemoryGovernanceError):
            TTLPolicy(policy_id="p", ttl_type=TTLCategory.FINITE, expires_at=5,
                      clock_epoch=0, policy_version="v", **partial)
        # The finite() helper proves every constraint and records the clock.
        finite = TTLPolicy.finite(policy_id="ttl:probe", expires_at=10,
                                  clock_epoch=0, policy_version="ttl-policy-v2")
        assert finite.is_finite
        assert finite.expires_at == 10
        assert finite.clock_epoch == 0
        assert finite.policy_version == "ttl-policy-v2"
        assert finite.constraints == (True,) * 7
        assert TTLPolicy.from_dict(finite.to_dict()) == finite
        for bad in ({**finite.to_dict(), "extra": 1},
                    {k: v for k, v in finite.to_dict().items()
                     if k != "policy_id"},
                    {**finite.to_dict(), "ttl_type": "MAYBE"}):
            with pytest.raises(MemoryGovernanceError):
                TTLPolicy.from_dict(bad)

    def test_selection_request_round_trip_and_dimension_negatives(self):
        request = _request(values=(0.0, 1.0), target=(2.0, 3.0))
        assert SelectionRequest.from_dict(request.to_dict()) == request
        assert request.to_dict() == SelectionRequest.from_dict(
            request.to_dict()).to_dict()
        for bad in ({**request.to_dict(), "extra": 1},
                    {**request.to_dict(), "clock": "not-a-clock"}):
            with pytest.raises(MemoryGovernanceError):
                SelectionRequest.from_dict(bad)
        with pytest.raises(MemoryGovernanceError):
            _request(values=(0.0, 1.0), target=(2.0,))
        with pytest.raises(MemoryGovernanceError):
            _request(values=(), target=())
        with pytest.raises(MemoryGovernanceError):
            _request(allowed=(0, 0))
        with pytest.raises(MemoryGovernanceError):
            _request(allowed=())
        with pytest.raises(MemoryGovernanceError):
            _request(holdout=("event-a", "event-a"))
        with pytest.raises(MemoryGovernanceError):
            _request(values=(float("nan"),), target=(2.0,))
        with pytest.raises(MemoryGovernanceError):
            _request(values=(float("inf"),), target=(2.0,))
        with pytest.raises(MemoryGovernanceError):
            _request(values=(2_000_000.0,), target=(2.0,))

    def test_selection_trace_round_trip_and_cross_field_negatives(self):
        store, _ = _synced_store(_LEDGER_PREFIX + "trace")
        trace = store.select(_request())
        data = trace.to_dict()
        assert trace.status is SelectionStatus.SELECTED
        assert trace.funnel_version == governance.FUNNEL_VERSION
        restored = SelectionTrace.from_dict(data)
        assert restored == trace
        assert restored.to_dict() == data
        # unknown fields / illegal status / funnel version are refused.
        for bad in ({**data, "extra": 1},
                    {**data, "status": "MAYBE"},
                    {**data, "funnel_version": "other-funnel"},
                    {**data, "chosen_action": None},
                    {**data, "uses": []},
                    {**data, "reason": "whatever"},
                    {**data, "conflict_sources": data["uses"]}):
            with pytest.raises(MemoryGovernanceError):
                SelectionTrace.from_dict(bad)
        # Illegal (non-MemUse, non-mapping) uses members are rejected, and uses
        # must be MemUse objects.
        with pytest.raises(MemoryGovernanceError):
            SelectionTrace.from_dict({**data, "uses": [42]})
        with pytest.raises(MemoryGovernanceError):
            SelectionTrace.from_dict({**data, "uses": "not-a-list"})

    def test_governed_decision_decided_round_trip_and_cross_field_negatives(self):
        uses = [{"memory_id": "mem-a", "source_event_id": "event-2",
                 "source_event_sha256": "a" * 64, "action": 0, "delta": [1.0]},
                {"memory_id": "mem-b", "source_event_id": "event-4",
                 "source_event_sha256": "b" * 64, "action": 1, "delta": [2.0]}]
        data = {"decision_id": "dec-1", "request_id": "request-1",
                "environment_id": _ENV, "permission_scope": _SCOPE,
                "status": "DECIDED", "chosen_action": 1,
                "predictions_by_action": {"0": [1.0], "1": [2.0]},
                "scores_by_action": {"0": 1.0, "1": 0.0}, "uses": uses,
                "reason": governance.GOVERNED_REASON_DECIDED,
                "replay_hash": "c" * 64, "trace_ref": "trace-main"}
        decision = GovernedDecision.from_dict(data)
        assert decision.status is DecisionStatus.DECIDED
        assert decision.chosen_action == 1
        assert dict(decision.predictions_by_action) == {0: (1.0,), 1: (2.0,)}
        assert dict(decision.scores_by_action) == {0: 1.0, 1: 0.0}
        assert len(decision.uses) == 2
        assert GovernedDecision.from_dict(decision.to_dict()).to_dict() == \
            decision.to_dict()
        # Illegal mapping members (bad keys/hashes/deltas) propagate from
        # MemUse.from_dict.
        bad_use = {**uses[0], "extra": 1}
        with pytest.raises(MemoryGovernanceError):
            GovernedDecision.from_dict({**data, "uses": [bad_use, uses[1]]})
        # Cross-field negatives for DECIDED.
        with pytest.raises(MemoryGovernanceError):
            GovernedDecision.from_dict({**data, "predictions_by_action": {}})
        with pytest.raises(MemoryGovernanceError):
            GovernedDecision.from_dict({**data, "chosen_action": None})
        with pytest.raises(MemoryGovernanceError):
            GovernedDecision.from_dict({**data, "chosen_action": 5})
        with pytest.raises(MemoryGovernanceError):
            GovernedDecision.from_dict({**data, "uses": []})
        with pytest.raises(MemoryGovernanceError):
            GovernedDecision.from_dict({**data, "reason": "random_reason"})
        with pytest.raises(MemoryGovernanceError):
            GovernedDecision.from_dict({**data, "replay_hash": "short"})
        with pytest.raises(MemoryGovernanceError):
            GovernedDecision.from_dict(
                {**data, "scores_by_action": {"0": float("nan"), "1": 0.0}})
        with pytest.raises(MemoryGovernanceError):
            GovernedDecision.from_dict(
                {**data, "predictions_by_action": {"0": [1.0, 2.0],
                                                   "1": [2.0, 3.0]},
                 "scores_by_action": {"0": 1.0, "1": 0.0}})

    def test_governed_decision_abstain_cross_field_negatives(self):
        data = {"decision_id": "dec-2", "request_id": "request-1",
                "environment_id": _ENV, "permission_scope": _SCOPE,
                "status": "ABSTAIN", "chosen_action": None,
                "predictions_by_action": {}, "scores_by_action": {}, "uses": [],
                "reason": ABSTAIN_REASON_NO_ACTIVE_MEMORY,
                "replay_hash": "d" * 64, "trace_ref": "trace-abstain"}
        decision = GovernedDecision.from_dict(data)
        assert decision.status is DecisionStatus.ABSTAIN
        assert GovernedDecision.from_dict(decision.to_dict()) == decision
        for bad in ({**data, "extra": 1},
                    {**data, "status": "MAYBE"},
                    {**data, "chosen_action": 0},
                    {**data, "predictions_by_action": {"0": [1.0]}},
                    {**data, "scores_by_action": {"0": 1.0}},
                    {**data, "uses": [{}]},
                    {**data, "reason": "not-a-reason"}):
            with pytest.raises(MemoryGovernanceError):
                GovernedDecision.from_dict(bad)

    def test_governed_decision_from_dict_rejects_non_mapping_uses(self):
        # The strict serialization contract REQUIRES GovernedDecision.from_dict
        # to reject a non-mapping/illegal member inside ``uses`` (like the
        # consumer's MemoryDecision.from_dict and like SelectionTrace.from_dict)
        # instead of silently dropping it. Any silent acceptance here is a
        # production finding, NOT a test relaxation.
        uses = [{"memory_id": "mem-a", "source_event_id": "event-2",
                 "source_event_sha256": "a" * 64, "action": 0, "delta": [1.0]}]
        data = {"decision_id": "dec-3", "request_id": "request-1",
                "environment_id": _ENV, "permission_scope": _SCOPE,
                "status": "DECIDED", "chosen_action": 0,
                "predictions_by_action": {"0": [1.0]},
                "scores_by_action": {"0": 1.0},
                "uses": uses + ([42] if False else []),
                "reason": governance.GOVERNED_REASON_DECIDED,
                "replay_hash": "e" * 64, "trace_ref": "trace-main"}
        # A DECIDED decision whose uses contains one valid mapping suffices to
        # keep the kept list non-empty, so silent filtering (if present) would
        # not trip the "DECIDED requires non-empty uses" check.
        mixed = dict(data)
        mixed["predictions_by_action"] = {"0": [1.0]}
        mixed["scores_by_action"] = {"0": 1.0}
        mixed["uses"] = uses + ["not-a-mapping", 42]
        with pytest.raises(MemoryGovernanceError):
            GovernedDecision.from_dict(mixed)
        # ABSTAIN refuses to silently absorb non-mapping uses members.
        abstain = {"decision_id": "dec-4", "request_id": "request-1",
                   "environment_id": _ENV, "permission_scope": _SCOPE,
                   "status": "ABSTAIN", "chosen_action": None,
                   "predictions_by_action": {}, "scores_by_action": {},
                   "uses": ["stray"], "reason": ABSTAIN_REASON_NO_ACTIVE_MEMORY,
                   "replay_hash": "f" * 64, "trace_ref": "trace-abstain"}
        with pytest.raises(MemoryGovernanceError):
            GovernedDecision.from_dict(abstain)

    def test_frozen_objects_reject_mutation_and_snapshots_are_detached(self):
        store, _ = _synced_store(_LEDGER_PREFIX + "frozen")
        record = store.records[0]
        with pytest.raises(TypeError):
            cast(Any, record.observation)[0] = 5.0
        with pytest.raises(TypeError):
            cast(Any, record.delta)[0] = 5.0
        trace = store.select(_request())
        decision = store.decide(_request())
        with pytest.raises(TypeError):
            cast(Any, decision.predictions_by_action)[0] = (9.0,)
        with pytest.raises(TypeError):
            cast(Any, decision.scores_by_action)[0] = 9.0
        with pytest.raises(TypeError):
            cast(Any, decision.uses)[0] = "x"
        with pytest.raises(TypeError):
            cast(Any, trace.uses)[0] = "x"
        with pytest.raises(TypeError):
            cast(Any, trace.holdout_event_ids)[0] = "x"
        # to_dict is detached: mutating it leaves the frozen object untouched.
        snap = record.to_dict()
        snap["observation"][0] = 99.0
        assert list(record.observation) == [0.0]
        snap2 = decision.to_dict()
        snap2["predictions_by_action"]["0"][0] = 99.0
        assert decision.predictions_by_action[0] == (1.0,)


# ---------------------------------------------------------------------------
# 2. GovernanceClock / TTLPolicy behavior inside the store
# ---------------------------------------------------------------------------
class TestGovernanceClockTTL:
    def _finite_store(self, ledger_id, *, expires_at=10, clock_epoch=0,
                      policy_id="ttl:probe"):
        ledger = _fresh_ledger(ledger_id)
        view = ledger.issue_prediction(observation=(0.0,), action=0)
        ledger.submit_outcome(
            OutcomeFact("INCONCLUSIVE", values=(1.0,), source_scope="simulation",
                        sim_only=True), prediction_id=view.prediction_id)
        store = _store(ledger_id)
        store.synchronize(ledger)
        record = store.records[0]
        policy = TTLPolicy.finite(policy_id=policy_id, expires_at=expires_at,
                                  clock_epoch=clock_epoch,
                                  policy_version="ttl-policy-v2")
        applied = store.apply_ttl_policy(record.memory_id, policy,
                                         GovernanceActor.USER, _SCOPE, _ENV)
        assert applied.ttl_policy_ref == policy.policy_id
        return store, ledger, record, policy

    def test_same_epoch_expiry_expires_and_stops_influencing_decide(self):
        ledger_id = _LEDGER_PREFIX + "ttl-expire"
        store, ledger, record, policy = self._finite_store(
            ledger_id, expires_at=10, clock_epoch=0)
        assert store.revision == 2  # sync + apply_ttl_policy
        # No expiry at (0, 5): the record stays ACTIVE and decides.
        store.advance_clock(GovernanceClock(0, 5))
        assert _required_record(store, record.memory_id).status is \
            MemoryGovernanceStatus.ACTIVE
        decision = store.decide(_request(clock=GovernanceClock(0, 5),
                                         allowed=(0,)))
        assert decision.status is DecisionStatus.DECIDED
        assert decision.chosen_action == 0
        # A request clock past expiry (record still ACTIVE) is TTL-blocked.
        blocked = store.decide(_request(clock=GovernanceClock(0, 12),
                                        allowed=(0,)))
        _assert_abstain_decision(blocked, ABSTAIN_REASON_TTL_NOT_CONSUMABLE)
        # advance_clock to the same-epoch expiry flips the record to EXPIRED.
        store.advance_clock(GovernanceClock(0, 10))
        assert store.read_record(record.memory_id) is None
        assert store.read_status(record.memory_id) == \
            MemoryGovernanceStatus.EXPIRED.value
        # EXPIRED no longer enters the funnel's consumable set.
        after = store.decide(_request(clock=GovernanceClock(0, 10),
                                      allowed=(0,)))
        _assert_abstain_decision(after, ABSTAIN_REASON_NO_ACTIVE_MEMORY)
        # expire_due is a direct sweep with the caller clock.
        store2, _, record2, _ = self._finite_store(
            _LEDGER_PREFIX + "ttl-expire-due", expires_at=10, clock_epoch=0)
        store2.expire_due(GovernanceClock(0, 12))
        assert store2.read_record(record2.memory_id) is None
        assert store2.read_status(record2.memory_id) == \
            MemoryGovernanceStatus.EXPIRED.value
        # The ledger was never written by any governed operation.
        assert ledger.ledger_state.ledger_sequence == 2

    def test_epoch_change_and_tick_rollback_quarantine_not_expire(self):
        # Epoch change after an established clock -> QUARANTINED, never auto-expiry.
        ledger_id = _LEDGER_PREFIX + "ttl-epoch"
        store, _, record, _ = self._finite_store(ledger_id, expires_at=100,
                                                 clock_epoch=0)
        store.advance_clock(GovernanceClock(0, 5))
        store.advance_clock(GovernanceClock(1, 0))
        assert store.read_record(record.memory_id) is None
        assert store.read_status(record.memory_id) == \
            MemoryGovernanceStatus.QUARANTINED.value
        assert store.read_status(record.memory_id) != \
            MemoryGovernanceStatus.EXPIRED.value
        _assert_abstain_decision(store.decide(_request(clock=GovernanceClock(1, 0),
                                                       allowed=(0,))),
                                 ABSTAIN_REASON_NO_ACTIVE_MEMORY)
        # review_epoch releases the quarantined record back to ACTIVE.
        released = store.review_epoch(GovernanceClock(1, 0))
        assert released and released[0].status is MemoryGovernanceStatus.ACTIVE
        assert _required_record(store, record.memory_id).status is \
            MemoryGovernanceStatus.ACTIVE
        # Same-epoch monotonic tick rollback also fails closed to QUARANTINED.
        ledger_id2 = _LEDGER_PREFIX + "ttl-rollback"
        store2, _, record2, _ = self._finite_store(ledger_id2, expires_at=100,
                                                   clock_epoch=0)
        store2.advance_clock(GovernanceClock(0, 5))
        store2.advance_clock(GovernanceClock(0, 4))
        assert store2.read_record(record2.memory_id) is None
        assert store2.read_status(record2.memory_id) == \
            MemoryGovernanceStatus.QUARANTINED.value
        assert store2.read_status(record2.memory_id) != \
            MemoryGovernanceStatus.EXPIRED.value
        # expire_due with a foreign epoch also quarantines (fail-closed).
        store3, _, record3, _ = self._finite_store(
            _LEDGER_PREFIX + "ttl-expire-epoch", expires_at=10, clock_epoch=0)
        store3.expire_due(GovernanceClock(1, 0))
        assert store3.read_record(record3.memory_id) is None
        assert store3.read_status(record3.memory_id) == \
            MemoryGovernanceStatus.QUARANTINED.value

    def test_no_ttl_is_clock_independent(self):
        ledger_id = _LEDGER_PREFIX + "ttl-no-ttl"
        store, ledger = _synced_store(ledger_id)
        for record in store.records:
            assert record.ttl_policy_ref == "ttl:no_ttl"
            assert record.status is MemoryGovernanceStatus.ACTIVE
        # The default NO_TTL policy is unaffected by any clock/epoch/tick.
        store.advance_clock(GovernanceClock(0, 0))
        store.advance_clock(GovernanceClock(5, 100))
        store.advance_clock(GovernanceClock(5, 4))  # rollback is irrelevant here
        store.expire_due(GovernanceClock(0, 0))
        decision = store.decide(_request(clock=GovernanceClock(5, 4)))
        assert decision.status is DecisionStatus.DECIDED
        for record in store.records:
            assert _required_record(store, record.memory_id).status is \
                MemoryGovernanceStatus.ACTIVE
        assert ledger.ledger_state.ledger_sequence == 4

    def test_agent_cannot_change_ttl(self):
        ledger_id = _LEDGER_PREFIX + "ttl-agent"
        ledger = _fresh_ledger(ledger_id)
        view = ledger.issue_prediction(observation=(0.0,), action=0)
        ledger.submit_outcome(
            OutcomeFact("INCONCLUSIVE", values=(1.0,), source_scope="simulation",
                        sim_only=True), prediction_id=view.prediction_id)
        store = _store(ledger_id)
        store.synchronize(ledger)
        record = store.records[0]
        rev = store.revision  # 1
        assert record.ttl_policy_ref == "ttl:no_ttl"
        assert "ttl:agent" not in store.to_dict()["ttl_policies"]
        policy = TTLPolicy.finite(policy_id="ttl:agent", expires_at=5,
                                  clock_epoch=0, policy_version="v")
        with pytest.raises(MemoryGovernanceError):
            store.apply_ttl_policy(record.memory_id, policy,
                                   GovernanceActor.AGENT, _SCOPE, _ENV)
        assert store.revision == rev
        assert _required_record(store, record.memory_id).ttl_policy_ref == "ttl:no_ttl"
        assert "ttl:agent" not in store.to_dict()["ttl_policies"]
        # A wrong permission scope is also refused (USER cannot act on it).
        with pytest.raises(MemoryGovernanceError):
            store.apply_ttl_policy(record.memory_id, policy,
                                   GovernanceActor.USER, "other-scope", _ENV)
        assert store.revision == rev

    def test_ttl_policy_id_reuse_with_different_semantics_is_refused(self):
        ledger_id = _LEDGER_PREFIX + "ttl-reuse"
        store, _, record, _ = self._finite_store(ledger_id)
        rev = store.revision
        other = TTLPolicy.finite(policy_id="ttl:probe", expires_at=999,
                                 clock_epoch=0, policy_version="v")
        with pytest.raises(MemoryGovernanceError):
            store.apply_ttl_policy(record.memory_id, other,
                                   GovernanceActor.USER, _SCOPE, _ENV)
        assert store.revision == rev
        # Re-applying identical semantics is a deterministic no-op.
        same = TTLPolicy.finite(policy_id="ttl:probe", expires_at=10,
                                clock_epoch=0, policy_version="ttl-policy-v2")
        assert store.apply_ttl_policy(record.memory_id, same,
                                      GovernanceActor.VERIFIER, _SCOPE,
                                      _ENV).ttl_policy_ref == "ttl:probe"
        assert store.revision == rev


# ---------------------------------------------------------------------------
# 3. Real ledger positive chain
# ---------------------------------------------------------------------------
class TestRealLedgerPositive:
    def test_full_positive_chain_traceable_and_deterministic(self):
        ledger_id = _LEDGER_PREFIX + "positive"
        ledger = _dual_ledger(ledger_id)
        journal_before = _thaw_events(ledger.journal)
        state_before = ledger.ledger_state.to_dict()
        store = _store(ledger_id)
        new_records = store.synchronize(ledger)

        # The ledger is only read, never written/subscribed/dispatched.
        assert _thaw_events(ledger.journal) == journal_before
        assert ledger.ledger_state.to_dict() == state_before
        assert ledger.ledger_state.ledger_sequence == 4

        assert len(new_records) == 2
        assert store.revision == 1
        assert store.ordinal == 2
        assert store.ledger_head == 4
        assert len(store.receipts) == 4
        assert len(store.records) == 2

        by_event = {ev["event_id"]: ev for ev in ledger.journal}
        for record in store.records:
            event = by_event[record.source_event_id]
            assert event["event_type"] == "outcome.settled"
            assert record.source_ledger_sequence == event["ledger_sequence"]
            assert record.source_event_sha256 == event["event_sha256"]
            assert record.ledger_id == ledger.ledger_id
            assert record.source_scope == "simulation"
            assert record.verification_status == "INCONCLUSIVE"
            assert record.environment_id == _ENV
            assert record.permission_scope == _SCOPE
            assert record.status is MemoryGovernanceStatus.ACTIVE
            assert record.memory_id.startswith(store.store_id + ":memory:")
            entry = event["payload"]["entry"]
            outcome = event["payload"]["outcome"]
            assert record.action == entry["action"]
            expected_delta = tuple(
                a - b for a, b in zip(outcome["values"], entry["observation"]))
            assert record.delta == expected_delta
            assert record.delta == tuple(
                event["payload"]["effect"]["overlay_delta"])
            # evidence/content hashes are re-derived canonical digests.
            assert record.evidence_chain_ref == _canon({
                "ledger_id": ledger.ledger_id,
                "source_event_id": record.source_event_id,
                "source_ledger_sequence": record.source_ledger_sequence,
                "source_event_sha256": record.source_event_sha256})
            assert record.content_hash == _canon({
                "action": record.action, "observation": list(record.observation),
                "outcome": list(record.outcome), "delta": list(record.delta)})

        # decide: deterministic candidates whose uses point at real events.
        request = _request()
        decision = store.decide(request)
        assert decision.status is DecisionStatus.DECIDED
        assert decision.chosen_action == 1
        assert dict(decision.predictions_by_action) == {0: (1.0,), 1: (2.0,)}
        assert dict(decision.scores_by_action) == {0: 1.0, 1: 0.0}
        assert len(decision.uses) == 2
        for use in decision.uses:
            event = by_event[use.source_event_id]
            assert use.source_event_sha256 == event["event_sha256"]
            assert use.action == event["payload"]["entry"]["action"]
            assert use.delta == tuple(event["payload"]["effect"]["overlay_delta"])
            assert store.read_receipt(event["ledger_sequence"]) is not None
        # decide is a pure read: no revision bump.
        assert store.revision == 1
        assert store.decide(request) == decision

        # select: deterministic trace that stamps records once.
        trace1 = store.select(request)
        assert trace1.status is SelectionStatus.SELECTED
        assert trace1.chosen_action == 1
        assert trace1.funnel_version == governance.FUNNEL_VERSION
        assert len(trace1.uses) == 2
        assert all(use.source_event_id in by_event for use in trace1.uses)
        assert store.revision == 2  # one stamping write
        trace2 = store.select(request)
        assert trace2 == trace1
        assert trace2.to_dict() == trace1.to_dict()
        assert store.revision == 2  # repeated identical select is idempotent
        for record in store.records:
            assert _required_record(store, record.memory_id).selection_trace_ref == \
                trace1.selection_id
        # decision trace_ref links to the deterministic selection id.
        assert decision.trace_ref == trace1.selection_id
        assert store.select(request).selection_id == trace1.selection_id

        # repeat synchronize over the identical ledger is idempotent.
        assert store.synchronize(ledger) == ()
        assert store.to_dict()["revision"] == store.revision

    def test_non_episode_suffix_advances_receipts_without_new_records(self):
        ledger_id = _LEDGER_PREFIX + "non-episode-suffix"
        ledger = _dual_ledger(ledger_id)
        store = _store(ledger_id)
        store.synchronize(ledger)
        assert store.ledger_head == 4
        revision = store.revision
        ledger.issue_prediction(observation=(0.0,), action=0)
        assert store.synchronize(ledger) == ()
        assert store.ledger_head == 5
        assert len(store.receipts) == 5
        assert store.revision == revision + 1
        assert store.synchronize(ledger) == ()
        assert store.revision == revision + 1

    def test_request_dimension_mismatch_fails_closed_for_both_directions(self):
        ledger_id = _LEDGER_PREFIX + "dimension-mismatch"
        ledger = _dual_ledger(ledger_id)
        store = _store(ledger_id)
        store.synchronize(ledger)
        before = store.to_dict()
        bad_wide = _request(values=(0.0, 0.0, 0.0),
                            target=(1.0, 1.0, 1.0))
        with pytest.raises(MemoryGovernanceError):
            store.decide(bad_wide)
        with pytest.raises(MemoryGovernanceError):
            store.select(bad_wide)
        assert store.to_dict() == before

        ledger3 = PredictionLifecycleLedger(
            state_dim=2, n_actions=2, environment_id=_ENV,
            generation_id="p1-baseline", journal_limit=256,
            ledger_id=_LEDGER_PREFIX + "dimension-mismatch-3d")
        for action, values in ((0, (1.0, 0.0)), (1, (0.0, 2.0))):
            view = ledger3.issue_prediction(observation=(0.0, 0.0), action=action)
            ledger3.submit_outcome(
                OutcomeFact("INCONCLUSIVE", values=values,
                            source_scope="simulation", sim_only=True),
                prediction_id=view.prediction_id)
        store3 = _store(ledger3.ledger_id)
        store3.synchronize(ledger3)
        bad_narrow = _request()
        before3 = store3.to_dict()
        with pytest.raises(MemoryGovernanceError):
            store3.decide(bad_narrow)
        with pytest.raises(MemoryGovernanceError):
            store3.select(bad_narrow)
        assert store3.to_dict() == before3

    def test_mean_delta_aggregation_and_request_mappability(self):
        ledger_id = _LEDGER_PREFIX + "positive-mean"
        ledger = _fresh_ledger(ledger_id)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=1, value=2.0)
        store = _store(ledger_id)
        store.synchronize(ledger)
        assert len(store.records) == 3
        decision = store.decide(_request(target=(3.0,)))
        assert decision.status is DecisionStatus.DECIDED
        # action0 mean delta = 1.0 (two episodes), action1 delta = 2.0.
        assert dict(decision.predictions_by_action) == {0: (1.0,), 1: (2.0,)}
        assert dict(decision.scores_by_action) == {0: 2.0, 1: 1.0}
        assert decision.chosen_action == 1
        assert len(decision.uses) == 3
        # Mapping-form requests are identical to object-form requests.
        req = _request(target=(3.0,))
        mapped = store.decide(req.to_dict())
        assert mapped == decision
        assert store.decide(req.to_dict()) == decision
        traced = store.select(req.to_dict())
        assert traced == store.select(req)
        with pytest.raises(MemoryGovernanceError):
            store.decide(cast(Any, None))
        with pytest.raises(MemoryGovernanceError):
            store.select({"request_id": "x", "environment_id": _ENV,
                          "values": (0.0,), "target_values": (2.0,),
                          "allowed_actions": (0,), "permission_scope": _SCOPE,
                          "holdout_event_ids": (), "clock": {}, "extra": 1})

    def test_lowest_action_tie_break(self):
        ledger_id = _LEDGER_PREFIX + "positive-tie"
        ledger = _fresh_ledger(ledger_id)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=1, value=1.0)
        store = _store(ledger_id)
        store.synchronize(ledger)
        decision = store.decide(_request())
        assert decision.status is DecisionStatus.DECIDED
        assert dict(decision.predictions_by_action) == {0: (1.0,), 1: (1.0,)}
        assert dict(decision.scores_by_action) == {0: 1.0, 1: 1.0}
        assert decision.chosen_action == 0  # smallest action wins the tie.


# ---------------------------------------------------------------------------
# 4. Behavioral counterfactual
# ---------------------------------------------------------------------------
class TestBehavioralCounterfactual:
    def test_structured_abstentions_have_no_choice_nor_scores(self):
        ledger_id = _LEDGER_PREFIX + "counterfactual-reasons"
        request = _request()

        # (a) empty / unsynced store.
        empty = _store(ledger_id)
        _assert_abstain_decision(empty.decide(request),
                                 ABSTAIN_REASON_NO_ACTIVE_MEMORY)

        # (b) sync then disable memory -> ABSTAIN memory_disabled.
        store, ledger = _synced_store(ledger_id)
        rev = store.revision
        store.set_memory_enabled(False)
        assert store.revision == rev + 1
        _assert_abstain_decision(store.decide(request),
                                 ABSTAIN_REASON_MEMORY_DISABLED)
        assert store.revision == rev + 1  # decide/select never write
        store.set_memory_enabled(True)
        assert store.decide(request).status is DecisionStatus.DECIDED

        # (c) wrong environment.
        _assert_abstain_decision(store.decide(_request(environment_id="env-x")),
                                 ABSTAIN_REASON_ENVIRONMENT_MISMATCH)

        # (d) wrong permission scope.
        _assert_abstain_decision(store.decide(_request(scope="other-scope")),
                                 ABSTAIN_REASON_PERMISSION_SCOPE_MISMATCH)

        # (e) unsupported action.
        _assert_abstain_decision(store.decide(_request(allowed=(0, 7))),
                                 ABSTAIN_REASON_UNSUPPORTED_ACTION)
        _assert_abstain_decision(store.decide(_request(allowed=(7,))),
                                 ABSTAIN_REASON_UNSUPPORTED_ACTION)

        # (f) full holdout -> holdout_blocked.
        holdout = tuple(r.source_event_id for r in store.records)
        _assert_abstain_decision(store.decide(_request(holdout=holdout)),
                                 ABSTAIN_REASON_HOLDOUT_BLOCKED)
        # Every ABSTAIN selection trace is also content-free.
        trace = store.select(_request(holdout=holdout))
        assert trace.status is SelectionStatus.ABSTAIN
        assert trace.chosen_action is None
        assert trace.uses == ()
        assert trace.reason in governance._ABSTAIN_REASONS  # closed set only
        assert store.revision == rev + 2  # enable/disable writes only

    def test_held_out_source_never_leaks_into_uses(self):
        ledger_id = _LEDGER_PREFIX + "counterfactual-holdout"
        ledger = _fresh_ledger(ledger_id)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=1, value=2.0)
        store = _store(ledger_id)
        store.synchronize(ledger)
        # Hold back exactly one of the action0 records; the other still
        # supports action0, so the funnel selects without leaking it.
        victim = next(r for r in store.records if r.action == 0).source_event_id
        decision = store.decide(_request(holdout=(victim,)))
        assert decision.status is DecisionStatus.DECIDED
        used_sources = {use.source_event_id for use in decision.uses}
        assert victim not in used_sources
        assert len(used_sources) == 2
        # Holding out is a pure funnel parameter: identical requests (same
        # clock/holdout) produce byte-identical decisions.
        assert store.decide(_request(holdout=(victim,))) == decision
        assert store.decide(_request(holdout=(victim,))).replay_hash == \
            decision.replay_hash

    def test_abstain_to_decided_requires_every_channel_open(self):
        ledger_id = _LEDGER_PREFIX + "counterfactual-ablation"
        store, ledger = _synced_store(ledger_id)
        request = _request()
        assert store.decide(request).status is DecisionStatus.DECIDED

        # 1. memory disabled -> ABSTAIN.
        store.set_memory_enabled(False)
        _assert_abstain_decision(store.decide(request),
                                 ABSTAIN_REASON_MEMORY_DISABLED)
        store.set_memory_enabled(True)
        assert store.decide(request).status is DecisionStatus.DECIDED

        # 2. revoke both records -> ABSTAIN no_active_memory.
        for record in list(store.records):
            store.revoke(record.memory_id, GovernanceActor.USER, _SCOPE, _ENV)
        rev = store.revision
        _assert_abstain_decision(store.decide(request),
                                 ABSTAIN_REASON_NO_ACTIVE_MEMORY)
        assert store.revision == rev  # decide never writes.

        # 3. an issue-only ledger (no settlement) admits no governed record.
        issued = _fresh_ledger(_LEDGER_PREFIX + "counterfactual-issued")
        issued.issue_prediction(observation=(0.0,), action=0)
        store2 = _store(issued.ledger_id)
        assert store2.synchronize(issued) == ()
        _assert_abstain_decision(store2.decide(request),
                                 ABSTAIN_REASON_NO_ACTIVE_MEMORY)
        assert store2.records == ()
        assert store2.revision == 1


# ---------------------------------------------------------------------------
# 5. Source / integrity negatives
# ---------------------------------------------------------------------------
class TestSourceIntegrityNegatives:
    _TAMPER_CASES = {
        "swap_order": "journal sequences are not contiguous",
        "sequence_gap": "journal sequences are not contiguous",
        "previous_hash_first":
            "first journal event cannot carry a previous hash",
        "payload_sha": "journal payload hash mismatch",
        "event_sha": "journal event hash mismatch",
        "duplicate_event_id": "journal event_id is reused",
        "duplicate_event_sha": "journal event_sha256 is reused",
        "tail_mismatch": "journal tail hash does not match ledger state",
        "truncated_prefix": "retained journal must be complete from sequence 1",
        "dropped_middle": "retained journal must be complete from sequence 1",
        "wrong_ledger_id": "journal ledger identity is invalid",
    }

    def test_faithful_double_syncs_identically(self):
        # Sanity: a _TamperLedger with no tamper is a real
        # PredictionLifecycleLedger whose inherited ledger_id/ledger_state plus
        # a re-thawed faithful journal synchronize to the exact same store.
        ledger_id = _LEDGER_PREFIX + "double-faithful"
        faithful = _TamperLedger(tamper=None, state_dim=1, n_actions=2,
                                 environment_id=_ENV, generation_id="p1-baseline",
                                 journal_limit=64, ledger_id=ledger_id)
        _sim_settle(faithful, action=0, value=1.0)
        _sim_settle(faithful, action=1, value=2.0)
        assert isinstance(faithful, PredictionLifecycleLedger)
        plain = _dual_ledger(ledger_id)
        store1 = _store(ledger_id)
        store2 = _store(ledger_id)
        store1.synchronize(faithful)
        store2.synchronize(plain)
        assert store1.to_dict() == store2.to_dict()
        assert store1.decide(_request()) == store2.decide(_request())

    @pytest.mark.parametrize("kind", sorted(_TAMPER_CASES))
    def test_tampered_journal_rejected_state_unchanged(self, kind):
        ledger_id = _LEDGER_PREFIX + "tamper-" + kind
        tampered = _dual_tamper_ledger(kind, ledger_id)
        store = _store(ledger_id)
        before = store.to_dict()
        with pytest.raises(MemoryGovernanceError,
                           match=self._TAMPER_CASES[kind]):
            store.synchronize(tampered)
        assert store.to_dict() == before
        assert store.revision == 0
        assert store.records == ()
        assert store.receipts == ()
        assert store.ledger_head == 0
        assert store.ordinal == 0
        _assert_abstain_decision(store.decide(_request()),
                                 ABSTAIN_REASON_NO_ACTIVE_MEMORY)

    def test_synchronize_requires_real_ledger_not_arbitrary_mapping(self):
        store = _store(_LEDGER_PREFIX + "identity-check")
        before = store.to_dict()
        with pytest.raises(MemoryGovernanceError,
                           match="requires a PredictionLifecycleLedger instance"):
            store.synchronize({"ledger_id": store.ledger_id})
        with pytest.raises(MemoryGovernanceError):
            store.synchronize(None)
        assert store.to_dict() == before

    def test_wrong_bound_ledger_id_rejected_before_journal_reading(self):
        ledger_id = _LEDGER_PREFIX + "identity-mismatch"
        ledger = _dual_ledger(ledger_id)
        store = _store("some-unrelated-ledger-id")
        before = store.to_dict()
        with pytest.raises(MemoryGovernanceError,
                           match="does not match the configured ledger_id"):
            store.synchronize(ledger)
        assert store.to_dict() == before
        assert store.revision == 0

    def test_real_truncated_hot_journal_rejected(self):
        ledger_id = _LEDGER_PREFIX + "real-truncated"
        ledger = PredictionLifecycleLedger(
            state_dim=1, n_actions=2, environment_id=_ENV,
            generation_id="p1-baseline", journal_limit=2, ledger_id=ledger_id)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=1, value=2.0)
        _sim_settle(ledger, action=0, value=3.0)
        assert ledger.ledger_state.ledger_sequence == 6
        assert ledger.ledger_state.journal_hot_start_sequence > 1
        store = _store(ledger_id)
        before = store.to_dict()
        with pytest.raises(MemoryGovernanceError):
            store.synchronize(ledger)
        assert store.to_dict() == before
        assert store.revision == 0

    def test_durable_source_rederives_after_truncated_checkpoint_hot_window(self, tmp_path):
        ledger_id = _LEDGER_PREFIX + "durable-restart"
        wal_path = tmp_path / "governance.wal"
        checkpoint = tmp_path / "governance.json"
        ledger = PredictionLifecycleLedger(
            state_dim=1, n_actions=2, environment_id=_ENV,
            generation_id="p1-baseline", journal_limit=2, ledger_id=ledger_id,
            durable_wal_path=wal_path)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=1, value=2.0)
        _sim_settle(ledger, action=0, value=1.0)
        original = _store(ledger_id)
        original.synchronize_durable(ledger)
        original_decision = original.decide(_request())
        head_before = ledger.ledger_state.ledger_sequence
        wal_before = ledger.durable_wal_head
        ledger.save_checkpoint(checkpoint)
        ledger.close()

        restored = PredictionLifecycleLedger.load_checkpoint(
            checkpoint, durable_wal_path=wal_path)
        try:
            assert restored.ledger_state.journal_hot_start_sequence > 1
            hot_store = _store(ledger_id)
            with pytest.raises(MemoryGovernanceError, match="complete from sequence 1"):
                hot_store.synchronize(restored)
            durable_store = _store(ledger_id)
            records = durable_store.synchronize_durable(restored)
            assert len(records) == len(original.records)
            assert durable_store.receipts == original.receipts
            assert durable_store.decide(_request()).to_dict() == original_decision.to_dict()
            snapshot = durable_store.to_dict()
            assert durable_store.synchronize_durable(restored) == ()
            assert durable_store.to_dict() == snapshot
            assert restored.ledger_state.ledger_sequence == head_before
            assert restored.durable_wal_head == wal_before
            assert restored.get_delivery_errors() == ()
        finally:
            restored.close()

    def test_durable_source_failure_leaves_store_unchanged(self, tmp_path):
        ledger_id = _LEDGER_PREFIX + "durable-closed"
        store = _store(ledger_id)
        plain = _dual_ledger(ledger_id)
        before = store.to_dict()
        with pytest.raises(MemoryGovernanceError):
            store.synchronize_durable(plain)
        assert store.to_dict() == before

        wal_path = tmp_path / "closed.wal"
        ledger = PredictionLifecycleLedger(
            state_dim=1, n_actions=2, environment_id=_ENV,
            generation_id="p1-baseline", ledger_id=ledger_id,
            durable_wal_path=wal_path)
        _sim_settle(ledger, action=0, value=1.0)
        ledger.close()
        with pytest.raises(MemoryGovernanceError):
            store.synchronize_durable(ledger)
        assert store.to_dict() == before

    def test_monkeypatched_bad_journal_view_rejected(self, monkeypatch):
        # Inject a bad read-only journal view of a real ledger without touching
        # protected internals; the real ledger_state still declares a non-empty
        # head, so the injected empty journal is refused for the whole sync.
        ledger_id = _LEDGER_PREFIX + "monkeypatch-journal"
        ledger = _dual_ledger(ledger_id)
        store = _store(ledger_id)
        before = store.to_dict()
        monkeypatch.setattr(type(ledger), "journal", property(lambda self: ()))
        with pytest.raises(MemoryGovernanceError):
            store.synchronize(ledger)
        assert store.to_dict() == before
        assert store.revision == 0
        assert store.records == ()
        assert store.receipts == ()

    def test_monkeypatched_bad_ledger_state_view_rejected(self, monkeypatch):
        # Inject a bad read-only ledger_state view of a real ledger: an empty
        # foreign state paired with the real non-empty journal is contradictory
        # and the whole sync is refused.
        ledger_id = _LEDGER_PREFIX + "monkeypatch-state"
        ledger = _dual_ledger(ledger_id)
        store = _store(ledger_id)
        before = store.to_dict()
        foreign_state = _fresh_ledger("foreign-state").ledger_state
        monkeypatch.setattr(type(ledger), "ledger_state",
                            property(lambda self: foreign_state))
        with pytest.raises(MemoryGovernanceError):
            store.synchronize(ledger)
        assert store.to_dict() == before
        assert store.revision == 0
        assert store.records == ()
        assert store.receipts == ()

    @pytest.mark.parametrize("kind", [
        "external_verified", "external_inconclusive", "external_failed",
        "external_unknown", "cancelled", "expired", "no_action_sim"])
    def test_non_sim_only_sources_never_produce_governed_records(self, kind):
        ledger_id = _LEDGER_PREFIX + "admission-" + kind
        ledger = _fresh_ledger(ledger_id)
        view = ledger.issue_prediction(observation=(0.0,), action=0)
        if kind == "external_verified":
            ledger.submit_outcome(OutcomeFact("VERIFIED", source_scope="external"),
                                  prediction_id=view.prediction_id)
        elif kind == "external_inconclusive":
            ledger.submit_outcome(
                OutcomeFact("INCONCLUSIVE", values=(1.0,), source_scope="external"),
                prediction_id=view.prediction_id)
        elif kind == "external_failed":
            ledger.submit_outcome(OutcomeFact("FAILED", values=(1.0,),
                                              source_scope="external"),
                                  prediction_id=view.prediction_id)
        elif kind == "external_unknown":
            ledger.submit_outcome(OutcomeFact("UNKNOWN", values=(1.0,),
                                              source_scope="external"),
                                  prediction_id=view.prediction_id)
        elif kind == "cancelled":
            ledger.cancel_prediction(prediction_id=view.prediction_id,
                                     reason="cancel-probe")
        elif kind == "expired":
            ledger.expire_prediction(prediction_id=view.prediction_id,
                                     reason="expired-probe")
        elif kind == "no_action_sim":
            ledger2 = _fresh_ledger(ledger_id)
            view2 = ledger2.issue_prediction(observation=(0.0,), action=None)
            ledger2.submit_outcome(
                OutcomeFact("INCONCLUSIVE", values=(1.0,), source_scope="simulation",
                            sim_only=True), prediction_id=view2.prediction_id)
            ledger = ledger2
        journal_before = _thaw_events(ledger.journal)
        store = _store(ledger_id)
        assert store.synchronize(ledger) == ()
        assert store.records == ()
        assert store.revision == 1
        _assert_abstain_decision(store.decide(_request(
            environment_id=cast(str, ledger.environment_id))),
            ABSTAIN_REASON_NO_ACTIVE_MEMORY)
        assert _thaw_events(ledger.journal) == journal_before

    def test_tampered_future_suffix_is_rejected_and_prefix_rewrites_fail(self):
        # A strict suffix of NEW events is the only admissible growth; a
        # changed prefix (same ledger identity, different committed facts) is
        # rejected across a second store synchronize.
        ledger_id = _LEDGER_PREFIX + "suffix-prefix"
        ledger = _fresh_ledger(ledger_id)
        _sim_settle(ledger, action=0, value=1.0)
        store, _ = _synced_store(ledger_id, ledger)
        assert len(store.records) == 1
        snapshot = store.to_dict()
        # A strictly appended suffix is admissible; records/revision grow.
        _sim_settle(ledger, action=1, value=2.0)
        added = store.synchronize(ledger)
        assert len(added) == 1
        assert len(store.records) == 2
        # A re-built ledger with a different first settlement is a changed
        # prefix and must be refused with the store unchanged.
        changed = _fresh_ledger(ledger_id)
        _sim_settle(changed, action=0, value=1.5)
        changed_store = _store(ledger_id)
        changed_store.synchronize(changed)
        before = changed_store.to_dict()
        with pytest.raises(MemoryGovernanceError,
                           match="ledger prefix changed; only strict suffixes"):
            changed_store.synchronize(ledger)
        assert changed_store.to_dict() == before
        assert snapshot["revision"] < store.to_dict()["revision"]


# ---------------------------------------------------------------------------
# 6. Permissions / deletion
# ---------------------------------------------------------------------------
class TestPermissionsDeletion:
    def test_user_verifier_revoke_and_agent_rejection(self):
        ledger_id = _LEDGER_PREFIX + "permission-revoke"
        ledger = _dual_ledger(ledger_id)
        journal_before = _thaw_events(ledger.journal)
        state_before = ledger.ledger_state.to_dict()
        store = _store(ledger_id)
        store.synchronize(ledger)
        record_a, record_b = store.records
        rev = store.revision  # 1

        revoked_a = store.revoke(record_a.memory_id, GovernanceActor.USER,
                                 _SCOPE, _ENV)
        assert revoked_a.status is MemoryGovernanceStatus.REVOKED
        assert store.revision == rev + 1
        assert _thaw_events(ledger.journal) == journal_before
        assert ledger.ledger_state.to_dict() == state_before

        revoked_b = store.revoke(record_b.memory_id, "VERIFIER", _SCOPE, _ENV)
        assert revoked_b.status is MemoryGovernanceStatus.REVOKED
        assert store.revision == rev + 2
        assert _thaw_events(ledger.journal) == journal_before

        # All revoked -> the same request abstains with no active memory.
        _assert_abstain_decision(store.decide(_request()),
                                 ABSTAIN_REASON_NO_ACTIVE_MEMORY)

        # AGENT / repeat / unknown / wrong-scope revocation attempts are
        # refused and the visible state (revision) stays unchanged.
        for actor, memory_id in ((GovernanceActor.AGENT, record_a.memory_id),
                                 (GovernanceActor.AGENT, record_b.memory_id),
                                 ("VERIFIER", record_a.memory_id),
                                 ("USER", "no-such-record"),
                                 ("UNKNOWN_ROLE", record_b.memory_id)):
            with pytest.raises(MemoryGovernanceError):
                store.revoke(memory_id, actor, _SCOPE, _ENV)
            assert store.revision == rev + 2
            assert _thaw_events(ledger.journal) == journal_before
        with pytest.raises(MemoryGovernanceError):
            store.revoke(record_a.memory_id, GovernanceActor.USER,
                         "other-scope", _ENV)
        with pytest.raises(MemoryGovernanceError):
            store.revoke(record_a.memory_id, GovernanceActor.USER,
                         _SCOPE, "env-other")
        assert store.revision == rev + 2

    def test_supersede_permits_user_verifier_only(self):
        ledger_id = _LEDGER_PREFIX + "permission-supersede"
        store, ledger = _synced_store(ledger_id)
        record = store.records[0]
        rev = store.revision
        superseded = store.supersede(record.memory_id, GovernanceActor.USER,
                                     _SCOPE, _ENV)
        assert superseded.status is MemoryGovernanceStatus.SUPERSEDED
        assert store.revision == rev + 1
        # The superseded side is removed from the consumable set; the peer
        # record alone still supports the funnel deterministically.
        assert store.decide(_request(allowed=(1,))).status is \
            DecisionStatus.DECIDED
        with pytest.raises(MemoryGovernanceError):
            store.supersede(record.memory_id, GovernanceActor.AGENT,
                            _SCOPE, _ENV)
        assert store.revision == rev + 1
        # Supersede the peer record too -> no active governed memory.
        peer = _retained_records(store)[1]
        assert store.supersede(peer.memory_id, "VERIFIER", _SCOPE,
                               _ENV).status is MemoryGovernanceStatus.SUPERSEDED
        _assert_abstain_decision(store.decide(_request()),
                                 ABSTAIN_REASON_NO_ACTIVE_MEMORY)

    def test_delete_local_retains_only_minimal_receipt(self, monkeypatch):
        ledger_id = _LEDGER_PREFIX + "permission-delete"
        ledger = _dual_ledger(ledger_id)
        ledger2 = _dual_ledger(_LEDGER_PREFIX + "permission-delete-2")
        journal_before = _thaw_events(ledger.journal)
        state_before = ledger.ledger_state.to_dict()
        store = _store(ledger_id)
        store.synchronize(ledger)
        record_a, record_b = store.records
        rev = store.revision  # 1

        receipt = store.delete_local(record_a.memory_id, GovernanceActor.USER,
                                     _SCOPE, _ENV)
        assert store.revision == rev + 1
        assert store.read_record(record_a.memory_id) is None
        assert store.read_record_safe(record_a.memory_id) is None
        assert store.read_status(record_a.memory_id) == \
            MemoryGovernanceStatus.DELETED.value
        assert store.read_deletion_receipt(record_a.memory_id) == receipt
        assert store.deleted_memory_ids == (record_a.memory_id,)
        assert _thaw_events(ledger.journal) == journal_before
        assert ledger.ledger_state.to_dict() == state_before

        # The receipt is minimal: only identities + scope/evidence hashes.
        receipt_dict = receipt.to_dict()
        assert receipt.source_ledger_fact_retained is True
        assert receipt.scope_hash == record_a.content_hash
        assert receipt.source_event_id == record_a.source_event_id
        assert receipt.source_ledger_sequence == record_a.source_ledger_sequence
        assert receipt.evidence_ref == record_a.source_event_sha256
        assert receipt.deleted_layers == ("records", "caches", "selections")
        for name in ("action", "observation", "outcome", "delta",
                     "content_hash"):
            assert name not in receipt_dict
        assert set(receipt_dict) <= {
            "receipt_id", "memory_id", "source_event_id", "source_ledger_sequence",
            "scope_hash", "deleted_layers", "source_ledger_fact_retained",
            "reason", "actor", "evidence_ref"}
        retained_record = store.read_record(record_b.memory_id)
        assert retained_record is not None
        assert retained_record.status is MemoryGovernanceStatus.ACTIVE
        # The peer governed record is still in the store; the ledger fact is
        # retained for both.
        assert len(store.records) == 1
        assert store.read_status(record_b.memory_id) == "ACTIVE"

        # Delete the remaining record -> decide ABSTAINs.
        store.delete_local(record_b.memory_id, "VERIFIER", _SCOPE, _ENV)
        _assert_abstain_decision(store.decide(_request()),
                                 ABSTAIN_REASON_NO_ACTIVE_MEMORY)

        # AGENT / repeat / unknown / deleted / wrong-scope are all refused.
        for actor in (GovernanceActor.AGENT, "UNKNOWN_ROLE"):
            with pytest.raises(MemoryGovernanceError):
                store.delete_local(record_b.memory_id, actor, _SCOPE, _ENV)
        with pytest.raises(MemoryGovernanceError):
            store.delete_local("no-such-record", GovernanceActor.USER,
                               _SCOPE, _ENV)
        with pytest.raises(MemoryGovernanceError):
            store.delete_local(record_b.memory_id, GovernanceActor.USER,
                               _SCOPE, _ENV)  # already deleted
        with pytest.raises(MemoryGovernanceError):
            store.delete_local(record_b.memory_id, GovernanceActor.USER,
                               "other-scope", _ENV)
        assert _thaw_events(ledger.journal) == journal_before

        # Snapshot round trip after deletion preserves the minimal state.
        snapshot = store.to_dict()
        restored = GovernedMemoryStore.from_dict(snapshot)
        assert restored.to_dict() == snapshot
        assert restored.read_record(record_a.memory_id) is None
        assert restored.read_status(record_a.memory_id) == "DELETED"
        assert restored.read_record(record_b.memory_id) is None
        assert restored.read_status(record_b.memory_id) == "DELETED"
        # A second, untouched ledger keeps its full journal.
        assert _thaw_events(ledger2.journal)[-1]["event_type"] == \
            "outcome.settled"


# ---------------------------------------------------------------------------
# 7. Open-conflict rule
# ---------------------------------------------------------------------------
class TestOpenConflict:
    def _conflict_store(self, ledger_id):
        ledger = _fresh_ledger(ledger_id)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=0, value=-1.0)
        store = _store(ledger_id)
        store.synchronize(ledger)
        return store, ledger

    def test_opposite_deltas_are_an_open_conflict_and_never_averaged(self):
        ledger_id = _LEDGER_PREFIX + "conflict-open"
        store, ledger = self._conflict_store(ledger_id)
        retained = _retained_records(store)
        assert len(retained) == 2
        assert {r.delta for r in retained} == {(1.0,), (-1.0,)}
        assert {r.status for r in retained} == {
            MemoryGovernanceStatus.CONFLICT_OPEN}
        # Both sides are retained in the audit but hidden from full reads:
        assert store.records == ()
        for record in retained:
            assert store.read_record(record.memory_id) is None
            safe = store.read_record_safe(record.memory_id)
            assert safe is not None
            assert safe["action"] is None
        # decide ABSTAINs with the fixed conflict reason and no averaging/voting.
        decision = store.decide(_request())
        _assert_abstain_decision(decision, ABSTAIN_REASON_CONFLICT_OPEN)
        assert store.revision == 1  # synchronize only

    def test_conflict_trace_keeps_both_sources_and_never_votes(self):
        ledger_id = _LEDGER_PREFIX + "conflict-trace"
        store, ledger = self._conflict_store(ledger_id)
        rev = store.revision
        trace = store.select(_request())
        assert trace.status is SelectionStatus.ABSTAIN
        assert trace.reason == ABSTAIN_REASON_CONFLICT_OPEN
        assert trace.chosen_action is None
        assert trace.uses == ()
        assert len(trace.conflict_sources) == 2
        # conflict sources are ordered like records: (source_ledger_sequence,
        # memory_id); their ids map to the real retained journal events.
        retained = _retained_records(store)
        expected_ids = [r.source_event_id for r in retained]
        expected_by_id = {r.source_event_id: r.source_event_sha256
                          for r in retained}
        assert [use.source_event_id for use in trace.conflict_sources] == \
            expected_ids
        for source in trace.conflict_sources:
            assert source.source_event_sha256 == expected_by_id[source.source_event_id]
            assert set(source.to_dict()) == {
                "memory_id", "source_event_id", "source_event_sha256"}
        assert all(source.source_event_id in {ev["event_id"] for ev in ledger.journal}
                   for source in trace.conflict_sources)
        # ABSTAIN selection is a pure read: no stamping, no revision change.
        assert store.revision == rev
        # The conflict abstention is replay-stable.
        assert store.select(_request()) == trace
        assert store.select(_request()).to_dict() == trace.to_dict()
        # A request in a different environment is not conflict-blocked by
        # these records: no active in-environment record remains, so the
        # funnel reports no active memory instead.
        assert store.select(_request(environment_id="env-x")).reason == \
            ABSTAIN_REASON_NO_ACTIVE_MEMORY

    def test_deleting_one_side_keeps_the_survivor_conflict_open(self):
        ledger_id = _LEDGER_PREFIX + "conflict-delete"
        store, ledger = self._conflict_store(ledger_id)
        retained = _retained_records(store)
        survivor = retained[0]
        victim = retained[1]
        store.delete_local(victim.memory_id, GovernanceActor.USER, _SCOPE, _ENV)
        assert store.read_record(victim.memory_id) is None
        assert store.read_status(victim.memory_id) == "DELETED"
        # The remaining CONFLICT_OPEN side stays CONFLICT_OPEN: the local
        # content layer of the deleted side is gone, but the retained side is
        # preserved as the single counter-evidence source.
        kept = next(record for record in _retained_records(store)
                     if record.memory_id == survivor.memory_id)
        assert kept.status is MemoryGovernanceStatus.CONFLICT_OPEN
        assert store.read_record(survivor.memory_id) is None
        decision = store.decide(_request())
        _assert_abstain_decision(decision, ABSTAIN_REASON_CONFLICT_OPEN)
        trace = store.select(_request())
        assert [use.source_event_id for use in trace.conflict_sources] == \
            [survivor.source_event_id]
        assert trace.conflict_sources[0].source_event_sha256 == \
            survivor.source_event_sha256
        # The ledger journal still retains both original facts.
        by_event = {ev["event_id"]: ev for ev in ledger.journal}
        assert survivor.source_event_id in by_event
        assert victim.source_event_id in by_event


# ---------------------------------------------------------------------------
# 8. Selection funnel determinism / holdout / capacity / snapshot
# ---------------------------------------------------------------------------
class TestSelectionFunnel:
    def test_funnel_version_is_fixed_and_replay_is_byte_identical(self):
        ledger_id = _LEDGER_PREFIX + "funnel-stable"
        store, _ = _synced_store(ledger_id)
        request = _request()
        trace = store.select(request)
        decision = store.decide(request)
        assert trace.funnel_version == governance.FUNNEL_VERSION
        assert governance.FUNNEL_VERSION == "governed-experience-selection-v1"
        # Identical request/clock/holdout -> identical ids and replay hashes.
        for _ in range(3):
            again = store.select(request)
            assert again.selection_id == trace.selection_id
            assert again.replay_hash == trace.replay_hash
            assert again.to_dict() == trace.to_dict()
            decide_again = store.decide(request)
            assert decide_again.decision_id == decision.decision_id
            assert decide_again.replay_hash == decision.replay_hash
            assert decide_again.to_dict() == decision.to_dict()
        # Mapping-form requests normalize to the same funnel input.
        mapped = store.select(request.to_dict())
        assert mapped.to_dict() == trace.to_dict()
        assert mapped.selection_id == trace.selection_id
        # A modified request must change the replay hash (funnel is sensitive).
        other = _request(request_id="gov-request-2")
        assert store.select(other).replay_hash != trace.replay_hash
        assert store.select(_request(clock=GovernanceClock(0, 1))).replay_hash \
            != trace.replay_hash
        assert store.select(_request(holdout=(store.records[0].source_event_id,
                                              store.records[1].source_event_id))
                            ).replay_hash != trace.replay_hash

    def test_snapshot_round_trip_preserves_behavior(self):
        ledger_id = _LEDGER_PREFIX + "funnel-snapshot"
        store, ledger = _synced_store(ledger_id)
        store.select(_request())  # stamps selection_trace_ref
        snapshot = store.to_dict()
        restored = GovernedMemoryStore.from_dict(snapshot)
        assert restored.to_dict() == snapshot
        assert restored.decide(_request()) == store.decide(_request())
        assert restored.select(_request()) == store.select(_request())
        assert restored.revision == store.revision
        assert restored.records == store.records
        assert GovernedMemoryStore.from_dict(snapshot).to_dict() == snapshot

    def test_capacity_overflow_rejects_whole_operation(self):
        ledger_id = _LEDGER_PREFIX + "capacity"
        ledger = _dual_ledger(ledger_id)
        store = _store(ledger_id, max_records=1)
        before = store.to_dict()
        with pytest.raises(MemoryGovernanceError):
            store.synchronize(ledger)
        assert store.to_dict() == before
        assert store.records == ()
        assert store.revision == 0
        assert store.ordinal == 0

        store2 = _store(ledger_id, max_events=3)
        before2 = store2.to_dict()
        with pytest.raises(MemoryGovernanceError):
            store2.synchronize(ledger)
        assert store2.to_dict() == before2
        assert store2.records == ()
        assert store2.revision == 0

    def test_constructor_hard_limits_and_strict_bool(self):
        with pytest.raises(MemoryGovernanceError):
            _store("x", max_events=0)
        with pytest.raises(MemoryGovernanceError):
            _store("x", max_events=4097)
        with pytest.raises(MemoryGovernanceError):
            _store("x", max_records=0)
        with pytest.raises(MemoryGovernanceError):
            _store("x", max_records=1025)
        with pytest.raises(MemoryGovernanceError):
            _store("x", memory_enabled="yes")
        with pytest.raises(MemoryGovernanceError):
            _store("", memory_enabled=True)
        with pytest.raises(MemoryGovernanceError):
            _store("x", store_id="")
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryStore(ledger_id="x", permission_scope="")

    def test_snapshot_strict_field_and_cross_link_rejection(self):
        ledger_id = _LEDGER_PREFIX + "snapshot-strict"
        store, _ = _synced_store(ledger_id)
        snapshot = store.to_dict()
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryStore.from_dict({**snapshot, "extra": 1})
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryStore.from_dict({**snapshot, "version": 2})
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryStore.from_dict({**snapshot, "schema": "other"})
        bad_config = dict(snapshot)
        bad_config["config"] = {**snapshot["config"], "extra": 1}
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryStore.from_dict(bad_config)
        # Tampered record content hash is refused.
        bad_records = dict(snapshot)
        bad_records["records"] = dict(snapshot["records"])
        memory_id = sorted(bad_records["records"])[0]
        bad_records["records"][memory_id] = dict(
            bad_records["records"][memory_id])
        bad_records["records"][memory_id]["content_hash"] = "0" * 64
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryStore.from_dict(bad_records)
        # A self-consistent-looking content rewrite is still rejected because
        # the retained source episode is the authority.
        forged_content = dict(snapshot)
        forged_content["records"] = dict(snapshot["records"])
        forged_content["records"][memory_id] = dict(
            forged_content["records"][memory_id])
        forged_content["records"][memory_id]["outcome"] = [99.0]
        forged_content["records"][memory_id]["delta"] = [99.0]
        forged_content["records"][memory_id]["content_hash"] = _canon({
            "action": forged_content["records"][memory_id]["action"],
            "observation": forged_content["records"][memory_id]["observation"],
            "outcome": [99.0], "delta": [99.0]})
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryStore.from_dict(forged_content)
        # A record flagged DELETED inside records is refused (must be a receipt).
        deleted_record = dict(snapshot)
        deleted_record["records"] = dict(snapshot["records"])
        deleted_record["records"][memory_id] = dict(
            deleted_record["records"][memory_id])
        deleted_record["records"][memory_id]["status"] = "DELETED"
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryStore.from_dict(deleted_record)
        # A non-canonical memory_id is refused.
        relabeled = dict(snapshot)
        relabeled["records"] = dict(snapshot["records"])
        relabeled["records"][memory_id] = dict(relabeled["records"][memory_id])
        relabeled["records"][memory_id]["memory_id"] = "not-canonical"
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryStore.from_dict(relabeled)

        # A deletion receipt must bind to a retained real episode/receipt.
        deleted_store, deleted_ledger = _synced_store(
            _LEDGER_PREFIX + "snapshot-deletion-binding")
        deleted_record = deleted_store.records[0]
        deleted_store.delete_local(deleted_record.memory_id, GovernanceActor.USER,
                                   _SCOPE, _ENV)
        forged = deleted_store.to_dict()
        deletion_key = next(iter(forged["deletion_receipts"]))
        deletion = dict(forged["deletion_receipts"][deletion_key])
        deletion["source_event_id"] = "forged-event"
        deletion["source_ledger_sequence"] = 1
        forged["deletion_receipts"] = {deletion_key: deletion}
        with pytest.raises(MemoryGovernanceError):
            GovernedMemoryStore.from_dict(forged)
        assert deleted_ledger.ledger_state.ledger_sequence == 4

    def test_non_active_full_reads_are_redacted_but_status_is_retained(self):
        ledger_id = _LEDGER_PREFIX + "read-redaction"
        store, _ = _synced_store(ledger_id)
        record = store.records[0]
        store.revoke(record.memory_id, GovernanceActor.USER, _SCOPE, _ENV)
        assert store.read_record(record.memory_id) is None
        assert store.read_status(record.memory_id) == "REVOKED"
        safe = store.read_record_safe(record.memory_id)
        assert safe is not None
        assert safe["status"] == "REVOKED"
        for field in ("action", "observation", "outcome", "delta"):
            assert safe[field] is None
        assert all(item["status"] == "REVOKED" or
                   item["status"] == "ACTIVE" for item in store.safe_records)
        with pytest.raises(MemoryGovernanceError):
            store.to_dict()

    def test_selection_replay_hash_binds_source_content(self):
        first, _ = _synced_store(_LEDGER_PREFIX + "replay-content-a")
        second, _ = _synced_store(_LEDGER_PREFIX + "replay-content-b")
        first_decision = first.decide(_request())
        second_decision = second.decide(_request())
        assert first_decision.replay_hash != second_decision.replay_hash
        assert first_decision.decision_id != second_decision.decision_id


# ---------------------------------------------------------------------------
# 9. Module isolation
# ---------------------------------------------------------------------------
class TestModuleIsolation:
    _BANNED = [
        "main", "memory", "memory_persist", "recall", "working_memory",
        "experience_index", "experience_store", "lm_model", "training_inbox",
        "tool_bus", "action_gate", "screen_ops", "conversation_handler",
        "llm", "sst", "ssm", "models", "train_logs",
    ]

    def test_module_namespace_has_no_banned_names(self):
        # Namespace evidence only: the order of sys.modules is never used.
        module_namespace = governance.__dict__
        for name in self._BANNED:
            assert name not in module_namespace, \
                f"banned symbol imported into dn_memory_governance: {name}"

    def test_module_never_imports_banned_paths_source_scan(self):
        # Scan the actual source import statements of the governance module
        # and its direct singleton dependency (the consumer) for banned stems.
        for module in (governance, memory_consumer):
            source = Path(cast(str, module.__file__)).read_text(encoding="utf-8")
            statements = []
            for line in source.splitlines():
                stripped = line.strip()
                if stripped.startswith("import ") or stripped.startswith("from "):
                    statements.append(stripped)
            assert statements, f"expected import statements in {module.__name__}"
            for statement in statements:
                head = statement.split()[1].split(".")[0]
                for banned in self._BANNED:
                    assert head != banned, (
                        f"{module.__name__} imports banned path in: {statement}")

    def test_module_scope_limit_text_and_producer_identities(self):
        doc = " ".join((governance.__doc__ or "").lower().split())
        for phrase in ("candidate / infrastructure_only", "not production e2e",
                       "not digital life", "not consciousness", "not general-intelligence evidence",
                       "not a fact source"):
            assert phrase in doc
        assert governance.PRODUCER == "dn_memory_governance"
        assert governance.SCHEMA_VERSION == "dn-memory-governance-v1"
        assert governance.FUNNEL_VERSION == "governed-experience-selection-v1"
        assert governance.__all__