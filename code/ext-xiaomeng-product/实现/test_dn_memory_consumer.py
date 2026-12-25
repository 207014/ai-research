"""DN-Growth ledger-bound memory consumer (``dn_memory_consumer``) contract tests.

Scope: this batch proves a FINITE, deterministic, ledger-bound candidate
chain only -- committed sim-only P1 fact -> frozen derived memory episode ->
deterministic memory consumption -> next candidate action difference ->
traceable receipt.  It is NOT production E2E, NOT open-world adaptation, NOT
digital life, NOT consciousness, NOT personality transfer, and NOT 通用智能
evidence.  Every fact is consumed exclusively from a real
``PredictionLifecycleLedger`` instance's committed journal; arbitrary
mappings are never ingested; ``synchronize`` is never called with anything
that is not a real ``PredictionLifecycleLedger`` (the only controlled
exception is a test double subclass that overrides ONLY the read-only
``.journal`` property with deep-copied, optionally re-signed, tampered
versions of the real ledger journal while ``.ledger_id``/``.ledger_state``
still come from the real base).  All values are fixed and deterministic:
no randomness, no wall clocks, no UUIDs, no seeds, no ``main``, no legacy
memory/recall/working-memory, no model, no training, no real actions.

Coverage index (each numbered section matches the task batch):
  1  frozen/serialization: every public frozen object to_dict/from_dict
     round trip, unknown fields, illegal enums, NaN/Inf, vector dimension
     mismatches, duplicate allowed_actions, MemoryDecision DECIDED/ABSTAIN
     cross-field negatives, and deep-frozen mutation rejection.
  2  real-ledger positive: fresh ledger (state_dim=1, n_actions=2), two
     sim-only INCONCLUSIVE settlements (action0 delta 1, action1 delta 2),
     journal/state integrity, receipts bound to real events, episodes bound
     to outcome events with matching source sha, and a fully traceable
     DECIDED request values=(0,), target=(2,), allowed=(0,1) choosing
     action1 with exact scores/predictions/uses.
  3  behavioral counterfactual: empty consumer ABSTAIN; disabled memory
     ABSTAIN; issue-only ledger ABSTAIN; qualified sync DECIDED; the chosen
     action feeds an isolated AdaptiveCore + competing HypothesisSet
     ``predict`` while the no-memory path never calls ``predict``.
  4  event integrity negatives: a controlled ``PredictionLifecycleLedger``
     subclass whose only override is the read-only ``journal`` property
     returns deep-copied tampered versions of the hash-verified journal;
     every tamper (order/sequence, previous hash, payload SHA, event SHA,
     duplicate event id/sha, tail mismatch, truncation, gap, wrong ledger
     identity) makes ``synchronize`` raise ``MemoryConsumerError`` and
     leaves the consumer snapshot/revision unchanged; non-ledger inputs are
     also rejected.
  5  admission negatives: external/VERIFIED, audit-only, cancelled and
     incomplete/no-action simulation settlements stay receipt-only with no
     active episode; re-signed subclass journals whose effect.action or
     overlay_delta disagrees with the entry never admit an episode.
  6  suffix/idempotency: repeat sync adds nothing and keeps revision; a new
     strict suffix adds only suffix receipts/episodes with revision +1; a
     changed prefix is rejected with state unchanged.
  7  retrieval negatives/tie: environment mismatch, unsupported action,
     equal-score minimal-action tie-break, USER/VERIFIER-only local
     revocation with the ledger immutable, AGENT/repeat/unknown rejected.
  8  capacity/snapshot/isolation: max_events/max_episodes prechecks refuse
     with full state unchanged; deterministic snapshot round trip; unknown
     top/config keys and receipt/episode cross-link rejection; the module
     never imports main/memory/working-memory/LLM/SSM/training/tool/action
     and the module scope-limit text is present.
  9  ablation matrix: the SAME request flips ABSTAIN -> DECIDED only when
     synced+ACTIVE+same-environment+enabled ledger-derived episodes exist;
     disabling, revoking, wrong environment, wrong binding, tampered events
     or mismatched effects all return to ABSTAIN with no unexpected writes.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, cast

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dn_memory_consumer as memory_consumer  # noqa: E402
from dn_memory_consumer import (  # noqa: E402
    ABSTAIN_REASON_ENVIRONMENT_MISMATCH,
    ABSTAIN_REASON_MEMORY_DISABLED,
    ABSTAIN_REASON_NO_ACTIVE_MEMORY,
    ABSTAIN_REASON_UNSUPPORTED_ACTION,
    DECISION_REASON_DECIDED,
    LedgerBoundMemoryConsumer,
    LedgerEventReceipt,
    LedgerMemoryEpisode,
    MemoryActorKind,
    MemoryConsumerError,
    MemoryDecision,
    MemoryDecisionRequest,
    MemoryDecisionStatus,
    MemoryEpisodeStatus,
    MemoryUse,
)
from p1_ledger_core import (  # noqa: E402
    OutcomeFact,
    PredictionLifecycleLedger,
)
from dn_adaptive_core import (  # noqa: E402
    AdaptiveCore,
    HypothesisModel,
    HypothesisSet,
    HypothesisStatus,
    ObservationFrame,
    ObservationQuality,
    SourceScope,
)

_ENV = "env-sim"
_LEDGER_PREFIX = "tl-dn-memory-consumer-"
_REQ = ("request-1", _ENV, (0.0,), (2.0,), (0, 1))


# ---------------------------------------------------------------------------
# Canonical digest / journal copy helpers (test-side independent re-signing)
# ---------------------------------------------------------------------------
def _canon(value):
    """Canonical SHA-256 over a nested JSON-like value (tuples/proxies thawed)."""

    def _jsonlike(v):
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
                    sim_only=True),
        prediction_id=view.prediction_id)
    return view


def _dual_ledger(ledger_id):
    """Real ledger: action0 delta 1, action1 delta 2 (4 events)."""
    ledger = _fresh_ledger(ledger_id)
    _sim_settle(ledger, action=0, value=1.0)
    _sim_settle(ledger, action=1, value=2.0)
    return ledger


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
        if kind == "effect_action_mismatch":
            evs[3] = dict(evs[3])
            evs[3]["payload"] = dict(evs[3]["payload"])
            evs[3]["payload"]["effect"] = dict(evs[3]["payload"]["effect"])
            evs[3]["payload"]["effect"]["action"] = 0  # entry.action == 1
            return _resign(evs)
        if kind == "effect_delta_mismatch":
            evs[3] = dict(evs[3])
            evs[3]["payload"] = dict(evs[3]["payload"])
            evs[3]["payload"]["effect"] = dict(evs[3]["payload"]["effect"])
            evs[3]["payload"]["effect"]["overlay_delta"] = [5.0]
            return _resign(evs)
        if kind == "entry_lifecycle_state_gate":
            evs[3] = dict(evs[3])
            evs[3]["payload"] = dict(evs[3]["payload"])
            evs[3]["payload"]["entry"] = dict(evs[3]["payload"]["entry"])
            evs[3]["payload"]["entry"]["lifecycle_state"] = "PENDING"
            return _resign(evs)
        if kind == "disposition_effective_status_gate":
            evs[3] = dict(evs[3])
            evs[3]["payload"] = dict(evs[3]["payload"])
            evs[3]["payload"]["disposition"] = dict(evs[3]["payload"]["disposition"])
            evs[3]["payload"]["disposition"]["effective_status"] = "UNKNOWN"
            return _resign(evs)
        if kind == "disposition_kind_gate":
            evs[3] = dict(evs[3])
            evs[3]["payload"] = dict(evs[3]["payload"])
            evs[3]["payload"]["disposition"] = dict(evs[3]["payload"]["disposition"])
            evs[3]["payload"]["disposition"]["kind"] = "AUDIT"
            return _resign(evs)
        if kind == "disposition_eligibility_gate":
            evs[3] = dict(evs[3])
            evs[3]["payload"] = dict(evs[3]["payload"])
            evs[3]["payload"]["disposition"] = dict(evs[3]["payload"]["disposition"])
            evs[3]["payload"]["disposition"]["eligibility"] = "INELIGIBLE"
            return _resign(evs)
        raise AssertionError(f"unknown tamper kind {kind}")

    return apply


def _dual_tamper_ledger(kind, ledger_id):
    ledger = _TamperLedger(tamper=_tamper_builder(kind), state_dim=1, n_actions=2,
                           environment_id=_ENV, generation_id="p1-baseline",
                           journal_limit=64, ledger_id=ledger_id)
    _sim_settle(ledger, action=0, value=1.0)
    _sim_settle(ledger, action=1, value=2.0)
    return ledger


def _consumer(ledger_id, **kwargs):
    return LedgerBoundMemoryConsumer(ledger_id=ledger_id, **kwargs)


def _request(request_id=_REQ[0], environment_id=_ENV, values=(0.0,),
             target=(2.0,), allowed=(0, 1)):
    return MemoryDecisionRequest(request_id, environment_id, values, target,
                                 allowed)


def _assert_abstain(decision, reason):
    assert decision.status is MemoryDecisionStatus.ABSTAIN
    assert decision.reason == reason
    assert decision.chosen_action is None
    assert dict(decision.predictions_by_action) == {}
    assert dict(decision.scores_by_action) == {}
    assert decision.uses == ()


# ---------------------------------------------------------------------------
# 1. Frozen / serialization contracts
# ---------------------------------------------------------------------------
class TestFrozenSerialization:
    def test_event_receipt_round_trip_and_unknown_fields(self):
        receipt = LedgerEventReceipt(
            ledger_id="ledger-a", event_id="event-1", ledger_sequence=1,
            event_sha256="a" * 64, previous_event_sha256=None,
            event_type="outcome.settled", payload_sha256="b" * 64)
        data = receipt.to_dict()
        restored = LedgerEventReceipt.from_dict(data)
        assert restored == receipt
        assert restored.to_dict() == data
        # previous hash is preserved as an Optional SHA.
        receipt2 = LedgerEventReceipt.from_dict({
            "ledger_id": "ledger-a", "event_id": "event-2", "ledger_sequence": 2,
            "event_sha256": "a" * 64, "previous_event_sha256": "b" * 64,
            "event_type": "prediction.issued", "payload_sha256": "c" * 64})
        assert receipt2.previous_event_sha256 == "b" * 64
        for bad in ({**data, "extra": 1},
                    {**data, "event_sha256": "short"},
                    {**data, "event_sha256": "z" * 64},
                    {**data, "ledger_sequence": 0},
                    {**data, "event_type": ""}):
            with pytest.raises(MemoryConsumerError):
                LedgerEventReceipt.from_dict(bad)

    def test_episode_round_trip_delta_derivation_and_unknown_fields(self):
        episode = LedgerMemoryEpisode(
            episode_id="ep-1", source_event_id="event-2", source_ledger_sequence=2,
            source_event_sha256="a" * 64, prediction_id="p-1", trace_id="t-1",
            environment_id=_ENV, action=0, observation=(0.0,),
            prediction=(0.0,), outcome=(1.0,), delta=(1.0,),
            status=MemoryEpisodeStatus.ACTIVE)
        data = episode.to_dict()
        assert LedgerMemoryEpisode.from_dict(data) == episode
        # delta must equal outcome - observation (re-derived on restore).
        forged = {**data, "delta": [0.0]}
        with pytest.raises(MemoryConsumerError):
            LedgerMemoryEpisode.from_dict(forged)
        # inconsistent vector dimensions are rejected.
        with pytest.raises(MemoryConsumerError):
            LedgerMemoryEpisode.from_dict({**data, "prediction": [0.0, 0.0]})
        # empty vectors are rejected.
        with pytest.raises(MemoryConsumerError):
            LedgerMemoryEpisode.from_dict({**data, "observation": []})
        with pytest.raises(MemoryConsumerError):
            LedgerMemoryEpisode.from_dict({**data, "extra": 1})
        with pytest.raises(MemoryConsumerError):
            LedgerMemoryEpisode.from_dict({**data, "status": "EXPLODED"})

    def test_request_round_trip_and_duplicate_action_rejection(self):
        request = _request(values=(0.0, 1.0), target=(2.0, 3.0))
        assert MemoryDecisionRequest.from_dict(request.to_dict()) == request
        assert request.to_dict() == MemoryDecisionRequest.from_dict(
            request.to_dict()).to_dict()
        with pytest.raises(MemoryConsumerError):
            MemoryDecisionRequest.from_dict({**request.to_dict(), "extra": 1})
        with pytest.raises(MemoryConsumerError):
            _request(values=(0.0, 1.0), target=(2.0,))  # dimension mismatch
        with pytest.raises(MemoryConsumerError):
            _request(values=(), target=())  # empty vector
        with pytest.raises(MemoryConsumerError):
            _request(allowed=(0, 0))  # duplicate allowed action
        with pytest.raises(MemoryConsumerError):
            _request(allowed=())
        with pytest.raises(MemoryConsumerError):
            _request(values=(float("nan"),), target=(2.0,))
        with pytest.raises(MemoryConsumerError):
            _request(values=(float("inf"),), target=(2.0,))
        with pytest.raises(MemoryConsumerError):
            _request(values=(2_000_000.0,), target=(2.0,))  # beyond _MAX_ABS

    def test_memory_use_round_trip_and_validation(self):
        use = MemoryUse(episode_id="ep-1", source_event_id="event-2",
                        source_event_sha256="a" * 64, action=0, delta=(1.0,))
        assert MemoryUse.from_dict(use.to_dict()) == use
        with pytest.raises(MemoryConsumerError):
            MemoryUse.from_dict({**use.to_dict(), "extra": 1})
        with pytest.raises(MemoryConsumerError):
            MemoryUse.from_dict({**use.to_dict(), "delta": [float("nan")]})

    def test_episode_and_use_delta_upper_bound_is_max_abs(self):
        # The legal boundary: |delta| == _MAX_ABS (1_000_000.0) is accepted.
        episode_ok = LedgerMemoryEpisode(
            episode_id="ep-bound", source_event_id="event-2",
            source_ledger_sequence=2, source_event_sha256="a" * 64,
            prediction_id="p-1", trace_id="t-1", environment_id=_ENV, action=0,
            observation=(0.0,), prediction=(0.0,), outcome=(1_000_000.0,),
            delta=(1_000_000.0,), status=MemoryEpisodeStatus.ACTIVE)
        assert episode_ok.delta == (1_000_000.0,)
        use_ok = MemoryUse(episode_id="ep-bound", source_event_id="event-2",
                           source_event_sha256="a" * 64, action=0,
                           delta=(1_000_000.0,))
        assert use_ok.delta == (1_000_000.0,)
        # delta beyond _MAX_ABS (1_500_000.0) raises MemoryConsumerError in
        # both the frozen episode and the frozen memory use.
        with pytest.raises(MemoryConsumerError):
            LedgerMemoryEpisode(
                episode_id="ep-bound", source_event_id="event-2",
                source_ledger_sequence=2, source_event_sha256="a" * 64,
                prediction_id="p-1", trace_id="t-1", environment_id=_ENV,
                action=0, observation=(0.0,), prediction=(0.0,),
                outcome=(1_000_000.0,), delta=(1_500_000.0,),
                status=MemoryEpisodeStatus.ACTIVE)
        with pytest.raises(MemoryConsumerError):
            MemoryUse(episode_id="ep-bound", source_event_id="event-2",
                      source_event_sha256="a" * 64, action=0,
                      delta=(1_500_000.0,))

    def _decided_data(self, **overrides):
        uses = [{"episode_id": "ep-a", "source_event_id": "event-2",
                 "source_event_sha256": "a" * 64, "action": 0, "delta": [1.0]},
                {"episode_id": "ep-b", "source_event_id": "event-4",
                 "source_event_sha256": "b" * 64, "action": 1, "delta": [2.0]}]
        data = {
            "decision_id": "dec-1", "request_id": "request-1",
            "environment_id": _ENV, "status": "DECIDED", "chosen_action": 1,
            "predictions_by_action": {"0": [1.0], "1": [2.0]},
            "scores_by_action": {"0": 1.0, "1": 0.0}, "uses": uses,
            "reason": DECISION_REASON_DECIDED,
        }
        data.update(overrides)
        return data

    def _abstain_data(self, **overrides):
        data = {
            "decision_id": "dec-2", "request_id": "request-1",
            "environment_id": _ENV, "status": "ABSTAIN", "chosen_action": None,
            "predictions_by_action": {}, "scores_by_action": {}, "uses": [],
            "reason": ABSTAIN_REASON_NO_ACTIVE_MEMORY,
        }
        data.update(overrides)
        return data

    def test_memory_decision_decided_round_trip(self):
        decision = MemoryDecision.from_dict(self._decided_data())
        assert decision.status is MemoryDecisionStatus.DECIDED
        assert decision.chosen_action == 1
        assert dict(decision.predictions_by_action) == {0: (1.0,), 1: (2.0,)}
        assert dict(decision.scores_by_action) == {0: 1.0, 1: 0.0}
        assert len(decision.uses) == 2
        assert decision.reason == DECISION_REASON_DECIDED
        assert MemoryDecision.from_dict(decision.to_dict()).to_dict() == \
            decision.to_dict()

    def test_memory_decision_abstain_round_trip(self):
        decision = MemoryDecision.from_dict(self._abstain_data())
        assert decision.status is MemoryDecisionStatus.ABSTAIN
        assert decision.chosen_action is None
        assert decision.uses == ()
        assert MemoryDecision.from_dict(decision.to_dict()).to_dict() == \
            decision.to_dict()
        for bad in ({**decision.to_dict(), "extra": 1},
                    {**self._abstain_data(), "reason": "not-a-reason"},
                    {**self._abstain_data(), "status": "MAYBE"}):
            with pytest.raises(MemoryConsumerError):
                MemoryDecision.from_dict(bad)

    def test_memory_decision_decided_cross_field_negatives(self):
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._decided_data(predictions_by_action={}))
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._decided_data(
                predictions_by_action={"0": [1.0]},  # key set diverges
                scores_by_action={"0": 1.0, "1": 0.0}))
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._decided_data(chosen_action=None))
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._decided_data(chosen_action=5))
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._decided_data(uses=[]))
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._decided_data(reason="random_reason"))
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._decided_data(
                predictions_by_action={"0": [1.0, 2.0], "1": [2.0, 3.0]},
                scores_by_action={"0": 1.0, "1": 0.0}))
        # use whose action is outside the supported set.
        bad_use = [{"episode_id": "ep-x", "source_event_id": "e",
                    "source_event_sha256": "a" * 64, "action": 7, "delta": [1.0]}]
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._decided_data(uses=bad_use))
        # use delta dimension mismatch against the prediction dims.
        bad_use2 = [{"episode_id": "ep-x", "source_event_id": "e",
                     "source_event_sha256": "a" * 64, "action": 0,
                     "delta": [1.0, 2.0]}]
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._decided_data(uses=bad_use2))
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._decided_data(
                scores_by_action={"0": float("nan"), "1": 0.0}))

    def test_memory_decision_abstain_cross_field_negatives(self):
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._abstain_data(chosen_action=0))
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._abstain_data(
                predictions_by_action={"0": [1.0]}))
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._abstain_data(
                scores_by_action={"0": 1.0}))
        with pytest.raises(MemoryConsumerError):
            MemoryDecision.from_dict(self._abstain_data(uses=[{}]))

    def test_frozen_objects_reject_mutation_and_snapshots_are_detached(self):
        episode = LedgerMemoryEpisode(
            episode_id="ep-1", source_event_id="event-2", source_ledger_sequence=2,
            source_event_sha256="a" * 64, prediction_id="p-1", trace_id="t-1",
            environment_id=_ENV, action=0, observation=(0.0,),
            prediction=(0.0,), outcome=(1.0,), delta=(1.0,),
            status=MemoryEpisodeStatus.ACTIVE)
        with pytest.raises(TypeError):
            cast(Any, episode.observation)[0] = 5.0
        with pytest.raises(TypeError):
            cast(Any, episode.delta)[0] = 5.0
        decision = MemoryDecision.from_dict(self._decided_data())
        with pytest.raises(TypeError):
            cast(Any, decision.predictions_by_action)[0] = (9.0,)
        with pytest.raises(TypeError):
            cast(Any, decision.scores_by_action)[0] = 9.0
        # to_dict is detached: mutating it leaves the frozen object untouched.
        snap = episode.to_dict()
        snap["observation"][0] = 99.0
        assert list(episode.observation) == [0.0]
        snap2 = decision.to_dict()
        snap2["predictions_by_action"]["0"][0] = 99.0
        assert decision.predictions_by_action[0] == (1.0,)


# ---------------------------------------------------------------------------
# 2. Real ledger positive chain
# ---------------------------------------------------------------------------
class TestRealLedgerPositive:
    def test_full_positive_chain_traceable(self):
        ledger_id = _LEDGER_PREFIX + "positive"
        ledger = _dual_ledger(ledger_id)
        journal_before = _thaw_events(ledger.journal)
        state_before = ledger.ledger_state.to_dict()
        consumer = _consumer(ledger_id)
        new_episodes = consumer.synchronize(ledger)

        # ledger journal/state/entries facts are untouched by the consumer.
        assert _thaw_events(ledger.journal) == journal_before
        assert ledger.ledger_state.to_dict() == state_before
        assert ledger.ledger_state.ledger_sequence == 4

        assert len(new_episodes) == 2
        assert consumer.receipt_count == 4
        assert consumer.episode_count == 2
        assert consumer.ordinal == 2
        assert consumer.ledger_head == 4
        assert consumer.revision == 1

        # every real event has a receipt whose digests match the journal.
        for seq, event in enumerate(ledger.journal, start=1):
            receipt = consumer.read_receipt(seq)
            assert receipt is not None
            assert receipt.event_id == event["event_id"]
            assert receipt.event_sha256 == event["event_sha256"]
            assert receipt.payload_sha256 == event["payload_sha256"]
            assert receipt.ledger_sequence == seq
            assert receipt.ledger_id == ledger.ledger_id
        assert len(consumer.receipts) == 4

        # every episode is bound to a real outcome.settled event by sha.
        by_seq = {ev["ledger_sequence"]: ev for ev in ledger.journal}
        actions = set()
        for episode in consumer.episodes:
            event = by_seq[episode.source_ledger_sequence]
            assert event["event_type"] == "outcome.settled"
            assert event["event_id"] == episode.source_event_id
            assert event["event_sha256"] == episode.source_event_sha256
            peer_receipt = receipt_of(consumer, episode)
            assert peer_receipt is not None
            assert event["event_sha256"] == peer_receipt.event_sha256
            payload = event["payload"]
            entry = payload["entry"]
            outcome = payload["outcome"]
            assert episode.action == entry["action"]
            expected_delta = tuple(
                a - b for a, b in zip(outcome["values"], entry["observation"]))
            assert episode.delta == expected_delta
            assert episode.delta == tuple(event["payload"]["effect"]["overlay_delta"])
            assert episode.status is MemoryEpisodeStatus.ACTIVE
            actions.add(episode.action)
        assert actions == {0, 1}

        # determinism: two equal requests produce the identical decision.
        request = _request()
        decision = consumer.decide(request)
        assert consumer.decide(request) == decision
        # decide is a pure read: it never bumps revision.
        assert consumer.revision == 1

        assert decision.status is MemoryDecisionStatus.DECIDED
        assert decision.chosen_action == 1
        assert decision.reason == DECISION_REASON_DECIDED
        assert dict(decision.predictions_by_action) == {0: (1.0,), 1: (2.0,)}
        assert dict(decision.scores_by_action) == {0: 1.0, 1: 0.0}
        # uses are fully traceable to the synced episodes and journal events.
        assert len(decision.uses) == 2
        for use in decision.uses:
            episode = consumer.read_episode(use.episode_id)
            assert episode is not None
            assert use.source_event_id == episode.source_event_id
            assert use.source_event_sha256 == episode.source_event_sha256
            assert use.delta == episode.delta
            assert by_seq[episode.source_ledger_sequence][
                "event_sha256"] == use.source_event_sha256

    def test_mean_delta_aggregation_over_multiple_episodes(self):
        ledger_id = _LEDGER_PREFIX + "positive-mean"
        ledger = _fresh_ledger(ledger_id)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=1, value=2.0)
        consumer = _consumer(ledger_id)
        consumer.synchronize(ledger)
        assert consumer.episode_count == 3
        decision = consumer.decide(_request(target=(3.0,)))
        assert decision.status is MemoryDecisionStatus.DECIDED
        # action0 mean delta = 1.0 (two episodes), action1 delta = 2.0.
        assert dict(decision.predictions_by_action) == {0: (1.0,), 1: (2.0,)}
        assert dict(decision.scores_by_action) == {0: 2.0, 1: 1.0}
        assert decision.chosen_action == 1
        # both action0 episodes appear in uses, ordered by (seq, episode_id).
        uses = [(u.action, u.episode_id) for u in decision.uses]
        assert len(uses) == 3

    def test_request_mappability_and_invalid_request_rejected(self):
        consumer = _consumer(_LEDGER_PREFIX + "positive-map")
        consumer.synchronize(_dual_ledger(_LEDGER_PREFIX + "positive-map"))
        decision = consumer.decide(_request().to_dict())
        assert decision.status is MemoryDecisionStatus.DECIDED
        assert decision.chosen_action == 1
        with pytest.raises(MemoryConsumerError):
            consumer.decide(cast(Any, None))
        with pytest.raises(MemoryConsumerError):
            consumer.decide({"request_id": "x", "environment_id": _ENV,
                             "values": (0.0,), "target_values": (2.0,),
                             "allowed_actions": (0,), "extra": 1})


def receipt_of(consumer, episode):
    return consumer.read_receipt(episode.source_ledger_sequence)


# ---------------------------------------------------------------------------
# 3. Behavioral counterfactual
# ---------------------------------------------------------------------------
class TestBehavioralCounterfactual:
    def test_same_request_abstains_without_memory_and_decides_with_memory(self):
        ledger_id = _LEDGER_PREFIX + "counterfactual"
        # (a) empty consumer -> ABSTAIN.
        empty = _consumer(ledger_id)
        _assert_abstain(empty.decide(_request()),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)
        # (b) memory disabled after a qualified sync -> ABSTAIN.
        ledger = _dual_ledger(ledger_id)
        consumer = _consumer(ledger_id)
        consumer.synchronize(ledger)
        before_rev = consumer.revision
        consumer.set_memory_enabled(False)
        assert consumer.revision == before_rev + 1
        _assert_abstain(consumer.decide(_request()),
                        ABSTAIN_REASON_MEMORY_DISABLED)
        consumer.set_memory_enabled(True)
        assert consumer.revision == before_rev + 2
        assert consumer.decide(_request()).status is MemoryDecisionStatus.DECIDED
        # (c) ledger with an issued prediction but no settlement -> ABSTAIN.
        issued_only = _fresh_ledger(_LEDGER_PREFIX + "counterfactual-issued")
        issued_only.issue_prediction(observation=(0.0,), action=0)
        issued_consumer = _consumer(issued_only.ledger_id)
        assert issued_consumer.synchronize(issued_only) == ()
        assert issued_consumer.receipt_count == 1
        assert issued_consumer.episode_count == 0
        _assert_abstain(issued_consumer.decide(_request()),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)
        # (d) after the qualified sync the identical request is DECIDED.
        assert consumer.decide(_request()).status is MemoryDecisionStatus.DECIDED

    def test_chosen_action_flows_into_isolated_adaptive_core_predict(self):
        ledger_id = _LEDGER_PREFIX + "counterfactual-core"
        consumer = _consumer(ledger_id)
        consumer.synchronize(_dual_ledger(ledger_id))
        decision = consumer.decide(_request())
        assert decision.status is MemoryDecisionStatus.DECIDED
        assert decision.chosen_action == 1

        # A no-memory decision has no chosen action, so predict is never fed:
        # the isolated core is untouched and never called.
        no_memory = _consumer(ledger_id)
        absent = no_memory.decide(_request())
        _assert_abstain(absent, ABSTAIN_REASON_NO_ACTIVE_MEMORY)
        assert absent.chosen_action is None

        core = AdaptiveCore(core_id="iso-core")
        core.observe(ObservationFrame(
            frame_id="fr-1", stream_id="stream-s", environment_id=_ENV,
            time_index=1, values={"x": 0.0},
            quality=ObservationQuality.COMPLETE,
            source_scope=SourceScope.SIMULATION))
        h1 = HypothesisModel(
            hypothesis_id="h1", lineage_id="line-1", environment_scope=_ENV,
            relation_kind="linear",
            parameters={"action_effect": {"0": {"x": 0.0}, "1": {"x": 1.0}}},
            status=HypothesisStatus.CANDIDATE)
        h2 = HypothesisModel(
            hypothesis_id="h2", lineage_id="line-2", environment_scope=_ENV,
            relation_kind="linear",
            parameters={"action_effect": {"0": {"x": 1.0}, "1": {"x": 1.0}}},
            status=HypothesisStatus.CANDIDATE)
        core.install_hypothesis_set(HypothesisSet(
            set_id="set-1", members=(h1, h2), beliefs={"h1": 0.5, "h2": 0.5}))
        rev_before_predict = core.revision
        # The counterfactual: predict is only invoked with the memory-chosen
        # candidate action (1); the no-memory path never calls predict.
        record = core.predict(decision.chosen_action)
        assert record.action == 1
        assert record.status.value == "OPEN"
        assert sorted(record.hypothesis_predictions) == ["h1", "h2"]
        assert dict(record.hypothesis_predictions["h1"]) == {"x": 1.0}
        assert dict(record.hypothesis_predictions["h2"]) == {"x": 1.0}
        assert record.environment_id == _ENV
        assert core.revision == rev_before_predict + 1
        assert core.predict(decision.chosen_action).action == 1


# ---------------------------------------------------------------------------
# 4. Event integrity negatives (tampered-journal test doubles)
# ---------------------------------------------------------------------------
class TestEventIntegrityNegatives:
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
        # Sanity: the double with no tamper is a valid PredictionLifecycleLedger
        # whose inherited ledger_id/ledger_state plus re-thawed journal still
        # synchronize to the exact same result as the plain real ledger.
        ledger_id = _LEDGER_PREFIX + "double-faithful"
        tampered = _TamperLedger(tamper=None, state_dim=1, n_actions=2,
                                 environment_id=_ENV, generation_id="p1-baseline",
                                 journal_limit=64, ledger_id=ledger_id)
        _sim_settle(tampered, action=0, value=1.0)
        _sim_settle(tampered, action=1, value=2.0)
        assert isinstance(tampered, PredictionLifecycleLedger)
        plain = _fresh_ledger(ledger_id)
        plain_view0 = plain.issue_prediction(observation=(0.0,), action=0)
        plain.submit_outcome(
            OutcomeFact("INCONCLUSIVE", values=(1.0,), source_scope="simulation",
                        sim_only=True), prediction_id=plain_view0.prediction_id)
        plain_view1 = plain.issue_prediction(observation=(0.0,), action=1)
        plain.submit_outcome(
            OutcomeFact("INCONCLUSIVE", values=(2.0,), source_scope="simulation",
                        sim_only=True), prediction_id=plain_view1.prediction_id)
        c1 = _consumer(ledger_id)
        c2 = _consumer(ledger_id)
        assert c1.synchronize(plain) == c2.synchronize(tampered)
        assert c1.to_dict() == c2.to_dict()

    @pytest.mark.parametrize("kind", sorted(_TAMPER_CASES))
    def test_tampered_journal_rejected_state_unchanged(self, kind):
        ledger_id = _LEDGER_PREFIX + "tamper-" + kind
        tampered = _dual_tamper_ledger(kind, ledger_id)
        consumer = _consumer(ledger_id)
        before = consumer.to_dict()
        with pytest.raises(MemoryConsumerError, match=self._TAMPER_CASES[kind]):
            consumer.synchronize(tampered)
        assert consumer.to_dict() == before
        assert consumer.revision == 0
        assert consumer.receipt_count == 0
        assert consumer.episode_count == 0
        assert consumer.ledger_head == 0
        _assert_abstain(consumer.decide(_request()),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)

    def test_synchronize_requires_real_ledger_not_arbitrary_mapping(self):
        consumer = _consumer(_LEDGER_PREFIX + "identity-check")
        with pytest.raises(MemoryConsumerError,
                           match="requires a PredictionLifecycleLedger instance"):
            consumer.synchronize({"ledger_id": consumer.ledger_id})
        with pytest.raises(MemoryConsumerError):
            consumer.synchronize(None)

    def test_wrong_bound_ledger_id_rejected_before_journal_reading(self):
        ledger_id = _LEDGER_PREFIX + "identity-mismatch"
        ledger = _dual_ledger(ledger_id)
        consumer = _consumer("some-unrelated-ledger-id")
        before = consumer.to_dict()
        with pytest.raises(MemoryConsumerError,
                           match="does not match the configured ledger_id"):
            consumer.synchronize(ledger)
        assert consumer.to_dict() == before

    def test_real_truncated_hot_journal_rejected(self):
        # A real ledger whose bounded hot window no longer starts at sequence 1
        # is refused by the consumer (complete-from-1 invariant).
        ledger_id = _LEDGER_PREFIX + "real-truncated"
        ledger = PredictionLifecycleLedger(
            state_dim=1, n_actions=2, environment_id=_ENV,
            generation_id="p1-baseline", journal_limit=2, ledger_id=ledger_id)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=1, value=2.0)
        _sim_settle(ledger, action=0, value=3.0)
        assert ledger.ledger_state.ledger_sequence == 6
        assert ledger.ledger_state.journal_hot_start_sequence > 1
        consumer = _consumer(ledger_id)
        before = consumer.to_dict()
        with pytest.raises(MemoryConsumerError):
            consumer.synchronize(ledger)
        assert consumer.to_dict() == before
        assert consumer.revision == 0


# ---------------------------------------------------------------------------
# 5. Admission negatives
# ---------------------------------------------------------------------------
class TestAdmissionNegatives:
    def test_external_verified_is_receipt_only(self):
        ledger_id = _LEDGER_PREFIX + "admission-verified"
        ledger = _fresh_ledger(ledger_id)
        view = ledger.issue_prediction(observation=(0.0,), action=0)
        ledger.submit_outcome(OutcomeFact("VERIFIED", source_scope="external"),
                              prediction_id=view.prediction_id)
        consumer = _consumer(ledger_id)
        assert consumer.synchronize(ledger) == ()
        assert consumer.receipt_count == ledger.ledger_state.ledger_sequence
        assert consumer.episode_count == 0
        _assert_abstain(consumer.decide(_request()),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)

    def test_audit_only_inconclusive_external_is_receipt_only(self):
        ledger_id = _LEDGER_PREFIX + "admission-audit"
        ledger = _fresh_ledger(ledger_id)
        view = ledger.issue_prediction(observation=(0.0,), action=0)
        ledger.submit_outcome(
            OutcomeFact("INCONCLUSIVE", values=(1.0,), source_scope="external"),
            prediction_id=view.prediction_id)
        consumer = _consumer(ledger_id)
        assert consumer.synchronize(ledger) == ()
        assert consumer.receipt_count == 2
        assert consumer.episode_count == 0
        settle = ledger.journal[-1]
        assert settle["payload"]["disposition"]["state_scope"] == "audit_only"
        _assert_abstain(consumer.decide(_request()),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)

    def test_cancelled_prediction_is_receipt_only(self):
        ledger_id = _LEDGER_PREFIX + "admission-cancelled"
        ledger = _fresh_ledger(ledger_id)
        view = ledger.issue_prediction(observation=(0.0,), action=0)
        ledger.cancel_prediction(prediction_id=view.prediction_id,
                                 reason="cancel-probe")
        consumer = _consumer(ledger_id)
        assert consumer.synchronize(ledger) == ()
        assert consumer.receipt_count == 2
        assert consumer.episode_count == 0
        assert ledger.journal[-1]["event_type"] == "prediction.cancelled"
        _assert_abstain(consumer.decide(_request()),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)

    def test_incomplete_no_action_simulation_settlement_is_receipt_only(self):
        ledger_id = _LEDGER_PREFIX + "admission-no-action"
        ledger = _fresh_ledger(ledger_id)
        view = ledger.issue_prediction(observation=(0.0,), action=None)
        ledger.submit_outcome(
            OutcomeFact("INCONCLUSIVE", values=(1.0,), source_scope="simulation",
                        sim_only=True), prediction_id=view.prediction_id)
        consumer = _consumer(ledger_id)
        assert consumer.synchronize(ledger) == ()
        assert consumer.receipt_count == 2
        assert consumer.episode_count == 0
        settle = ledger.journal[-1]
        assert settle["payload"]["entry"]["action"] is None
        _assert_abstain(consumer.decide(_request()),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)

    def test_effect_action_mismatch_never_admits_an_episode(self):
        # A hash-re-signed journal whose effect.action disagrees with the
        # entry's action is refused by the strict tail-bound verification
        # (the re-signed tail cannot equal the committed ledger tail), so the
        # mismatched event can never become an active episode.
        ledger_id = _LEDGER_PREFIX + "admission-effect-action"
        tampered = _dual_tamper_ledger("effect_action_mismatch", ledger_id)
        consumer = _consumer(ledger_id)
        before = consumer.to_dict()
        with pytest.raises(MemoryConsumerError):
            consumer.synchronize(tampered)
        assert consumer.to_dict() == before
        assert consumer.episode_count == 0
        assert consumer.receipt_count == 0
        _assert_abstain(consumer.decide(_request()),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)

    def test_effect_overlay_delta_mismatch_never_admits_an_episode(self):
        ledger_id = _LEDGER_PREFIX + "admission-effect-delta"
        tampered = _dual_tamper_ledger("effect_delta_mismatch", ledger_id)
        consumer = _consumer(ledger_id)
        before = consumer.to_dict()
        with pytest.raises(MemoryConsumerError):
            consumer.synchronize(tampered)
        assert consumer.to_dict() == before
        assert consumer.episode_count == 0
        assert consumer.receipt_count == 0
        _assert_abstain(consumer.decide(_request()),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)

    @pytest.mark.parametrize("kind", [
        "entry_lifecycle_state_gate", "disposition_effective_status_gate",
        "disposition_kind_gate", "disposition_eligibility_gate"])
    def test_settled_sim_admission_gate_tamper_never_admits_episode(self, kind):
        # A fully re-signed journal that breaks exactly one settled-simulation
        # contract field (entry.lifecycle_state, disposition effective_status,
        # kind, or eligibility) is refused by the strict tail-bound
        # verification -- its re-signed tail can never equal the committed
        # base ledger_state tail -- so no episode is admitted, no DECIDED is
        # possible, and the consumer state/revision stays unchanged.
        ledger_id = _LEDGER_PREFIX + "admission-gate-" + kind
        tampered = _dual_tamper_ledger(kind, ledger_id)
        consumer = _consumer(ledger_id)
        before = consumer.to_dict()
        with pytest.raises(MemoryConsumerError):
            consumer.synchronize(tampered)
        assert consumer.to_dict() == before
        assert consumer.episode_count == 0
        assert consumer.receipt_count == 0
        _assert_abstain(consumer.decide(_request()),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)


# ---------------------------------------------------------------------------
# 6. Durable source / suffix / idempotency
# ---------------------------------------------------------------------------
class TestDurableJournalSource:
    def test_durable_source_rederives_after_truncated_checkpoint_hot_window(self, tmp_path):
        ledger_id = _LEDGER_PREFIX + "durable-restart"
        wal_path = tmp_path / "memory.wal"
        checkpoint = tmp_path / "memory.json"
        ledger = PredictionLifecycleLedger(
            state_dim=1, n_actions=2, environment_id=_ENV,
            generation_id="p1-baseline", journal_limit=2, ledger_id=ledger_id,
            durable_wal_path=wal_path)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=1, value=2.0)
        _sim_settle(ledger, action=0, value=1.0)
        original = _consumer(ledger_id)
        original_episodes = original.synchronize_durable(ledger)
        original_decision = original.decide(_request())
        head_before = ledger.ledger_state.ledger_sequence
        wal_before = ledger.durable_wal_head
        ledger.save_checkpoint(checkpoint)
        ledger.close()

        restored = PredictionLifecycleLedger.load_checkpoint(
            checkpoint, durable_wal_path=wal_path)
        try:
            assert restored.ledger_state.journal_hot_start_sequence > 1
            hot_consumer = _consumer(ledger_id)
            with pytest.raises(MemoryConsumerError, match="complete from sequence 1"):
                hot_consumer.synchronize(restored)
            durable_consumer = _consumer(ledger_id)
            durable_episodes = durable_consumer.synchronize_durable(restored)
            assert durable_episodes == original_episodes
            assert durable_consumer.receipts == original.receipts
            assert durable_consumer.decide(_request()).to_dict() == original_decision.to_dict()
            snapshot = durable_consumer.to_dict()
            assert durable_consumer.synchronize_durable(restored) == ()
            assert durable_consumer.to_dict() == snapshot
            assert restored.ledger_state.ledger_sequence == head_before
            assert restored.durable_wal_head == wal_before
            assert restored.get_delivery_errors() == ()
        finally:
            restored.close()

    def test_durable_source_requires_real_open_durable_ledger(self, tmp_path):
        ledger_id = _LEDGER_PREFIX + "durable-closed"
        consumer = _consumer(ledger_id)
        plain = _dual_ledger(ledger_id)
        before = consumer.to_dict()
        with pytest.raises(MemoryConsumerError):
            consumer.synchronize_durable(plain)
        assert consumer.to_dict() == before

        wal_path = tmp_path / "closed.wal"
        ledger = PredictionLifecycleLedger(
            state_dim=1, n_actions=2, environment_id=_ENV,
            generation_id="p1-baseline", ledger_id=ledger_id,
            durable_wal_path=wal_path)
        _sim_settle(ledger, action=0, value=1.0)
        ledger.close()
        with pytest.raises(Exception):
            consumer.synchronize_durable(ledger)
        assert consumer.to_dict() == before


class TestSuffixIdempotency:
    def test_resync_idempotent_and_suffix_only_append(self):
        ledger_id = _LEDGER_PREFIX + "suffix"
        ledger = _dual_ledger(ledger_id)
        consumer = _consumer(ledger_id)
        assert len(consumer.synchronize(ledger)) == 2
        snapshot_after_first = consumer.to_dict()
        assert consumer.revision == 1

        # A re-synchronization over the unchanged prefix adds nothing.
        assert consumer.synchronize(ledger) == ()
        assert consumer.to_dict() == snapshot_after_first
        assert consumer.revision == 1
        assert consumer.episode_count == 2
        assert consumer.receipt_count == 4

        # A strict suffix (one new action0 settlement) adds only suffix events.
        _sim_settle(ledger, action=0, value=1.0)
        assert ledger.ledger_state.ledger_sequence == 6
        new_episodes = consumer.synchronize(ledger)
        assert len(new_episodes) == 1
        assert consumer.revision == 2
        assert consumer.receipt_count == 6
        assert consumer.episode_count == 3
        assert consumer.ledger_head == 6
        assert consumer.read_receipt(6) is not None
        assert consumer.read_receipt(5) is not None
        # prefix receipts are identical to the previous snapshot's.
        receipt_one = consumer.read_receipt(1)
        assert receipt_one is not None
        assert receipt_one.event_sha256 == \
            snapshot_after_first["receipts"]["1"]["event_sha256"]
        receipt_four = consumer.read_receipt(4)
        assert receipt_four is not None
        assert receipt_four.event_sha256 == \
            snapshot_after_first["receipts"]["4"]["event_sha256"]

    def test_changed_prefix_rejected_state_unchanged(self):
        ledger_id = _LEDGER_PREFIX + "suffix-prefix"
        good_ledger = _fresh_ledger(ledger_id)
        good_view = good_ledger.issue_prediction(observation=(0.0,), action=0)
        good_ledger.submit_outcome(
            OutcomeFact("INCONCLUSIVE", values=(1.0,), source_scope="simulation",
                        sim_only=True), prediction_id=good_view.prediction_id)
        consumer = _consumer(ledger_id)
        consumer.synchronize(good_ledger)
        snapshot = consumer.to_dict()

        # Same ledger identity, but the first settlement achieved a different
        # outcome -> the committed prefix now differs.
        changed_ledger = _fresh_ledger(ledger_id)
        changed_view = changed_ledger.issue_prediction(observation=(0.0,),
                                                       action=0)
        changed_ledger.submit_outcome(
            OutcomeFact("INCONCLUSIVE", values=(1.5,), source_scope="simulation",
                        sim_only=True), prediction_id=changed_view.prediction_id)
        assert changed_ledger.journal[1]["event_sha256"] != \
            good_ledger.journal[1]["event_sha256"]
        with pytest.raises(MemoryConsumerError,
                           match="ledger prefix changed; only strict suffixes"):
            consumer.synchronize(changed_ledger)
        assert consumer.to_dict() == snapshot
        assert consumer.revision == 1
        assert consumer.episode_count == 1
        assert consumer.receipt_count == 2


# ---------------------------------------------------------------------------
# 7. Retrieval negatives / tie / revocation
# ---------------------------------------------------------------------------
class TestRetrievalNegativesAndTie:
    def test_wrong_environment_abstains(self):
        ledger_id = _LEDGER_PREFIX + "retrieval-env"
        consumer = _consumer(ledger_id)
        consumer.synchronize(_dual_ledger(ledger_id))
        _assert_abstain(consumer.decide(_request(environment_id="env-other")),
                        ABSTAIN_REASON_ENVIRONMENT_MISMATCH)

    def test_unsupported_action_abstains(self):
        ledger_id = _LEDGER_PREFIX + "retrieval-action"
        ledger = _fresh_ledger(ledger_id)
        _sim_settle(ledger, action=0, value=1.0)
        consumer = _consumer(ledger_id)
        consumer.synchronize(ledger)
        _assert_abstain(consumer.decide(_request(allowed=(0, 1))),
                        ABSTAIN_REASON_UNSUPPORTED_ACTION)
        _assert_abstain(consumer.decide(_request(allowed=(1,))),
                        ABSTAIN_REASON_UNSUPPORTED_ACTION)
        # A supported single choice still decides deterministically.
        assert consumer.decide(_request(allowed=(0,))).status is \
            MemoryDecisionStatus.DECIDED

    def test_tie_breaks_to_minimum_action(self):
        ledger_id = _LEDGER_PREFIX + "retrieval-tie"
        ledger = _fresh_ledger(ledger_id)
        _sim_settle(ledger, action=0, value=1.0)
        _sim_settle(ledger, action=1, value=1.0)
        consumer = _consumer(ledger_id)
        consumer.synchronize(ledger)
        decision = consumer.decide(_request())
        assert decision.status is MemoryDecisionStatus.DECIDED
        assert dict(decision.predictions_by_action) == {0: (1.0,), 1: (1.0,)}
        assert dict(decision.scores_by_action) == {0: 1.0, 1: 1.0}
        assert decision.chosen_action == 0  # smallest action wins the tie

    def test_revocation_local_only_and_actor_authority(self):
        ledger_id = _LEDGER_PREFIX + "retrieval-revoke"
        ledger = _dual_ledger(ledger_id)
        journal_before = _thaw_events(ledger.journal)
        ledger_state_before = ledger.ledger_state.to_dict()
        consumer = _consumer(ledger_id)
        consumer.synchronize(ledger)
        episode_a, episode_b = consumer.episodes

        # USER may revoke locally; revision +1; ledger stays immutable.
        revoked_a = consumer.revoke_episode(episode_a.episode_id,
                                            MemoryActorKind.USER)
        assert revoked_a.status is MemoryEpisodeStatus.REVOKED
        assert consumer.revision == 2
        revoked_episode_a = consumer.read_episode(episode_a.episode_id)
        assert revoked_episode_a is not None
        assert revoked_episode_a.status is MemoryEpisodeStatus.REVOKED
        assert _thaw_events(ledger.journal) == journal_before
        assert ledger.ledger_state.to_dict() == ledger_state_before

        # VERIFIER (string form) may revoke the remaining active episode.
        revoked_b = consumer.revoke_episode(episode_b.episode_id, "VERIFIER")
        assert revoked_b.status is MemoryEpisodeStatus.REVOKED
        assert consumer.revision == 3
        assert _thaw_events(ledger.journal) == journal_before

        # All episodes revoked -> the same request abstains with no active memory.
        _assert_abstain(consumer.decide(_request()),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)

        # AGENT / repeat / unknown revocation attempts are refused and the
        # visible state (revision) stays unchanged; ledger still untouched.
        for actor, episode_id in ((MemoryActorKind.AGENT, episode_a.episode_id),
                                  (MemoryActorKind.AGENT, episode_b.episode_id),
                                  ("VERIFIER", episode_a.episode_id),
                                  ("USER", "no-such-episode"),
                                  ("UNKNOWN_ROLE", episode_b.episode_id)):
            with pytest.raises(MemoryConsumerError):
                consumer.revoke_episode(episode_id, actor)
            assert consumer.revision == 3
            assert _thaw_events(ledger.journal) == journal_before


# ---------------------------------------------------------------------------
# 8. Capacity / snapshot / isolation
# ---------------------------------------------------------------------------
class TestCapacitySnapshotIsolation:
    def test_max_events_precheck_rejects_with_state_unchanged(self):
        ledger_id = _LEDGER_PREFIX + "capacity-events"
        ledger = _dual_ledger(ledger_id)
        consumer = _consumer(ledger_id, max_events=3, max_episodes=2)
        before = consumer.to_dict()
        with pytest.raises(MemoryConsumerError,
                           match="receipt capacity exceeded"):
            consumer.synchronize(ledger)
        assert consumer.to_dict() == before
        assert consumer.receipt_count == 0
        assert consumer.episode_count == 0
        assert consumer.ledger_head == 0
        assert consumer.revision == 0
        assert consumer.ordinal == 0

    def test_max_episodes_precheck_rejects_with_state_unchanged(self):
        ledger_id = _LEDGER_PREFIX + "capacity-episodes"
        ledger = _dual_ledger(ledger_id)
        consumer = _consumer(ledger_id, max_events=128, max_episodes=1)
        before = consumer.to_dict()
        with pytest.raises(MemoryConsumerError,
                           match="episode capacity exceeded"):
            consumer.synchronize(ledger)
        assert consumer.to_dict() == before
        assert consumer.receipt_count == 0
        assert consumer.episode_count == 0
        assert consumer.revision == 0

    def test_constructor_hard_limits_and_strict_bool(self):
        with pytest.raises(MemoryConsumerError):
            _consumer("x", max_events=0)
        with pytest.raises(MemoryConsumerError):
            _consumer("x", max_events=4097)
        with pytest.raises(MemoryConsumerError):
            _consumer("x", max_episodes=0)
        with pytest.raises(MemoryConsumerError):
            _consumer("x", max_episodes=1025)
        with pytest.raises(MemoryConsumerError):
            _consumer("x", memory_enabled="yes")
        with pytest.raises(MemoryConsumerError):
            _consumer("", memory_enabled=True)

    def test_snapshot_round_trip_deterministic_including_revoked(self):
        ledger_id = _LEDGER_PREFIX + "snapshot"
        consumer = _consumer(ledger_id)
        consumer.synchronize(_dual_ledger(ledger_id))
        consumer.revoke_episode(consumer.episodes[0].episode_id,
                                MemoryActorKind.USER)
        snapshot = consumer.to_dict()
        restored = LedgerBoundMemoryConsumer.from_dict(snapshot)
        assert restored.to_dict() == snapshot
        assert restored.revision == consumer.revision
        assert restored.episode_count == consumer.episode_count
        assert restored.receipt_count == consumer.receipt_count
        assert restored.ledger_head == consumer.ledger_head
        assert restored.decide(_request()) == consumer.decide(_request())
        # A second restore from the same snapshot is byte-deterministic.
        assert LedgerBoundMemoryConsumer.from_dict(
            snapshot).to_dict() == snapshot

    def test_snapshot_strict_field_and_cross_link_rejection(self):
        ledger_id = _LEDGER_PREFIX + "snapshot-strict"
        consumer = _consumer(ledger_id)
        consumer.synchronize(_dual_ledger(ledger_id))
        snapshot = consumer.to_dict()

        with pytest.raises(MemoryConsumerError):
            LedgerBoundMemoryConsumer.from_dict({**snapshot, "extra": 1})
        with pytest.raises(MemoryConsumerError):
            LedgerBoundMemoryConsumer.from_dict({**snapshot, "version": 2})
        with pytest.raises(MemoryConsumerError):
            LedgerBoundMemoryConsumer.from_dict({**snapshot, "schema": "other"})
        bad_config = dict(snapshot)
        bad_config["config"] = {**snapshot["config"], "extra": 1}
        with pytest.raises(MemoryConsumerError):
            LedgerBoundMemoryConsumer.from_dict(bad_config)
        bad_config2 = dict(snapshot)
        bad_config2["config"] = dict(snapshot["config"])
        bad_config2["config"]["memory_enabled"] = "yes"
        with pytest.raises(MemoryConsumerError):
            LedgerBoundMemoryConsumer.from_dict(bad_config2)

        # A receipt removed mid-chain breaks the contiguous 1..head coverage.
        dropped = dict(snapshot)
        dropped["receipts"] = {k: v for k, v in snapshot["receipts"].items()
                               if k != "2"}
        with pytest.raises(MemoryConsumerError):
            LedgerBoundMemoryConsumer.from_dict(dropped)

        # Duplicate receipt event identity is rejected.
        duplicated = dict(snapshot)
        duplicated["receipts"] = dict(snapshot["receipts"])
        duplicated["receipts"]["4"] = dict(snapshot["receipts"]["1"])
        with pytest.raises(MemoryConsumerError):
            LedgerBoundMemoryConsumer.from_dict(duplicated)

        # Episode cross-link: pointing an episode at a different ledger receipt
        # is refused (episode must bind to its own retained receipt).
        relinked = dict(snapshot)
        relinked["episodes"] = dict(snapshot["episodes"])
        first_episode_id = sorted(relinked["episodes"])[0]
        relinked["episodes"][first_episode_id] = dict(
            relinked["episodes"][first_episode_id])
        relinked["episodes"][first_episode_id]["source_event_id"] = \
            snapshot["receipts"]["1"]["event_id"]
        with pytest.raises(MemoryConsumerError,
                           match="episode does not bind to a retained ledger"):
            LedgerBoundMemoryConsumer.from_dict(relinked)

    def test_snapshot_ordinal_must_equal_episode_count(self):
        ledger_id = _LEDGER_PREFIX + "snapshot-ordinal"
        consumer = _consumer(ledger_id)
        consumer.synchronize(_dual_ledger(ledger_id))
        snapshot = consumer.to_dict()
        assert snapshot["ordinal"] == len(snapshot["episodes"]) == 2
        # ordinal differing from the episode count (lower or higher) is refused.
        low = dict(snapshot)
        low["ordinal"] = 1
        with pytest.raises(MemoryConsumerError,
                           match="ordinal must equal the number"):
            LedgerBoundMemoryConsumer.from_dict(low)
        high = dict(snapshot)
        high["ordinal"] = 3
        with pytest.raises(MemoryConsumerError,
                           match="ordinal must equal the number"):
            LedgerBoundMemoryConsumer.from_dict(high)
        # A normal snapshot that includes a REVOKED episode still restores
        # (ordinal still equals the episode count; revocation is local-only).
        consumer.revoke_episode(consumer.episodes[0].episode_id,
                                MemoryActorKind.USER)
        revoked_snapshot = consumer.to_dict()
        assert revoked_snapshot["ordinal"] == \
            len(revoked_snapshot["episodes"]) == 2
        restored = LedgerBoundMemoryConsumer.from_dict(revoked_snapshot)
        assert restored.to_dict() == revoked_snapshot
        statuses = {(e.source_ledger_sequence, e.status.value)
                    for e in restored.episodes}
        assert (consumer.episodes[0].source_ledger_sequence, "REVOKED") in statuses
        assert (consumer.episodes[1].source_ledger_sequence, "ACTIVE") in statuses

    def test_module_isolation_and_scope_limit_text(self):
        # The consumer and its test harness never import legacy/production
        # paths: no main, no old memory/recall/working_memory, no model, no
        # training, no tool, no action gate.
        banned = [
            "main", "memory", "memory_persist", "recall", "working_memory",
            "lm_model", "training_inbox", "tool_bus", "action_gate",
            "conversation_handler", "llm", "sst", "ssm",
        ]
        module_namespace = memory_consumer.__dict__
        for name in banned:
            assert name not in module_namespace, f"legacy symbol imported: {name}"
        # The module scope-limit text exists and is explicit.
        doc = memory_consumer.__doc__ or ""
        lowered = " ".join(doc.lower().split())
        for phrase in ("candidate / infrastructure_only", "not production e2e",
                       "not digital life", "not consciousness", "not general-intelligence evidence",
                       "not a fact source"):
            assert phrase in lowered
        assert memory_consumer.PRODUCER == "dn_memory_consumer"
        assert memory_consumer.SCHEMA_VERSION == "dn-memory-consumer-v1"


# ---------------------------------------------------------------------------
# 9. Ablation matrix: the same request flips ABSTAIN <-> DECIDED only when
#    synced + ACTIVE + same-environment + enabled ledger-derived episodes
#    exist; every closed channel returns to ABSTAIN.
# ---------------------------------------------------------------------------
class TestAblation:
    def _synced_consumer(self, ledger_id):
        consumer = _consumer(ledger_id)
        consumer.synchronize(_dual_ledger(ledger_id))
        return consumer

    def test_abstain_to_decided_requires_each_channel_open(self):
        ledger_id = _LEDGER_PREFIX + "ablation-main"
        consumer = self._synced_consumer(ledger_id)
        request = _request()
        assert consumer.decide(request).status is MemoryDecisionStatus.DECIDED

        # 1. memory disabled -> ABSTAIN, enabled again -> DECIDED.
        consumer.set_memory_enabled(False)
        _assert_abstain(consumer.decide(request),
                        ABSTAIN_REASON_MEMORY_DISABLED)
        consumer.set_memory_enabled(True)
        assert consumer.decide(request).status is MemoryDecisionStatus.DECIDED

        # 2. revoked episodes -> ABSTAIN no_active_memory.
        for episode in consumer.episodes:
            consumer.revoke_episode(episode.episode_id, MemoryActorKind.USER)
        rev = consumer.revision
        _assert_abstain(consumer.decide(request),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)
        assert consumer.revision == rev  # decide never writes.

        # 3. wrong environment -> ABSTAIN environment_mismatch.
        consumer2 = self._synced_consumer(_LEDGER_PREFIX + "ablation-env")
        _assert_abstain(consumer2.decide(_request(environment_id="env-other")),
                        ABSTAIN_REASON_ENVIRONMENT_MISMATCH)

        # 4. unsupported allowed action -> ABSTAIN unsupported_action.
        consumer3 = self._synced_consumer(_LEDGER_PREFIX + "ablation-act")
        _assert_abstain(consumer3.decide(_request(allowed=(0, 9))),
                        ABSTAIN_REASON_UNSUPPORTED_ACTION)

        # 5. an issue-only ledger (no settlement) -> no episodes -> ABSTAIN.
        issued = _fresh_ledger(_LEDGER_PREFIX + "ablation-issued")
        issued.issue_prediction(observation=(0.0,), action=0)
        consumer4 = _consumer(issued.ledger_id)
        consumer4.synchronize(issued)
        _assert_abstain(consumer4.decide(request),
                        ABSTAIN_REASON_NO_ACTIVE_MEMORY)

    def test_tampered_events_never_support_a_decision(self):
        for kind in ("tail_mismatch", "effect_action_mismatch",
                     "effect_delta_mismatch"):
            ledger_id = _LEDGER_PREFIX + "ablation-tamper-" + kind
            tampered = _dual_tamper_ledger(kind, ledger_id)
            consumer = _consumer(ledger_id)
            before = consumer.to_dict()
            with pytest.raises(MemoryConsumerError):
                consumer.synchronize(tampered)
            assert consumer.to_dict() == before
            _assert_abstain(consumer.decide(_request()),
                            ABSTAIN_REASON_NO_ACTIVE_MEMORY)

    def test_no_unexpected_writes_to_ledger_or_consumer(self):
        ledger_id = _LEDGER_PREFIX + "ablation-writes"
        ledger = _fresh_ledger(ledger_id)
        _sim_settle(ledger, action=0, value=1.0)
        journal_before = _thaw_events(ledger.journal)
        state_before = {k: v for k, v in ledger.ledger_state.to_dict().items()
                        if k not in ("entries", "journal", "command_receipts")}
        consumer = _consumer(ledger_id)
        assert len(consumer.synchronize(ledger)) == 1
        assert consumer.revision == 1

        # decide (with valid and invalid inputs) never mutates the consumer.
        snapshot = consumer.to_dict()
        consumer.decide(_request())
        with pytest.raises(MemoryConsumerError):
            consumer.decide(cast(Any, None))
        with pytest.raises(MemoryConsumerError):
            consumer.decide(_request(values=(float("nan"),), target=(2.0,)))
        assert consumer.to_dict() == snapshot
        assert consumer.revision == 1

        # The ledger is completely untouched by every consumer operation.
        assert _thaw_events(ledger.journal) == journal_before
        current = ledger.ledger_state.to_dict()
        assert {k: current[k] for k in state_before} == state_before