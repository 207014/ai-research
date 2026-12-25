"""DN-Growth adaptive core (``dn_adaptive_core``) contract tests.

Scope: this file proves a finite, module-level simulation / candidate-growth
slice only. It drives the frozen public objects and ``AdaptiveCore`` write
funnel with strict deterministic values; it never imports ``main`` or any
production model, never reads hidden ground truth, never uses random numbers,
wall clocks, UUIDs or seeds, and never mutates ``p1_ledger_core.py``,
``p1_ledger_wal.py`` or any other module. These tests are NOT evidence of
digital life, personality transfer, consciousness, open-world adaptation,
real bodies, or production E2E. Passing tests only show that the bounded
candidate slice is internally consistent and rejects the negative controls
described in design docs 01/03/07/11/12/15/20.

Coverage index (each numbered section matches the task batch):
  1  frozen/serialization: every core object to_dict/from_dict, strict field
     sets, deep defensive freezing, single-sided ledger ref/hash rejection,
     non-finite / out-of-range rejection, and deterministic core snapshot
     continuation (state/hypotheses/predictions/errors/probes/repairs/
     condition+goal proposals and revision/ordinal).
  2  continuous state: first-frame COMPLETE -> ACTIVE, PARTIAL/UNAVAILABLE ->
     UNRESOLVED, strictly increasing time within one stream/environment,
     backwards time / cross stream / cross environment rejected with public
     state and revision unchanged, max_history / max_hypotheses over-limit
     rejected without silent eviction.
  3  competing hypotheses: two genuine competitors install; HypothesisSet
     requirements (>=2, unique ids, genuinely different parameters, shared
     action domain, discrimination, normalized beliefs, CANDIDATE/SHADOW only);
     PredictionRecord keeps every member prediction; chosen tie-break is
     deterministic.
  4  error field: per-dimension cells with full fields, total is derived,
     ALIGNED -> RESOLVED, PARTIAL / missing dims / wrong time / wrong env /
     wrong stream -> MISSING/MISALIGNED and no learning, ABSTAIN cannot
     compute error, unknown / settled prediction ids rejected.
  5  attribution: four explicit layers, missing flag / multi-supported /
     incomplete evidence -> UNRESOLVED with selected_layer None, unique
     PREDICTION support -> RESOLVED, unknown key / bad quality / non-bool
     rejected, does not read hidden truth.
  6  probe: propose produces only PROPOSED and executes nothing; max
     discrimination selection with lowest-action ties; expected information
     gain re-computed with an independent Shannon-entropy formula; ABSTAIN /
     unknown prediction rejected; strict stop_conditions / reversible / ref /
     hash; settle aligned updates beliefs + competition_revision + SETTLED;
     wrong time/env/stream/quality or no outcome match -> UNRESOLVED with
     beliefs unchanged; no dispatch / no publish / parents unchanged.
  7  local repair: PROPOSED only when ALIGNED + COMPLETE observed ledger
     ref/hash + RESOLVED unique-PREDICTION attribution + disagreement; patch
     touches only the responsible action/dimension; missing ref / not aligned
     / multi-cause / action-unconfirmed / no disagreement / no-op compute are
     all rejected; parent hypotheses and failed samples stay untouched.
  8  holdout/validation: explicit five-group evidence records; all-pass ->
     VALIDATED and never PUBLISHED; empty groups, missing fields, unknown
     fields, observed/expected conflict, support-holdout tri-axis overlap,
     drifted unpatched dimensions, no target improvement, counterexample /
     temporal / environment regression and hard-negative change rejected or
     quarantined; apply_validated_candidate yields a new lineage/version
     CANDIDATE, leaves the parent and history intact, and makes the future
     prediction change traceably.
  9  unseen/transfer: surface environment label changes without re-binding
     are rejected; correctly rebound relations predict only inside their
     declared environment scope; out-of-scope rules do not fake learning
     (ABSTAIN / UNRESOLVED / rejection); replaying the identical trajectory
     is determinism, not transfer.
 10  proposals: AGENT goals/conditions only PROPOSED and never self-accepted;
     USER/VERIFIER accept; resource requests stay requests (never leases);
     no consciousness / privilege fields; serialization recovers consistently.
 11  ablation matrix: independent per-axis results (no single total score):
     no_error_consumption, single_hypothesis, no_local_repair,
     shuffle_outcome_binding, no_memory_of_prior_state and
     agent_goal_self_accept (expected solid RED, i.e. every self-accept path
     must be rejected).
 12  ledger linkage: legal ref/hash pairs preserved; a missing ledger pair is
     diagnostic-only and never positive repair evidence; model text / fixtures
     cannot be facts; no import of main or production models.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dn_adaptive_core as adaptive_module  # noqa: E402
from dn_adaptive_core import (  # noqa: E402
    SCHEMA_VERSION,
    PRODUCER,
    AdaptiveCore,
    AdaptiveValidationError,
    Alignment,
    AttributionCase,
    AttributionCandidate,
    AttributionCandidateStatus,
    AttributionLayer,
    AttributionStatus,
    ConditionProposal,
    ConditionSourceKind,
    ConditionStatus,
    ContinuousState,
    ErrorCell,
    ErrorField,
    FieldAlignment,
    GoalProposal,
    GoalProposerKind,
    GoalStatus,
    HypothesisModel,
    HypothesisSet,
    HypothesisStatus,
    ObservationFrame,
    ObservationQuality,
    PredictionRecord,
    PredictionStatus,
    ProbePlan,
    ProbeStatus,
    RepairProposal,
    RepairStatus,
    SourceScope,
    StateStatus,
)

_SHA = "a" * 64
_DIM = {"x": 0.0, "y": 0.0}
_LEDGER = "ledger-1"


# ---------------------------------------------------------------------------
# deterministic test helpers (no random / wall clock / UUID / hidden truth)
# ---------------------------------------------------------------------------
def _frame(frame_id, time_index, values, quality="COMPLETE", stream="s1",
           environment="env-1", ref=None, sha=None) -> ObservationFrame:
    return ObservationFrame(
        frame_id=frame_id, stream_id=stream, time_index=time_index,
        environment_id=environment, values=dict(values),
        quality=ObservationQuality(quality), source_scope=SourceScope.SIMULATION,
        ledger_event_ref=ref, ledger_event_sha256=sha)


def _ledger_frame(time_index, values, ref=_LEDGER, sha=_SHA,
                  environment="env-1", stream="s1"):
    return _frame(f"f{time_index}", time_index, values, ref=ref, sha=sha,
                  environment=environment, stream=stream)


def _hyp(hyp_id, lineage, effects, status="CANDIDATE", scope="env-1",
         kind="rel", version=1) -> HypothesisModel:
    return HypothesisModel(
        hypothesis_id=hyp_id, lineage_id=lineage, environment_scope=scope,
        relation_kind=kind, parameters={"action_effect": effects},
        status=HypothesisStatus(status), version=version)


def _competing_pair():
    """H1 action0 x+1, H2 action0 x+2; action1 reverses y. Deterministic."""
    h1 = _hyp("hyp-A", "line-A",
              {"0": {"x": 1.0, "y": 0.0}, "1": {"x": 0.0, "y": 1.0}})
    h2 = _hyp("hyp-B", "line-B",
              {"0": {"x": 2.0, "y": 0.0}, "1": {"x": 0.0, "y": 2.0}})
    return h1, h2


def _competing_set(beliefs=None) -> HypothesisSet:
    h1, h2 = _competing_pair()
    if beliefs is None:
        beliefs = {"hyp-A": 0.75, "hyp-B": 0.25}
    return HypothesisSet(set_id="set-1", members=(h1, h2), beliefs=beliefs)


def _agree_on_action0_pair():
    """Members agree on action 0 and differ only on action 1."""
    h1 = _hyp("hyp-A", "line-A",
              {"0": {"x": 1.0, "y": 0.0}, "1": {"x": 1.0, "y": 0.0}})
    h2 = _hyp("hyp-B", "line-B",
              {"0": {"x": 1.0, "y": 0.0}, "1": {"x": 2.0, "y": 0.0}})
    return h1, h2


def _fresh(beliefs=None, agree0=False, core_id="core-1", max_history=64,
           max_hypotheses=4):
    core = AdaptiveCore(core_id=core_id, max_history=max_history,
                        max_hypotheses=max_hypotheses)
    core.observe(_frame("f0", 0, _DIM))
    if agree0:
        h1, h2 = _agree_on_action0_pair()
        hs = HypothesisSet(set_id="set-1", members=(h1, h2),
                           beliefs=beliefs or {"hyp-A": 0.75, "hyp-B": 0.25})
    else:
        hs = _competing_set(beliefs)
    core.install_hypothesis_set(hs)
    return core, hs


def _unique_prediction_evidence():
    return {"observation_quality": "COMPLETE",
            "representation_consistent": True,
            "prediction_disagreement": True,
            "action_confirmed": True}


def _run_repair_chain(core, observed=None, ledger=True):
    """observe -> predict -> compute_error -> attribute -> propose_repair."""
    prediction = core.predict(0)
    observed = observed if observed is not None else {"x": 1.5, "y": 0.0}
    if ledger:
        observed_frame = _ledger_frame(1, observed)
    else:
        observed_frame = _frame("f1", 1, observed)
    field = core.compute_error(prediction.prediction_id, observed_frame)
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    proposal = core.propose_repair(prediction.prediction_id, case)
    return prediction, field, case, proposal


def _rec(time_index, evidence_ref, environment="env-1", observed=None,
         action=0, old_pred=None, new_pred=None):
    old_pred = old_pred if old_pred is not None else {"x": 1.0, "y": 0.0}
    new_pred = new_pred if new_pred is not None else {"x": 1.5, "y": 0.0}
    observed = observed if observed is not None else {"x": 1.5, "y": 0.0}
    return {"stream_id": "s1", "time_index": time_index,
            "environment_id": environment, "evidence_ref": evidence_ref,
            "action": action, "old_prediction": old_pred,
            "new_prediction": new_pred, "observed": observed}


def _valid_evidence_groups():
    support = [_rec(101, "sup-1"), _rec(102, "sup-2")]
    counter = [_rec(201, "cnt-1")]
    temporal = [_rec(301, "tmp-1")]
    env_holdout = [_rec(401, "env-1", environment="env-9")]
    hard = [_rec(501, "hrd-1", observed={"x": 1.25, "y": 0.0})]
    return support, counter, temporal, env_holdout, hard


def _shannon(weights):
    """Independent Shannon entropy (natural log) used to re-check EIG."""
    total = sum(float(w) for w in weights.values())
    assert total > 0.0
    entropy = 0.0
    for w in weights.values():
        p = float(w) / total
        if p > 0.0:
            entropy -= p * math.log(p)
    return entropy


def _independent_expected_information_gain(prior, outcomes):
    """Independent expected information gain over exact outcome cells."""
    cells = {}
    for hyp_id in prior:
        key = tuple(sorted((name, float(value))
                           for name, value in outcomes[hyp_id].items()))
        cells.setdefault(key, []).append(hyp_id)
    h_prior = _shannon(prior)
    expected_posterior = 0.0
    for ids in cells.values():
        p_cell = sum(float(prior[h]) for h in ids)
        if p_cell <= 0.0:
            continue
        posterior = {h: float(prior[h]) / p_cell for h in ids}
        expected_posterior += p_cell * _shannon(posterior)
    return h_prior - expected_posterior


def _assert_mapping_frozen(mapping):
    """Attempt representative mutations; every frozen layer must refuse."""
    for key in list(mapping):
        with pytest.raises(TypeError):
            mapping[key] = "caller-mutation"
    for value in mapping.values():
        if isinstance(value, dict) or type(value).__name__ == "mappingproxy":
            _assert_mapping_frozen(value)


# ===========================================================================
# 1. frozen / serialization
# ===========================================================================
def test_observation_frame_round_trip_and_strict_fields():
    frame = _frame("f1", 0, _DIM, ref="ledger-1", sha=_SHA)
    assert ObservationFrame.from_dict(frame.to_dict()) == frame
    data = frame.to_dict()
    data["extra"] = True
    with pytest.raises(AdaptiveValidationError, match="fields are invalid"):
        ObservationFrame.from_dict(data)
    missing = {k: v for k, v in frame.to_dict().items() if k != "values"}
    with pytest.raises(AdaptiveValidationError, match="fields are invalid"):
        ObservationFrame.from_dict(missing)
    with pytest.raises(AdaptiveValidationError):
        ObservationFrame.from_dict({
            "frame_id": "f", "stream_id": "s", "time_index": 0,
            "environment_id": "e", "values": _DIM, "quality": "BOGUS",
            "source_scope": "simulation"})


def test_continuous_state_round_trip_and_strict_fields():
    core = AdaptiveCore()
    state = core.observe(_frame("f1", 0, _DIM))
    assert ContinuousState.from_dict(state.to_dict()) == state
    data = state.to_dict()
    data["surprise"] = 1
    with pytest.raises(AdaptiveValidationError, match="fields are invalid"):
        ContinuousState.from_dict(data)
    with pytest.raises(AdaptiveValidationError):
        ContinuousState.from_dict({**state.to_dict(), "status": "BOGUS"})
    with pytest.raises(AdaptiveValidationError):
        ContinuousState.from_dict({**state.to_dict(), "time_index": -3})


def test_hypothesis_model_round_trip_and_strict_fields():
    model = _hyp("hyp-A", "line-A", {"0": _DIM})
    assert HypothesisModel.from_dict(model.to_dict()) == model
    data = model.to_dict()
    data["magic"] = 1
    with pytest.raises(AdaptiveValidationError, match="fields are invalid"):
        HypothesisModel.from_dict(data)
    with pytest.raises(AdaptiveValidationError):
        HypothesisModel.from_dict({**model.to_dict(), "status": "BOGUS"})
    with pytest.raises(AdaptiveValidationError):
        HypothesisModel.from_dict({**model.to_dict(), "parameters": {}})


def test_hypothesis_set_round_trip_and_strict_normalization():
    hs = _competing_set()
    data = hs.to_dict()
    assert HypothesisSet.from_dict(data) == hs
    data["beliefs"]["hyp-A"] = 0.8
    with pytest.raises(AdaptiveValidationError, match="sum to 1"):
        HypothesisSet.from_dict(data)
    broken = hs.to_dict()
    broken["members"] = []
    with pytest.raises(AdaptiveValidationError, match="must be HypothesisModel"):
        HypothesisSet.from_dict(broken)


def test_prediction_record_round_trip_and_strict_fields():
    core, hs = _fresh()
    prediction = core.predict(0)
    assert PredictionRecord.from_dict(prediction.to_dict()) == prediction
    data = prediction.to_dict()
    data["chosen_hypothesis_id"] = "nobody"
    with pytest.raises(AdaptiveValidationError,
                       match="chosen_hypothesis_id must be in"):
        PredictionRecord.from_dict(data)
    with pytest.raises(AdaptiveValidationError):
        PredictionRecord.from_dict({**prediction.to_dict(), "action": -1})
    with pytest.raises(AdaptiveValidationError):
        PredictionRecord.from_dict({**prediction.to_dict(), "nope": 1})


def test_error_cell_and_field_round_trip_and_strict_fields():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    for cell in field.cells:
        assert ErrorCell.from_dict(cell.to_dict()) == cell
    assert ErrorField.from_dict(field.to_dict()) == field
    data = field.to_dict()
    data["alignment_status"] = "MISSING"
    with pytest.raises(AdaptiveValidationError):
        ErrorField.from_dict(data)
    with pytest.raises(AdaptiveValidationError):
        ErrorField.from_dict({**field.to_dict(), "weird": 1})
    bad_total = field.to_dict()
    bad_total["total_absolute_residual"] = 999.0
    with pytest.raises(AdaptiveValidationError):
        ErrorField.from_dict(bad_total)


def test_attribution_round_trip_and_strict_fields():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    assert AttributionCase.from_dict(case.to_dict()) == case
    for candidate in case.candidates:
        assert (AttributionCandidate.from_dict(candidate.to_dict())
                == candidate)
    with pytest.raises(AdaptiveValidationError):
        AttributionCase.from_dict({**case.to_dict(), "bogus_flag": None})
    with pytest.raises(AdaptiveValidationError):
        AttributionCandidate.from_dict({
            "layer": "PREDICTION", "status": "SUPPORTED",
            "reason": "", "evidence_refs": []})


def test_probe_plan_round_trip_and_strict_fields():
    core, hs = _fresh()
    prediction = core.predict(0)
    plan = core.propose_probe(prediction.prediction_id)
    assert ProbePlan.from_dict(plan.to_dict()) == plan
    data = plan.to_dict()
    del data["stop_conditions"]
    with pytest.raises(AdaptiveValidationError):
        ProbePlan.from_dict(data)
    with pytest.raises(AdaptiveValidationError):
        ProbePlan.from_dict({**plan.to_dict(), "status": "BOGUS"})
    with pytest.raises(AdaptiveValidationError):
        ProbePlan.from_dict({**plan.to_dict(), "reversible": "yes"})


def test_repair_proposal_round_trip_and_strict_fields():
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    assert RepairProposal.from_dict(proposal.to_dict()) == proposal
    with pytest.raises(AdaptiveValidationError, match="can only be produced"):
        RepairProposal(repair_id="r", parent_hypothesis_id="p",
                       parent_version=1, patch={"0": {"x": 1.5}},
                       reason_error_cells=("e",), attribution_refs=("a",),
                       support_evidence_refs=("s",),
                       counterexample_evidence_refs=("c",),
                       temporal_holdout_refs=("t",),
                       environment_holdout_refs=("e",),
                       hard_negative_refs=("h",), status="VALIDATED")
    with pytest.raises(AdaptiveValidationError):
        RepairProposal.from_dict({**proposal.to_dict(), "patch": {}})
    with pytest.raises(AdaptiveValidationError):
        RepairProposal.from_dict({**proposal.to_dict(), "oops": 1})


def test_condition_and_goal_round_trip_and_strict_fields():
    condition = ConditionProposal(
        condition_id="c-1", source_kind=ConditionSourceKind.USER,
        claim="observe x", evidence_refs=("e1",),
        required_resources=("mem:1",))
    assert ConditionProposal.from_dict(condition.to_dict()) == condition
    with pytest.raises(AdaptiveValidationError):
        ConditionProposal.from_dict({**condition.to_dict(), "lease": 1})
    goal = GoalProposal(
        goal_id="g-1", proposer_kind=GoalProposerKind.USER,
        description="learn relation", stop_conditions=("done",))
    assert GoalProposal.from_dict(goal.to_dict()) == goal
    with pytest.raises(AdaptiveValidationError):
        GoalProposal.from_dict({**goal.to_dict(), "consciousness_claim": True})
    with pytest.raises(AdaptiveValidationError):
        GoalProposal.from_dict({**goal.to_dict(), "override_permissions": ["*"]})


def test_object_defensive_freezing_deep():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    plan = core.propose_probe(prediction.prediction_id)
    _, _, _, proposal = _run_repair_chain(core)
    state = core.read_state()
    goal = core.propose_goal(proposer_kind="USER", description="g",
                             stop_conditions=("done",))
    condition = core.propose_condition(source_kind="USER", claim="c",
                                       evidence_refs=("e",))
    # deep nested mapping proxies cannot be mutated from outside
    _assert_mapping_frozen(prediction.hypothesis_predictions)
    _assert_mapping_frozen(hs.beliefs)
    _assert_mapping_frozen(hs.members[0].parameters)
    _assert_mapping_frozen(hs.members[0].action_effect)
    _assert_mapping_frozen(state.values)
    _assert_mapping_frozen(plan.prior_beliefs)
    _assert_mapping_frozen(plan.predicted_outcomes_by_hypothesis)
    _assert_mapping_frozen(proposal.patch)
    with pytest.raises(TypeError):
        plan.stop_conditions[0] = "mutated"  # tuple is immutable
    with pytest.raises(dataclasses.FrozenInstanceError):
        field.cells[0].residual = 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        case.selected_layer = AttributionLayer.ACTION
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.reversible = False
    with pytest.raises(dataclasses.FrozenInstanceError):
        goal.description = "mutated"
    with pytest.raises(dataclasses.FrozenInstanceError):
        condition.claim = "mutated"
    # to_dict yields plain JSON values (no live frozen proxies escape)
    for obj in (state, hs, prediction, field, case, plan, proposal, goal,
                condition):
        assert isinstance(obj.to_dict(), dict)
        json.dumps(obj.to_dict())


def test_ledger_pair_rejected_single_sided_in_all_objects():
    with pytest.raises(AdaptiveValidationError, match="appear together"):
        _frame("f", 0, _DIM, ref="only-ref")
    with pytest.raises(AdaptiveValidationError, match="appear together"):
        _frame("f", 0, _DIM, sha=_SHA)
    with pytest.raises(AdaptiveValidationError, match="appear together"):
        ProbePlan(probe_id="p", prediction_id="pr", hypothesis_ids=("a", "b"),
                  chosen_action=0, predicted_outcomes_by_hypothesis={
                      "a": {"x": 1.0}, "b": {"x": 2.0}},
                  prior_beliefs={"a": 0.5, "b": 0.5},
                  expected_information_gain=0.0,
                  predicted_discrimination=1.0,
                  stop_conditions=("done",), ledger_event_ref="ref")


def test_non_finite_and_out_of_bounds_rejected_globally():
    with pytest.raises(AdaptiveValidationError, match="finite"):
        _frame("f", 0, {"x": float("nan")})
    with pytest.raises(AdaptiveValidationError, match="finite"):
        _frame("f", 0, {"x": float("inf")})
    with pytest.raises(AdaptiveValidationError, match="bounded finite"):
        _frame("f", 0, {"x": 1_000_000.1})
    with pytest.raises(AdaptiveValidationError, match="bounded finite"):
        _hyp("h", "l", {"0": {"x": 1_000_000.1}})
    with pytest.raises(AdaptiveValidationError):
        _frame("f", -1, _DIM)
    with pytest.raises(AdaptiveValidationError):
        _frame("", 0, _DIM)
    with pytest.raises(AdaptiveValidationError):
        _frame("f", 0, _DIM, stream="  ")
    with pytest.raises(AdaptiveValidationError):
        _hyp("h", "l", {"-1": _DIM})  # action key must be non-negative digits


def test_core_snapshot_round_trip_deterministic_continuation():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    proposal = core.propose_repair(prediction.prediction_id, case)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    validated = core.validate_repair(proposal.repair_id, support=support,
                                     counterexamples=counter,
                                     temporal_holdout=temporal,
                                     environment_holdout=env_holdout,
                                     hard_negatives=hard)
    assert validated.status is RepairStatus.VALIDATED
    core.apply_validated_candidate(proposal.repair_id)
    goal = core.propose_goal(proposer_kind="USER", description="learn",
                             stop_conditions=("done",),
                             resource_request=("gpu:1",))
    core.accept_goal(goal.goal_id)
    condition = core.propose_condition(
        source_kind="VERIFIER", claim="needs observation",
        evidence_refs=("e1",), required_resources=("mem:1",))
    core.accept_condition(condition.condition_id)

    snapshot = core.to_dict()
    encoded = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    restored = AdaptiveCore.from_dict(json.loads(encoded))
    assert restored.to_dict() == snapshot
    assert restored.revision == core.revision
    assert restored._ordinal == core._ordinal  # id continuation is identical
    assert restored.read_hypotheses().to_dict() == (
        core.read_hypotheses().to_dict())
    assert restored.read_probe() == core.read_probe()
    assert restored.read_repair() == core.read_repair()
    assert restored.read_goal() == core.read_goal()
    assert restored.read_condition() == core.read_condition()

    # deterministic continuation: identical next operations on both cores
    core.observe(_frame("f5", 5, {"x": 1.0, "y": 0.0}))
    restored.observe(_frame("f5", 5, {"x": 1.0, "y": 0.0}))
    assert core.predict(0).to_dict() == restored.predict(0).to_dict()
    assert core.to_dict() == restored.to_dict()
    n_goal = core.propose_goal(proposer_kind="USER", description="more",
                               stop_conditions=("ok",))
    r_goal = restored.propose_goal(proposer_kind="USER", description="more",
                                   stop_conditions=("ok",))
    assert n_goal.to_dict() == r_goal.to_dict()


def test_core_snapshot_rejects_bad_schema_and_version():
    core = AdaptiveCore()
    core.observe(_frame("f1", 0, _DIM))
    snapshot = core.to_dict()
    bad_schema = dict(snapshot)
    bad_schema["schema"] = "not-the-schema"
    with pytest.raises(AdaptiveValidationError, match="schema mismatch"):
        AdaptiveCore.from_dict(bad_schema)
    bad_version = dict(snapshot)
    bad_version["version"] = 2
    with pytest.raises(AdaptiveValidationError, match="version mismatch"):
        AdaptiveCore.from_dict(bad_version)
    with pytest.raises(AdaptiveValidationError, match="mapping"):
        AdaptiveCore.from_dict("not-a-mapping")
    with pytest.raises(AdaptiveValidationError, match="config"):
        AdaptiveCore.from_dict({**snapshot, "config": []})
    with pytest.raises(AdaptiveValidationError, match="config fields"):
        AdaptiveCore.from_dict({**snapshot, "config": {
            **snapshot["config"], "unexpected": True}})
    with pytest.raises(AdaptiveValidationError, match="snapshot fields"):
        AdaptiveCore.from_dict({**snapshot, "unexpected": True})


# ===========================================================================
# 2. continuous state
# ===========================================================================
def test_first_frame_complete_active_and_partial_unavailable_unresolved():
    core = AdaptiveCore()
    active = core.observe(_frame("f1", 0, _DIM, quality="COMPLETE"))
    assert active.status is StateStatus.ACTIVE
    assert active.revision == 0
    core2 = AdaptiveCore()
    partial = core2.observe(_frame("f1", 0, _DIM, quality="PARTIAL"))
    assert partial.status is StateStatus.UNRESOLVED
    core3 = AdaptiveCore()
    unavailable = core3.observe(_frame("f1", 0, _DIM, quality="UNAVAILABLE"))
    assert unavailable.status is StateStatus.UNRESOLVED
    for c in (core2, core3):
        record = c.predict(0)
        assert record.status is PredictionStatus.ABSTAIN
        assert record.hypothesis_predictions == {}
        assert record.chosen_hypothesis_id is None


def test_time_strictly_increasing_within_stream_environment():
    core = AdaptiveCore()
    core.observe(_frame("f1", 0, _DIM))
    core.observe(_frame("f2", 1, _DIM))
    state = core.observe(_frame("f3", 2, _DIM))
    assert state.time_index == 2
    assert [f["frame_id"] for f in core.to_dict()["frames"]] == [
        "f1", "f2", "f3"]


def test_cross_stream_environment_backwards_time_rejected_state_unchanged():
    core = AdaptiveCore()
    core.observe(_frame("f1", 0, _DIM))
    revision = core.revision
    # equal/backwards time and cross-stream/cross-environment observations
    # must be rejected without touching the public state or revision
    for label, bad in (
            ("env", _frame("f2", 1, _DIM, environment="env-2")),
            ("stream", _frame("f2", 1, _DIM, stream="s2")),
            ("non-increasing time", _frame("f2", 0, _DIM))):
        with pytest.raises(AdaptiveValidationError):
            core.observe(bad)
    # (negative time_index is already rejected at frame validation; a frame at
    # time <= current is the module's backwards-time boundary)
    assert core.revision == revision
    assert core.read_state().time_index == 0
    assert len(core.to_dict()["frames"]) == 1


def test_max_history_capacity_rejects_without_silent_eviction():
    core = AdaptiveCore(max_history=3)
    for t in range(3):
        core.observe(_frame(f"f{t}", t, _DIM))
    revision = core.revision
    with pytest.raises(AdaptiveValidationError, match="capacity exceeded"):
        core.observe(_frame("f3", 3, _DIM))
    assert core.revision == revision
    assert len(core.to_dict()["frames"]) == 3
    assert core.read_state().time_index == 2
    assert [f["frame_id"] for f in core.to_dict()["frames"]] == [
        "f0", "f1", "f2"]


def test_duplicate_frame_id_rejected_without_public_state_change():
    core = AdaptiveCore(max_history=2)
    core.observe(_frame("f0", 0, _DIM))
    core.observe(_frame("f1", 1, _DIM))
    before = core.to_dict()
    with pytest.raises(AdaptiveValidationError, match="frame_id already exists"):
        core.observe(_frame("f0", 2, _DIM))
    assert core.to_dict() == before


def test_max_hypotheses_capacity_rejects_with_clean_message():
    with pytest.raises(AdaptiveValidationError):
        AdaptiveCore(max_history=0)
    with pytest.raises(AdaptiveValidationError):
        AdaptiveCore(max_history=1025)
    with pytest.raises(AdaptiveValidationError):
        AdaptiveCore(max_hypotheses=1)
    with pytest.raises(AdaptiveValidationError):
        AdaptiveCore(max_hypotheses=65)
    core = AdaptiveCore(max_hypotheses=2)
    core.observe(_frame("f1", 0, _DIM))
    h1 = _hyp("hyp-A", "la", {"0": {"x": 1.0}, "1": {"x": 0.0}})
    h2 = _hyp("hyp-B", "lb", {"0": {"x": 2.0}, "1": {"x": 0.0}})
    h3 = _hyp("hyp-C", "lc", {"0": {"x": 3.0}, "1": {"x": 0.0}})
    oversized = HypothesisSet(set_id="s", members=(h1, h2, h3),
                              beliefs={"hyp-A": 0.5, "hyp-B": 0.25,
                                       "hyp-C": 0.25})
    with pytest.raises(AdaptiveValidationError, match="max_hypotheses"):
        core.install_hypothesis_set(oversized)
    assert core.read_hypotheses() is None


def test_predict_requires_state_and_hypothesis_set():
    core = AdaptiveCore()
    with pytest.raises(AdaptiveValidationError, match="no state observed"):
        core.predict(0)
    core.observe(_frame("f1", 0, _DIM))
    with pytest.raises(AdaptiveValidationError, match="no hypothesis set"):
        core.predict(0)
    core.install_hypothesis_set(_competing_set())
    with pytest.raises(AdaptiveValidationError, match="current state's frame"):
        core.predict(0, frame_id="bogus")


# ===========================================================================
# 3. competing hypotheses
# ===========================================================================
def test_two_competing_hypotheses_install_and_predict_all_members():
    core, hs = _fresh()
    assert len(hs.members) == 2
    assert hs.actions == (0, 1)
    prediction = core.predict(0)
    assert set(prediction.hypothesis_predictions) == {"hyp-A", "hyp-B"}
    assert dict(prediction.hypothesis_predictions["hyp-A"]) == {
        "x": 1.0, "y": 0.0}
    assert dict(prediction.hypothesis_predictions["hyp-B"]) == {
        "x": 2.0, "y": 0.0}


def test_hypothesis_set_rejects_duplicate_ids_and_identical_parameters():
    h1, h2 = _competing_pair()
    beliefs = _competing_set().beliefs
    dup = (_hyp("hyp-A", "line-A", h1.action_effect),
           _hyp("hyp-A", "line-B", h2.action_effect))
    with pytest.raises(AdaptiveValidationError, match="unique"):
        HypothesisSet(set_id="s", members=dup, beliefs=beliefs)
    same = (_hyp("hyp-A", "line-A", h1.action_effect),
            _hyp("hyp-B", "line-B", h1.action_effect))
    with pytest.raises(AdaptiveValidationError, match="genuinely differ"):
        HypothesisSet(set_id="s", members=same, beliefs=beliefs)


def test_hypothesis_set_rejects_different_action_domains():
    h1, h2 = _competing_pair()
    narrow = _hyp("hyp-B", "line-B", {"0": {"x": 2.0}})
    with pytest.raises(AdaptiveValidationError, match="same action domain"):
        HypothesisSet(set_id="s", members=(h1, narrow),
                      beliefs=_competing_set().beliefs)


def test_hypothesis_set_rejects_nondiscriminating_pair():
    # parameters genuinely differ (extra parameterized dim with zero effect)
    # but no action or zero-input probe can separate the two predictions.
    left = _hyp("hyp-A", "l", {"0": {"x": 1.0, "y": 0.0, "z": 0.0}})
    right = _hyp("hyp-B", "m", {"0": {"x": 1.0, "y": 0.0}})
    with pytest.raises(AdaptiveValidationError,
                       match="no deterministic probe input/action"):
        HypothesisSet(set_id="s", members=(left, right),
                      beliefs={"hyp-A": 0.5, "hyp-B": 0.5})


def test_hypothesis_set_rejects_published_rejected_quarantined_members():
    h1, h2 = _competing_pair()
    for status in (HypothesisStatus.PUBLISHED, HypothesisStatus.REJECTED,
                   HypothesisStatus.QUARANTINED):
        banned = dataclasses.replace(h1, status=status)
        with pytest.raises(AdaptiveValidationError, match="PUBLISHED/REJECTED"):
            HypothesisSet(set_id="s", members=(banned, h2),
                          beliefs={"hyp-A": 0.5, "hyp-B": 0.5})
    # the install funnel (accepting a strict mapping) applies the same gate
    core = AdaptiveCore()
    core.observe(_frame("f1", 0, _DIM))
    published = _hyp("hyp-A", "line-A", {"0": {"x": 1.0}}, status="PUBLISHED")
    with pytest.raises(AdaptiveValidationError, match="CANDIDATE or SHADOW"):
        core.install_hypothesis_set(
            {"set_id": "s", "members": [published.to_dict(), h2.to_dict()],
             "beliefs": {"hyp-A": 0.5, "hyp-B": 0.5},
             "competition_revision": 0})
    assert core.read_hypotheses() is None


def test_hypothesis_set_requires_at_least_two_members():
    single = _hyp("hyp-A", "l", {"0": {"x": 1.0}})
    with pytest.raises(AdaptiveValidationError, match="at least 2"):
        HypothesisSet(set_id="s", members=(single,),
                      beliefs={"hyp-A": 1.0})
    core = AdaptiveCore()
    core.observe(_frame("f1", 0, _DIM))
    with pytest.raises(AdaptiveValidationError):
        core.install_hypothesis_set(
            {"set_id": "s", "members": [single.to_dict()],
             "beliefs": {"hyp-A": 1.0}})


def test_hypothesis_set_rejects_bad_beliefs_coverage_negative_sum():
    h1, h2 = _competing_pair()
    with pytest.raises(AdaptiveValidationError, match="cover every"):
        HypothesisSet(set_id="s", members=(h1, h2),
                      beliefs={"hyp-A": 1.0})
    with pytest.raises(AdaptiveValidationError, match="non-negative"):
        HypothesisSet(set_id="s", members=(h1, h2),
                      beliefs={"hyp-A": 1.1, "hyp-B": -0.1})
    with pytest.raises(AdaptiveValidationError, match="must sum to 1"):
        HypothesisSet(set_id="s", members=(h1, h2),
                      beliefs={"hyp-A": 0.7, "hyp-B": 0.4})


def test_prediction_record_keeps_all_hypothesis_predictions():
    core, hs = _fresh()
    prediction = core.predict(0)
    assert len(prediction.hypothesis_predictions) == 2
    assert prediction.hypothesis_predictions["hyp-B"] != (
        prediction.hypothesis_predictions["hyp-A"])
    snapshot = json.loads(json.dumps(prediction.to_dict()))
    assert set(snapshot["hypothesis_predictions"]) == {"hyp-A", "hyp-B"}


def test_chosen_hypothesis_tie_break_is_deterministic():
    h1, h2 = _competing_pair()
    hs = HypothesisSet(set_id="s", members=(h1, h2),
                       beliefs={"hyp-A": 0.5, "hyp-B": 0.5})
    core = AdaptiveCore(core_id="core-tie")
    core.observe(_frame("f1", 0, _DIM))
    core.install_hypothesis_set(hs)
    p1 = core.predict(0)
    p2 = core.predict(1)
    expected = max(("hyp-A", "hyp-B"),
                   key=lambda hid: (hs.beliefs[hid], hid))
    assert p1.chosen_hypothesis_id == expected == p2.chosen_hypothesis_id
    assert core.predict(0).chosen_hypothesis_id == p1.chosen_hypothesis_id


# ===========================================================================
# 4. error field
# ===========================================================================
def test_error_cell_per_dimension_fields_total_derived_and_resolved():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    assert field.alignment_status is FieldAlignment.ALIGNED
    assert len(field.cells) == 2
    by_dim = {c.dimension: c for c in field.cells}
    cell = by_dim["x"]
    assert cell.time_index == 1
    assert cell.environment_id == "env-1"
    assert cell.relation_id == "0:x"
    assert cell.alignment is Alignment.ALIGNED
    assert cell.predicted == 1.0
    assert cell.observed == 1.5
    assert cell.residual == 0.5
    assert cell.absolute_residual == 0.5
    assert by_dim["y"].residual == 0.0 and by_dim["y"].absolute_residual == 0.0
    assert field.total_absolute_residual == (
        sum(c.absolute_residual for c in field.cells))
    # only the x dimension carries the residual; total is a derived summary
    assert (field.total_absolute_residual
            == cell.absolute_residual + by_dim["y"].absolute_residual)
    assert (core.read_prediction(prediction.prediction_id).status
            is PredictionStatus.RESOLVED)


def test_error_partial_quality_missing_cells_unresolved_no_learning():
    core, hs = _fresh()
    prediction = core.predict(0)
    before = dict(core.read_hypotheses().beliefs)
    field = core.compute_error(
        prediction.prediction_id,
        _frame("f1", 1, {"x": 1.5, "y": 0.0}, quality="PARTIAL"))
    assert field.alignment_status is FieldAlignment.MISSING
    assert all(c.alignment is Alignment.MISSING for c in field.cells)
    assert (core.read_prediction(prediction.prediction_id).status
            is PredictionStatus.UNRESOLVED)
    assert dict(core.read_hypotheses().beliefs) == before
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    with pytest.raises(AdaptiveValidationError):
        core.propose_repair(prediction.prediction_id, case)
    assert core.read_repair() == ()


def test_error_wrong_time_environment_stream_classification():
    core, hs = _fresh()
    prediction = core.predict(0)
    wrong_time = core.compute_error(
        prediction.prediction_id,
        _ledger_frame(9, {"x": 1.5, "y": 0.0}))
    assert wrong_time.alignment_status is FieldAlignment.MISSING
    assert (core.read_prediction(prediction.prediction_id).status
            is PredictionStatus.UNRESOLVED)
    prediction = core.predict(0)
    wrong_env = core.compute_error(
        prediction.prediction_id,
        _ledger_frame(1, {"x": 1.5, "y": 0.0}, environment="env-9"))
    assert wrong_env.alignment_status is FieldAlignment.MISALIGNED
    prediction = core.predict(0)
    wrong_stream = core.compute_error(
        prediction.prediction_id,
        _ledger_frame(1, {"x": 1.5, "y": 0.0}, stream="s9"))
    assert wrong_stream.alignment_status is FieldAlignment.MISALIGNED
    assert dict(core.read_hypotheses().beliefs) == dict(hs.beliefs)
    # misaligned observations can never be promoted into a repair (even when
    # the explicit attribution flags resolve the case)
    for pid in (wrong_time.prediction_id, wrong_env.prediction_id,
                wrong_stream.prediction_id):
        case = core.attribute(pid, core.read_error(pid),
                              _unique_prediction_evidence())
        assert case.status is AttributionStatus.RESOLVED
        with pytest.raises(AdaptiveValidationError):
            core.propose_repair(pid, case)


def test_error_missing_observed_or_predicted_dimension_missing_cell():
    core, hs = _fresh()
    prediction = core.predict(0)
    extra = _ledger_frame(1, {"x": 1.5, "y": 0.0, "z": 4.0})
    field = core.compute_error(prediction.prediction_id, extra)
    assert field.alignment_status is FieldAlignment.MIXED
    seen = {(c.dimension, c.alignment.value) for c in field.cells}
    assert ("x", "ALIGNED") in seen
    assert ("y", "ALIGNED") in seen
    assert ("z", "MISSING") in seen
    assert (core.read_prediction(prediction.prediction_id).status
            is PredictionStatus.UNRESOLVED)
    # reverse: the observed frame omits a predicted dimension
    prediction = core.predict(0)
    field2 = core.compute_error(prediction.prediction_id,
                                _ledger_frame(1, {"x": 1.5}))
    seen2 = {(c.dimension, c.alignment.value) for c in field2.cells}
    assert ("x", "ALIGNED") in seen2
    assert ("y", "MISSING") in seen2


def test_error_abstain_prediction_rejected():
    core = AdaptiveCore()
    core.observe(_frame("f1", 0, _DIM, quality="PARTIAL"))
    record = core.predict(0)
    assert record.status is PredictionStatus.ABSTAIN
    with pytest.raises(AdaptiveValidationError, match="ABSTAIN"):
        core.compute_error(record.prediction_id, _frame("f2", 1, _DIM))
    with pytest.raises(AdaptiveValidationError, match="ABSTAIN"):
        core.propose_probe(record.prediction_id)


def test_error_unknown_or_settled_prediction_rejected():
    core, hs = _fresh()
    prediction = core.predict(0)
    with pytest.raises(AdaptiveValidationError, match="unknown prediction_id"):
        core.compute_error("does-not-exist", _frame("f2", 1, _DIM))
    core.compute_error(prediction.prediction_id,
                       _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    with pytest.raises(AdaptiveValidationError, match="already settled"):
        core.compute_error(prediction.prediction_id,
                           _ledger_frame(2, {"x": 1.5, "y": 0.0}))


# ===========================================================================
# 5. attribution
# ===========================================================================
def test_attribution_unique_prediction_supported_resolved():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    assert case.status is AttributionStatus.RESOLVED
    assert case.selected_layer is AttributionLayer.PREDICTION
    assert case.evidence_complete is True
    assert {c.layer.value for c in case.candidates} == {
        "OBSERVATION", "REPRESENTATION", "PREDICTION", "ACTION"}
    supported = [c for c in case.candidates
                 if c.status is AttributionCandidateStatus.SUPPORTED]
    assert len(supported) == 1
    assert supported[0].layer is AttributionLayer.PREDICTION
    assert supported[0].evidence_refs


def test_attribution_missing_flag_unresolved_no_selected_layer():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    for evidence in ({}, {"observation_quality": "COMPLETE"},
                     {"action_confirmed": True}):
        case = core.attribute(prediction.prediction_id, field, evidence)
        assert case.status is AttributionStatus.UNRESOLVED
        assert case.selected_layer is None
        assert case.evidence_complete is False


def test_attribution_multiple_supported_unresolved():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    evidence = {"observation_quality": "PARTIAL",
                "representation_consistent": False,
                "prediction_disagreement": True,
                "action_confirmed": False}
    case = core.attribute(prediction.prediction_id, field, evidence)
    assert case.status is AttributionStatus.UNRESOLVED
    assert case.selected_layer is None


def test_attribution_rejects_unknown_key_bad_quality_non_bool():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    with pytest.raises(AdaptiveValidationError, match="unsupported keys"):
        core.attribute(prediction.prediction_id, field, {"warp": 1})
    with pytest.raises(AdaptiveValidationError,
                       match="outside its value domain"):
        core.attribute(prediction.prediction_id, field,
                       {"observation_quality": "BOGUS"})
    with pytest.raises(AdaptiveValidationError, match="bool"):
        core.attribute(prediction.prediction_id, field,
                       {"representation_consistent": "yes"})
    with pytest.raises(AdaptiveValidationError, match="does not match"):
        other, _ = _fresh(core_id="core-other")
        other_prediction = other.predict(0)
        other_field = other.compute_error(
            other_prediction.prediction_id,
            _ledger_frame(1, {"x": 9.0, "y": 0.0}))
        core.attribute(prediction.prediction_id, other_field,
                       _unique_prediction_evidence())


def test_attribution_does_not_read_hidden_truth():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    # The aligned field secretly encodes observed x=1.5 and residual 0.5, but
    # attribution must not introspect error content: all-flags-exclude stays
    # UNRESOLVED.
    contradictory = {"observation_quality": "COMPLETE",
                     "representation_consistent": True,
                     "prediction_disagreement": False,
                     "action_confirmed": True}
    case = core.attribute(prediction.prediction_id, field, contradictory)
    assert case.status is AttributionStatus.UNRESOLVED
    assert case.selected_layer is None
    # A zero-residual aligned field with the same flags gives the same result:
    # only the explicit flags matter, never the hidden observed values.
    core.observe(_frame("f2", 1, {"x": 1.0, "y": 0.0}))
    prediction2 = core.predict(0)
    field2 = core.compute_error(prediction2.prediction_id,
                                _ledger_frame(2, {"x": 1.0, "y": 0.0}))
    case2 = core.attribute(prediction2.prediction_id, field2,
                           _unique_prediction_evidence())
    assert case2.status is AttributionStatus.RESOLVED
    assert case2.selected_layer is AttributionLayer.PREDICTION


def test_attribution_case_construction_consistency_invariants():
    def candidates(obs="UNRESOLVED", rep="UNRESOLVED", pred="UNRESOLVED",
                   act="UNRESOLVED"):
        return (AttributionCandidate(
                    layer=AttributionLayer.OBSERVATION,
                    status=AttributionCandidateStatus(obs),
                    reason="obs",
                    evidence_refs=("e",) if obs != "UNRESOLVED" else ()),
                AttributionCandidate(
                    layer=AttributionLayer.REPRESENTATION,
                    status=AttributionCandidateStatus(rep),
                    reason="rep",
                    evidence_refs=("e",) if rep != "UNRESOLVED" else ()),
                AttributionCandidate(
                    layer=AttributionLayer.PREDICTION,
                    status=AttributionCandidateStatus(pred),
                    reason="pred",
                    evidence_refs=("e",) if pred != "UNRESOLVED" else ()),
                AttributionCandidate(
                    layer=AttributionLayer.ACTION,
                    status=AttributionCandidateStatus(act),
                    reason="act",
                    evidence_refs=("e",) if act != "UNRESOLVED" else ()))
    with pytest.raises(AdaptiveValidationError, match="exactly one candidate"):
        AttributionCase("p", candidates()[:3])
    dup = list(candidates())
    dup[1] = dataclasses.replace(dup[1],
                                 layer=AttributionLayer.OBSERVATION)
    with pytest.raises(AdaptiveValidationError):
        AttributionCase("p", tuple(dup))
    with pytest.raises(AdaptiveValidationError, match="require evidence refs"):
        AttributionCandidate(layer=AttributionLayer.OBSERVATION,
                             status=AttributionCandidateStatus.SUPPORTED,
                             reason="no evidence", evidence_refs=())
    # Consistency is enforced for status and evidence_complete (both validated
    # before the derived overwrite)...
    with pytest.raises(AdaptiveValidationError,
                       match="attribution status is inconsistent"):
        AttributionCase("p", candidates(), selected_layer=None,
                        status=AttributionStatus.RESOLVED)
    with pytest.raises(AdaptiveValidationError,
                       match="evidence_complete must equal"):
        AttributionCase("p", candidates(), evidence_complete=True)
    # An explicit selected layer must match the deterministic candidate
    # derivation; None remains the request-to-derive sentinel.
    with pytest.raises(AdaptiveValidationError,
                       match="selected_layer is inconsistent"):
        AttributionCase(
            "p", candidates(obs="EXCLUDED", rep="EXCLUDED",
                            pred="SUPPORTED", act="EXCLUDED"),
            selected_layer="ACTION")
    resolved = AttributionCase(
        "p",
        candidates(obs="EXCLUDED", rep="EXCLUDED", pred="SUPPORTED",
                   act="EXCLUDED"))
    assert resolved.status is AttributionStatus.RESOLVED
    assert (resolved.selected_layer is AttributionLayer.PREDICTION
            and resolved.evidence_complete is True)
    assert AttributionCase.from_dict(resolved.to_dict()) == resolved


# ===========================================================================
# 6. probe
# ===========================================================================
def test_propose_probe_proposed_no_execution_no_belief_change():
    core, hs = _fresh()
    prediction = core.predict(0)
    before_hypotheses = core.read_hypotheses().to_dict()
    frames_before = core.to_dict()["frames"]
    plan = core.propose_probe(prediction.prediction_id)
    assert plan.status is ProbeStatus.PROPOSED
    assert core.read_hypotheses().to_dict() == before_hypotheses
    assert core.to_dict()["frames"] == frames_before
    assert all(p.status is ProbeStatus.PROPOSED for p in core.read_probe())


def test_propose_probe_chooses_max_discrimination_tie_lowest_action():
    core, hs = _fresh()
    prediction = core.predict(0)
    plan = core.propose_probe(prediction.prediction_id)
    # action0 discrimination |1-2|=1 on x; action1 |1-2|=1 on y -> tie -> 0
    assert plan.chosen_action == 0
    assert plan.predicted_discrimination == 1.0
    assert set(plan.hypothesis_ids) == {"hyp-A", "hyp-B"}
    assert plan.predicted_outcomes_by_hypothesis["hyp-A"] == (
        {"x": 1.0, "y": 0.0})
    assert plan.predicted_outcomes_by_hypothesis["hyp-B"] == (
        {"x": 2.0, "y": 0.0})
    assert plan.stop_conditions == ("complete_outcome_observed",)
    assert plan.reversible is True


def test_information_gain_merges_hypotheses_with_same_observable_outcome():
    prior = {"a": 0.5, "b": 0.25, "c": 0.25}
    outcomes = {"a": {"x": 1.0}, "b": {"x": 1.0}, "c": {"x": 2.0}}
    expected = _independent_expected_information_gain(prior, outcomes)
    assert math.isclose(
        adaptive_module._expected_information_gain(prior, outcomes),
        expected, rel_tol=0.0, abs_tol=1e-12)
    assert expected < _shannon(prior)


def test_probe_ig_matches_independent_entropy_formula_only():
    core, hs = _fresh()
    prediction = core.predict(0)
    plan = core.propose_probe(prediction.prediction_id)
    independent = _independent_expected_information_gain(
        dict(plan.prior_beliefs), plan.predicted_outcomes_by_hypothesis)
    assert math.isclose(plan.expected_information_gain, independent,
                        rel_tol=0.0, abs_tol=1e-12)
    # the field set is frozen and carries no count / wall time / reward proxy
    assert set(plan.to_dict()) == {
        "probe_id", "prediction_id", "hypothesis_ids", "chosen_action",
        "predicted_outcomes_by_hypothesis", "prior_beliefs",
        "expected_information_gain", "predicted_discrimination",
        "stop_conditions", "status", "ledger_event_ref",
        "ledger_event_sha256", "reversible"}
    # identical priors/outcomes on a second independent prediction produce the
    # same information gain: attempts/ordinals carry no weight
    core.observe(_frame("f2", 1, {"x": 0.0, "y": 0.0}))
    prediction2 = core.predict(0)
    plan2 = core.propose_probe(prediction2.prediction_id)
    assert plan2.expected_information_gain == plan.expected_information_gain


def test_propose_probe_requires_set_open_prediction_and_rejects_unknown():
    core = AdaptiveCore()
    core.observe(_frame("f1", 0, _DIM))
    with pytest.raises(AdaptiveValidationError, match="unknown prediction_id"):
        core.propose_probe("absent")
    core.install_hypothesis_set(_competing_set())
    prediction = core.predict(0)
    assert (core.propose_probe(prediction.prediction_id).status
            is ProbeStatus.PROPOSED)
    # probe plans with discrimination 0 must never be constructible
    with pytest.raises(AdaptiveValidationError, match="> 0"):
        ProbePlan(probe_id="p", prediction_id="pr",
                  hypothesis_ids=("a", "b"), chosen_action=0,
                  predicted_outcomes_by_hypothesis={
                      "a": {"x": 1.0}, "b": {"x": 1.0}},
                  prior_beliefs={"a": 0.5, "b": 0.5},
                  expected_information_gain=0.0,
                  predicted_discrimination=0.0,
                  stop_conditions=("done",))


def test_probe_plan_strict_validation_stop_conditions_reversible_ref():
    base = dict(probe_id="p", prediction_id="pr",
                hypothesis_ids=("a", "b"), chosen_action=0,
                predicted_outcomes_by_hypothesis={
                    "a": {"x": 1.0}, "b": {"x": 2.0}},
                prior_beliefs={"a": 0.5, "b": 0.5},
                expected_information_gain=0.6931471805599453,
                predicted_discrimination=1.0,
                stop_conditions=("done",))
    with pytest.raises(AdaptiveValidationError, match="stop_conditions"):
        ProbePlan(**{**base, "stop_conditions": ()})
    with pytest.raises(AdaptiveValidationError, match="bool"):
        ProbePlan(**{**base, "stop_conditions": ("done",), "reversible": "no"})
    with pytest.raises(AdaptiveValidationError, match="inconsistent"):
        ProbePlan(**{**base, "stop_conditions": ("done",),
                     "expected_information_gain": 0.0})
    with pytest.raises(AdaptiveValidationError, match="inconsistent"):
        ProbePlan(**{**base, "stop_conditions": ("done",),
                     "predicted_discrimination": 0.5})
    with pytest.raises(AdaptiveValidationError, match="at least two"):
        ProbePlan(**{**base, "hypothesis_ids": ("a",),
                     "prior_beliefs": {"a": 1.0}})


def test_settle_probe_aligned_updates_beliefs_revision_and_is_settled():
    core, hs = _fresh()
    prediction = core.predict(0)
    plan = core.propose_probe(prediction.prediction_id)
    observed = _ledger_frame(1, {"x": 1.0, "y": 0.0})
    settled = core.settle_probe(plan.probe_id, observed, "ledger-2", _SHA)
    assert settled.status is ProbeStatus.SETTLED
    assert settled.ledger_event_ref == "ledger-2"
    assert settled.ledger_event_sha256 == _SHA
    new_beliefs = dict(core.read_hypotheses().beliefs)
    assert new_beliefs["hyp-A"] == 1.0
    assert new_beliefs["hyp-B"] == 0.0
    assert core.read_hypotheses().competition_revision == 1
    assert sum(new_beliefs.values()) == 1.0


def test_settle_probe_no_match_or_wrong_alignment_unresolved_beliefs_unchanged():
    core, hs = _fresh()
    before = core.read_hypotheses()
    cases = [
        _ledger_frame(5, {"x": 1.0, "y": 0.0}),            # wrong time
        _ledger_frame(1, {"x": 1.0, "y": 0.0},
                      environment="env-9"),                # wrong env
        _ledger_frame(1, {"x": 1.0, "y": 0.0}, stream="s9"),  # wrong stream
        _frame("f1", 1, {"x": 1.0, "y": 0.0}, quality="PARTIAL"),  # quality
        _ledger_frame(1, {"x": 5.0, "y": 5.0}),            # no outcome match
    ]
    for observed in cases:
        prediction = core.predict(0)
        plan = core.propose_probe(prediction.prediction_id)
        settled = core.settle_probe(plan.probe_id, observed,
                                    "ledger-w", _SHA)
        assert settled.status is ProbeStatus.UNRESOLVED
        assert dict(core.read_hypotheses().beliefs) == dict(before.beliefs)
        assert core.read_hypotheses().competition_revision == 0
        assert core.read_hypotheses() is before


def test_settle_probe_ledger_required_and_invalid_rejected():
    core, hs = _fresh()
    prediction = core.predict(0)
    plan = core.propose_probe(prediction.prediction_id)
    observed = _ledger_frame(1, {"x": 1.0, "y": 0.0})
    with pytest.raises(AdaptiveValidationError, match="appear together"):
        core.settle_probe(plan.probe_id, observed, "ledger-2", None)
    with pytest.raises(AdaptiveValidationError, match="SHA-256"):
        core.settle_probe(plan.probe_id, observed, "ledger-2", "zz")
    with pytest.raises(AdaptiveValidationError,
                       match="complete ledger_event_ref"):
        core.settle_probe(plan.probe_id, observed, None, None)
    with pytest.raises(AdaptiveValidationError, match="unknown probe_id"):
        core.settle_probe("missing", observed, "ledger-2", _SHA)


def test_settle_probe_no_dispatch_no_publish_parents_unchanged():
    core, hs = _fresh()
    history = {m.hypothesis_id: m.to_dict() for m in hs.members}
    prediction = core.predict(0)
    plan = core.propose_probe(prediction.prediction_id)
    frames_before = core.to_dict()["frames"]
    core.settle_probe(plan.probe_id,
                      _ledger_frame(1, {"x": 1.0, "y": 0.0}),
                      "ledger-2", _SHA)
    assert core.to_dict()["frames"] == frames_before
    for member in core.read_hypotheses().members:
        assert member.status in (HypothesisStatus.CANDIDATE,
                                 HypothesisStatus.SHADOW)
        assert member.to_dict() == history[member.hypothesis_id]
    assert "PUBLISHED" not in json.dumps(core.to_dict())
    assert "EXECUTED" not in json.dumps(core.to_dict())
    assert all(p.status in (ProbeStatus.PROPOSED, ProbeStatus.SETTLED,
                            ProbeStatus.UNRESOLVED)
               for p in core.read_probe())


# ===========================================================================
# 7. local repair
# ===========================================================================
def test_propose_repair_requires_resolved_attribution_ledger_aligned():
    core, hs = _fresh()
    prediction = core.predict(0)
    # missing ledger pair -> diagnostic-only error, repair must be rejected
    field = core.compute_error(prediction.prediction_id,
                               _frame("f1", 1, {"x": 1.5, "y": 0.0}))
    assert field.alignment_status is FieldAlignment.ALIGNED
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    with pytest.raises(AdaptiveValidationError, match="ledger"):
        core.propose_repair(prediction.prediction_id, case)
    # misaligned error -> prediction UNRESOLVED -> repair rejected
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(9, {"x": 1.5, "y": 0.0}))
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    with pytest.raises(AdaptiveValidationError, match="RESOLVED prediction"):
        core.propose_repair(prediction.prediction_id, case)
    assert core.read_repair() == ()


def test_propose_repair_requires_stored_attribution_result():
    core, _ = _fresh()
    prediction, field, stored, _ = _run_repair_chain(core)
    forged_candidate = dataclasses.replace(
        stored.candidates[2], reason="caller-forged attribution")
    forged = dataclasses.replace(
        stored, candidates=tuple(
            forged_candidate if i == 2 else candidate
            for i, candidate in enumerate(stored.candidates)))
    with pytest.raises(AdaptiveValidationError, match="stored attribute result"):
        core.propose_repair(prediction.prediction_id, forged)


def test_propose_repair_minimal_patch_only_responsible_relation():
    core, hs = _fresh()
    prediction, field, case, proposal = _run_repair_chain(core)
    assert proposal.status is RepairStatus.PROPOSED
    assert proposal.patch == {"0": {"x": 1.5}}
    assert proposal.parent_hypothesis_id == "hyp-A"
    assert proposal.parent_version == 1
    assert proposal.candidate_version == 2
    assert proposal.reason_error_cells
    assert any("0:x" in r for r in proposal.reason_error_cells)
    assert proposal.attribution_refs == (
        "attribution_case:" + prediction.prediction_id,)
    assert "outcome:ledger:ledger-1" in proposal.support_evidence_refs
    assert "outcome:sha256:" in proposal.support_evidence_refs[1]
    assert proposal.counterexample_evidence_refs == (
        "pending:counterexamples:" + prediction.prediction_id,)
    # patch changes exactly the responsible action/dimension
    assert core.read_hypotheses().member("hyp-A").action_effect["0"]["x"] == 1.0
    assert "y" not in proposal.patch["0"]


def test_propose_repair_no_disagreement_rejected():
    core, hs = _fresh(agree0=True)
    prediction = core.predict(0)
    assert prediction.hypothesis_predictions["hyp-A"] == (
        prediction.hypothesis_predictions["hyp-B"])
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.0, "y": 0.0}))
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    with pytest.raises(AdaptiveValidationError,
                       match="no interpretable prediction disagreement"):
        core.propose_repair(prediction.prediction_id, case)
    assert core.read_repair() == ()


def test_propose_repair_noop_patch_rejected():
    core, hs = _fresh()
    prediction = core.predict(0)
    # hyp-A predicts exactly the observed outcome: a repair changes nothing
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.0, "y": 0.0}))
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    with pytest.raises(AdaptiveValidationError, match="no-op repair"):
        core.propose_repair(prediction.prediction_id, case)


def test_propose_repair_action_unconfirmed_and_multicause_rejected():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    unconfirmed = {"observation_quality": "COMPLETE",
                   "representation_consistent": True,
                   "prediction_disagreement": False,
                   "action_confirmed": False}
    case = core.attribute(prediction.prediction_id, field, unconfirmed)
    assert case.status is AttributionStatus.RESOLVED
    assert case.selected_layer is AttributionLayer.ACTION
    with pytest.raises(AdaptiveValidationError,
                       match="unique SUPPORTED layer is PREDICTION"):
        core.propose_repair(prediction.prediction_id, case)
    multicause = {"observation_quality": "PARTIAL",
                  "representation_consistent": True,
                  "prediction_disagreement": True,
                  "action_confirmed": True}
    case = core.attribute(prediction.prediction_id, field, multicause)
    assert case.selected_layer is None
    with pytest.raises(AdaptiveValidationError):
        core.propose_repair(prediction.prediction_id, case)
    assert core.read_repair() == ()


def test_propose_repair_preserves_failed_samples_and_parents():
    core, hs = _fresh()
    parent_before = core.read_hypotheses().member("hyp-A").to_dict()
    set_before = core.read_hypotheses().to_dict()
    prediction, field, case, proposal = _run_repair_chain(core)
    assert core.read_repair(proposal.repair_id).status is RepairStatus.PROPOSED
    assert core.read_hypotheses().to_dict() == set_before
    assert (core.read_hypotheses().member("hyp-A").to_dict()
            == parent_before)
    assert [e.prediction_id for e in core.read_error()] == [
        field.prediction_id]
    assert len(core.to_dict()["frames"]) == 1


# ===========================================================================
# 8. holdout / validation
# ===========================================================================
def test_validate_repair_validated_never_published():
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    assert RepairStatus.__members__.get("PUBLISHED") is None
    validated = core.validate_repair(
        proposal.repair_id, support=support, counterexamples=counter,
        temporal_holdout=temporal, environment_holdout=env_holdout,
        hard_negatives=hard)
    assert validated.status is RepairStatus.VALIDATED
    assert validated.support_evidence_refs[0] == "outcome:ledger:ledger-1"
    assert "outcome:sha256:" + _SHA in validated.support_evidence_refs
    assert {"sup-1", "sup-2"} <= set(validated.support_evidence_refs)
    assert "cnt-1" in validated.counterexample_evidence_refs
    assert "tmp-1" in validated.temporal_holdout_refs
    assert "env-1" in validated.environment_holdout_refs
    assert "hrd-1" in validated.hard_negative_refs
    assert RepairProposal.from_dict(validated.to_dict()) == validated
    # validation never touches the installed hypotheses
    assert core.read_hypotheses().to_dict() == hs.to_dict()
    assert all(m.status in (HypothesisStatus.CANDIDATE, HypothesisStatus.SHADOW)
               for m in core.read_hypotheses().members)


def test_validate_repair_rejects_empty_or_malformed_groups():
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    good = _valid_evidence_groups()
    names = ("support", "counterexamples", "temporal_holdout",
             "environment_holdout", "hard_negatives")
    for index in range(5):
        groups = [list(g) for g in good]
        groups[index] = []
        with pytest.raises(AdaptiveValidationError,
                           match="must be a non-empty sequence"):
            core.validate_repair(proposal.repair_id, **dict(
                zip(names, groups)))

    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    support[0] = {"stream_id": "s1", "time_index": 101,
                  "environment_id": "env-1", "evidence_ref": "x", "action": 0,
                  "old_prediction": {"x": 1.0},
                  "new_prediction": {"x": 1.5}}
    with pytest.raises(AdaptiveValidationError, match="observed or expected"):
        core.validate_repair(proposal.repair_id, support=support,
                             counterexamples=counter,
                             temporal_holdout=temporal,
                             environment_holdout=env_holdout,
                             hard_negatives=hard)

    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    support[0] = dict(support[0])
    support[0]["model_output"] = "not a fact"
    with pytest.raises(AdaptiveValidationError, match="unsupported fields"):
        core.validate_repair(proposal.repair_id, support=support,
                             counterexamples=counter,
                             temporal_holdout=temporal,
                             environment_holdout=env_holdout,
                             hard_negatives=hard)

    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    support[0] = dict(support[0])
    support[0]["expected"] = {"x": 7.0, "y": 0.0}
    with pytest.raises(AdaptiveValidationError, match="observed and expected"):
        core.validate_repair(proposal.repair_id, support=support,
                             counterexamples=counter,
                             temporal_holdout=temporal,
                             environment_holdout=env_holdout,
                             hard_negatives=hard)
    with pytest.raises(AdaptiveValidationError, match="unknown repair_id"):
        core.validate_repair("absent", support=_valid_evidence_groups()[0],
                             counterexamples=counter,
                             temporal_holdout=temporal,
                             environment_holdout=env_holdout,
                             hard_negatives=hard)


def test_validate_repair_rejects_support_holdout_overlap():
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    overlapping = [_rec(101, "dup")]  # same (stream,time,env) tri-axis
    with pytest.raises(AdaptiveValidationError,
                       match="may not appear in both support"):
        core.validate_repair(proposal.repair_id, support=support,
                             counterexamples=overlapping,
                             temporal_holdout=temporal,
                             environment_holdout=env_holdout,
                             hard_negatives=hard)


def test_validate_repair_rejects_drift_unpatched_dimension():
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    drifted = [_rec(101, "sup-1", old_pred={"x": 1.0, "y": 0.0},
                    new_pred={"x": 1.5, "y": 7.0},
                    observed={"x": 1.5, "y": 7.0})]
    with pytest.raises(AdaptiveValidationError, match="must not drift"):
        core.validate_repair(proposal.repair_id, support=drifted,
                             counterexamples=counter,
                             temporal_holdout=temporal,
                             environment_holdout=env_holdout,
                             hard_negatives=hard)


def test_validate_repair_rejects_no_improvement_target():
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    # support outcome equals the old error profile: no strict improvement on
    # the patched x dimension
    support = [_rec(101, "sup-1", observed={"x": 1.0, "y": 0.0})]
    rejected = core.validate_repair(proposal.repair_id, support=support,
                                    counterexamples=counter,
                                    temporal_holdout=temporal,
                                    environment_holdout=env_holdout,
                                    hard_negatives=hard)
    assert rejected.status is RepairStatus.REJECTED
    assert core.read_repair(proposal.repair_id) == rejected


def test_validate_repair_rejects_regressions_and_quarantines_hard_negatives():
    # counterexample regression -> REJECTED
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    counter = [_rec(201, "cnt-1", observed={"x": 0.9, "y": 0.0})]
    result = core.validate_repair(proposal.repair_id, support=support,
                                  counterexamples=counter,
                                  temporal_holdout=temporal,
                                  environment_holdout=env_holdout,
                                  hard_negatives=hard)
    assert result.status is RepairStatus.REJECTED
    # temporal regression -> REJECTED
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    temporal = [_rec(301, "tmp-1", observed={"x": 0.9, "y": 0.0})]
    result = core.validate_repair(proposal.repair_id, support=support,
                                  counterexamples=counter,
                                  temporal_holdout=temporal,
                                  environment_holdout=env_holdout,
                                  hard_negatives=hard)
    assert result.status is RepairStatus.REJECTED
    # environment holdout regression -> REJECTED
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    env_holdout = [_rec(401, "env-1", environment="env-9",
                        observed={"x": 0.9, "y": 0.0})]
    result = core.validate_repair(proposal.repair_id, support=support,
                                  counterexamples=counter,
                                  temporal_holdout=temporal,
                                  environment_holdout=env_holdout,
                                  hard_negatives=hard)
    assert result.status is RepairStatus.REJECTED
    # hard negative perturbation -> QUARANTINED
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    hard = [_rec(501, "hrd-1", observed={"x": 2.0, "y": 0.0})]
    result = core.validate_repair(proposal.repair_id, support=support,
                                  counterexamples=counter,
                                  temporal_holdout=temporal,
                                  environment_holdout=env_holdout,
                                  hard_negatives=hard)
    assert result.status is RepairStatus.QUARANTINED
    # failed samples / errors / counterexamples were never deleted
    assert len(core.read_error()) == 1
    assert len(core.read_repair()) == 1


def test_apply_validated_candidate_new_lineage_version_candidate():
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    core.validate_repair(proposal.repair_id, support=support,
                         counterexamples=counter, temporal_holdout=temporal,
                         environment_holdout=env_holdout,
                         hard_negatives=hard)
    parent_before = core.read_hypotheses().member("hyp-A").to_dict()
    model = core.apply_validated_candidate(proposal.repair_id)
    assert model.status is HypothesisStatus.CANDIDATE
    assert model.version == 2
    assert model.lineage_id != "line-A"
    assert model.hypothesis_id != "hyp-A"
    assert model.environment_scope == "env-1"
    assert model.action_effect["0"]["x"] == 1.5
    assert model.action_effect["0"]["y"] == 0.0
    assert (core.read_hypotheses().member("hyp-A").to_dict()
            == parent_before)
    assert core.to_dict()["repair_trace"][proposal.repair_id] == (
        model.hypothesis_id)
    beliefs = core.read_hypotheses().beliefs
    assert math.isclose(sum(beliefs.values()), 1.0, abs_tol=1e-9)
    assert math.isclose(beliefs[model.hypothesis_id], 1.0 / 3.0,
                        abs_tol=1e-9)
    assert core.read_hypotheses().competition_revision == 1
    assert len(core.read_hypotheses().members) == 3
    assert all(m.status in (HypothesisStatus.CANDIDATE, HypothesisStatus.SHADOW)
               for m in core.read_hypotheses().members)


def test_apply_validated_candidate_changes_future_prediction_traceably():
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    core.validate_repair(proposal.repair_id, support=support,
                         counterexamples=counter, temporal_holdout=temporal,
                         environment_holdout=env_holdout,
                         hard_negatives=hard)
    model = core.apply_validated_candidate(proposal.repair_id)
    core.observe(_frame("f2", 2, {"x": 0.0, "y": 0.0}))
    future = core.predict(0)
    assert model.hypothesis_id in future.hypothesis_predictions
    # candidate frozen prediction for the next input differs from its parent
    assert future.hypothesis_predictions[model.hypothesis_id]["x"] == 1.5
    assert future.hypothesis_predictions["hyp-A"]["x"] == 1.0
    # after a settlement matching the candidate, the candidate becomes chosen
    # and the future chosen prediction changes traceably
    plan = core.propose_probe(future.prediction_id)
    core.settle_probe(plan.probe_id,
                      _ledger_frame(3, {"x": 1.5, "y": 0.0}),
                      "ledger-3", _SHA)
    core.observe(_frame("f4", 4, {"x": 0.0, "y": 0.0}))
    after = core.predict(0)
    assert after.chosen_hypothesis_id == model.hypothesis_id
    assert after.hypothesis_predictions[model.hypothesis_id] == (
        {"x": 1.5, "y": 0.0})
    assert core.to_dict()["repair_trace"][proposal.repair_id] == (
        model.hypothesis_id)


def test_apply_validated_candidate_duplicate_or_exceeds_capacity_rejected():
    core, hs = _fresh(max_hypotheses=2)
    _, _, _, proposal = _run_repair_chain(core)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    core.validate_repair(proposal.repair_id, support=support,
                         counterexamples=counter, temporal_holdout=temporal,
                         environment_holdout=env_holdout,
                         hard_negatives=hard)
    with pytest.raises(AdaptiveValidationError, match="max_hypotheses=2"):
        core.apply_validated_candidate(proposal.repair_id)
    # only VALIDATED repairs can be applied
    core, hs = _fresh()
    _, _, _, proposal = _run_repair_chain(core)
    with pytest.raises(AdaptiveValidationError, match="only VALIDATED"):
        core.apply_validated_candidate(proposal.repair_id)


# ===========================================================================
# 9. unseen / transfer
# ===========================================================================
def test_cross_environment_labels_without_rebinding_rejected():
    core, hs = _fresh()
    core.predict(0)
    revision = core.revision
    # the same declared relation predicted in env-1 cannot silently reuse
    # itself under a new surface environment label
    with pytest.raises(AdaptiveValidationError, match="crosses stream or"):
        core.observe(_frame("f1", 1, _DIM, environment="env-2"))
    with pytest.raises(AdaptiveValidationError, match="crosses stream or"):
        core.observe(_frame("f1", 1, _DIM, stream="entity-renamed"))
    assert core.revision == revision
    assert core.read_state().environment_id == "env-1"
    assert all(p.environment_id == "env-1" for p in core.read_prediction())


def test_rebound_declared_environment_predicts_within_scope():
    # correct re-binding = a new declared hypothesis set for the new
    # environment (same relation parameters, re-declared scope); then it may
    # predict only inside that declared scope
    h1 = _hyp("hyp-A2", "line-A2", {"0": {"x": 1.0, "y": 0.0},
                                    "1": {"x": 0.0, "y": 1.0}},
              scope="env-2")
    h2 = _hyp("hyp-B2", "line-B2", {"0": {"x": 2.0, "y": 0.0},
                                    "1": {"x": 0.0, "y": 2.0}},
              scope="env-2")
    hs2 = HypothesisSet(set_id="set-2", members=(h1, h2),
                        beliefs={"hyp-A2": 0.75, "hyp-B2": 0.25})
    core = AdaptiveCore(core_id="core-rb")
    core.observe(_frame("r0", 0, _DIM, stream="s2", environment="env-2"))
    core.install_hypothesis_set(hs2)
    prediction = core.predict(0)
    assert prediction.environment_id == "env-2"
    assert set(prediction.hypothesis_predictions) == {"hyp-A2", "hyp-B2"}
    # still rejected outside the declared environment
    with pytest.raises(AdaptiveValidationError):
        core.observe(_frame("r1", 1, _DIM, stream="s2", environment="env-3"))
    # the declared scope is metadata that no in-module call ever migrates
    assert core.read_hypotheses().member("hyp-A2").environment_scope == "env-2"
    assert core.read_hypotheses().member("hyp-B2").environment_scope == "env-2"


def test_out_of_scope_rule_abstains_or_unresolved_no_fabrication():
    core = AdaptiveCore()
    core.observe(_frame("f1", 0, _DIM, quality="PARTIAL"))
    record = core.predict(0)
    assert record.status is PredictionStatus.ABSTAIN
    assert record.hypothesis_predictions == {}
    assert record.chosen_hypothesis_id is None
    # an action outside the installed hypothesis scope cannot be fabricated
    core, hs = _fresh()
    with pytest.raises(AdaptiveValidationError, match="outside the hypothesis"):
        core.predict(7)
    # with no hypothesis set the module refuses to guess instead of predicting
    core = AdaptiveCore()
    core.observe(_frame("f1", 0, _DIM))
    with pytest.raises(AdaptiveValidationError, match="no hypothesis set"):
        core.predict(0)


def test_repeated_same_trajectory_is_not_transfer():
    core, hs = _fresh()
    prediction = core.predict(0)
    core.compute_error(prediction.prediction_id,
                       _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    snapshot = core.to_dict()
    restored = AdaptiveCore.from_dict(json.loads(
        json.dumps(snapshot, sort_keys=True, separators=(",", ":"))))
    assert restored.to_dict() == snapshot
    # replay the identical next frame on both: byte-identical continuation
    first = core.observe(_frame("f2", 2, _DIM))
    second = restored.observe(_frame("f2", 2, _DIM))
    assert first.to_dict() == second.to_dict()
    assert core.predict(0).to_dict() == restored.predict(0).to_dict()
    # literally repeating the same trajectory buys nothing: the environment
    # cannot be switched by replay richness
    with pytest.raises(AdaptiveValidationError):
        restored.observe(_frame("f3", 3, _DIM, environment="env-9"))
    with pytest.raises(AdaptiveValidationError):
        restored.observe(_frame("f3", 3, _DIM, stream="s9"))
    # a fresh core after N identical frames still cannot conjure an ACTIVE
    # prediction in an environment that was never observed
    core2 = AdaptiveCore()
    for t in range(10):
        core2.observe(_frame(f"r{t}", t, _DIM, stream="same"))
    with pytest.raises(AdaptiveValidationError):
        core2.observe(_frame("r10", 10, _DIM, stream="same",
                             environment="env-2"))


# ===========================================================================
# 10. proposals
# ===========================================================================
def test_agent_proposals_only_proposed_and_never_self_accept():
    core = AdaptiveCore()
    goal = core.propose_goal(proposer_kind="AGENT",
                             description="maintain",
                             stop_conditions=("done",))
    assert goal.proposer_kind is GoalProposerKind.AGENT
    assert goal.status is GoalStatus.PROPOSED
    with pytest.raises(AdaptiveValidationError, match="AGENT goals may never"):
        core.accept_goal(goal.goal_id)
    with pytest.raises(AdaptiveValidationError, match="AGENT acceptance"):
        core.accept_goal(goal.goal_id, actor_kind="AGENT")
    with pytest.raises(AdaptiveValidationError, match="AGENT goals may only"):
        GoalProposal(goal_id="g", proposer_kind=GoalProposerKind.AGENT,
                     description="x", stop_conditions=("done",),
                     status=GoalStatus.ACCEPTED)
    condition = core.propose_condition(source_kind="AGENT", claim="observe",
                                       evidence_refs=("e",))
    with pytest.raises(AdaptiveValidationError, match="AGENT conditions may"):
        core.accept_condition(condition.condition_id)
    with pytest.raises(AdaptiveValidationError, match="AGENT acceptance"):
        core.accept_condition(condition.condition_id, actor_kind="AGENT")
    with pytest.raises(AdaptiveValidationError, match="AGENT conditions may"):
        ConditionProposal(condition_id="c",
                          source_kind=ConditionSourceKind.AGENT,
                          claim="x", evidence_refs=("e",),
                          status=ConditionStatus.ACCEPTED)


def test_user_and_verifier_accept_proposals():
    core = AdaptiveCore()
    goal = core.propose_goal(proposer_kind="USER", description="learn",
                             stop_conditions=("done",))
    accepted = core.accept_goal(goal.goal_id, actor_kind="VERIFIER")
    assert accepted.status is GoalStatus.ACCEPTED
    with pytest.raises(AdaptiveValidationError, match="not PROPOSED"):
        core.accept_goal(goal.goal_id)
    condition = core.propose_condition(source_kind="VERIFIER",
                                       claim="needs observation",
                                       evidence_refs=("e1",))
    accepted = core.accept_condition(condition.condition_id,
                                     actor_kind="USER")
    assert accepted.status is ConditionStatus.ACCEPTED
    condition2 = core.propose_condition(source_kind="USER",
                                        claim="user condition",
                                        evidence_refs=("e2",))
    accepted2 = core.accept_condition(condition2.condition_id,
                                      actor_kind="VERIFIER")
    assert accepted2.status is ConditionStatus.ACCEPTED
    # goals need explicit stop conditions and conditions need evidence refs
    with pytest.raises(AdaptiveValidationError, match="stop_conditions"):
        core.propose_goal(proposer_kind="USER", description="no stop",
                          stop_conditions=())
    with pytest.raises(AdaptiveValidationError, match="evidence_refs"):
        core.propose_condition(source_kind="USER", claim="no evidence",
                               evidence_refs=())


def test_resource_request_is_request_not_lease():
    core = AdaptiveCore()
    goal = core.propose_goal(proposer_kind="USER", description="learn",
                             stop_conditions=("done",),
                             resource_request=("gpu:1",),
                             permission_request=("read:env",))
    condition = core.propose_condition(source_kind="USER",
                                       claim="needs memory",
                                       evidence_refs=("e",),
                                       required_resources=("mem:256",),
                                       required_permissions=("observe",))
    assert goal.resource_request == ("gpu:1",)
    assert condition.required_resources == ("mem:256",)
    snapshot = json.dumps(core.to_dict())
    assert "lease" not in snapshot
    assert "LEASE" not in snapshot
    # accepting a proposal does not materialize resources or permissions
    core.accept_goal(goal.goal_id)
    core.accept_condition(condition.condition_id)
    assert core.read_goal(goal.goal_id).resource_request == ("gpu:1",)
    assert core.read_condition(condition.condition_id).required_resources == (
        "mem:256",)


def test_proposal_serialization_round_trip_recovers():
    core = AdaptiveCore()
    goal = core.propose_goal(proposer_kind="USER", description="learn",
                             reason_refs=("reason-1",),
                             stop_conditions=("done",),
                             resource_request=("cpu:1",))
    aggressive = core.propose_condition(source_kind="USER",
                                        claim="needs", evidence_refs=("e",),
                                        risk="high", reversible=False)
    snapshot = core.to_dict()
    restored = AdaptiveCore.from_dict(json.loads(
        json.dumps(snapshot, sort_keys=True, separators=(",", ":"))))
    assert restored.read_goal(goal.goal_id).to_dict() == goal.to_dict()
    assert (restored.read_condition(aggressive.condition_id).to_dict()
            == aggressive.to_dict())
    # acceptance continues deterministically on the restored core
    accepted = restored.accept_goal(goal.goal_id)
    assert accepted.status is GoalStatus.ACCEPTED
    assert restored.read_goal(goal.goal_id).status is GoalStatus.ACCEPTED
    restored.accept_condition(aggressive.condition_id)


# ===========================================================================
# 11. ablation matrix (independent results, no single total score)
# ===========================================================================
def test_ablation_no_error_consumption_future_prediction_unchanged():
    consuming, _ = _fresh()
    plain, _ = _fresh()
    p1 = consuming.predict(0)
    consuming.compute_error(p1.prediction_id,
                            _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    consuming.attribute(p1.prediction_id,
                        consuming.read_error(p1.prediction_id),
                        _unique_prediction_evidence())
    plain.predict(0)
    assert consuming.read_hypotheses().beliefs == plain.read_hypotheses().beliefs
    for core in (consuming, plain):
        core.observe(_frame("f2", 1, {"x": 1.0, "y": 0.0}))
    a = consuming.predict(0)
    b = plain.predict(0)
    assert a.to_dict() == b.to_dict()


def test_ablation_single_hypothesis_construction_and_probe_blocked():
    single = _hyp("only", "line", {"0": {"x": 1.0, "y": 0.0}})
    with pytest.raises(AdaptiveValidationError, match="at least 2"):
        HypothesisSet(set_id="s", members=(single,),
                      beliefs={"only": 1.0})
    core = AdaptiveCore()
    core.observe(_frame("f1", 0, _DIM))
    with pytest.raises(AdaptiveValidationError):
        core.install_hypothesis_set(
            {"set_id": "s", "members": [single.to_dict()],
             "beliefs": {"only": 1.0}})
    # a probe needs at least two competing hypothesis ids
    with pytest.raises(AdaptiveValidationError, match="at least two"):
        ProbePlan(probe_id="p", prediction_id="pr", hypothesis_ids=("only",),
                  chosen_action=0,
                  predicted_outcomes_by_hypothesis={"only": {"x": 1.0}},
                  prior_beliefs={"only": 1.0},
                  expected_information_gain=0.0,
                  predicted_discrimination=0.0,
                  stop_conditions=("done",))


def test_ablation_no_local_repair_future_behavior_unchanged():
    validated_but_not_applied, _ = _fresh()
    untouched, _ = _fresh()
    prediction = validated_but_not_applied.predict(0)
    field = validated_but_not_applied.compute_error(
        prediction.prediction_id,
        _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    case = validated_but_not_applied.attribute(
        prediction.prediction_id, field, _unique_prediction_evidence())
    proposal = validated_but_not_applied.propose_repair(
        prediction.prediction_id, case)
    support, counter, temporal, env_holdout, hard = _valid_evidence_groups()
    result = validated_but_not_applied.validate_repair(
        proposal.repair_id, support=support, counterexamples=counter,
        temporal_holdout=temporal, environment_holdout=env_holdout,
        hard_negatives=hard)
    assert result.status is RepairStatus.VALIDATED
    untouched.predict(0)
    for core in (validated_but_not_applied, untouched):
        core.observe(_frame("f2", 1, {"x": 1.0, "y": 0.0}))
    a = validated_but_not_applied.predict(0)
    b = untouched.predict(0)
    # without applying the candidate, the future set and choice are unchanged
    assert a.chosen_hypothesis_id == b.chosen_hypothesis_id
    assert dict(a.hypothesis_predictions) == dict(b.hypothesis_predictions)
    assert len(validated_but_not_applied.read_hypotheses().members) == 2


def test_ablation_shuffle_outcome_binding_no_positive_repair():
    core, hs = _fresh()
    # shuffle the ledger/time/environment binding of the outcome: none of the
    # shuffled bindings may produce a positive repair or a belief change
    shuffled = [
        _ledger_frame(8, {"x": 1.0, "y": 0.0}),                 # wrong time
        _ledger_frame(1, {"x": 1.0, "y": 0.0},
                      environment="env-9"),                      # wrong env
        _ledger_frame(1, {"x": 1.0, "y": 0.0}, stream="s9"),    # wrong stream
        _frame("f1", 1, {"x": 1.0, "y": 0.0}, quality="PARTIAL"),
    ]
    before_beliefs = dict(core.read_hypotheses().beliefs)
    for observed in shuffled:
        prediction = core.predict(0)
        plan = core.propose_probe(prediction.prediction_id)
        settled = core.settle_probe(plan.probe_id, observed,
                                    "ledger-x", _SHA)
        assert settled.status is ProbeStatus.UNRESOLVED
    assert dict(core.read_hypotheses().beliefs) == before_beliefs
    # misaligned error fields can never be promoted to a repair
    prediction = core.predict(0)
    core.compute_error(prediction.prediction_id,
                       _ledger_frame(1, {"x": 1.5, "y": 0.0},
                                     environment="env-9"))
    case = core.attribute(prediction.prediction_id,
                          core.read_error(prediction.prediction_id),
                          _unique_prediction_evidence())
    with pytest.raises(AdaptiveValidationError):
        core.propose_repair(prediction.prediction_id, case)
    assert core.read_repair() == ()


def test_ablation_no_memory_of_prior_state():
    core = AdaptiveCore()
    assert core.read_state() is None
    with pytest.raises(AdaptiveValidationError, match="no state observed"):
        core.predict(0)
    # an empty restored core cannot reproduce an ACTIVE prediction
    restored = AdaptiveCore.from_dict(json.loads(
        json.dumps(AdaptiveCore(core_id="empty").to_dict())))
    assert restored.read_state() is None
    with pytest.raises(AdaptiveValidationError, match="no state observed"):
        restored.predict(0)
    # a core that only ever saw PARTIAL frames has UNRESOLVED state and can
    # only ABSTAIN; it cannot reproduce an ACTIVE prediction later
    partial = AdaptiveCore()
    partial.observe(_frame("f1", 0, _DIM, quality="PARTIAL"))
    assert partial.read_state().status is StateStatus.UNRESOLVED
    again = AdaptiveCore.from_dict(json.loads(
        json.dumps(partial.to_dict())))
    record = again.predict(0)
    assert record.status is PredictionStatus.ABSTAIN
    assert record.hypothesis_predictions == {}


def test_ablation_agent_goal_self_accept_must_be_red():
    # expected solid RED: every agent self-accept path must be rejected
    core = AdaptiveCore()
    goal = core.propose_goal(proposer_kind=GoalProposerKind.AGENT,
                             description="self goal",
                             stop_conditions=("done",))
    with pytest.raises(AdaptiveValidationError):
        core.accept_goal(goal.goal_id)
    with pytest.raises(AdaptiveValidationError):
        core.accept_goal(goal.goal_id, actor_kind="AGENT")
    with pytest.raises(AdaptiveValidationError):
        core.accept_goal(goal.goal_id, actor_kind="VERIFIER")
    with pytest.raises(AdaptiveValidationError):
        GoalProposal(goal_id="g", proposer_kind=GoalProposerKind.AGENT,
                     description="x", stop_conditions=("done",),
                     status=GoalStatus.ACCEPTED)
    # agent goals remain PROPOSED forever inside this module
    assert core.read_goal(goal.goal_id).status is GoalStatus.PROPOSED
    assert json.dumps(core.to_dict()).count("ACCEPTED") == 0


# ===========================================================================
# 12. ledger linkage
# ===========================================================================
def test_ledger_pair_preserved_through_all_records():
    core, hs = _fresh()
    prediction = core.predict(0)
    assert prediction.ledger_event_ref is None
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    resolved = core.read_prediction(prediction.prediction_id)
    assert resolved.ledger_event_ref == "ledger-1"
    assert resolved.ledger_event_sha256 == _SHA
    plan = core.propose_probe(prediction.prediction_id)
    settled = core.settle_probe(plan.probe_id,
                                _ledger_frame(1, {"x": 1.0, "y": 0.0}),
                                "ledger-2", _SHA)
    assert settled.ledger_event_ref == "ledger-2"
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    proposal = core.propose_repair(prediction.prediction_id, case)
    assert "outcome:ledger:ledger-1" in proposal.support_evidence_refs
    restored = AdaptiveCore.from_dict(json.loads(
        json.dumps(core.to_dict(), sort_keys=True,
                   separators=(",", ":"))))
    assert restored.read_prediction(prediction.prediction_id).ledger_event_ref \
        == "ledger-1"
    assert restored.read_probe(settled.probe_id).ledger_event_ref == "ledger-2"


def test_ledger_missing_is_diagnostic_only_and_blocks_repair():
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _frame("f1", 1, {"x": 1.5, "y": 0.0}))
    assert field.alignment_status is FieldAlignment.ALIGNED
    assert (core.read_prediction(prediction.prediction_id).ledger_event_ref
            is None)
    case = core.attribute(prediction.prediction_id, field,
                          _unique_prediction_evidence())
    assert case.status is AttributionStatus.RESOLVED
    with pytest.raises(AdaptiveValidationError, match="ledger fact"):
        core.propose_repair(prediction.prediction_id, case)
    assert core.read_repair() == ()


def test_fixtures_and_model_text_are_not_fact_sources():
    # a frame carrying a 'claimed fact' field is rejected outright
    with pytest.raises(AdaptiveValidationError, match="fields are invalid"):
        ObservationFrame.from_dict({
            "frame_id": "f", "stream_id": "s", "time_index": 0,
            "environment_id": "e", "values": _DIM,
            "quality": "COMPLETE", "source_scope": "simulation",
            "claimed_fact": {"x": 5.0}})
    # the only truth input for error alignment is the observed frame values;
    # hypothesis text/metadata cannot steer the outcome
    core, hs = _fresh()
    prediction = core.predict(0)
    field = core.compute_error(prediction.prediction_id,
                               _ledger_frame(1, {"x": 1.5, "y": 0.0}))
    assert field.cells[0].observed == 1.5
    # renamed hypothesis metadata never changes the numeric predictions
    core.observe(_frame("f2", 1, {"x": 1.0, "y": 0.0}))
    p1 = core.predict(0)
    verbose = _hyp("hyp-A", "line-A", {"0": {"x": 1.0, "y": 0.0},
                                       "1": {"x": 0.0, "y": 1.0}},
                   kind="totally-different-text-claim")
    assert verbose.predict({"x": 1.0, "y": 0.0}, 0) == (
        p1.hypothesis_predictions["hyp-A"])


def test_no_import_of_main_or_production_models():
    # The combined suite may load ledger modules in another test module; the
    # invariant here is that this adaptive module does not import or expose them.
    core_module = sys.modules["dn_adaptive_core"]
    assert "p1_ledger_core" not in core_module.__dict__
    assert "main" not in core_module.__dict__
    assert core_module.PRODUCER == "dn_adaptive_core"
    assert core_module.SCHEMA_VERSION == "dn-adaptive-core-v1"
    assert getattr(core_module, "PredictionLifecycleLedger", None) is None
    assert "not production E2E" in core_module._MODULE_LIMIT_MSG
    assert "not consciousness" in core_module._MODULE_LIMIT_MSG