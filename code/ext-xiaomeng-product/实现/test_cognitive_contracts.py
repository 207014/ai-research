"""Tests for the environment-independent cognitive contract layer."""

import json
from types import MappingProxyType

import pytest

from cognitive_contracts import (
    Action,
    EvidenceStatus,
    Goal,
    LifecycleStatus,
    Observation,
    Outcome,
    SkillCandidate,
    VerificationStatus,
)


def make_action(**changes):
    values = {
        "action_id": "action-1",
        "action_code": 1,
        "parameters": {"outer": {"value": 1}},
        "environment_id": "environment-a",
        "reversible": True,
        "permission_level": "operator",
        "action_space_ref": "space-v1",
    }
    values.update(changes)
    return Action(**values)


def make_observation(**changes):
    values = {
        "observation_id": "observation-1",
        "environment_id": "environment-a",
        "environment_version": "v1",
        "values": (1.0, 2.5),
        "metadata": {"outer": {"values": [1, 2]}},
        "evidence_status": EvidenceStatus.OBSERVED,
    }
    values.update(changes)
    return Observation(**values)


def make_skill(**changes):
    values = {
        "skill_id": "skill-1",
        "revision": 1,
        "preconditions": ("ready",),
        "postconditions": ("complete",),
        "parameter_slots": ("target",),
        "steps": (make_action(),),
        "failure_modes": ("unavailable",),
        "environment_scope": ("environment-a",),
        "evidence_refs": ("evidence-1",),
        "status": LifecycleStatus.CANDIDATE,
        "generated_by": "test-generator",
    }
    values.update(changes)
    return SkillCandidate(**values)


@pytest.mark.parametrize(
    "value",
    tuple(EvidenceStatus),
)
def test_evidence_status_is_string_enum(value):
    assert isinstance(value, str)
    assert EvidenceStatus.validate(value.value) is value


@pytest.mark.parametrize("value", tuple(VerificationStatus))
def test_verification_status_is_string_enum(value):
    assert isinstance(value, str)
    assert VerificationStatus.validate(value.value) is value


def test_status_validation_rejects_unknown_string():
    with pytest.raises(ValueError, match="Unknown EvidenceStatus"):
        EvidenceStatus.validate("not-a-status")


def test_status_validation_rejects_non_string():
    with pytest.raises(TypeError, match="evidence_status"):
        EvidenceStatus.validate(1)


def test_observation_constructs_with_enum_and_optional_fields():
    observation = make_observation(
        evidence_status="INFERRED",
        source_ref="source-1",
        wall_time="2026-09-04T00:00:00Z",
        mono_ns=0,
    )
    assert observation.evidence_status is EvidenceStatus.INFERRED
    assert observation.values == (1.0, 2.5)
    assert observation.source_ref == "source-1"


def test_observation_rejects_empty_identity():
    with pytest.raises(ValueError, match="observation_id cannot be empty"):
        make_observation(observation_id=" ")


@pytest.mark.parametrize("field", ("environment_id", "environment_version"))
def test_observation_rejects_empty_environment_fields(field):
    with pytest.raises(ValueError, match=f"{field} cannot be empty"):
        make_observation(**{field: ""})


def test_observation_requires_tuple_values():
    with pytest.raises(TypeError, match="values must be a tuple"):
        make_observation(values=[1.0])


@pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf")))
def test_observation_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="values\\[0\\] must be finite"):
        make_observation(values=(value,))


def test_observation_rejects_boolean_value():
    with pytest.raises(TypeError, match="values\\[0\\] must be numeric"):
        make_observation(values=(True,))


def test_observation_rejects_negative_mono_ns():
    with pytest.raises(ValueError, match="mono_ns cannot be negative"):
        make_observation(mono_ns=-1)


def test_observation_rejects_non_integer_mono_ns():
    with pytest.raises(TypeError, match="mono_ns must be int"):
        make_observation(mono_ns=1.5)


def test_observation_deep_freezes_metadata_snapshot():
    metadata = {"outer": {"inner": [1]}}
    observation = make_observation(metadata=metadata)
    metadata["outer"]["inner"].append(2)
    assert observation.to_dict()["metadata"] == {"outer": {"inner": [1]}}
    assert isinstance(observation.metadata, MappingProxyType)


def test_observation_nested_metadata_is_immutable():
    observation = make_observation()
    with pytest.raises(TypeError):
        observation.metadata["new"] = 1
    with pytest.raises(TypeError):
        observation.metadata["outer"]["new"] = 1


def test_observation_to_dict_is_a_new_mutable_copy():
    observation = make_observation()
    payload = observation.to_dict()
    payload["metadata"]["outer"]["values"].append(3)
    assert observation.to_dict()["metadata"]["outer"]["values"] == [1, 2]


@pytest.mark.parametrize("invalid", ({"bad": {1, 2}}, {"bad": b"data"}, {"bad": object()}))
def test_observation_rejects_non_json_metadata(invalid):
    with pytest.raises(TypeError, match="non-JSON-compatible"):
        make_observation(metadata=invalid)


def test_observation_rejects_non_string_metadata_key():
    with pytest.raises(TypeError, match="key must be string"):
        make_observation(metadata={1: "value"})


def test_observation_rejects_non_finite_nested_metadata():
    with pytest.raises(ValueError, match="metadata.outer.value must be finite"):
        make_observation(metadata={"outer": {"value": float("nan")}})


def test_observation_canonical_json_is_sorted_compact_and_stable():
    observation = make_observation(metadata={"z": 1, "a": "中文"})
    encoded = observation.canonical_json()
    assert encoded == observation.canonical_json()
    assert encoded.index('"a"') < encoded.index('"z"')
    assert "中文" in encoded
    assert ": " not in encoded
    assert json.loads(encoded) == observation.to_dict()


def test_action_constructs_and_freezes_parameters():
    parameters = {"nested": {"items": [1]}}
    action = make_action(parameters=parameters)
    parameters["nested"]["items"].append(2)
    assert action.to_dict()["parameters"] == {"nested": {"items": [1]}}
    with pytest.raises(TypeError):
        action.parameters["new"] = 1


@pytest.mark.parametrize("action_code", (-1, True, 1.0))
def test_action_rejects_invalid_action_code(action_code):
    error = ValueError if action_code == -1 else TypeError
    with pytest.raises(error):
        make_action(action_code=action_code)


@pytest.mark.parametrize("field", ("action_id", "environment_id", "permission_level", "action_space_ref"))
def test_action_rejects_empty_required_text(field):
    with pytest.raises(ValueError, match=f"{field} cannot be empty"):
        make_action(**{field: " "})


def test_action_rejects_non_boolean_reversible():
    with pytest.raises(TypeError, match="reversible must be bool"):
        make_action(reversible=1)


def test_action_rejects_non_mapping_parameters():
    with pytest.raises(TypeError, match="parameters must be a mapping"):
        make_action(parameters=("bad",))


def test_action_canonical_json_is_stable():
    action = make_action(parameters={"z": 1, "a": 2})
    assert action.canonical_json() == action.canonical_json()
    assert json.loads(action.canonical_json()) == action.to_dict()


def test_goal_constructs_and_deep_freezes_all_structured_data():
    desired = {"target": {"items": [1]}}
    goal = Goal(
        goal_id="goal-1",
        description="Reach a valid state",
        desired_state=desired,
        avoid_state={"blocked": False},
        success_criteria=("condition-a", {"threshold": 2}),
        constraints={"limit": 5},
        budget={"units": 7},
    )
    desired["target"]["items"].append(2)
    assert goal.to_dict()["desired_state"] == {"target": {"items": [1]}}
    assert goal.to_dict()["success_criteria"] == ["condition-a", {"threshold": 2}]


@pytest.mark.parametrize("field", ("goal_id", "description"))
def test_goal_rejects_empty_required_text(field):
    values = {
        "goal_id": "goal-1",
        "description": "description",
        "desired_state": {},
        "avoid_state": {},
        "success_criteria": (),
        "constraints": {},
        "budget": {},
    }
    values[field] = ""
    with pytest.raises(ValueError, match=f"{field} cannot be empty"):
        Goal(**values)


def test_goal_requires_tuple_success_criteria():
    with pytest.raises(TypeError, match="success_criteria must be a tuple"):
        Goal("goal", "desc", {}, {}, [], {}, {})


def test_goal_rejects_invalid_structured_content():
    with pytest.raises(TypeError, match="non-JSON-compatible"):
        Goal("goal", "desc", {}, {}, (), {"items": {1}}, {})


def test_goal_canonical_json_is_stable():
    goal = Goal("goal", "desc", {"z": 1, "a": 2}, {}, (), {}, {})
    assert goal.canonical_json() == goal.canonical_json()
    assert json.loads(goal.canonical_json()) == goal.to_dict()


def test_outcome_constructs_verified_when_evidence_gate_is_satisfied():
    outcome = Outcome(
        outcome_id="outcome-1",
        environment_id="environment-a",
        action_id="action-1",
        observation_after=make_observation(),
        verification_status=VerificationStatus.VERIFIED,
        evidence_status=EvidenceStatus.ACTION_VERIFIED,
        terminal=False,
        reason="verified",
        evidence_refs=("evidence-1",),
    )
    assert outcome.verification_status is VerificationStatus.VERIFIED


@pytest.mark.parametrize(
    "observation,evidence,refs,error",
    (
        (None, EvidenceStatus.ACTION_VERIFIED, ("evidence",), "must have observation_after"),
        (make_observation(), EvidenceStatus.OBSERVED, ("evidence",), "requires ACTION_VERIFIED"),
        (make_observation(), EvidenceStatus.MODEL_PROPOSED, ("evidence",), "requires ACTION_VERIFIED"),
        (make_observation(), EvidenceStatus.SIM_ONLY, ("evidence",), "requires ACTION_VERIFIED"),
        (make_observation(), EvidenceStatus.TOOL_VERIFIED, (), "at least one evidence_ref"),
    ),
)
def test_outcome_verified_evidence_gate(observation, evidence, refs, error):
    with pytest.raises(ValueError, match=error):
        Outcome(
            "outcome-1",
            "environment-a",
            "action-1",
            observation,
            VerificationStatus.VERIFIED,
            evidence,
            False,
            "result",
            refs,
        )


def test_outcome_allows_unverified_model_proposal_without_claiming_success():
    outcome = Outcome(
        "outcome-1",
        "environment-a",
        "action-1",
        None,
        VerificationStatus.UNVERIFIED,
        EvidenceStatus.MODEL_PROPOSED,
        False,
        "proposal only",
        (),
    )
    assert outcome.evidence_status is EvidenceStatus.MODEL_PROPOSED


def test_outcome_requires_observation_instance_when_present():
    with pytest.raises(TypeError, match="observation_after must be an Observation"):
        Outcome("out", "env", "action", {}, "FAILED", "OBSERVED", False, "bad", ())


def test_outcome_requires_tuple_evidence_refs_and_non_empty_entries():
    with pytest.raises(TypeError, match="evidence_refs must be a tuple"):
        Outcome("out", "env", "action", None, "FAILED", "OBSERVED", False, "bad", [])
    with pytest.raises(ValueError, match="evidence_refs\\[0\\] cannot be empty"):
        Outcome("out", "env", "action", None, "FAILED", "OBSERVED", False, "bad", ("",))


def test_outcome_canonical_json_is_stable():
    outcome = Outcome("out", "env", "action", None, "FAILED", "OBSERVED", True, "bad", ())
    assert outcome.canonical_json() == outcome.canonical_json()
    assert json.loads(outcome.canonical_json()) == outcome.to_dict()


def test_skill_constructs_and_keeps_action_steps():
    skill = make_skill()
    assert skill.status is LifecycleStatus.CANDIDATE
    assert skill.steps == (make_action(),)


@pytest.mark.parametrize("revision", (0, -1, True, 1.0))
def test_skill_rejects_invalid_revision(revision):
    error = ValueError if isinstance(revision, int) and not isinstance(revision, bool) else TypeError
    with pytest.raises(error):
        make_skill(revision=revision)


def test_skill_rejects_empty_steps():
    with pytest.raises(ValueError, match="steps cannot be empty"):
        make_skill(steps=())


def test_skill_requires_tuple_steps_of_actions():
    with pytest.raises(TypeError, match="steps must be a tuple"):
        make_skill(steps=[make_action()])
    with pytest.raises(TypeError, match="steps must contain only Action"):
        make_skill(steps=("not-action",))


def test_skill_rejects_empty_generated_by():
    with pytest.raises(ValueError, match="generated_by cannot be empty"):
        make_skill(generated_by=" ")


def test_skill_transition_is_one_way_and_preserves_old_object():
    candidate = make_skill()
    shadow = candidate.with_status(LifecycleStatus.SHADOW)
    verified = shadow.with_status(LifecycleStatus.VERIFIED)
    degraded = verified.with_status(LifecycleStatus.DEGRADED)
    assert candidate.status is LifecycleStatus.CANDIDATE
    assert shadow.status is LifecycleStatus.SHADOW
    assert verified.status is LifecycleStatus.VERIFIED
    assert degraded.status is LifecycleStatus.DEGRADED


@pytest.mark.parametrize(
    "source,target",
    (
        (LifecycleStatus.SHADOW, LifecycleStatus.CANDIDATE),
        (LifecycleStatus.VERIFIED, LifecycleStatus.SHADOW),
        (LifecycleStatus.RETIRED, LifecycleStatus.VERIFIED),
        (LifecycleStatus.QUARANTINED, LifecycleStatus.CANDIDATE),
        (LifecycleStatus.CANDIDATE, LifecycleStatus.VERIFIED),
    ),
)
def test_skill_rejects_illegal_or_backward_transition(source, target):
    with pytest.raises(ValueError, match="Invalid transition"):
        make_skill(status=source).with_status(target)


def test_skill_degraded_state_can_only_retire_or_quarantine():
    degraded = make_skill(status=LifecycleStatus.VERIFIED).with_status("DEGRADED")
    assert degraded.with_status("QUARANTINED").status is LifecycleStatus.QUARANTINED
    with pytest.raises(ValueError, match="Invalid transition"):
        degraded.with_status("VERIFIED")


def test_skill_to_dict_returns_new_mutable_payload():
    skill = make_skill()
    payload = skill.to_dict()
    payload["steps"][0]["parameters"]["outer"]["value"] = 99
    assert skill.steps[0].to_dict()["parameters"]["outer"]["value"] == 1


def test_skill_canonical_json_is_stable():
    skill = make_skill()
    assert skill.canonical_json() == skill.canonical_json()
    assert json.loads(skill.canonical_json()) == skill.to_dict()
