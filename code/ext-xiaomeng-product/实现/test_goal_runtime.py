"""Focused tests for the environment-independent goal runtime."""

import json
from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest

from cognitive_contracts import Goal, Observation, Outcome, VerificationStatus
from goal_runtime import GoalRecord, GoalRuntime, GoalRuntimeStatus


def make_goal(
    goal_id="goal-1",
    parent_goal_id=None,
    environment_id=None,
    environment_version=None,
    **changes,
):
    operation_ref = {
        "action_id": "action-1",
        "environment_id": environment_id or "environment-a",
    }
    if environment_version is not None:
        operation_ref["environment_version"] = environment_version
    values = {
        "goal_id": goal_id,
        "description": "Reach the desired state",
        "desired_state": {
            "target": {"ready": True},
            "operation_ref": operation_ref,
        },
        "avoid_state": {"blocked": False},
        "success_criteria": ("ready", {"threshold": 1}),
        "constraints": {"environment_id": environment_id or "not-used-by-runtime"},
        "budget": {"attempts": 3},
        "user_control_ref": "user-confirmation-ref",
        "parent_goal_id": parent_goal_id,
    }
    values.update(changes)
    return Goal(**values)


def make_outcome(
    verification_status=VerificationStatus.VERIFIED,
    evidence_status="ACTION_VERIFIED",
    environment_id="environment-a",
    reason="verified result",
    action_id="action-1",
    evidence_refs=None,
    environment_version="v1",
    terminal=True,
):
    """Build an Outcome-shaped object for testing the runtime's defensive gate.

    The contract constructor intentionally rejects invalid VERIFIED combinations.
    This helper bypasses that constructor so the runtime can also be tested as a
    second, independent enforcement boundary.
    """
    outcome = object.__new__(Outcome)
    object.__setattr__(outcome, "outcome_id", "outcome-1")
    object.__setattr__(outcome, "environment_id", environment_id)
    object.__setattr__(outcome, "action_id", action_id)
    object.__setattr__(
        outcome,
        "observation_after",
        Observation(
            observation_id="observation-1",
            environment_id=environment_id,
            environment_version=environment_version,
            values=(1.0,),
            metadata={},
            evidence_status="OBSERVED",
        ),
    )
    object.__setattr__(outcome, "verification_status", verification_status)
    object.__setattr__(outcome, "evidence_status", evidence_status)
    object.__setattr__(outcome, "terminal", terminal)
    object.__setattr__(outcome, "reason", reason)
    object.__setattr__(
        outcome,
        "evidence_refs",
        (f"action:{action_id}", "ready") if evidence_refs is None else evidence_refs,
    )
    return outcome


def to_verifying(runtime, goal_id="goal-1", environment_version=None):
    runtime.submit(make_goal(goal_id, environment_version=environment_version))
    runtime.bind_action(
        goal_id,
        "action-1",
        "environment-a",
        environment_version=environment_version,
        success_refs=("ready",),
    )
    runtime.transition(goal_id, GoalRuntimeStatus.VALIDATING, "validate candidate")
    runtime.transition(goal_id, GoalRuntimeStatus.ACCEPTED, "user accepted candidate")
    runtime.transition(goal_id, GoalRuntimeStatus.PLANNING, "plan explicitly approved")
    runtime.transition(goal_id, GoalRuntimeStatus.EXECUTING, "begin controlled attempt")
    return runtime.transition(goal_id, GoalRuntimeStatus.VERIFYING, "check outcome")


_SETUP_PATHS = {
    "PROPOSED": (),
    "VALIDATING": ("VALIDATING",),
    "ACCEPTED": ("VALIDATING", "ACCEPTED"),
    "PLANNING": ("VALIDATING", "ACCEPTED", "PLANNING"),
    "EXECUTING": ("VALIDATING", "ACCEPTED", "PLANNING", "EXECUTING"),
    "VERIFYING": ("VALIDATING", "ACCEPTED", "PLANNING", "EXECUTING", "VERIFYING"),
    "PAUSED": ("VALIDATING", "ACCEPTED", "PLANNING", "EXECUTING", "PAUSED"),
}


def advance_to(runtime, source, goal_id="goal-1"):
    for status in _SETUP_PATHS[source]:
        runtime.transition(goal_id, status, "setup")


def test_status_enum_contains_exact_requested_states():
    assert {status.value for status in GoalRuntimeStatus} == {
        "PROPOSED", "VALIDATING", "ACCEPTED", "PLANNING", "EXECUTING", "VERIFYING",
        "COMPLETED", "BLOCKED", "NEEDS_CLARIFICATION", "FAILED", "ABANDONED",
        "EXPIRED", "PAUSED",
    }


def test_submit_keeps_model_proposal_as_proposed():
    runtime = GoalRuntime(authority_ref="test-authority")
    record = runtime.submit(make_goal())
    assert record.status is GoalRuntimeStatus.PROPOSED
    assert record.progress == 0.0
    assert record.attempts == 0
    assert record.revision == 0


def test_goal_record_is_frozen_and_structured_goal_is_frozen():
    record = GoalRuntime(authority_ref="test-authority").submit(make_goal())
    with pytest.raises(FrozenInstanceError):
        record.status = GoalRuntimeStatus.ACCEPTED
    assert isinstance(record.goal.desired_state, MappingProxyType)
    with pytest.raises(TypeError):
        record.goal.desired_state["new"] = True


@pytest.mark.parametrize(
    "source,target",
    [
        ("PROPOSED", "VALIDATING"),
        ("PROPOSED", "NEEDS_CLARIFICATION"),
        ("PROPOSED", "BLOCKED"),
        ("VALIDATING", "ACCEPTED"),
        ("VALIDATING", "NEEDS_CLARIFICATION"),
        ("VALIDATING", "BLOCKED"),
        ("ACCEPTED", "PLANNING"),
        ("ACCEPTED", "BLOCKED"),
        ("PLANNING", "EXECUTING"),
        ("PLANNING", "BLOCKED"),
        ("EXECUTING", "VERIFYING"),
        ("EXECUTING", "PAUSED"),
        ("EXECUTING", "FAILED"),
        ("EXECUTING", "ABANDONED"),
        ("VERIFYING", "FAILED"),
        ("VERIFYING", "NEEDS_CLARIFICATION"),
        ("PAUSED", "ABANDONED"),
    ],
)
def test_allowed_transition(source, target):
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    advance_to(runtime, source)
    result = runtime.transition("goal-1", target, "explicit transition")
    assert result.status.value == target


@pytest.mark.parametrize(
    "source,target",
    [
        ("PROPOSED", "ACCEPTED"),
        ("PROPOSED", "EXECUTING"),
        ("VALIDATING", "PLANNING"),
        ("ACCEPTED", "EXECUTING"),
        ("PLANNING", "VERIFYING"),
        ("VERIFYING", "PAUSED"),
        ("PAUSED", "VERIFYING"),
        ("EXECUTING", "COMPLETED"),
    ],
)
def test_disallowed_transition_is_rejected(source, target):
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    advance_to(runtime, source)
    with pytest.raises(ValueError, match="Invalid transition|requires complete_from_outcome"):
        runtime.transition("goal-1", target, "should reject")


@pytest.mark.parametrize("status", ["COMPLETED", "BLOCKED", "NEEDS_CLARIFICATION", "FAILED", "ABANDONED"])
def test_terminal_status_cannot_continue(status):
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    if status == "COMPLETED":
        to_verifying(runtime)
        runtime.complete_from_outcome("goal-1", make_outcome())
    elif status in ("FAILED", "ABANDONED"):
        advance_to(runtime, "EXECUTING")
        runtime.transition("goal-1", status, "terminal")
    else:
        runtime.transition("goal-1", status, "terminal")
    with pytest.raises(ValueError, match="Invalid transition"):
        runtime.transition("goal-1", "VALIDATING", "must remain terminal")


def test_expired_is_a_declared_terminal_status_without_an_implicit_entry_path():
    record = GoalRecord(
        goal=make_goal(),
        status=GoalRuntimeStatus.EXPIRED,
        progress=0.0,
        attempts=0,
        last_reason="time budget expired",
        parent_goal_id=None,
        revision=0,
    )
    assert record.status is GoalRuntimeStatus.EXPIRED


def test_completed_requires_outcome_path():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    with pytest.raises(ValueError, match="complete_from_outcome"):
        runtime.transition("goal-1", "COMPLETED", "model says done")


def test_verified_action_evidence_completes_and_sets_progress_one():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    completed = runtime.complete_from_outcome("goal-1", make_outcome())
    assert completed.status is GoalRuntimeStatus.COMPLETED
    assert completed.progress == 1.0
    assert completed.last_reason == "verified result"


def test_verified_tool_evidence_completes():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    result = runtime.complete_from_outcome(
        "goal-1", make_outcome(evidence_status="TOOL_VERIFIED")
    )
    assert result.status is GoalRuntimeStatus.COMPLETED


@pytest.mark.parametrize(
    "verification,evidence,expected",
    [
        (VerificationStatus.FAILED, "OBSERVED", GoalRuntimeStatus.FAILED),
        (VerificationStatus.INCONCLUSIVE, "OBSERVED", GoalRuntimeStatus.NEEDS_CLARIFICATION),
        (VerificationStatus.UNVERIFIED, "MODEL_PROPOSED", GoalRuntimeStatus.NEEDS_CLARIFICATION),
    ],
)
def test_outcome_gate_never_completes_without_verified_evidence(verification, evidence, expected):
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    result = runtime.complete_from_outcome(
        "goal-1", make_outcome(verification_status=verification, evidence_status=evidence)
    )
    assert result.status is expected
    assert result.status is not GoalRuntimeStatus.COMPLETED


def test_verified_claim_with_unsafe_evidence_is_rejected_and_preserves_state():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    with pytest.raises(ValueError, match="ACTION_VERIFIED or TOOL_VERIFIED"):
        runtime.complete_from_outcome(
            "goal-1",
            make_outcome(
                verification_status=VerificationStatus.VERIFIED,
                evidence_status="OBSERVED",
            ),
        )
    assert runtime.get("goal-1").status is GoalRuntimeStatus.VERIFYING


def test_pause_preserves_progress_and_resume_is_bounded_attempt():
    runtime = GoalRuntime(max_attempts=2, authority_ref="test-authority")
    runtime.submit(make_goal())
    runtime.transition("goal-1", "VALIDATING", "validate")
    runtime.transition("goal-1", "ACCEPTED", "accept")
    runtime.transition("goal-1", "PLANNING", "plan")
    runtime.transition("goal-1", "EXECUTING", "attempt one")
    runtime.update_progress("goal-1", 0.4, "partial")
    paused = runtime.pause("goal-1", "wait for clarification")
    assert paused.progress == 0.4
    assert paused.attempts == 1
    resumed = runtime.resume("goal-1", "clarification received")
    assert resumed.status is GoalRuntimeStatus.EXECUTING
    assert resumed.attempts == 2
    runtime.pause("goal-1", "pause again")
    with pytest.raises(ValueError, match="attempts limit"):
        runtime.resume("goal-1", "third attempt forbidden")


def test_progress_has_bounds_and_is_monotonic():
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    runtime.update_progress("goal-1", 0.25, "quarter")
    with pytest.raises(ValueError, match="cannot decrease"):
        runtime.update_progress("goal-1", 0.2, "backward")
    for invalid in (-0.01, 1.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises((ValueError, TypeError)):
            runtime.update_progress("goal-1", invalid, "invalid")
    assert runtime.update_progress("goal-1", 1, "complete measured work").progress == 1.0


def test_pause_and_terminal_records_cannot_fake_progress():
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    advance_to(runtime, "EXECUTING")
    runtime.pause("goal-1", "wait")
    with pytest.raises(ValueError, match="PAUSED"):
        runtime.update_progress("goal-1", 1.0, "pretend work continued")
    runtime.resume("goal-1", "resume")
    runtime.transition("goal-1", "FAILED", "attempt failed")
    with pytest.raises(ValueError, match="terminal"):
        runtime.update_progress("goal-1", 1.0, "pretend complete")


def test_duplicate_submit_same_content_is_idempotent():
    runtime = GoalRuntime(authority_ref="test-authority")
    original = make_goal()
    first = runtime.submit(original)
    runtime.transition("goal-1", "VALIDATING", "review")
    returned = runtime.submit(make_goal())
    assert returned is runtime.get("goal-1")
    assert returned.goal == original
    assert returned.status is GoalRuntimeStatus.VALIDATING
    assert first.revision == 0
    assert any(event["event"] == "duplicate_submit" for event in runtime.to_dict()["audit"])


def test_duplicate_submit_conflict_is_rejected_and_audited_without_replacing_history():
    runtime = GoalRuntime(authority_ref="test-authority")
    original = make_goal()
    first = runtime.submit(original)
    runtime.transition("goal-1", "VALIDATING", "review")
    duplicate = make_goal(description="different proposed meaning")
    with pytest.raises(ValueError, match="Conflicting duplicate goal_id"):
        runtime.submit(duplicate)
    assert runtime.get("goal-1").goal.description == original.description
    assert runtime.get("goal-1").status is GoalRuntimeStatus.VALIDATING
    payload = runtime.to_dict()
    assert any(event["event"] == "duplicate_submit_conflict" for event in payload["audit"])
    conflict = [event for event in payload["audit"] if event["event"] == "duplicate_submit_conflict"][0]
    assert "submitted_goal" not in conflict
    assert first.revision == 0


def test_parent_goal_id_is_preserved_for_parent_and_child():
    runtime = GoalRuntime(authority_ref="test-authority")
    parent = runtime.submit(make_goal("parent"))
    child = runtime.submit(make_goal("child", parent_goal_id="parent"))
    assert parent.parent_goal_id is None
    assert child.parent_goal_id == "parent"
    assert child.goal.parent_goal_id == "parent"
    assert runtime.get("child").to_dict()["parent_goal_id"] == "parent"


def test_get_active_and_unknown_goal_validation():
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    runtime.submit(make_goal("goal-2"))
    assert [record.goal_id for record in runtime.active()] == ["goal-1", "goal-2"]
    runtime.transition("goal-1", "BLOCKED", "blocked")
    assert [record.goal_id for record in runtime.active()] == ["goal-2"]
    with pytest.raises(KeyError, match="Unknown goal_id"):
        runtime.get("missing")
    with pytest.raises(ValueError, match="goal_id cannot be empty"):
        runtime.get(" ")


@pytest.mark.parametrize("bad_goal", [None, "goal", object()])
def test_submit_rejects_non_goal(bad_goal):
    with pytest.raises(TypeError, match="goal must be a Goal"):
        GoalRuntime(authority_ref="test-authority").submit(bad_goal)


def test_invalid_inputs_are_rejected():
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    with pytest.raises(ValueError, match="Unknown GoalRuntimeStatus"):
        runtime.transition("goal-1", "UNKNOWN", "reason")
    with pytest.raises(TypeError, match="reason must be a string"):
        runtime.transition("goal-1", "VALIDATING", 1)
    with pytest.raises(TypeError, match="outcome must be an Outcome"):
        runtime.complete_from_outcome("goal-1", object())
    with pytest.raises(ValueError, match="max_attempts must be positive"):
        GoalRuntime(max_attempts=0)
    with pytest.raises(TypeError, match="max_attempts must be int"):
        GoalRuntime(max_attempts=True)


def test_serialization_is_stable_json_safe_and_returns_independent_payloads():
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    runtime.update_progress("goal-1", 0.5, "half")
    first = runtime.canonical_json()
    second = runtime.canonical_json()
    assert first == second
    payload = runtime.to_dict()
    assert json.loads(first) == payload
    payload["records"]["goal-1"]["goal"]["desired_state"]["target"]["ready"] = False
    payload["history"]["goal-1"][0]["goal"]["desired_state"]["target"]["ready"] = False
    assert runtime.get("goal-1").goal.desired_state["target"]["ready"] is True
    assert runtime.canonical_json() == first


def test_environment_ids_are_data_only_and_do_not_change_runtime_behavior():
    runtime_a = GoalRuntime(authority_ref="test-authority")
    runtime_b = GoalRuntime(authority_ref="test-authority")
    goal_a = make_goal("same-shape-a", environment_id="environment-a")
    goal_b = make_goal("same-shape-b", environment_id="environment-b")
    runtime_a.submit(goal_a)
    runtime_b.submit(goal_b)
    for runtime, goal_id in ((runtime_a, "same-shape-a"), (runtime_b, "same-shape-b")):
        runtime.transition(goal_id, "VALIDATING", "same validation")
        runtime.transition(goal_id, "ACCEPTED", "same acceptance")
        runtime.transition(goal_id, "PLANNING", "same planning")
        runtime.transition(goal_id, "EXECUTING", "same execution")
        runtime.transition(goal_id, "VERIFYING", "same verification")
    assert runtime_a.get("same-shape-a").status is runtime_b.get("same-shape-b").status
    assert runtime_a.get("same-shape-a").attempts == runtime_b.get("same-shape-b").attempts == 1
    assert runtime_a.get("same-shape-a").goal.constraints["environment_id"] == "environment-a"
    assert runtime_b.get("same-shape-b").goal.constraints["environment_id"] == "environment-b"


def test_unrelated_action_outcome_cannot_complete_goal():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    with pytest.raises(ValueError, match="outcome action_id"):
        runtime.complete_from_outcome(
            "goal-1", make_outcome(action_id="action-other", evidence_refs=("action:action-other",))
        )
    assert runtime.get("goal-1").status is GoalRuntimeStatus.VERIFYING


def test_outcome_from_wrong_environment_cannot_complete_goal():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    with pytest.raises(ValueError, match="environment_id"):
        runtime.complete_from_outcome("goal-1", make_outcome(environment_id="environment-other"))
    assert runtime.get("goal-1").status is GoalRuntimeStatus.VERIFYING


def test_outcome_from_wrong_bound_environment_version_cannot_complete_goal():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime, environment_version="v1")
    with pytest.raises(ValueError, match="environment_version"):
        runtime.complete_from_outcome(
            "goal-1", make_outcome(environment_version="v2")
        )
    assert runtime.get("goal-1").status is GoalRuntimeStatus.VERIFYING


def test_verified_nonterminal_outcome_cannot_complete_goal():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    with pytest.raises(ValueError, match="must be terminal"):
        runtime.complete_from_outcome("goal-1", make_outcome(terminal=False))
    assert runtime.get("goal-1").status is GoalRuntimeStatus.VERIFYING


def test_verified_outcome_without_bound_action_is_rejected_fail_closed():
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    for status in ("VALIDATING", "ACCEPTED", "PLANNING", "EXECUTING", "VERIFYING"):
        runtime.transition("goal-1", status, "setup")
    with pytest.raises(ValueError, match="no explicit action/environment binding"):
        runtime.complete_from_outcome("goal-1", make_outcome())


def test_binding_requires_nonempty_success_refs():
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    with pytest.raises(ValueError, match="success_refs cannot be empty"):
        runtime.bind_action("goal-1", "action-1", "environment-a")


def test_binding_without_structured_goal_reference_is_rejected():
    runtime = GoalRuntime(authority_ref="test-authority")
    goal = make_goal(desired_state={"target": {"ready": True}}, success_criteria=("ready",))
    runtime.submit(goal)
    with pytest.raises(ValueError, match="absent from goal"):
        runtime.bind_action(
            "goal-1",
            "action-1",
            "environment-a",
            success_refs=("ready",),
        )


def test_outcome_without_any_bound_action_reference_cannot_complete_goal():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    with pytest.raises(ValueError, match="outcome action_id"):
        runtime.complete_from_outcome(
            "goal-1",
            make_outcome(
                action_id="action-other", evidence_refs=("unrelated-evidence",)
            ),
        )
    assert runtime.get("goal-1").status is GoalRuntimeStatus.VERIFYING


def test_evidence_reference_cannot_replace_unrelated_outcome_action_id():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    with pytest.raises(ValueError, match="outcome action_id"):
        runtime.complete_from_outcome(
            "goal-1",
            make_outcome(
                action_id="action-other",
                evidence_refs=("action:action-1", "ready"),
            ),
        )
    assert runtime.get("goal-1").status is GoalRuntimeStatus.VERIFYING


def test_verified_outcome_requires_bound_action_and_success_evidence_refs():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    with pytest.raises(ValueError, match="bound action_id"):
        runtime.complete_from_outcome(
            "goal-1", make_outcome(evidence_refs=("ready",))
        )
    assert runtime.get("goal-1").status is GoalRuntimeStatus.VERIFYING


def test_wrong_bound_success_ref_cannot_complete_goal():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    with pytest.raises(ValueError, match="bound success reference"):
        runtime.complete_from_outcome(
            "goal-1",
            make_outcome(evidence_refs=("action:action-1", "threshold")),
        )
    assert runtime.get("goal-1").status is GoalRuntimeStatus.VERIFYING


def test_unknown_goal_cannot_consume_a_verified_outcome():
    runtime = GoalRuntime(authority_ref="test-authority")
    to_verifying(runtime)
    with pytest.raises(KeyError, match="Unknown goal_id"):
        runtime.complete_from_outcome("goal-unknown", make_outcome())
    assert runtime.get("goal-1").status is GoalRuntimeStatus.VERIFYING


def test_constraints_operation_ref_is_not_enough_for_completion_binding():
    runtime = GoalRuntime(authority_ref="test-authority")
    goal = make_goal(
        desired_state={"target": {"ready": True}},
        success_criteria=("ready",),
        constraints={
            "operation_ref": {
                "action_id": "action-1",
                "environment_id": "environment-a",
            }
        },
    )
    runtime.submit(goal)
    runtime.bind_action(
        "goal-1",
        "action-1",
        "environment-a",
        success_refs=("ready",),
    )
    for status in ("VALIDATING", "ACCEPTED", "PLANNING", "EXECUTING", "VERIFYING"):
        runtime.transition("goal-1", status, "setup")
    with pytest.raises(ValueError, match="success_criteria or desired_state"):
        runtime.complete_from_outcome("goal-1", make_outcome())


def test_unconfigured_authority_rejects_lifecycle_transition():
    runtime = GoalRuntime()
    runtime.submit(make_goal())
    with pytest.raises(PermissionError, match="authority required"):
        runtime.transition("goal-1", "VALIDATING", "untrusted caller")
    assert runtime.get("goal-1").status is GoalRuntimeStatus.PROPOSED


def test_authority_checker_denial_rejects_pause_and_preserves_state():
    def checker(_goal_id, target, _authority_ref):
        return target is not GoalRuntimeStatus.PAUSED

    runtime = GoalRuntime(authority_checker=checker)
    runtime.submit(make_goal())
    for status in ("VALIDATING", "ACCEPTED", "PLANNING", "EXECUTING"):
        runtime.transition("goal-1", status, "setup")
    with pytest.raises(PermissionError, match="authority denied"):
        runtime.pause("goal-1", "denied pause")
    assert runtime.get("goal-1").status is GoalRuntimeStatus.EXECUTING


def test_history_retains_prior_immutable_snapshots():
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    first = runtime.get("goal-1")
    runtime.transition("goal-1", "VALIDATING", "review")
    snapshots = runtime.history("goal-1")
    assert [item.status for item in snapshots] == [
        GoalRuntimeStatus.PROPOSED,
        GoalRuntimeStatus.VALIDATING,
    ]
    assert snapshots[0] is first
    assert snapshots[0].revision == 0
    assert runtime.get("goal-1").revision == 1


def test_terminal_status_is_irreversible_and_history_is_preserved():
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    runtime.transition("goal-1", "BLOCKED", "blocked")
    with pytest.raises(ValueError, match="Invalid transition"):
        runtime.transition("goal-1", "VALIDATING", "attempted reversal")
    assert [item.status for item in runtime.history("goal-1")] == [
        GoalRuntimeStatus.PROPOSED,
        GoalRuntimeStatus.BLOCKED,
    ]


def test_audit_does_not_store_reason_or_goal_body():
    runtime = GoalRuntime(authority_ref="test-authority")
    runtime.submit(make_goal())
    runtime.transition("goal-1", "VALIDATING", "sensitive explanation")
    audit_text = json.dumps(runtime.to_dict()["audit"], ensure_ascii=False)
    assert "sensitive explanation" not in audit_text
    assert "description" not in runtime.to_dict()["audit"][0]
    assert "reason_fingerprint" in runtime.to_dict()["audit"][-1]
