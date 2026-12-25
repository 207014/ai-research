"""Tests for the fail-closed, data-only recovery policy."""

import builtins
import json
import socket
import subprocess
from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest

from cognitive_contracts import Action, EvidenceStatus, Goal, Outcome, VerificationStatus
from recovery_policy import (
    AuthorizationState,
    FailureCode,
    FailureContext,
    RecoveryAction,
    RecoveryPolicy,
    RecoveryRecommendation,
    ResetMarker,
    SideEffectState,
)


def make_context(**changes):
    values = {
        "operation_id": "operation-1",
        "reason": "transient_execution_error",
        "outcome_status": VerificationStatus.FAILED,
        "attempts": 0,
        "max_attempts": 3,
        "reversible": True,
        "uncertainty": False,
        "goal_id": "goal-1",
        "evidence_refs": ("evidence-1",),
        "evidence_status": EvidenceStatus.TOOL_VERIFIED,
        "authorization_state": AuthorizationState.AUTHORIZED,
        "environment_id": "environment-a",
        "environment_version": "version-1",
        "idempotency_key": "idem-1",
        "authority_ref": "authority-1",
        "evidence_ref": "evidence-1",
        "receipt_ref": "receipt-1",
        "side_effect_state": SideEffectState.NO_SIDE_EFFECT,
    }
    values.update(changes)
    return FailureContext(**values)


def make_action(**changes):
    values = {
        "action_id": "action-1",
        "action_code": 1,
        "parameters": {},
        "environment_id": "environment-a",
        "reversible": True,
        "permission_level": "operator",
        "action_space_ref": "space-v1",
    }
    values.update(changes)
    return Action(**values)


def make_goal(**changes):
    values = {
        "goal_id": "goal-1",
        "description": "Maintain a valid state",
        "desired_state": {},
        "avoid_state": {},
        "success_criteria": (),
        "constraints": {},
        "budget": {},
    }
    values.update(changes)
    return Goal(**values)


def make_outcome(**changes):
    values = {
        "outcome_id": "outcome-1",
        "environment_id": "environment-a",
        "action_id": "action-1",
        "observation_after": None,
        "verification_status": VerificationStatus.FAILED,
        "evidence_status": "OBSERVED",
        "terminal": False,
        "reason": "failed",
        "evidence_refs": ("evidence-1",),
    }
    values.update(changes)
    return Outcome(**values)


@pytest.mark.parametrize("action", tuple(RecoveryAction))
def test_recovery_actions_are_string_enums_and_validate(action):
    assert isinstance(action, str)
    assert RecoveryAction.validate(action.value) is action


def test_recovery_action_rejects_unknown_or_non_string_values():
    with pytest.raises(ValueError, match="Unknown RecoveryAction"):
        RecoveryAction.validate("EXECUTE")
    with pytest.raises(TypeError, match="action must be a RecoveryAction"):
        RecoveryAction.validate(1)


def test_failure_codes_are_closed_and_validate_exact_values():
    assert FailureCode.validate("transient-execution-error") is FailureCode.TRANSIENT_EXECUTION_ERROR
    assert FailureCode.validate(FailureCode.PLAN_INVALID) is FailureCode.PLAN_INVALID
    with pytest.raises(ValueError, match="Unknown FailureCode"):
        FailureCode.validate("transient_execution_error with extra text")
    with pytest.raises(TypeError, match="FailureCode"):
        FailureCode.validate(1)


@pytest.mark.parametrize(
    "field,value,error",
    (
        ("operation_id", "", ValueError),
        ("reason", " ", ValueError),
        ("goal_id", 1, TypeError),
        ("attempts", -1, ValueError),
        ("attempts", True, TypeError),
        ("max_attempts", 0, ValueError),
        ("max_attempts", 1.5, TypeError),
        ("reversible", 1, TypeError),
        ("uncertainty", "false", TypeError),
        ("evidence_refs", ["evidence-1"], TypeError),
        ("evidence_refs", ("",), ValueError),
    ),
)
def test_failure_context_validates_required_fields(field, value, error):
    with pytest.raises(error):
        make_context(**{field: value})


def test_failure_context_is_frozen_and_serializes_to_mutable_data():
    context = make_context()
    with pytest.raises(FrozenInstanceError):
        context.attempts = 1
    payload = context.to_dict()
    payload["evidence_refs"].append("changed")
    assert context.evidence_refs == ("evidence-1",)


@pytest.mark.parametrize(
    "status",
    (VerificationStatus.UNVERIFIED, VerificationStatus.INCONCLUSIVE),
)
def test_missing_or_inconclusive_verification_abstains_without_retry(status):
    recommendation = RecoveryPolicy().recommend(make_context(outcome_status=status))
    assert recommendation.action is RecoveryAction.ABSTAIN
    assert recommendation.next_attempt_allowed is False
    assert recommendation.requires_user is True


def test_uncertainty_precedes_transient_retry_and_abstains():
    recommendation = RecoveryPolicy().recommend(make_context(uncertainty=True))
    assert recommendation.action is RecoveryAction.ABSTAIN
    assert recommendation.next_attempt_allowed is False


def test_verified_transient_outcome_never_retries():
    recommendation = RecoveryPolicy().recommend(
        make_context(outcome_status=VerificationStatus.VERIFIED)
    )
    assert recommendation.action is RecoveryAction.STOP
    assert recommendation.next_attempt_allowed is False
    assert recommendation.safe is False


def test_failure_code_conflict_with_reason_abstains():
    recommendation = RecoveryPolicy().recommend(
        make_context(
            reason="transient execution error",
            failure_code=FailureCode.PERMISSION_DENIED,
        )
    )
    assert recommendation.action is RecoveryAction.ABSTAIN
    assert recommendation.next_attempt_allowed is False
    assert recommendation.to_dict()["audit"]["failure_code"] is None


def test_reason_with_negation_or_attached_text_does_not_map():
    for reason in (
        "not transient execution error",
        "transient execution error; already handled",
        "prefix transient_execution_error",
    ):
        recommendation = RecoveryPolicy().recommend(make_context(reason=reason))
        assert recommendation.action is RecoveryAction.ABSTAIN
        assert recommendation.next_attempt_allowed is False
        assert recommendation.to_dict()["audit"]["failure_code"] is None


def test_authority_ref_allows_explicit_code_only_when_reason_is_not_mapped():
    recommendation = RecoveryPolicy().recommend(
        make_context(
            reason="provider receipt classifies failure",
            failure_code=FailureCode.TERMINAL_FAILURE,
        )
    )
    assert recommendation.action is RecoveryAction.STOP
    assert recommendation.to_dict()["audit"]["failure_code"] == "terminal_failure"


def test_environment_mismatch_stops_without_environment_name_branching():
    policy = RecoveryPolicy()
    first = policy.recommend(make_context(reason="environment mismatch", operation_id="operation-a"))
    second = policy.recommend(make_context(reason="environment mismatch", operation_id="operation-b"))
    assert first.action is second.action is RecoveryAction.STOP
    assert first.to_dict()["audit"]["operation_id"] != second.to_dict()["audit"]["operation_id"]


def test_unknown_irreversible_side_effect_stops_without_retry():
    recommendation = RecoveryPolicy().recommend(
        make_context(reason="irreversible side effect unknown", reversible=True)
    )
    assert recommendation.action is RecoveryAction.STOP
    assert recommendation.next_attempt_allowed is False


def test_goal_ambiguity_requests_clarification():
    recommendation = RecoveryPolicy().recommend(make_context(reason="goal ambiguous"))
    assert recommendation.action is RecoveryAction.CLARIFY
    assert recommendation.requires_user is True


@pytest.mark.parametrize(
    "reason",
    ("authorization required", "permission denied", "insufficient permission"),
)
def test_permission_failure_requests_authorization(reason):
    recommendation = RecoveryPolicy().recommend(make_context(reason=reason))
    assert recommendation.action is RecoveryAction.REQUEST_AUTHORIZATION
    assert recommendation.requires_user is True
    assert recommendation.next_attempt_allowed is False


def test_evidenced_reversible_rollback_is_recommended_but_not_executed():
    recommendation = RecoveryPolicy().recommend(make_context(reason="rollback required"))
    assert recommendation.action is RecoveryAction.ROLLBACK
    assert recommendation.safe is True
    assert recommendation.to_dict()["audit"]["execution_performed"] is False


@pytest.mark.parametrize(
    "reversible,evidence_refs",
    ((False, ("evidence-1",)), (True, ()), (False, ())),
)
def test_rollback_without_reversibility_and_evidence_stops(reversible, evidence_refs):
    recommendation = RecoveryPolicy().recommend(
        make_context(
            reason="rollback needed",
            reversible=reversible,
            evidence_refs=evidence_refs,
        )
    )
    assert recommendation.action is RecoveryAction.STOP


@pytest.mark.parametrize(
    "reason",
    ("terminal failure", "fatal failure"),
)
def test_terminal_failures_stop(reason):
    recommendation = RecoveryPolicy().recommend(make_context(reason=reason))
    assert recommendation.action is RecoveryAction.STOP


@pytest.mark.parametrize(
    "reason",
    ("plan invalid", "precondition failed", "strategy exhausted"),
)
def test_plan_faults_replan(reason):
    recommendation = RecoveryPolicy().recommend(make_context(reason=reason))
    assert recommendation.action is RecoveryAction.REPLAN
    assert recommendation.next_attempt_allowed is False


def test_reversible_transient_failure_under_limit_retries():
    recommendation = RecoveryPolicy(max_attempts=3).recommend(make_context(attempts=2))
    assert recommendation.action is RecoveryAction.RETRY
    assert recommendation.next_attempt_allowed is True
    assert recommendation.requires_user is False
    assert recommendation.safe is False


@pytest.mark.parametrize("attempts", (3, 4))
def test_transient_failure_at_or_over_context_limit_stops(attempts):
    recommendation = RecoveryPolicy(max_attempts=5).recommend(make_context(attempts=attempts))
    assert recommendation.action is RecoveryAction.STOP
    assert recommendation.next_attempt_allowed is False
    assert recommendation.safe is False


def test_policy_limit_is_stricter_than_context_limit_stops():
    recommendation = RecoveryPolicy(max_attempts=2).recommend(
        make_context(attempts=2, max_attempts=5)
    )
    assert recommendation.action is RecoveryAction.STOP
    assert recommendation.safe is False
    assert recommendation.to_dict()["audit"]["effective_max_attempts"] == 2


def test_irreversible_transient_failure_cannot_retry_automatically():
    recommendation = RecoveryPolicy().recommend(make_context(reversible=False))
    assert recommendation.action is RecoveryAction.STOP
    assert recommendation.next_attempt_allowed is False


def test_unclassified_failed_context_defaults_to_abstention():
    recommendation = RecoveryPolicy().recommend(make_context(reason="unexpected condition"))
    assert recommendation.action is RecoveryAction.ABSTAIN
    assert recommendation.requires_user is True
    assert recommendation.safe is False


def test_negated_transient_text_is_unclassified_and_cannot_retry():
    recommendation = RecoveryPolicy().recommend(
        make_context(reason="not transient_execution_error", details="untrusted text")
    )
    assert recommendation.action is RecoveryAction.ABSTAIN
    assert recommendation.next_attempt_allowed is False
    assert recommendation.to_dict()["audit"]["failure_code"] is None


def test_legacy_context_defaults_unknown_and_fails_closed():
    context = FailureContext(
        operation_id="operation-legacy",
        reason="transient_execution_error",
        outcome_status=VerificationStatus.FAILED,
        attempts=0,
        max_attempts=3,
        reversible=True,
        uncertainty=False,
        goal_id="goal-legacy",
        evidence_refs=("evidence-legacy",),
    )
    recommendation = RecoveryPolicy().recommend(context)
    assert context.authorization_state is AuthorizationState.UNKNOWN
    assert context.environment_id == "UNKNOWN"
    assert context.environment_version == "UNKNOWN"
    assert context.side_effect_state is SideEffectState.UNKNOWN
    assert recommendation.action is RecoveryAction.ABSTAIN
    assert recommendation.next_attempt_allowed is False
    assert recommendation.safe is False


@pytest.mark.parametrize(
    "status",
    ("OBSERVED", "INFERRED", "MODEL_PROPOSED", "SIM_ONLY", "INCONCLUSIVE"),
)
def test_unsafe_evidence_status_cannot_retry(status):
    recommendation = RecoveryPolicy().recommend(make_context(evidence_status=status))
    assert recommendation.action is RecoveryAction.ABSTAIN
    assert recommendation.next_attempt_allowed is False
    assert recommendation.safe is False


@pytest.mark.parametrize(
    "state",
    (
        SideEffectState.NONE,
        SideEffectState.IDEMPOTENT,
        SideEffectState.UNKNOWN,
        SideEffectState.PENDING,
        SideEffectState.COMMITTED,
        SideEffectState.ROLLED_BACK,
    ),
)
def test_non_explicit_safe_side_effect_state_stops_without_retry(state):
    recommendation = RecoveryPolicy().recommend(make_context(side_effect_state=state))
    assert recommendation.action is RecoveryAction.STOP
    assert recommendation.next_attempt_allowed is False
    assert recommendation.safe is False


def test_self_reported_authorization_is_not_sufficient_for_retry():
    recommendation = RecoveryPolicy().recommend(
        make_context(
            authority_ref=None,
            evidence_ref=None,
            receipt_ref=None,
        )
    )
    assert recommendation.action is RecoveryAction.ABSTAIN
    assert recommendation.next_attempt_allowed is False
    assert recommendation.safe is False


@pytest.mark.parametrize(
    "missing_field,expected_action",
    (
        ("authority_ref", RecoveryAction.ABSTAIN),
        ("evidence_ref", RecoveryAction.ABSTAIN),
        ("receipt_ref", RecoveryAction.ABSTAIN),
        ("side_effect_state", RecoveryAction.STOP),
    ),
)
def test_missing_retry_provenance_cannot_retry(missing_field, expected_action):
    changes = {missing_field: None}
    recommendation = RecoveryPolicy().recommend(make_context(**changes))
    assert recommendation.action is expected_action
    assert recommendation.next_attempt_allowed is False
    assert recommendation.safe is False


def test_explicit_safe_to_retry_side_effect_state_is_supported():
    context = make_context(side_effect_state=SideEffectState.SAFE_TO_RETRY)
    recommendation = RecoveryPolicy().recommend(context)
    assert recommendation.action is RecoveryAction.RETRY
    assert recommendation.safe is False


def test_fail_closed_guard_precedes_goal_clarification():
    recommendation = RecoveryPolicy().recommend(
        make_context(reason="goal ambiguous", outcome_status=VerificationStatus.UNVERIFIED)
    )
    assert recommendation.action is RecoveryAction.ABSTAIN


def test_record_appends_history_without_overwriting_prior_entries():
    policy = RecoveryPolicy()
    first = make_context(operation_id="operation-1", attempts=0)
    second = make_context(operation_id="operation-1", attempts=3)
    policy.record(first)
    policy.record(second)
    assert len(policy.history) == 2
    assert policy.history[0][0] is first
    assert policy.history[0][1].action is RecoveryAction.RETRY
    assert policy.history[1][1].action is RecoveryAction.STOP
    assert policy.history[1][1].safe is False


def test_history_returns_immutable_snapshot():
    policy = RecoveryPolicy()
    policy.record(make_context())
    with pytest.raises(AttributeError):
        policy.history.append("invalid")


def test_reset_appends_marker_and_preserves_auditable_history():
    policy = RecoveryPolicy()
    first = make_context(operation_id="operation-a")
    second = make_context(operation_id="operation-b")
    policy.record(first)
    policy.record(second)
    history = policy.reset("operation-a")
    assert len(history) == 3
    assert history[0][0] is first
    assert history[1][0] is second
    assert isinstance(history[2], ResetMarker)
    assert history[2].operation_id == "operation-a"
    assert history[2].to_dict() == {
        "record_type": "reset_marker",
        "operation_id": "operation-a",
        "original_operation_id": "operation-a",
        "reset_event": "RESET",
        "execution_performed": False,
    }
    assert len(policy.query_history("operation-a")) == 2
    assert len(policy.query_history("operation-a", include_reset_markers=False)) == 1
    with pytest.raises(ValueError, match="original_operation_id"):
        ResetMarker("operation-a", original_operation_id="operation-b")


@pytest.mark.parametrize("max_attempts", (0, -1, True, 1.5))
def test_policy_validates_positive_integer_max_attempts(max_attempts):
    error = ValueError if isinstance(max_attempts, int) and not isinstance(max_attempts, bool) else TypeError
    with pytest.raises(error):
        RecoveryPolicy(max_attempts=max_attempts)


def test_retry_recommendation_cannot_be_marked_safe():
    with pytest.raises(ValueError, match="RETRY recommendations must not be marked safe"):
        RecoveryRecommendation(
            RecoveryAction.RETRY,
            "request retry",
            True,
            False,
            True,
            {},
        )


def test_recommendation_deep_freezes_audit_and_returns_mutable_copy():
    audit = {"nested": {"values": [1]}}
    recommendation = RecoveryRecommendation(
        RecoveryAction.ABSTAIN,
        "needs review",
        True,
        True,
        False,
        audit,
    )
    audit["nested"]["values"].append(2)
    assert recommendation.to_dict()["audit"] == {"nested": {"values": [1]}}
    assert isinstance(recommendation.audit, MappingProxyType)
    payload = recommendation.to_dict()
    payload["audit"]["nested"]["values"].append(3)
    assert recommendation.to_dict()["audit"] == {"nested": {"values": [1]}}


def test_serialization_is_stable_compact_and_json_safe():
    policy = RecoveryPolicy()
    context = make_context(goal_id="goal-中文")
    recommendation = policy.recommend(context)
    policy.record(context)
    for value in (context, recommendation, policy):
        encoded = value.canonical_json()
        assert encoded == value.canonical_json()
        assert ": " not in encoded
        assert json.loads(encoded) == value.to_dict()
    assert "goal-中文" in policy.canonical_json()


@pytest.mark.parametrize("environment_id", ("environment-a", "environment-z"))
def test_from_contracts_treats_environment_id_as_contract_data(environment_id):
    context = FailureContext.from_contracts(
        operation_id="operation-1",
        reason="transient execution error",
        outcome=make_outcome(
            environment_id=environment_id,
            evidence_status=EvidenceStatus.TOOL_VERIFIED,
        ),
        attempts=0,
        max_attempts=3,
        action=make_action(environment_id=environment_id),
            goal=make_goal(),
            uncertainty=False,
            authorization_state=AuthorizationState.AUTHORIZED,
            environment_version="version-1",
            authority_ref="authority-1",
            evidence_ref="evidence-1",
            receipt_ref="receipt-1",
            side_effect_state=SideEffectState.NO_SIDE_EFFECT,
        )
    assert RecoveryPolicy().recommend(context).action is RecoveryAction.RETRY



def test_from_contracts_converts_environment_or_action_mismatch_to_stop():
    context = FailureContext.from_contracts(
        operation_id="operation-1",
        reason="transient execution error",
        outcome=make_outcome(environment_id="environment-b", action_id="action-2"),
        attempts=0,
        max_attempts=3,
        action=make_action(environment_id="environment-a", action_id="action-1"),
        goal=make_goal(),
        uncertainty=False,
    )
    assert "contract_mismatch" in context.reason
    assert RecoveryPolicy().recommend(context).action is RecoveryAction.STOP


@pytest.mark.parametrize(
    "outcome,action,goal,error",
    ((object(), make_action(), make_goal(), "outcome"), (make_outcome(), object(), make_goal(), "action"), (make_outcome(), make_action(), object(), "goal")),
)
def test_from_contracts_requires_only_cognitive_contract_types(outcome, action, goal, error):
    with pytest.raises(TypeError, match=f"{error} must be"):
        FailureContext.from_contracts(
            operation_id="operation-1",
            reason="transient error",
            outcome=outcome,
            attempts=0,
            max_attempts=3,
            action=action,
            goal=goal,
            uncertainty=False,
        )


def test_recommend_and_record_do_not_perform_external_side_effects(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("external operation was attempted")

    monkeypatch.setattr(builtins, "open", fail)
    monkeypatch.setattr(socket, "create_connection", fail)
    monkeypatch.setattr(subprocess, "run", fail)
    policy = RecoveryPolicy()
    recommendation = policy.recommend(make_context())
    policy.record(make_context(operation_id="operation-2"))
    assert recommendation.action is RecoveryAction.RETRY
    assert len(policy.history) == 1
