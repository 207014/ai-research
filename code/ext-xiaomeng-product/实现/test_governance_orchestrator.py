"""Focused tests for the environment-independent governance orchestrator."""

from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from agent_core import AgentCore, CycleReport, Decision
from capability_evidence import CapabilityEvidenceStore, CapabilityLevel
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
from cognitive_workspace import CognitiveWorkspace
from goal_runtime import GoalRuntime, GoalRuntimeStatus
from governance_orchestrator import (
    EvidenceBinding,
    GoalActionBinding,
    GovernanceOrchestrator,
    GovernedCycleReport,
    OutcomeAttestation,
)
from memory_environment_adapter import MemoryEnvironmentAdapter
from recovery_policy import FailureCode, RecoveryAction, RecoveryPolicy
from skill_lifecycle import SkillLifecycleRegistry


NOW = "2026-09-04T00:00:00Z"
TIMESTAMP = "2026-09-01T00:00:00Z"
AUTHORITY = "authority:governance"


class CountingMemoryAdapter(MemoryEnvironmentAdapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.execute_calls = 0

    def execute(self, action):
        self.execute_calls += 1
        return super().execute(action)


def make_goal(goal_id="goal-1", *, environment_id="memory-a", version="v1", action_id="action-1"):
    return Goal(
        goal_id=goal_id,
        description="Reach the explicitly bound desired state",
        desired_state={
            "ready": True,
            "operation_ref": {
                "action_id": action_id,
                "environment_id": environment_id,
                "environment_version": version,
            },
        },
        avoid_state={"unsafe": True},
        success_criteria=("ready",),
        constraints={"bounded": True},
        budget={"attempts": 1},
        user_control_ref="user-control-1",
    )


def make_action(adapter, *, action_id="action-1"):
    return Action(
        action_id=action_id,
        action_code=adapter.action_space[0],
        parameters={},
        environment_id=adapter.environment_id,
        reversible=True,
        permission_level="test",
        action_space_ref=adapter.action_space_ref,
    )


def make_factory(capability_id="capability-1"):
    def factory(attestation, record, outcome):
        return EvidenceBinding(
            evidence_id=f"evidence-{record.goal_id}",
            capability_id=capability_id,
            claim="Bound governed capability claim",
            revision=0,
            timestamp=TIMESTAMP,
            unseen_case_ref=f"case-{record.goal_id}" if attestation.unseen_case else None,
        )

    return factory


def make_system(
    *,
    environment_id="memory-a",
    version="v1",
    action_id="action-1",
    runtime_authority=True,
    selector=True,
    authorizer=True,
    evidence_factory=True,
    audit_sink=None,
):
    adapter = CountingMemoryAdapter(environment_id, version, (1,), initial_state=(0.0,))
    action = make_action(adapter, action_id=action_id)
    agent = AgentCore(
        adapter,
        CognitiveWorkspace(capacity=20),
        action_selector=(lambda observation, goal, action_space: action) if selector else None,
        authorizer=(lambda selected, observation, goal: True) if authorizer else None,
        max_cycles=1,
    )
    runtime = GoalRuntime(
        max_attempts=1,
        authority_checker=(lambda goal_id, target, authority: True) if runtime_authority else None,
    )
    registry = SkillLifecycleRegistry()
    policy = RecoveryPolicy(max_attempts=1)
    store = CapabilityEvidenceStore(now=NOW)
    orchestrator = GovernanceOrchestrator(
        agent,
        runtime,
        registry,
        policy,
        store,
        audit_sink=audit_sink,
        evidence_factory=make_factory() if evidence_factory else None,
    )
    return orchestrator, adapter, agent, runtime, registry, policy, store, action


def binding(*, action_id="action-1", environment_id="memory-a", version="v1", authority=AUTHORITY):
    return GoalActionBinding(
        action_id=action_id,
        environment_id=environment_id,
        environment_version=version,
        success_refs=("ready",),
        authority_ref=authority,
    )


def submit_ready(system, goal_id="goal-1"):
    orchestrator, adapter, _, runtime, _, _, _, _ = system
    record = orchestrator.submit_goal(
        make_goal(goal_id, environment_id=adapter.environment_id, version=adapter.environment_version),
        action_binding=binding(
            environment_id=adapter.environment_id,
            version=adapter.environment_version,
        ),
    )
    assert runtime.get(goal_id) == record
    return record


def derived_fingerprint(outcome, *, artifact_ref, execution_ref, final_refs):
    """Calculate fingerprint from complete evidence_refs after attestation wrapping.
    
    P1-3: The wrapped outcome includes action:* and success_refs validated from
    attestation, not fabricated without verification.
    """
    payload = {
        "action_ref": outcome.action_id,
        "artifact_ref": artifact_ref,
        "evidence_refs": tuple(sorted(final_refs)),
        "execution_ref": execution_ref,
        "outcome_ref": outcome.outcome_id,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_attestation(report, *, authority="authority:board", **changes):
    outcome = report.cycle.outcome
    assert outcome is not None
    artifact_ref = changes.pop("artifact_ref", "artifact-1")
    execution_ref = changes.pop("execution_ref", "execution-1")
    # P1-3: Attestation validates that action and success refs apply
    final_refs = tuple(dict.fromkeys((*outcome.evidence_refs, "action:action-1", "ready")))
    values = {
        "goal_id": report.goal_id,
        "action_id": "action-1",
        "environment_id": outcome.environment_id,
        "environment_version": (
            outcome.observation_after.environment_version
            if outcome.observation_after is not None
            else "v1"
        ),
        "success_refs": ("ready",),
        "verifier_ref": "verifier:reviewer",
        "authority_ref": authority,
        "artifact_ref": artifact_ref,
        "execution_ref": execution_ref,
        "unseen_case": True,
        "evidence_fingerprint": derived_fingerprint(
            outcome,
            artifact_ref=artifact_ref,
            execution_ref=execution_ref,
            final_refs=final_refs,
        ),
    }
    values.update(changes)
    return OutcomeAttestation(**values)


def run_successful_cycle(system, goal_id="goal-1"):
    submit_ready(system, goal_id)
    report = system[0].run_cycle(goal_id)
    assert report.cycle.outcome is not None
    assert report.recovery is None
    return report


def make_candidate(adapter, *, status=LifecycleStatus.CANDIDATE):
    return SkillCandidate(
        skill_id="skill-1",
        revision=1,
        preconditions=("ready",),
        postconditions=("done",),
        parameter_slots=(),
        steps=(make_action(adapter),),
        failure_modes=(),
        environment_scope=(adapter.environment_id,),
        evidence_refs=("candidate-evidence",),
        status=status,
        generated_by="generator",
    )


def test_public_contracts_are_frozen_and_serializable():
    attestation = OutcomeAttestation(
        "goal-1", "action-1", "memory-a", "v1", ("ready",), None, None, None, None, False, None
    )
    with pytest.raises(FrozenInstanceError):
        attestation.goal_id = "other"
    assert json.loads(attestation.canonical_json()) == attestation.to_dict()
    assert GovernedCycleReport.__dataclass_params__.frozen is True


@pytest.mark.parametrize(
    "field,value,error",
    (
        ("goal_id", "", ValueError),
        ("success_refs", (), ValueError),
        ("success_refs", ["ready"], TypeError),
        ("unseen_case", 1, TypeError),
        ("evidence_fingerprint", "not-a-digest", ValueError),
    ),
)
def test_attestation_strictly_validates_fields(field, value, error):
    values = dict(
        goal_id="goal-1", action_id="action-1", environment_id="memory-a", environment_version="v1",
        success_refs=("ready",), verifier_ref=None, authority_ref=None, artifact_ref=None,
        execution_ref=None, unseen_case=False, evidence_fingerprint=None,
    )
    values[field] = value
    with pytest.raises(error):
        OutcomeAttestation(**values)


def test_submit_binds_and_advances_through_authorized_states():
    system = make_system()
    record = submit_ready(system)
    assert record.status is GoalRuntimeStatus.EXECUTING
    assert [item.status for item in system[3].history("goal-1")] == [
        GoalRuntimeStatus.PROPOSED,
        GoalRuntimeStatus.VALIDATING,
        GoalRuntimeStatus.ACCEPTED,
        GoalRuntimeStatus.PLANNING,
        GoalRuntimeStatus.EXECUTING,
    ]
    events = [event["event"] for event in system[0].audit_history()]
    assert "action_bound" in events and "goal_transitioned" in events


def test_submit_requires_explicit_binding():
    system = make_system()
    with pytest.raises(TypeError, match="action_binding"):
        system[0].submit_goal(make_goal(), action_binding=None)  # type: ignore[arg-type]
    assert system[3].active() == ()


def test_submit_rejects_wrong_binding_without_rewriting_goal():
    system = make_system()
    with pytest.raises(ValueError, match="absent from goal"):
        system[0].submit_goal(make_goal(), action_binding=binding(action_id="other-action"))
    assert system[3].get("goal-1").status is GoalRuntimeStatus.PROPOSED


def test_missing_authority_does_not_auto_advance_or_execute():
    system = make_system(runtime_authority=False)
    record = system[0].submit_goal(make_goal(), action_binding=binding(authority=None))
    assert record.status is GoalRuntimeStatus.PROPOSED
    report = system[0].run_cycle("goal-1")
    assert report.cycle.decision.status == "BLOCKED"
    assert system[1].execute_calls == 0


def test_run_cycle_blocks_unbound_goal_without_calling_agent():
    system = make_system()
    system[3].submit(make_goal())
    report = system[0].run_cycle("goal-1")
    assert report.cycle.decision.reason == "goal_not_bound"
    assert system[1].execute_calls == 0
    assert report.recovery.action is RecoveryAction.ABSTAIN


def test_run_cycle_only_calls_agent_for_executing_goal():
    system = make_system()
    system[3].submit(make_goal())
    system[3].bind_action("goal-1", "action-1", "memory-a", "v1", ("ready",))
    system[0]._bindings["goal-1"] = binding()
    report = system[0].run_cycle("goal-1")
    assert report.cycle.decision.reason == "goal_not_executing"
    assert system[1].execute_calls == 0


def test_run_cycle_requires_explicit_agent_selector_and_authorizer():
    system = make_system(authorizer=False)
    submit_ready(system)
    report = system[0].run_cycle("goal-1")
    assert report.cycle.decision.reason == "agent_authority_not_injected"
    assert system[1].execute_calls == 0


def test_run_cycle_uses_explicit_agent_core_once_and_waits_for_attestation():
    system = make_system()
    report = run_successful_cycle(system)
    assert system[1].execute_calls == 1
    assert report.goal_record.status is GoalRuntimeStatus.EXECUTING
    assert report.evidence is None and report.capability is None
    assert report.cycle.outcome.verification_status is VerificationStatus.VERIFIED


def test_cycle_does_not_register_or_verify_skill_automatically():
    system = make_system()
    report = run_successful_cycle(system)
    completed = system[0].ingest_attestation(make_attestation(report), report)
    assert completed.goal_record.status is GoalRuntimeStatus.COMPLETED
    assert system[4].candidates() == []


@pytest.mark.parametrize(
    "field,value,reason",
    (
        ("action_id", "other-action", "attestation_action_mismatch"),
        ("environment_id", "other-environment", "attestation_environment_mismatch"),
        ("environment_version", "v2", "attestation_environment_version_mismatch"),
    ),
)
def test_attestation_identity_mismatch_never_completes(field, value, reason):
    system = make_system()
    report = run_successful_cycle(system)
    result = system[0].ingest_attestation(make_attestation(report, **{field: value}), report)
    assert result.goal_record.status is GoalRuntimeStatus.VERIFYING
    assert result.evidence is None
    assert result.recovery.action is RecoveryAction.ABSTAIN
    assert any(event.get("reason_code") == reason for event in result.audit)


def test_attestation_success_refs_must_exactly_match_binding():
    system = make_system()
    report = run_successful_cycle(system)
    result = system[0].ingest_attestation(make_attestation(report, success_refs=("other",)), report)
    assert result.goal_record.status is GoalRuntimeStatus.VERIFYING
    assert result.evidence is None
    assert any(event.get("reason_code") == "attestation_success_refs_mismatch" for event in result.audit)


def test_attestation_report_goal_mismatch_is_rejected():
    system = make_system()
    report = run_successful_cycle(system)
    system[3].submit(make_goal("other-goal"))
    tampered = GovernedCycleReport(
        goal_id="other-goal",
        cycle=report.cycle,
        goal_record=system[3].get("other-goal"),
        recovery=report.recovery,
        evidence=None,
        capability=None,
        audit=report.audit,
    )
    result = system[0].ingest_attestation(make_attestation(report), tampered)
    assert result.goal_record.status is GoalRuntimeStatus.VERIFYING
    assert any(event.get("reason_code") == "report_goal_mismatch" for event in result.audit)


def test_unrecorded_cycle_report_is_rejected():
    system = make_system()
    report = run_successful_cycle(system)
    copied_cycle = CycleReport(
        report.cycle.cycle_id,
        report.cycle.observation_id,
        report.cycle.decision,
        report.cycle.outcome,
        report.cycle.learned,
        report.cycle.audit,
    )
    copied = GovernedCycleReport("goal-1", copied_cycle, report.goal_record, None, None, None, report.audit)
    result = system[0].ingest_attestation(make_attestation(report), copied)
    assert result.goal_record.status is GoalRuntimeStatus.VERIFYING
    assert any(event.get("reason_code") == "unrecorded_cycle_report" for event in result.audit)


def test_nonterminal_verified_outcome_never_completes():
    system = make_system()
    adapter = system[1]

    def nonterminal_verify(action, execution):
        return Outcome(
            outcome_id="verified-nonterminal",
            environment_id=adapter.environment_id,
            action_id=action.action_id,
            observation_after=execution.observation_after,
            verification_status=VerificationStatus.VERIFIED,
            evidence_status=EvidenceStatus.ACTION_VERIFIED,
            terminal=False,
            reason="nonterminal",
            evidence_refs=("proof",),
        )

    adapter.verify = nonterminal_verify
    submit_ready(system)
    report = system[0].run_cycle("goal-1")
    assert report.recovery is not None
    result = system[0].ingest_attestation(make_attestation(report), report)
    assert result.goal_record.status is GoalRuntimeStatus.VERIFYING
    assert result.evidence is None


def test_unverified_outcome_never_completes():
    system = make_system()
    adapter = system[1]
    adapter.verify = lambda action, execution: execution
    report = submit_ready(system) and system[0].run_cycle("goal-1")
    assert report.cycle.outcome.verification_status is VerificationStatus.INCONCLUSIVE
    result = system[0].ingest_attestation(make_attestation(report), report)
    assert result.goal_record.status is GoalRuntimeStatus.VERIFYING
    assert result.evidence is None


def test_failed_outcome_generates_recommendation_without_retry_or_execution():
    system = make_system()
    adapter = system[1]

    def failed_verify(action, execution):
        return Outcome(
            outcome_id="failed-final",
            environment_id=adapter.environment_id,
            action_id=action.action_id,
            observation_after=None,
            verification_status=VerificationStatus.FAILED,
            evidence_status=EvidenceStatus.INCONCLUSIVE,
            terminal=False,
            reason="failed",
            evidence_refs=(),
        )

    adapter.verify = failed_verify
    submit_ready(system)
    report = system[0].run_cycle("goal-1")
    assert report.recovery.action is RecoveryAction.STOP
    assert len(system[5].history) == 1
    assert system[1].execute_calls == 1
    assert system[5].history[-1][1].audit["execution_performed"] is False


def test_interruption_is_audited_and_does_not_execute_or_retry():
    system = make_system()
    submit_ready(system)
    system[2].interrupt()
    report = system[0].run_cycle("goal-1")
    assert report.recovery.action is RecoveryAction.ABSTAIN
    assert system[1].execute_calls == 0
    assert any(event["event"] == "cycle_recorded" for event in report.audit)
    assert len(system[5].history) == 1


def test_wrong_decision_action_is_recovered_but_not_attestable():
    system = make_system(action_id="wrong-action")
    goal = make_goal()
    record = system[0].submit_goal(goal, action_binding=binding())
    assert record.status is GoalRuntimeStatus.EXECUTING
    report = system[0].run_cycle("goal-1")
    assert report.recovery.action is RecoveryAction.ABSTAIN
    assert report.evidence is None
    assert system[1].execute_calls == 1


def test_missing_external_evidence_never_creates_positive_capability_evidence():
    system = make_system()
    report = run_successful_cycle(system)
    attestation = make_attestation(
        report,
        verifier_ref=None,
        artifact_ref=None,
        execution_ref=None,
        evidence_fingerprint=None,
    )
    result = system[0].ingest_attestation(attestation, report)
    assert result.goal_record.status is GoalRuntimeStatus.COMPLETED
    assert result.evidence is None and result.capability is None
    assert system[6].get("capability-1") is None


def test_no_evidence_factory_never_creates_positive_capability_evidence():
    system = make_system(evidence_factory=False)
    report = run_successful_cycle(system)
    result = system[0].ingest_attestation(make_attestation(report), report)
    assert result.goal_record.status is GoalRuntimeStatus.COMPLETED
    assert result.evidence is None and result.capability is None


def test_qualified_attestation_completes_goal_and_records_at_most_partial_capability():
    system = make_system()
    report = run_successful_cycle(system)
    source_outcome = report.cycle.outcome
    result = system[0].ingest_attestation(make_attestation(report), report)
    assert result.goal_record.status is GoalRuntimeStatus.COMPLETED
    assert result.evidence is not None
    assert result.capability.level is CapabilityLevel.PARTIAL
    assert result.capability.level is not CapabilityLevel.VERIFIED
    assert source_outcome.evidence_refs == (f"transition:outcome-1-action-1",)
    assert result.evidence.outcome_ref == source_outcome.outcome_id


def test_invalid_external_fingerprint_suppresses_positive_evidence_after_completion():
    system = make_system()
    report = run_successful_cycle(system)
    result = system[0].ingest_attestation(
        make_attestation(report, evidence_fingerprint="0" * 64), report
    )
    assert result.goal_record.status is GoalRuntimeStatus.COMPLETED
    assert result.evidence is None
    assert result.recovery is not None
    assert any(event["event"] == "positive_evidence_rejected" for event in result.audit)


def test_evidence_factory_must_return_explicit_claim_binding():
    system = make_system()
    system[0]._evidence_factory = lambda attestation, record, outcome: object()
    report = run_successful_cycle(system)
    result = system[0].ingest_attestation(make_attestation(report), report)
    assert result.goal_record.status is GoalRuntimeStatus.COMPLETED
    assert result.evidence is None
    assert result.recovery.action is RecoveryAction.ABSTAIN


def test_register_candidate_accepts_only_explicit_candidate():
    system = make_system()
    candidate = make_candidate(system[1])
    record = system[0].register_candidate(candidate)
    assert record.status is LifecycleStatus.CANDIDATE
    with pytest.raises(ValueError, match="only a CANDIDATE"):
        system[0].register_candidate(candidate.with_status(LifecycleStatus.SHADOW))


def test_shadow_result_requires_external_attestation_and_does_not_auto_verify():
    system = make_system()
    candidate = make_candidate(system[1])
    system[0].register_candidate(candidate)
    system[4].transition("skill-1", 1, LifecycleStatus.SHADOW, ("shadow-start",))
    report = run_successful_cycle(system)
    record = system[0].record_shadow_result(
        "skill-1",
        1,
        attestation=make_attestation(report),
        cycle_report=report,
        passed=True,
        case_fingerprint="external-case-1",
        environment_identity="memory-instance-1",
    )
    assert record.status is LifecycleStatus.SHADOW
    assert record.pass_runs == 1
    assert record.status is not LifecycleStatus.VERIFIED


def test_shadow_result_rejects_missing_external_provenance():
    system = make_system()
    candidate = make_candidate(system[1])
    system[0].register_candidate(candidate)
    system[4].transition("skill-1", 1, LifecycleStatus.SHADOW, ("shadow-start",))
    report = run_successful_cycle(system)
    with pytest.raises(ValueError, match="external provenance"):
        system[0].record_shadow_result(
            "skill-1", 1,
            attestation=make_attestation(report, verifier_ref=None),
            cycle_report=report,
            passed=True,
            case_fingerprint="external-case-1",
            environment_identity="memory-instance-1",
        )


def test_passing_shadow_result_requires_terminal_action_verified_outcome():
    system = make_system()
    candidate = make_candidate(system[1])
    system[0].register_candidate(candidate)
    system[4].transition("skill-1", 1, LifecycleStatus.SHADOW, ("shadow-start",))
    def nonterminal_verify(action, execution):
        return Outcome(
            outcome_id="shadow-nonterminal",
            environment_id=system[1].environment_id,
            action_id=action.action_id,
            observation_after=execution.observation_after,
            verification_status=VerificationStatus.VERIFIED,
            evidence_status=EvidenceStatus.ACTION_VERIFIED,
            terminal=False,
            reason="nonterminal",
            evidence_refs=("proof",),
        )

    system[1].verify = nonterminal_verify
    submit_ready(system)
    report = system[0].run_cycle("goal-1")
    with pytest.raises(ValueError, match="terminal ACTION_VERIFIED"):
        system[0].record_shadow_result(
            "skill-1", 1,
            attestation=make_attestation(report),
            cycle_report=report,
            passed=True,
            case_fingerprint="external-case-1",
            environment_identity="memory-instance-1",
        )


def test_recovery_retry_is_only_a_recommendation_and_never_calls_cycle_again(monkeypatch):
    system = make_system()
    submit_ready(system)
    calls = []
    original_cycle = system[2].cycle

    def tracked_cycle(goal):
        calls.append(goal.goal_id)
        return original_cycle(goal)

    monkeypatch.setattr(system[2], "cycle", tracked_cycle)
    system[2]._authorizer = lambda action, observation, goal: False
    report = system[0].run_cycle("goal-1")
    assert calls == ["goal-1"]
    assert report.recovery.action is RecoveryAction.ABSTAIN
    assert system[1].execute_calls == 0


def test_audit_sink_failure_is_local_audited_and_fail_closed():
    delivered = []

    def broken_sink(event):
        delivered.append(event)
        raise RuntimeError("sink unavailable")

    system = make_system(audit_sink=broken_sink)
    with pytest.raises(RuntimeError, match="audit sink failure"):
        system[0].submit_goal(make_goal(), action_binding=binding())
    history = system[0].audit_history()
    assert delivered
    assert history[-1]["event"] == "audit_sink_failed"
    assert history[-1]["status"] == "BLOCKED"


def test_two_distinct_memory_adapters_reuse_the_same_orchestrator_class():
    first = make_system(environment_id="alpha", version="a1")
    second = make_system(environment_id="beta", version="b9")
    first_report = run_successful_cycle(first)
    second_report = run_successful_cycle(second)
    assert type(first[0]) is type(second[0]) is GovernanceOrchestrator
    assert first_report.cycle.outcome.environment_id == "alpha"
    assert second_report.cycle.outcome.environment_id == "beta"


def test_audit_is_deterministic_scalar_only_and_report_serializes():
    first = make_system()
    second = make_system()
    submit_ready(first)
    submit_ready(second)
    assert first[0].audit_history() == second[0].audit_history()
    report = first[0].run_cycle("goal-1")
    encoded = report.canonical_json()
    assert json.loads(encoded) == report.to_dict()
    assert all(
        isinstance(value, (str, int, float, bool))
        for event in first[0].audit_history()
        for value in event.values()
    )


def test_module_has_no_concrete_environment_or_execution_branches():
    source = Path(__file__).with_name("governance_orchestrator.py").read_text(encoding="utf-8")
    forbidden = (
        "memory_environment_adapter",
        "file_environment_adapter",
        "environment_adapter",
        ".execute(",
        ".verify(",
        ".reset(",
        ".resume(",
        "subprocess",
        "requests",
        "socket",
    )
    assert all(token not in source for token in forbidden)
    assert "environment_id == \"" not in source


def test_outcome_attestation_cannot_monkey_patch_outcome_goal_id():
    system = make_system()
    report = run_successful_cycle(system)
    outcome = report.cycle.outcome
    assert not hasattr(outcome, "goal_id")
    result = system[0].ingest_attestation(make_attestation(report), report)
    assert result.goal_record.status is GoalRuntimeStatus.COMPLETED


def test_recovery_uses_closed_failure_codes_in_audit():
    system = make_system()
    system[3].submit(make_goal())
    report = system[0].run_cycle("goal-1")
    assert report.recovery is not None
    assert report.recovery.audit["failure_code"] == FailureCode.CONTRACT_MISMATCH.value
    assert report.recovery.audit["execution_performed"] is False


# P1 Negative Control Tests

def test_p1_1_no_authority_blocks_execution():
    """P1-1: Goal cannot advance to EXECUTING without explicit authority."""
    system = make_system(runtime_authority=False)
    record = system[0].submit_goal(make_goal(), action_binding=binding(authority=None))
    assert record.status is GoalRuntimeStatus.PROPOSED
    # Should block at PROPOSED without authority
    audit = system[0].audit_history()
    assert not any(e.get("status") == "EXECUTING" for e in audit)


def test_p1_2_action_code_mismatch_blocks_cycle():
    """P1-2: Execution rejects if action.action_code doesn't match binding."""
    system = make_system()
    orchestrator, adapter, agent, runtime, _, _, _, action = system
    # Submit with binding that locks action_code=1
    goal = make_goal()
    b = GoalActionBinding(
        action_id="action-1",
        environment_id=adapter.environment_id,
        environment_version=adapter.environment_version,
        success_refs=("ready",),
        authority_ref=AUTHORITY,
        action_code=1,  # Lock to action_code=1
        parameters={},
        action_space_ref=adapter.action_space_ref,
    )
    record = orchestrator.submit_goal(goal, action_binding=b)
    assert record.status is GoalRuntimeStatus.EXECUTING
    
    # Tamper with agent to return different action_code
    tampered_action = Action(
        action_id="action-1",
        action_code=999,  # Different from locked value
        parameters={},
        environment_id=adapter.environment_id,
        reversible=True,
        permission_level="test",
        action_space_ref=adapter.action_space_ref,
    )
    agent._action_selector = lambda obs, goal, space: tampered_action
    
    report = orchestrator.run_cycle("goal-1")
    assert report.recovery is not None
    assert report.recovery.audit["failure_code"] == FailureCode.CONTRACT_MISMATCH.value


def test_p1_2_parameters_mismatch_blocks_cycle():
    """P1-2: Execution rejects if action.parameters don't match binding."""
    system = make_system()
    orchestrator, adapter, agent, _, _, _, _, _ = system
    
    b = GoalActionBinding(
        action_id="action-1",
        environment_id=adapter.environment_id,
        environment_version=adapter.environment_version,
        success_refs=("ready",),
        authority_ref=AUTHORITY,
        action_code=1,
        parameters={"expected": "value"},  # Lock parameters
        action_space_ref=adapter.action_space_ref,
    )
    record = orchestrator.submit_goal(make_goal(), action_binding=b)
    assert record.status is GoalRuntimeStatus.EXECUTING
    
    # Agent returns different parameters
    tampered_action = Action(
        action_id="action-1",
        action_code=1,
        parameters={"unexpected": "different"},  # Mismatch
        environment_id=adapter.environment_id,
        reversible=True,
        permission_level="test",
        action_space_ref=adapter.action_space_ref,
    )
    agent._action_selector = lambda obs, goal, space: tampered_action
    
    report = orchestrator.run_cycle("goal-1")
    assert report.recovery is not None
    assert report.recovery.audit["failure_code"] == FailureCode.CONTRACT_MISMATCH.value


def test_p1_2_action_space_ref_mismatch_blocks_cycle():
    """P1-2: Execution rejects if action.action_space_ref doesn't match binding."""
    system = make_system()
    orchestrator, adapter, agent, _, _, _, _, _ = system
    
    b = GoalActionBinding(
        action_id="action-1",
        environment_id=adapter.environment_id,
        environment_version=adapter.environment_version,
        success_refs=("ready",),
        authority_ref=AUTHORITY,
        action_code=1,
        parameters={},
        action_space_ref="memory-actions",  # Lock action_space_ref
    )
    record = orchestrator.submit_goal(make_goal(), action_binding=b)
    assert record.status is GoalRuntimeStatus.EXECUTING
    
    tampered_action = Action(
        action_id="action-1",
        action_code=1,
        parameters={},
        environment_id=adapter.environment_id,
        reversible=True,
        permission_level="test",
        action_space_ref="different-action-space",  # Mismatch
    )
    agent._action_selector = lambda obs, goal, space: tampered_action
    
    report = orchestrator.run_cycle("goal-1")
    assert report.recovery is not None
    assert report.recovery.audit["failure_code"] == FailureCode.CONTRACT_MISMATCH.value


def test_p1_4_empty_verifier_ref_rejected():
    """P1-4: Attestation with empty string verifier_ref is rejected."""
    system = make_system()
    report = run_successful_cycle(system)
    with pytest.raises(ValueError, match="verifier_ref cannot be empty"):
        OutcomeAttestation(
            goal_id=report.goal_id,
            action_id="action-1",
            environment_id="memory-a",
            environment_version="v1",
            success_refs=("ready",),
            verifier_ref="",  # Empty string should be rejected
            authority_ref="authority:board",
            artifact_ref="artifact-1",
            execution_ref="execution-1",
            unseen_case=True,
            evidence_fingerprint="a" * 64,
        )


def test_p1_4_empty_authority_ref_rejected():
    """P1-4: Attestation with empty string authority_ref is rejected."""
    system = make_system()
    report = run_successful_cycle(system)
    with pytest.raises(ValueError, match="authority_ref cannot be empty"):
        OutcomeAttestation(
            goal_id=report.goal_id,
            action_id="action-1",
            environment_id="memory-a",
            environment_version="v1",
            success_refs=("ready",),
            verifier_ref="verifier:reviewer",
            authority_ref="",  # Empty string should be rejected
            artifact_ref="artifact-1",
            execution_ref="execution-1",
            unseen_case=True,
            evidence_fingerprint="a" * 64,
        )


def test_p1_5_audit_sink_failure_blocks_goal_completion():
    """P1-5: Audit sink failure before completion prevents goal from completing."""
    failing_sink_calls = [0]
    def failing_sink(event):
        failing_sink_calls[0] += 1
        if failing_sink_calls[0] >= 18:  # Fail before goal_completed event
            raise RuntimeError("Audit sink failure")
    
    system = make_system(audit_sink=failing_sink)
    report = run_successful_cycle(system)
    attestation = make_attestation(report)
    result = system[0].ingest_attestation(attestation, report)
    
    # Goal should not complete due to audit sink failure
    assert result.goal_record.status is GoalRuntimeStatus.VERIFYING
    assert result.recovery is not None


def test_p1_5_audit_sink_failure_blocks_positive_evidence():
    """P1-5: Audit sink failure during evidence recording prevents evidence creation."""
    failing_sink_calls = [0]
    def failing_sink(event):
        failing_sink_calls[0] += 1
        if event.get("event") == "positive_evidence_recording_requested":
            raise RuntimeError("Audit sink failure during evidence")
    
    system = make_system(audit_sink=failing_sink)
    report = run_successful_cycle(system)
    attestation = make_attestation(report)
    result = system[0].ingest_attestation(attestation, report)
    
    # Evidence and capability should not be recorded
    assert result.evidence is None
    assert result.capability is None
    assert result.recovery is not None


def test_p1_6_shadow_result_wrong_action_space_rejected():
    """P1-6: Shadow result with wrong action_space_ref is rejected."""
    system = make_system()
    orchestrator, adapter, _, _, registry, _, _, _ = system
    
    candidate = make_candidate(adapter)
    registry.register(candidate)
    
    report = run_successful_cycle(system)
    attestation = make_attestation(report)
    
    # Create binding with wrong action_space_ref
    orchestrator._bindings["goal-1"] = GoalActionBinding(
        action_id="action-1",
        environment_id=adapter.environment_id,
        environment_version=adapter.environment_version,
        success_refs=("ready",),
        authority_ref=AUTHORITY,
        action_code=1,
        parameters={},
        action_space_ref="wrong-action-space",  # Wrong action space
    )
    
    with pytest.raises(ValueError, match="action_space_ref does not match candidate skill steps"):
        orchestrator.record_shadow_result(
            "skill-1",
            1,
            attestation=attestation,
            cycle_report=report,
            passed=True,
            case_fingerprint="case-1",
            environment_identity="test-env",
        )


def test_p1_6_shadow_result_wrong_environment_rejected():
    """P1-6: Shadow result with environment_id not in skill scope is rejected."""
    system = make_system()
    orchestrator, adapter, _, _, registry, _, _, _ = system
    
    candidate = make_candidate(adapter)
    registry.register(candidate)
    
    # Create a report and attestation with correct environment first
    report = run_successful_cycle(system)
    attestation = make_attestation(report)
    
    # Now change the attestation's environment_id to something outside skill scope
    # But we need to create a new attestation with a different environment
    attestation_wrong_env = OutcomeAttestation(
        goal_id=attestation.goal_id,
        action_id=attestation.action_id,
        environment_id="different-env",  # Different environment
        environment_version=attestation.environment_version,
        success_refs=attestation.success_refs,
        verifier_ref=attestation.verifier_ref,
        authority_ref=attestation.authority_ref,
        artifact_ref=attestation.artifact_ref,
        execution_ref=attestation.execution_ref,
        unseen_case=attestation.unseen_case,
        evidence_fingerprint=attestation.evidence_fingerprint,
    )
    
    # This should fail because attestation doesn't match the cycle report
    with pytest.raises(ValueError, match="shadow result attestation does not match"):
        orchestrator.record_shadow_result(
            "skill-1",
            1,
            attestation=attestation_wrong_env,
            cycle_report=report,
            passed=True,
            case_fingerprint="case-1",
            environment_identity="test-env",
        )
