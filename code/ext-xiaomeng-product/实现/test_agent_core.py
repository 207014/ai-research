"""Focused fail-closed tests for the environment-neutral AgentCore.

All adapters here are deterministic in-memory doubles. No external operation is
used by this test module.
"""

from __future__ import annotations

import json

import pytest

from agent_core import AgentCore, CycleReport, Decision
from cognitive_contracts import (
    Action,
    EvidenceStatus,
    Goal,
    Observation,
    Outcome,
    VerificationStatus,
)
from cognitive_workspace import CognitiveWorkspace
from environment_adapter import validate_adapter


class MemoryAdapter:
    """A configurable in-memory adapter double with explicit call tracking."""

    def __init__(
        self,
        environment_id: str = "memory-a",
        environment_version: str = "v1",
        action_space: tuple[int, ...] = (1, 2),
    ) -> None:
        self.environment_id = environment_id
        self.environment_version = environment_version
        self.action_space = action_space
        self.calls: list[str] = []
        self.verify_inputs: list[tuple[Action, Outcome]] = []
        self.counter = 0
        self.observe_error: BaseException | None = None
        self.reset_error: BaseException | None = None
        self.execute_error: BaseException | None = None
        self.verify_error: BaseException | None = None
        self.resume_error: BaseException | None = None
        self.execute_override: Outcome | None = None
        self.verify_override: Outcome | None = None
        self.interrupted = False

    def _observation(self, label: str = "observed") -> Observation:
        return Observation(
            observation_id=f"{label}-{self.counter}",
            environment_id=self.environment_id,
            environment_version=self.environment_version,
            values=(float(self.counter),),
            metadata={"counter": self.counter, "private": "payload"},
            evidence_status=EvidenceStatus.OBSERVED,
        )

    def reset(self) -> Observation:
        self.calls.append("reset")
        if self.reset_error is not None:
            raise self.reset_error
        self.counter = 0
        return self._observation("reset")

    def observe(self) -> Observation:
        self.calls.append("observe")
        if self.observe_error is not None:
            raise self.observe_error
        return self._observation()

    def execute(self, action: Action) -> Outcome:
        self.calls.append("execute")
        if self.execute_error is not None:
            raise self.execute_error
        if self.execute_override is not None:
            return self.execute_override
        self.counter += action.action_code
        return Outcome(
            outcome_id=f"executed-{self.counter}",
            environment_id=self.environment_id,
            action_id=action.action_id,
            observation_after=self._observation("after-execute"),
            verification_status=VerificationStatus.UNVERIFIED,
            evidence_status=EvidenceStatus.OBSERVED,
            terminal=False,
            reason="execution proposal",
            evidence_refs=(),
        )

    def verify(self, action: Action, outcome: Outcome) -> Outcome:
        self.calls.append("verify")
        self.verify_inputs.append((action, outcome))
        if self.verify_error is not None:
            raise self.verify_error
        return self.verify_override if self.verify_override is not None else outcome

    def interrupt(self) -> None:
        self.calls.append("interrupt")
        self.interrupted = True

    def resume(self) -> None:
        self.calls.append("resume")
        if self.resume_error is not None:
            raise self.resume_error
        self.interrupted = False


def make_action(
    adapter: MemoryAdapter,
    code: int = 1,
    *,
    action_id: str = "selected",
) -> Action:
    return Action(
        action_id=action_id,
        action_code=code,
        parameters={"private": "action payload"},
        environment_id=adapter.environment_id,
        reversible=True,
        permission_level="test",
        action_space_ref="memory-actions",
    )


def make_goal() -> Goal:
    return Goal("goal-1", "advance", {"counter": 1}, {}, (), {}, {})


def make_outcome(
    adapter: MemoryAdapter,
    action: Action,
    *,
    status: VerificationStatus = VerificationStatus.VERIFIED,
    evidence: EvidenceStatus = EvidenceStatus.ACTION_VERIFIED,
    environment_id: str | None = None,
    action_id: str | None = None,
    after: Observation | None = None,
    terminal: bool = False,
    outcome_id: str = "verified-result",
) -> Outcome:
    if after is None and status is VerificationStatus.VERIFIED:
        after = adapter._observation("verified-after")
    return Outcome(
        outcome_id=outcome_id,
        environment_id=adapter.environment_id if environment_id is None else environment_id,
        action_id=action.action_id if action_id is None else action_id,
        observation_after=after,
        verification_status=status,
        evidence_status=evidence,
        terminal=terminal,
        reason="verification result",
        evidence_refs=("evidence-1",) if status is VerificationStatus.VERIFIED else (),
    )


def selected(adapter: MemoryAdapter, code: int = 1):
    return lambda observation, goal, action_space: make_action(adapter, code)


def allow(action: Action, observation: Observation, goal: Goal | None) -> bool:
    return True


def executable_agent(
    adapter: MemoryAdapter,
    workspace: CognitiveWorkspace,
    *,
    action_selector=None,
    authorizer=None,
    max_cycles: int = 1,
) -> AgentCore:
    return AgentCore(
        adapter,
        workspace,
        action_selector=(
            selected(adapter, adapter.action_space[0])
            if action_selector is None
            else action_selector
        ),
        authorizer=allow if authorizer is None else authorizer,
        max_cycles=max_cycles,
    )


def test_public_contract_types_are_available() -> None:
    assert AgentCore is not None
    assert Decision.__dataclass_params__.frozen is True
    assert CycleReport.__dataclass_params__.frozen is True


def test_validate_adapter_accepts_memory_adapter() -> None:
    validate_adapter(MemoryAdapter())


def test_validate_adapter_rejects_missing_method() -> None:
    adapter = MemoryAdapter()
    adapter.verify = None  # type: ignore[assignment]
    with pytest.raises(TypeError, match="Adapter.verify must be callable"):
        validate_adapter(adapter)


def test_validate_adapter_rejects_bad_action_space() -> None:
    adapter = MemoryAdapter(action_space=[1])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="action_space must be a tuple"):
        validate_adapter(adapter)


def test_init_validation_is_structural_only() -> None:
    adapter = MemoryAdapter()
    AgentCore(adapter, CognitiveWorkspace())
    assert adapter.calls == []


def test_reset_returns_observation_and_records_it() -> None:
    adapter = MemoryAdapter()
    workspace = CognitiveWorkspace(capacity=8)
    observation = AgentCore(adapter, workspace).reset()
    assert observation.environment_id == adapter.environment_id
    assert adapter.calls == ["reset"]
    item = workspace.get(observation.observation_id)
    assert item is not None
    assert item.kind == "observation"


def test_default_cycle_abstains_and_does_not_execute_adapter() -> None:
    adapter = MemoryAdapter(action_space=(9, 3, 7))
    report = AgentCore(adapter, CognitiveWorkspace(capacity=10)).cycle()
    assert report.decision.status == "ABSTAINED"
    assert report.decision.reason == "missing_selector"
    assert report.outcome is None
    assert adapter.calls == ["observe"]
    assert any(
        entry["stage"] == "execute"
        and entry["status"] == "SKIPPED"
        and entry["reason_code"] == "missing_selector"
        for entry in report.audit
    )


def test_missing_authorizer_blocks_selected_action_without_execute() -> None:
    adapter = MemoryAdapter()
    report = AgentCore(
        adapter,
        CognitiveWorkspace(capacity=10),
        action_selector=selected(adapter),
    ).cycle()
    assert report.decision.status == "BLOCKED"
    assert report.decision.reason == "missing_authorizer"
    assert report.decision.action is not None
    assert "execute" not in adapter.calls


def test_explicit_selector_and_authorizer_execute_then_verify() -> None:
    adapter = MemoryAdapter()
    action = make_action(adapter)
    final = make_outcome(adapter, action, terminal=True)
    adapter.verify_override = final
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=20),
        action_selector=lambda observation, goal, action_space: action,
    ).cycle(make_goal())
    assert report.decision.status == "SELECTED"
    assert report.outcome is final
    assert report.learned is True
    assert adapter.calls == ["observe", "execute", "verify"]
    assert [entry["stage"] for entry in report.audit] == [
        "observe", "activate", "predict", "selector", "activate",
        "authorization", "execute", "verify", "settle", "learn",
    ]


def test_selector_receives_goal_and_exact_action_space() -> None:
    adapter = MemoryAdapter(action_space=(4, 6))
    received: list[object] = []

    def selector(observation, goal, action_space):
        received.extend((observation, goal, action_space))
        return make_action(adapter, 4)

    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=10),
        action_selector=selector,
    ).cycle(make_goal())
    assert report.decision.action is not None
    assert received[1] == make_goal()
    assert received[2] == (4, 6)


def test_selector_none_abstains_and_does_not_execute() -> None:
    adapter = MemoryAdapter()
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=10),
        action_selector=lambda observation, goal, action_space: None,
    ).cycle()
    assert report.decision.status == "ABSTAINED"
    assert report.outcome is None
    assert "execute" not in adapter.calls


def test_selector_error_abstains_without_execute() -> None:
    adapter = MemoryAdapter()

    def broken_selector(observation, goal, action_space):
        raise ValueError("bad prediction")

    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=10),
        action_selector=broken_selector,
    ).cycle()
    assert report.decision.status == "ABSTAINED"
    assert report.decision.reason == "selector_error"
    assert "execute" not in adapter.calls


def test_authorizer_rejection_blocks_without_execute() -> None:
    adapter = MemoryAdapter()
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=10),
        authorizer=lambda action, observation, goal: False,
    ).cycle()
    assert report.decision.status == "BLOCKED"
    assert report.decision.reason == "authorization_rejected"
    assert "execute" not in adapter.calls


def test_authorizer_error_is_blocked_without_execute() -> None:
    adapter = MemoryAdapter()

    def reject_with_error(action, observation, goal):
        raise RuntimeError("policy failure")

    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=10),
        authorizer=reject_with_error,
    ).cycle()
    assert report.decision.status == "BLOCKED"
    assert "execute" not in adapter.calls
    assert next(
        entry for entry in report.audit if entry["stage"] == "authorization"
    )["error_type"] == "RuntimeError"


def test_invalid_selected_action_is_blocked_without_authorization_or_execute() -> None:
    adapter = MemoryAdapter(action_space=(1,))
    authorized: list[bool] = []
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=10),
        action_selector=lambda observation, goal, action_space: make_action(adapter, 99),
        authorizer=lambda action, observation, goal: authorized.append(True) or True,
    ).cycle()
    assert report.decision.status == "BLOCKED"
    assert authorized == []
    assert "execute" not in adapter.calls


def test_observe_error_uses_reset_then_explicit_authority_can_run() -> None:
    adapter = MemoryAdapter()
    adapter.observe_error = RuntimeError("observe unavailable")
    report = executable_agent(adapter, CognitiveWorkspace(capacity=12)).cycle()
    assert adapter.calls[:4] == ["observe", "reset", "execute", "verify"]
    assert report.observation_id.startswith("reset-")
    assert report.decision.status == "SELECTED"
    assert next(entry for entry in report.audit if entry["stage"] == "observe")["status"] == "RECOVERED"


def test_observe_and_reset_errors_abstain_without_selector_authorizer_or_execute() -> None:
    adapter = MemoryAdapter()
    adapter.observe_error = RuntimeError("observe unavailable")
    adapter.reset_error = RuntimeError("reset unavailable")
    selector_called = False
    authorizer_called = False

    def selector(observation, goal, action_space):
        nonlocal selector_called
        selector_called = True
        return make_action(adapter)

    def authorizer(action, observation, goal):
        nonlocal authorizer_called
        authorizer_called = True
        return True

    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=selector,
        authorizer=authorizer,
    ).cycle()
    assert report.decision.status == "ABSTAINED"
    assert report.decision.reason == "observation_unavailable"
    assert report.outcome is None
    assert adapter.calls == ["observe", "reset"]
    assert selector_called is False
    assert authorizer_called is False
    observe_audit = next(entry for entry in report.audit if entry["stage"] == "observe")
    assert observe_audit["observe_error_type"] == "RuntimeError"
    assert observe_audit["reset_error_type"] == "RuntimeError"


def test_execute_outcome_is_passed_to_verify() -> None:
    adapter = MemoryAdapter()
    action = make_action(adapter)
    execute_result = make_outcome(
        adapter,
        action,
        status=VerificationStatus.UNVERIFIED,
        evidence=EvidenceStatus.OBSERVED,
        outcome_id="execute-proposal",
    )
    adapter.execute_override = execute_result
    adapter.verify_override = make_outcome(adapter, action, outcome_id="verified-result")
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: action,
    ).cycle()
    assert len(adapter.verify_inputs) == 1
    assert adapter.verify_inputs[0][1] is execute_result
    assert report.outcome is adapter.verify_override


def test_execute_contract_mismatch_is_inconclusive_and_not_verified() -> None:
    adapter = MemoryAdapter()
    action = make_action(adapter)
    adapter.execute_override = make_outcome(adapter, action, action_id="other-action")
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: action,
    ).cycle()
    assert report.outcome is not None
    assert report.outcome.reason == "execute_error"
    assert report.learned is False
    assert adapter.calls == ["observe", "execute"]


def test_verify_replacement_result_is_final_only_when_contract_valid() -> None:
    adapter = MemoryAdapter()
    action = make_action(adapter)
    replacement = make_outcome(
        adapter,
        action,
        terminal=True,
        outcome_id="different-final",
    )
    adapter.verify_override = replacement
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: action,
    ).cycle()
    assert report.outcome is replacement
    assert report.outcome.outcome_id == "different-final"
    assert report.learned is True


@pytest.mark.parametrize("mismatch", ["environment", "action"])
def test_verify_identity_mismatch_is_fail_closed(mismatch: str) -> None:
    adapter = MemoryAdapter()
    action = make_action(adapter)
    kwargs = {"environment_id": "other"} if mismatch == "environment" else {"action_id": "other-action"}
    adapter.verify_override = make_outcome(adapter, action, **kwargs)
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: action,
    ).cycle()
    assert report.outcome is not None
    assert report.outcome.verification_status is VerificationStatus.INCONCLUSIVE
    assert report.outcome.reason == "verification_contract_mismatch"
    assert report.learned is False


def test_verify_none_is_inconclusive_and_not_learned() -> None:
    adapter = MemoryAdapter()
    adapter.verify = lambda action, outcome: None  # type: ignore[assignment]
    report = executable_agent(adapter, CognitiveWorkspace(capacity=12)).cycle()
    assert report.outcome is not None
    assert report.outcome.verification_status is VerificationStatus.INCONCLUSIVE
    assert report.outcome.reason == "verification_error"
    assert report.learned is False


def test_verify_exception_is_inconclusive_and_not_learned() -> None:
    adapter = MemoryAdapter()
    adapter.verify_error = RuntimeError("cannot verify")
    report = executable_agent(adapter, CognitiveWorkspace(capacity=12)).cycle()
    assert report.outcome is not None
    assert report.outcome.verification_status is VerificationStatus.INCONCLUSIVE
    assert report.outcome.reason == "verification_error"
    assert report.learned is False


def test_failed_outcome_is_retained_but_never_learned() -> None:
    adapter = MemoryAdapter()
    action = make_action(adapter)
    failed = make_outcome(
        adapter,
        action,
        status=VerificationStatus.FAILED,
        evidence=EvidenceStatus.OBSERVED,
    )
    adapter.verify_override = failed
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: action,
    ).cycle()
    assert report.outcome is failed
    assert report.learned is False


@pytest.mark.parametrize(
    "evidence",
    [
        EvidenceStatus.MODEL_PROPOSED,
        EvidenceStatus.SIM_ONLY,
        EvidenceStatus.ACTION_VERIFIED,
        EvidenceStatus.TOOL_VERIFIED,
    ],
)
def test_unverified_model_or_simulation_evidence_cannot_learn(
    evidence: EvidenceStatus,
) -> None:
    adapter = MemoryAdapter()
    action = make_action(adapter)
    adapter.verify_override = make_outcome(
        adapter,
        action,
        status=VerificationStatus.UNVERIFIED,
        evidence=evidence,
    )
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: action,
    ).cycle()
    assert report.outcome is not None
    assert report.outcome.verification_status is VerificationStatus.INCONCLUSIVE
    assert report.learned is False


def test_verified_outcome_with_tampered_evidence_contract_is_not_learned() -> None:
    adapter = MemoryAdapter()
    action = make_action(adapter)
    invalid_verified = make_outcome(adapter, action)
    object.__setattr__(invalid_verified, "evidence_status", EvidenceStatus.SIM_ONLY)
    object.__setattr__(invalid_verified, "evidence_refs", ())
    adapter.verify_override = invalid_verified
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: action,
    ).cycle()
    assert report.outcome is not None
    assert report.outcome.verification_status is VerificationStatus.INCONCLUSIVE
    assert report.outcome.reason == "verification_contract_mismatch"
    assert report.learned is False


@pytest.mark.parametrize(
    "evidence",
    [EvidenceStatus.ACTION_VERIFIED, EvidenceStatus.TOOL_VERIFIED],
)
def test_only_verified_action_or_tool_evidence_learns(evidence: EvidenceStatus) -> None:
    adapter = MemoryAdapter()
    action = make_action(adapter)
    adapter.verify_override = make_outcome(
        adapter,
        action,
        evidence=evidence,
        terminal=True,
    )
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: action,
    ).cycle()
    assert report.learned is True
    assert next(entry for entry in report.audit if entry["stage"] == "learn")["status"] == "LEARNED"


def test_nonterminal_verified_outcome_is_retained_but_cannot_be_learned() -> None:
    adapter = MemoryAdapter()
    action = make_action(adapter)
    adapter.verify_override = make_outcome(
        adapter,
        action,
        terminal=False,
    )

    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: action,
    ).cycle()

    assert report.outcome is adapter.verify_override
    assert report.outcome.verification_status is VerificationStatus.VERIFIED
    assert report.outcome.terminal is False
    assert report.learned is False
    learn_audit = next(entry for entry in report.audit if entry["stage"] == "learn")
    assert learn_audit["status"] == "SUPPRESSED"
    assert learn_audit["reason_code"] == "nonterminal_verified"


def test_execute_exception_returns_structured_inconclusive_outcome() -> None:
    adapter = MemoryAdapter()
    adapter.execute_error = RuntimeError("execution unavailable")
    report = executable_agent(adapter, CognitiveWorkspace(capacity=12)).cycle()
    assert report.decision.status == "SELECTED"
    assert report.outcome is not None
    assert report.outcome.verification_status is VerificationStatus.INCONCLUSIVE
    assert "verify" not in adapter.calls
    assert report.learned is False


def test_non_outcome_execute_return_is_structured_inconclusive() -> None:
    adapter = MemoryAdapter()
    adapter.execute = lambda action: None  # type: ignore[assignment]
    report = executable_agent(adapter, CognitiveWorkspace(capacity=12)).cycle()
    assert report.outcome is not None
    assert report.outcome.verification_status is VerificationStatus.INCONCLUSIVE
    assert report.learned is False


def test_interrupt_before_cycle_blocks_without_execute() -> None:
    adapter = MemoryAdapter()
    agent = executable_agent(adapter, CognitiveWorkspace(capacity=12), max_cycles=3)
    agent.interrupt()
    report = agent.cycle()
    assert report.decision.status == "ABSTAINED"
    assert report.decision.reason == "interrupted"
    assert adapter.calls == ["interrupt"]


def test_interrupt_between_authorization_and_execute_is_detected_locally() -> None:
    adapter = MemoryAdapter()
    agent: AgentCore

    def interrupting_authorizer(action, observation, goal):
        agent.interrupt()
        return True

    agent = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=12),
        authorizer=interrupting_authorizer,
    )
    report = agent.cycle()
    assert report.decision.status == "ABSTAINED"
    assert report.decision.reason == "interrupted"
    assert adapter.calls == ["observe", "interrupt"]
    execute_audit = next(entry for entry in report.audit if entry["stage"] == "execute")
    assert execute_audit["reason_code"] == "interrupted"


def test_resume_failure_keeps_interrupted_and_blocks_later_cycle() -> None:
    adapter = MemoryAdapter()
    agent = executable_agent(adapter, CognitiveWorkspace(capacity=12), max_cycles=2)
    agent.interrupt()
    adapter.resume_error = RuntimeError("resume unavailable")
    assert agent.resume() is False
    assert agent.interrupted is True
    report = agent.cycle()
    assert report.decision.reason == "interrupted"
    assert adapter.calls == ["interrupt", "resume"]


def test_resume_success_restores_scheduler_without_resetting_cycle_count() -> None:
    adapter = MemoryAdapter()
    agent = executable_agent(adapter, CognitiveWorkspace(capacity=12), max_cycles=2)
    first = agent.cycle()
    agent.interrupt()
    assert agent.resume() is True
    second = agent.cycle()
    assert first.decision.status == second.decision.status == "SELECTED"
    assert adapter.calls.count("reset") == 0
    assert adapter.calls.count("execute") == 2
    assert agent.run(1) == ()


def test_max_cycles_stops_additional_cycles() -> None:
    adapter = MemoryAdapter()
    agent = executable_agent(adapter, CognitiveWorkspace(capacity=12), max_cycles=1)
    first = agent.cycle()
    second = agent.cycle()
    assert first.cycle_id != second.cycle_id
    assert second.decision.status == "ABSTAINED"
    assert second.decision.reason == "max_cycles_reached"
    assert adapter.calls.count("execute") == 1


@pytest.mark.parametrize("count", [-1, 1.5, True, "2"])
def test_run_rejects_invalid_counts_without_side_effect(count: object) -> None:
    adapter = MemoryAdapter()
    agent = executable_agent(adapter, CognitiveWorkspace(capacity=12), max_cycles=2)
    assert agent.run(count) == ()  # type: ignore[arg-type]
    assert adapter.calls == []


def test_run_rejects_count_above_remaining_limit() -> None:
    adapter = MemoryAdapter()
    agent = executable_agent(adapter, CognitiveWorkspace(capacity=12), max_cycles=2)
    assert agent.run(3) == ()
    assert adapter.calls == []


def test_run_rejects_invalid_goal_without_side_effect() -> None:
    adapter = MemoryAdapter()
    agent = executable_agent(adapter, CognitiveWorkspace(capacity=12), max_cycles=2)
    assert agent.run(1, "bad") == ()  # type: ignore[arg-type]
    assert adapter.calls == []


def test_run_returns_exact_finite_number_of_reports() -> None:
    adapter = MemoryAdapter()
    reports = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=20),
        max_cycles=3,
    ).run(2)
    assert len(reports) == 2
    assert all(isinstance(report, CycleReport) for report in reports)
    assert adapter.calls.count("execute") == 2


def test_workspace_contains_observation_action_outcome_and_audit() -> None:
    adapter = MemoryAdapter()
    workspace = CognitiveWorkspace(capacity=20)
    report = executable_agent(adapter, workspace).cycle()
    kinds = {item.kind for item in workspace.snapshot()}
    assert {"observation", "action", "outcome", "audit"}.issubset(kinds)
    assert len(workspace.snapshot()) <= workspace.capacity
    assert all(item.activation > 0 for item in workspace.snapshot())
    assert report.outcome is not None


def test_workspace_is_bounded_when_many_cycles_are_run() -> None:
    adapter = MemoryAdapter()
    workspace = CognitiveWorkspace(capacity=3)
    reports = executable_agent(adapter, workspace, max_cycles=5).run(5)
    assert len(reports) == 5
    assert len(workspace.snapshot()) <= workspace.capacity


def test_decision_ids_and_audit_are_deterministic_for_same_inputs() -> None:
    first_adapter = MemoryAdapter()
    second_adapter = MemoryAdapter()
    first = executable_agent(first_adapter, CognitiveWorkspace(capacity=20)).cycle()
    second = executable_agent(second_adapter, CognitiveWorkspace(capacity=20)).cycle()
    assert first.decision.decision_id == second.decision.decision_id
    assert first.audit == second.audit
    assert first.to_dict()["audit"] == second.to_dict()["audit"]


def test_reports_are_json_serializable() -> None:
    report = executable_agent(MemoryAdapter(), CognitiveWorkspace(capacity=20)).cycle()
    encoded = json.dumps(report.to_dict(), sort_keys=True)
    assert "cycle_id" in encoded


def test_audit_contains_only_scalar_metadata_and_no_contract_payload() -> None:
    adapter = MemoryAdapter()
    report = executable_agent(adapter, CognitiveWorkspace(capacity=20)).cycle(make_goal())
    audit_text = json.dumps(report.audit, sort_keys=True)
    assert "private" not in audit_text
    assert "action payload" not in audit_text
    assert "verification result" not in audit_text
    allowed = {
        "stage", "status", "observation_id", "action_id", "action_code",
        "outcome_id", "reason_code", "reset_used", "error_type", "item_kind",
        "environment_id", "environment_version", "goal_id", "evidence_status",
        "observe_error_type", "reset_error_type",
    }
    assert all(set(entry).issubset(allowed) for entry in report.audit)
    assert all(
        isinstance(value, (str, int, float, bool)) or value is None
        for entry in report.audit
        for value in entry.values()
    )


def test_two_different_memory_adapters_use_same_agent_core_class() -> None:
    first_adapter = MemoryAdapter("alpha", "a-v1", (2,))
    second_adapter = MemoryAdapter("beta", "b-v1", (8,))
    first = executable_agent(first_adapter, CognitiveWorkspace(capacity=12)).cycle()
    second = executable_agent(second_adapter, CognitiveWorkspace(capacity=12)).cycle()
    assert type(first) is type(second) is CycleReport
    assert first.outcome is not None and second.outcome is not None
    assert first.outcome.environment_id == "alpha"
    assert second.outcome.environment_id == "beta"


def test_invalid_goal_is_abstained_without_adapter_execution() -> None:
    adapter = MemoryAdapter()
    report = executable_agent(adapter, CognitiveWorkspace(capacity=12)).cycle("bad")  # type: ignore[arg-type]
    assert report.decision.status == "ABSTAINED"
    assert report.decision.reason == "invalid_goal"
    assert adapter.calls == []


def test_cycle_report_keeps_decision_action_and_final_outcome() -> None:
    adapter = MemoryAdapter()
    action = make_action(adapter)
    final = make_outcome(adapter, action)
    adapter.verify_override = final
    report = executable_agent(
        adapter,
        CognitiveWorkspace(capacity=20),
        action_selector=lambda observation, goal, action_space: action,
    ).cycle()
    assert report.decision.action == action
    assert report.outcome == final
    assert report.observation_id == report.decision.observation_id
