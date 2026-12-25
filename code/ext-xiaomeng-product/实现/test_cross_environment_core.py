"""Cross-environment acceptance tests for the controlled cognitive core.

These tests exercise the real memory and temporary-directory file adapters.
They do not use network, commands, screens, or persistent project paths.
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import pytest

import agent_core
from agent_core import AgentCore
from capability_evidence import CapabilityEvidenceStore, CapabilityLevel, EvidenceItem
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
from file_environment_adapter import FileEnvironmentAdapter
from goal_runtime import GoalRuntime, GoalRuntimeStatus
from memory_environment_adapter import MemoryEnvironmentAdapter
from recovery_policy import (
    AuthorizationState,
    FailureContext,
    RecoveryAction,
    RecoveryPolicy,
    SideEffectState,
)
from skill_lifecycle import SkillLifecycleRegistry


class CallTracingAdapter:
    """Protocol-preserving wrapper that only records boundary calls."""

    def __init__(self, wrapped: Any) -> None:
        self.wrapped = wrapped
        self.calls: list[str] = []
        self.observe_error: BaseException | None = None
        self.reset_error: BaseException | None = None
        self.verify_error: BaseException | None = None

    @property
    def environment_id(self) -> str:
        return self.wrapped.environment_id

    @property
    def environment_version(self) -> str:
        return self.wrapped.environment_version

    @property
    def action_space(self) -> tuple[int, ...]:
        return self.wrapped.action_space

    @property
    def action_space_ref(self) -> str:
        return self.wrapped.action_space_ref

    def reset(self) -> Observation:
        self.calls.append("reset")
        if self.reset_error is not None:
            raise self.reset_error
        return self.wrapped.reset()

    def observe(self) -> Observation:
        self.calls.append("observe")
        if self.observe_error is not None:
            raise self.observe_error
        return self.wrapped.observe()

    def execute(self, action: Action) -> Outcome:
        self.calls.append("execute")
        return self.wrapped.execute(action)

    def verify(self, action: Action, outcome: Outcome) -> Outcome:
        self.calls.append("verify")
        if self.verify_error is not None:
            raise self.verify_error
        return self.wrapped.verify(action, outcome)

    def interrupt(self) -> None:
        self.calls.append("interrupt")
        self.wrapped.interrupt()

    def resume(self) -> None:
        self.calls.append("resume")
        self.wrapped.resume()


class VerifyOverrideAdapter(CallTracingAdapter):
    """Return a controlled final verification claim after real execution."""

    def __init__(
        self,
        wrapped: Any,
        finalizer: Callable[[Action, Outcome], Outcome],
    ) -> None:
        super().__init__(wrapped)
        self.finalizer = finalizer

    def verify(self, action: Action, outcome: Outcome) -> Outcome:
        self.calls.append("verify")
        return self.finalizer(action, outcome)


class ObservationVersionMismatchAdapter(CallTracingAdapter):
    """Report observations whose version disagrees with adapter identity."""

    def _wrong_version(self, observation: Observation) -> Observation:
        return replace(observation, environment_version="wrong-version")

    def reset(self) -> Observation:
        self.calls.append("reset")
        return self._wrong_version(self.wrapped.reset())

    def observe(self) -> Observation:
        self.calls.append("observe")
        return self._wrong_version(self.wrapped.observe())


class ExplicitSelector:
    """An injected selector with no concrete-environment branches."""

    def __init__(
        self,
        action_space_ref: str,
        parameters: dict[str, Any],
        action_id: str,
    ) -> None:
        self.action_space_ref = action_space_ref
        self.parameters = parameters
        self.action_id = action_id

    def __call__(
        self,
        observation: Observation,
        goal: Goal | None,
        action_space: tuple[int, ...],
    ) -> Action:
        del goal
        return Action(
            action_id=self.action_id,
            action_code=action_space[0],
            parameters=self.parameters,
            environment_id=observation.environment_id,
            reversible=True,
            permission_level="acceptance",
            action_space_ref=self.action_space_ref,
        )


def explicit_authorizer(
    action: Action,
    observation: Observation,
    goal: Goal | None,
) -> bool:
    """Authorize only the selected observation-bound action."""
    del goal
    return action.environment_id == observation.environment_id


def memory_adapter(
    *,
    environment_id: str = "memory-lab",
    environment_version: str = "m-v1",
    action_space: tuple[int, ...] = (1,),
    initial_state: tuple[float, ...] = (0.0,),
) -> MemoryEnvironmentAdapter:
    return MemoryEnvironmentAdapter(
        environment_id,
        environment_version,
        action_space,
        initial_state,
    )


def file_adapter(
    tmp_path: Path,
    *,
    environment_id: str = "file-lab",
    environment_version: str = "f-v1",
    action_space: tuple[int, ...] = (FileEnvironmentAdapter.LIST,),
) -> FileEnvironmentAdapter:
    return FileEnvironmentAdapter(
        environment_id=environment_id,
        environment_version=environment_version,
        workdir=tmp_path,
        action_space=action_space,
    )


def action_for(
    adapter: Any,
    *,
    action_id: str = "acceptance-action",
    code: int | None = None,
    environment_id: str | None = None,
    action_space_ref: str | None = None,
    parameters: dict[str, Any] | None = None,
) -> Action:
    selected_code = adapter.action_space[0] if code is None else code
    if parameters is None:
        parameters = (
            {"path": ""}
            if isinstance(adapter, FileEnvironmentAdapter)
            and selected_code == adapter.LIST
            else {}
        )
    return Action(
        action_id=action_id,
        action_code=selected_code,
        parameters=parameters,
        environment_id=adapter.environment_id if environment_id is None else environment_id,
        reversible=True,
        permission_level="acceptance",
        action_space_ref=(
            adapter.action_space_ref
            if action_space_ref is None
            else action_space_ref
        ),
    )


def verified_claim(action: Action, executed: Outcome, *, terminal: bool = True) -> Outcome:
    assert executed.observation_after is not None
    return Outcome(
        outcome_id=f"verified-{executed.outcome_id}",
        environment_id=executed.environment_id,
        action_id=action.action_id,
        observation_after=executed.observation_after,
        verification_status=VerificationStatus.VERIFIED,
        evidence_status=EvidenceStatus.ACTION_VERIFIED,
        terminal=terminal,
        reason="independent verification claim",
        evidence_refs=(f"evidence:{action.action_id}",),
    )


def build_core(
    adapter: Any,
    *,
    action_id: str = "acceptance-action",
    parameters: dict[str, Any] | None = None,
    max_cycles: int = 1,
) -> AgentCore:
    return AgentCore(
        adapter,
        CognitiveWorkspace(capacity=20),
        action_selector=ExplicitSelector(
            adapter.action_space_ref,
            {} if parameters is None else parameters,
            action_id,
        ),
        authorizer=explicit_authorizer,
        max_cycles=max_cycles,
    )


@pytest.mark.parametrize("kind", ("memory", "file"))
def test_one_core_uses_same_explicit_interfaces_and_boundary_sequence(
    tmp_path: Path,
    kind: str,
) -> None:
    wrapped = (
        memory_adapter()
        if kind == "memory"
        else file_adapter(tmp_path / "file-root")
    )
    adapter = CallTracingAdapter(wrapped)
    parameters = {} if kind == "memory" else {"path": ""}

    report = build_core(adapter, parameters=parameters).cycle()

    assert type(report) is agent_core.CycleReport
    assert adapter.calls == ["observe", "execute", "verify"]
    assert [entry["stage"] for entry in report.audit if entry["stage"] in {
        "observe", "execute", "verify"
    }] == ["observe", "execute", "verify"]
    assert report.outcome is not None
    assert report.outcome.environment_id == wrapped.environment_id


def test_explicit_selector_has_no_environment_identity_branch() -> None:
    source = inspect.getsource(ExplicitSelector)
    assert "if " not in source
    assert "memory" not in source.casefold()
    assert "file" not in source.casefold()
    assert "screen" not in source.casefold()


@pytest.mark.parametrize("kind", ("memory", "file"))
def test_execute_is_only_unverified_observed_until_real_verification(
    tmp_path: Path,
    kind: str,
) -> None:
    adapter = (
        memory_adapter()
        if kind == "memory"
        else file_adapter(tmp_path / "verify-root")
    )
    action = action_for(adapter)

    executed = adapter.execute(action)
    verified = adapter.verify(action, executed)

    assert executed.verification_status is VerificationStatus.UNVERIFIED
    assert executed.evidence_status is EvidenceStatus.OBSERVED
    assert executed.evidence_refs == ()
    assert verified.verification_status is VerificationStatus.VERIFIED
    assert verified.evidence_status is EvidenceStatus.ACTION_VERIFIED
    assert verified.evidence_refs


@pytest.mark.parametrize("kind", ("memory", "file"))
def test_learned_requires_final_verified_action_evidence(
    tmp_path: Path,
    kind: str,
) -> None:
    wrapped = (
        memory_adapter()
        if kind == "memory"
        else file_adapter(tmp_path / "learn-root")
    )
    adapter = VerifyOverrideAdapter(
        wrapped,
        lambda action, executed: verified_claim(action, executed),
    )
    parameters = {} if kind == "memory" else {"path": ""}

    report = build_core(adapter, parameters=parameters).cycle()

    assert report.outcome is not None
    assert report.outcome.verification_status is VerificationStatus.VERIFIED
    assert report.outcome.evidence_status is EvidenceStatus.ACTION_VERIFIED
    assert report.outcome.terminal is True
    assert report.learned is True


@pytest.mark.parametrize("kind", ("memory", "file"))
def test_environment_id_mismatch_blocks_before_side_effect(
    tmp_path: Path,
    kind: str,
) -> None:
    root = tmp_path / "environment-mismatch"
    adapter = (
        memory_adapter(initial_state=(4.0,))
        if kind == "memory"
        else file_adapter(root)
    )
    before_state = adapter.state if kind == "memory" else tuple(root.iterdir())
    mismatched = action_for(adapter, environment_id="other-environment")
    core = AgentCore(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: mismatched,
        authorizer=explicit_authorizer,
    )

    report = core.cycle()

    assert report.decision.reason == "action_outside_adapter_contract"
    assert report.outcome is None
    if kind == "memory":
        assert adapter.state == before_state
    else:
        assert tuple(root.iterdir()) == before_state


@pytest.mark.parametrize("kind", ("memory", "file"))
def test_action_space_mismatch_blocks_before_side_effect(
    tmp_path: Path,
    kind: str,
) -> None:
    root = tmp_path / "space-mismatch"
    adapter = (
        memory_adapter(action_space=(1,), initial_state=(4.0,))
        if kind == "memory"
        else file_adapter(root)
    )
    before_state = adapter.state if kind == "memory" else tuple(root.iterdir())
    mismatched = action_for(adapter, code=99)
    core = AgentCore(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: mismatched,
        authorizer=explicit_authorizer,
    )

    report = core.cycle()

    assert report.decision.reason == "action_outside_adapter_contract"
    assert report.outcome is None
    if kind == "memory":
        assert adapter.state == before_state
    else:
        assert tuple(root.iterdir()) == before_state


@pytest.mark.parametrize("kind", ("memory", "file"))
def test_action_space_reference_mismatch_is_fail_closed_without_side_effect(
    tmp_path: Path,
    kind: str,
) -> None:
    root = tmp_path / "ref-mismatch"
    adapter = (
        memory_adapter(initial_state=(4.0,))
        if kind == "memory"
        else file_adapter(root)
    )
    before_state = adapter.state if kind == "memory" else tuple(root.iterdir())
    mismatched = action_for(adapter, action_space_ref="wrong-action-space")
    core = AgentCore(
        adapter,
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: mismatched,
        authorizer=explicit_authorizer,
    )

    report = core.cycle()

    assert report.outcome is not None
    assert report.outcome.verification_status is not VerificationStatus.VERIFIED
    assert report.learned is False
    if kind == "memory":
        assert adapter.state == before_state
    else:
        assert tuple(root.iterdir()) == before_state


@pytest.mark.parametrize("kind", ("memory", "file"))
def test_observation_version_mismatch_abstains_without_execution(
    tmp_path: Path,
    kind: str,
) -> None:
    root = tmp_path / "version-mismatch"
    wrapped = (
        memory_adapter(initial_state=(4.0,))
        if kind == "memory"
        else file_adapter(root)
    )
    adapter = ObservationVersionMismatchAdapter(wrapped)
    core = build_core(adapter, parameters={} if kind == "memory" else {"path": ""})

    report = core.cycle()

    assert report.decision.reason == "observation_unavailable"
    assert adapter.calls == ["observe", "reset"]
    if kind == "memory":
        assert wrapped.state == (4.0,)
    else:
        assert tuple(root.iterdir()) == ()


def _forged_finalizer(kind: str) -> Callable[[Action, Outcome], Outcome]:
    def finalizer(action: Action, executed: Outcome) -> Outcome:
        if kind == "wrong_environment":
            return replace(executed, environment_id="forged-environment")
        if kind == "wrong_action":
            return replace(executed, action_id="forged-action")
        if kind == "wrong_version":
            assert executed.observation_after is not None
            wrong_after = replace(
                executed.observation_after,
                environment_version="forged-version",
            )
            return replace(executed, observation_after=wrong_after)
        if kind == "unverified":
            return executed
        if kind == "tampered_evidence":
            forged = verified_claim(action, executed)
            object.__setattr__(forged, "evidence_status", EvidenceStatus.SIM_ONLY)
            object.__setattr__(forged, "evidence_refs", ())
            return forged
        if kind == "nonterminal_verified":
            return verified_claim(action, executed, terminal=False)
        raise AssertionError(f"unexpected forged kind: {kind}")

    return finalizer


@pytest.mark.parametrize(
    "forgery",
    (
        "wrong_environment",
        "wrong_action",
        "wrong_version",
        "unverified",
        "tampered_evidence",
        "nonterminal_verified",
    ),
)
def test_forged_or_incomplete_verification_never_learns(forgery: str) -> None:
    adapter = VerifyOverrideAdapter(memory_adapter(), _forged_finalizer(forgery))

    report = build_core(adapter).cycle()

    assert report.learned is False
    assert report.outcome is not None
    if forgery == "nonterminal_verified":
        assert report.outcome.verification_status is VerificationStatus.VERIFIED
        assert report.outcome.terminal is False
    else:
        assert report.outcome.verification_status is not VerificationStatus.VERIFIED


@pytest.mark.parametrize("kind", ("memory", "file"))
def test_interrupt_resume_has_the_same_execution_boundary(
    tmp_path: Path,
    kind: str,
) -> None:
    root = tmp_path / "interrupt-root"
    wrapped = memory_adapter() if kind == "memory" else file_adapter(root)
    adapter = CallTracingAdapter(wrapped)
    core = build_core(adapter, parameters={} if kind == "memory" else {"path": ""}, max_cycles=2)

    core.interrupt()
    blocked = core.cycle()
    assert blocked.decision.reason == "interrupted"
    assert adapter.calls == ["interrupt"]
    assert core.resume() is True
    resumed = core.cycle()

    assert resumed.decision.status == "SELECTED"
    assert adapter.calls == ["interrupt", "resume", "observe", "execute", "verify"]


@pytest.mark.parametrize("kind", ("memory", "file"))
def test_observe_failure_recovers_through_reset_with_same_sequence(
    tmp_path: Path,
    kind: str,
) -> None:
    root = tmp_path / "observe-recovery-root"
    wrapped = memory_adapter() if kind == "memory" else file_adapter(root)
    adapter = CallTracingAdapter(wrapped)
    adapter.observe_error = RuntimeError("injected observe failure")
    core = build_core(adapter, parameters={} if kind == "memory" else {"path": ""})

    report = core.cycle()

    assert adapter.calls == ["observe", "reset", "execute", "verify"]
    assert next(entry for entry in report.audit if entry["stage"] == "observe")["status"] == "RECOVERED"


@pytest.mark.parametrize("kind", ("memory", "file"))
def test_verification_failure_is_inconclusive_and_never_learns(
    tmp_path: Path,
    kind: str,
) -> None:
    root = tmp_path / "verify-failure-root"
    wrapped = memory_adapter() if kind == "memory" else file_adapter(root)
    adapter = CallTracingAdapter(wrapped)
    adapter.verify_error = RuntimeError("injected verifier failure")
    report = build_core(
        adapter,
        parameters={} if kind == "memory" else {"path": ""},
    ).cycle()

    assert adapter.calls == ["observe", "execute", "verify"]
    assert report.outcome is not None
    assert report.outcome.verification_status is VerificationStatus.INCONCLUSIVE
    assert report.learned is False


@pytest.mark.parametrize("kind", ("memory", "file"))
def test_bounded_run_has_identical_finite_loop_semantics(
    tmp_path: Path,
    kind: str,
) -> None:
    root = tmp_path / "bounded-root"
    wrapped = memory_adapter() if kind == "memory" else file_adapter(root)
    adapter = CallTracingAdapter(wrapped)
    core = build_core(
        adapter,
        parameters={} if kind == "memory" else {"path": ""},
        max_cycles=2,
    )

    reports = core.run(2)
    blocked = core.cycle()

    assert len(reports) == 2
    assert all(report.decision.status == "SELECTED" for report in reports)
    assert blocked.decision.reason == "max_cycles_reached"
    assert adapter.calls.count("execute") == 2
    assert adapter.calls.count("verify") == 2


def test_file_workdirs_and_memory_states_are_strictly_isolated(tmp_path: Path) -> None:
    first_file = file_adapter(tmp_path / "first", action_space=(FileEnvironmentAdapter.WRITE,))
    second_file = file_adapter(tmp_path / "second", action_space=(FileEnvironmentAdapter.WRITE,))
    first_write = action_for(
        first_file,
        parameters={"path": "only-first.txt", "content": "first"},
    )
    assert first_file.execute(first_write).verification_status is VerificationStatus.UNVERIFIED
    assert (tmp_path / "first" / "only-first.txt").read_text(encoding="utf-8") == "first"
    assert not (tmp_path / "second" / "only-first.txt").exists()
    assert second_file.observe().values == (0.0, 0.0, 0.0, 0.0)

    first_memory = memory_adapter(environment_id="memory-one", initial_state=(0.0,))
    second_memory = memory_adapter(environment_id="memory-two", initial_state=(9.0,))
    first_memory.execute(action_for(first_memory))
    assert first_memory.state == (1.0,)
    assert second_memory.state == (9.0,)


def candidate_for_scope(scope: tuple[str, ...]) -> SkillCandidate:
    return SkillCandidate(
        skill_id="scope-bound-skill",
        revision=1,
        preconditions=("ready",),
        postconditions=("done",),
        parameter_slots=(),
        steps=tuple(
            Action(
                action_id=f"scope-action-{index}",
                action_code=index,
                parameters={},
                environment_id=environment_id,
                reversible=True,
                permission_level="shadow-only",
                action_space_ref="scope-actions",
            )
            for index, environment_id in enumerate(scope)
        ),
        failure_modes=("unknown",),
        environment_scope=scope,
        evidence_refs=(),
        status=LifecycleStatus.CANDIDATE,
        generated_by="generator-a",
    )


def test_skill_lifecycle_rejects_similar_but_unscoped_environment_name() -> None:
    registry = SkillLifecycleRegistry()
    candidate = candidate_for_scope(("memory-lab",))
    registry.register(candidate)
    registry.transition(candidate.skill_id, 1, LifecycleStatus.SHADOW, ("shadow-start",))

    with pytest.raises(ValueError, match="outside the candidate environment_scope"):
        registry.record_shadow_result(
            candidate.skill_id,
            1,
            True,
            True,
            "memory-lab-copy",
            {},
            case_fingerprint="case-copy",
            verifier_ref="verifier-copy",
            authority_ref="authority-copy",
            execution_ref="execution-copy",
            evidence_ref="evidence-copy",
            environment_version="v1",
            environment_identity="memory-lab-copy-instance",
        )
    assert registry.candidates("memory-lab-copy") == []


def test_capability_requires_explicit_outcome_evidence_per_environment(
    tmp_path: Path,
) -> None:
    memory = memory_adapter(environment_id="lab", environment_version="m-v1")
    files = file_adapter(
        tmp_path / "capability-root",
        environment_id="lab-copy",
        environment_version="f-v1",
    )
    memory_action = action_for(memory, action_id="memory-evidence")
    file_action = action_for(files, action_id="file-evidence")
    memory_verified = memory.verify(memory_action, memory.execute(memory_action))
    file_verified = files.verify(file_action, files.execute(file_action))
    store = CapabilityEvidenceStore(now="2026-09-04T00:00:00+00:00")

    first = EvidenceItem.from_outcome(
        evidence_id="memory-item",
        capability_id="cross-environment-claim",
        environment_version=memory.environment_version,
        claim="cross-environment-claim",
        outcome=memory_verified,
        unseen_case=True,
        independent_verifier_ref="verifier:memory",
        timestamp="2026-09-04T00:00:00+00:00",
        artifact_ref="artifact-memory",
        unseen_case_ref="case-memory",
    )
    first_record = store.record(first)
    assert first_record.level is CapabilityLevel.PARTIAL
    assert first_record.environment_scopes == (("lab", "m-v1"),)
    assert store.can_claim("cross-environment-claim", CapabilityLevel.VERIFIED) is False

    second = EvidenceItem.from_outcome(
        evidence_id="file-item",
        capability_id="cross-environment-claim",
        environment_version=files.environment_version,
        claim="cross-environment-claim",
        outcome=file_verified,
        unseen_case=True,
        independent_verifier_ref="verifier:file",
        timestamp="2026-09-04T00:00:00+00:00",
        artifact_ref="artifact-file",
        unseen_case_ref="case-file",
    )
    record = store.record(second)
    assert record.environment_scopes == (("lab", "m-v1"), ("lab-copy", "f-v1"))
    assert record.evidence_count == 2
    assert record.level is CapabilityLevel.PARTIAL


def test_recovery_policy_records_advice_without_execution_or_permission_relaxation() -> None:
    adapter = memory_adapter(initial_state=(7.0,))
    policy = RecoveryPolicy()
    context = FailureContext(
        operation_id="permission-bound-operation",
        reason="permission denied",
        outcome_status=VerificationStatus.FAILED,
        attempts=0,
        max_attempts=2,
        reversible=True,
        uncertainty=False,
        goal_id="recovery-goal",
        evidence_refs=("receipt",),
        evidence_status=EvidenceStatus.ACTION_VERIFIED,
        authorization_state=AuthorizationState.NOT_AUTHORIZED,
        environment_id=adapter.environment_id,
        environment_version=adapter.environment_version,
        side_effect_state=SideEffectState.NO_SIDE_EFFECT,
    )

    history = policy.record(context)

    assert len(history) == 1
    recommendation = history[0][1]
    assert recommendation.action is RecoveryAction.REQUEST_AUTHORIZATION
    assert recommendation.next_attempt_allowed is False
    assert recommendation.requires_user is True
    assert recommendation.audit["execution_performed"] is False
    assert adapter.state == (7.0,)


def goal_for(environment_id: str, environment_version: str) -> Goal:
    return Goal(
        goal_id="bound-goal",
        description="complete only the explicitly bound operation",
        desired_state={
            "operation_ref": {
                "action_id": "goal-action",
                "environment_id": environment_id,
                "environment_version": environment_version,
            }
        },
        avoid_state={},
        success_criteria=("complete",),
        constraints={},
        budget={"attempts": 1},
    )


def complete_outcome(
    environment_id: str,
    environment_version: str,
) -> Outcome:
    observation = Observation(
        observation_id="goal-observation",
        environment_id=environment_id,
        environment_version=environment_version,
        values=(1.0,),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    return Outcome(
        outcome_id="goal-outcome",
        environment_id=environment_id,
        action_id="goal-action",
        observation_after=observation,
        verification_status=VerificationStatus.VERIFIED,
        evidence_status=EvidenceStatus.ACTION_VERIFIED,
        terminal=True,
        reason="goal evidence verified",
        evidence_refs=("action:goal-action", "complete"),
    )


def move_goal_to_verifying(runtime: GoalRuntime) -> None:
    for status in (
        GoalRuntimeStatus.VALIDATING,
        GoalRuntimeStatus.ACCEPTED,
        GoalRuntimeStatus.PLANNING,
        GoalRuntimeStatus.EXECUTING,
        GoalRuntimeStatus.VERIFYING,
    ):
        runtime.transition("bound-goal", status, "controlled goal transition")


def test_goal_completion_requires_explicit_binding_and_matching_environment() -> None:
    runtime = GoalRuntime(authority_ref="goal-authority")
    runtime.submit(goal_for("memory-goal-environment", "v1"))
    move_goal_to_verifying(runtime)
    wrong_environment = complete_outcome("file-goal-environment", "v1")

    with pytest.raises(ValueError, match="no explicit action/environment binding"):
        runtime.complete_from_outcome("bound-goal", wrong_environment)
    assert runtime.get("bound-goal").status is GoalRuntimeStatus.VERIFYING

    runtime.bind_action(
        "bound-goal",
        "goal-action",
        "memory-goal-environment",
        environment_version="v1",
        success_refs=("complete",),
    )
    with pytest.raises(ValueError, match="outcome environment_id"):
        runtime.complete_from_outcome("bound-goal", wrong_environment)
    assert runtime.get("bound-goal").status is GoalRuntimeStatus.VERIFYING


def test_goal_bound_verified_outcome_can_complete_only_after_explicit_binding() -> None:
    runtime = GoalRuntime(authority_ref="goal-authority")
    runtime.submit(goal_for("memory-goal-environment", "v1"))
    runtime.bind_action(
        "bound-goal",
        "goal-action",
        "memory-goal-environment",
        environment_version="v1",
        success_refs=("complete",),
    )
    move_goal_to_verifying(runtime)

    completed = runtime.complete_from_outcome(
        "bound-goal",
        complete_outcome("memory-goal-environment", "v1"),
    )

    assert completed.status is GoalRuntimeStatus.COMPLETED
    assert completed.progress == 1.0


def test_agent_core_source_has_no_concrete_executor_imports_or_special_branches() -> None:
    source = inspect.getsource(agent_core)
    tree = ast.parse(source)
    forbidden_modules = {"file_executor", "task_engine", "screen_ops"}
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert not (imported & forbidden_modules)

    special_branch_terms = ("file", "game", "screen")
    special_tests = [
        ast.unparse(node.test).casefold()
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(term in ast.unparse(node.test).casefold() for term in special_branch_terms)
    ]
    assert special_tests == []
