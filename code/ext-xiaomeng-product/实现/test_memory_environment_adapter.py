"""Contract and integration tests for the deterministic memory adapter."""

from __future__ import annotations

import json

import pytest

from agent_core import AgentCore
from cognitive_contracts import (
    Action,
    EvidenceStatus,
    Observation,
    Outcome,
    VerificationStatus,
)
from cognitive_workspace import CognitiveWorkspace
from environment_adapter import EnvironmentAdapter, validate_adapter
from memory_environment_adapter import MemoryEnvironmentAdapter


def make_adapter(
    environment_id: str = "memory-a",
    environment_version: str = "v1",
    action_space: tuple[int, ...] = (1, 2),
    initial_state: tuple[float, ...] = (0.0, 4.0),
) -> MemoryEnvironmentAdapter:
    return MemoryEnvironmentAdapter(
        environment_id,
        environment_version,
        action_space,
        initial_state,
    )


def make_action(
    adapter: MemoryEnvironmentAdapter,
    code: int = 1,
    *,
    action_id: str = "action-1",
    environment_id: str | None = None,
    action_space_ref: str | None = None,
) -> Action:
    return Action(
        action_id=action_id,
        action_code=code,
        parameters={"note": "contract-test"},
        environment_id=(
            adapter.environment_id if environment_id is None else environment_id
        ),
        reversible=True,
        permission_level="test",
        action_space_ref=(
            adapter.action_space_ref
            if action_space_ref is None
            else action_space_ref
        ),
    )


def tamper_outcome(
    outcome: Outcome,
    *,
    observation_after: Observation | None = None,
    verification_status: VerificationStatus | None = None,
    evidence_status: EvidenceStatus | None = None,
    action_id: str | None = None,
) -> Outcome:
    object.__setattr__(
        outcome,
        "observation_after",
        outcome.observation_after if observation_after is None else observation_after,
    )
    if verification_status is not None:
        object.__setattr__(outcome, "verification_status", verification_status)
    if evidence_status is not None:
        object.__setattr__(outcome, "evidence_status", evidence_status)
    if action_id is not None:
        object.__setattr__(outcome, "action_id", action_id)
    return outcome


def test_memory_adapter_conforms_to_protocol() -> None:
    adapter = make_adapter()
    assert isinstance(adapter, EnvironmentAdapter)
    validate_adapter(adapter)


def test_constructor_exposes_strict_identity_and_action_space() -> None:
    adapter = make_adapter("alpha", "2026.1", (3, 7))
    assert adapter.environment_id == "alpha"
    assert adapter.environment_version == "2026.1"
    assert adapter.action_space == (3, 7)
    assert adapter.action_space_ref == "memory-actions"


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"environment_id": ""}, ValueError, "environment_id"),
        ({"environment_id": 1}, TypeError, "environment_id"),
        ({"environment_version": " "}, ValueError, "environment_version"),
        ({"environment_version": 1}, TypeError, "environment_version"),
        ({"action_space": []}, TypeError, "action_space"),
        ({"action_space": ()}, ValueError, "action_space"),
        ({"action_space": (1, "x")}, TypeError, "action_space"),
        ({"action_space": (True,)}, TypeError, "action_space"),
        ({"action_space": (-1,)}, ValueError, "non-negative"),
        ({"action_space": (1, 1)}, ValueError, "duplicate"),
    ],
)
def test_constructor_rejects_invalid_identity_or_action_space(
    kwargs: dict[str, object], error: type[Exception], match: str
) -> None:
    values: dict[str, object] = {
        "environment_id": "memory",
        "environment_version": "v1",
        "action_space": (1,),
    }
    values.update(kwargs)
    with pytest.raises(error, match=match):
        MemoryEnvironmentAdapter(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "initial_state, error, match",
    [
        ([], ValueError, "initial_state"),
        ("bad", TypeError, "initial_state"),
        ((True,), TypeError, "numeric"),
        (("bad",), TypeError, "numeric"),
        ((float("inf"),), ValueError, "finite"),
    ],
)
def test_constructor_rejects_invalid_numeric_state(
    initial_state: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        MemoryEnvironmentAdapter("memory", "v1", (1,), initial_state)  # type: ignore[arg-type]


def test_list_initial_state_is_normalized_to_an_independent_tuple() -> None:
    initial = [2, 5]
    adapter = MemoryEnvironmentAdapter("memory", "v1", (1,), initial)
    initial[0] = 99
    assert adapter.state == (2.0, 5.0)
    assert isinstance(adapter.state, tuple)


def test_reset_returns_initial_observation() -> None:
    adapter = make_adapter(initial_state=(2.0, 4.0))
    adapter.execute(make_action(adapter))
    observation = adapter.reset()
    assert isinstance(observation, Observation)
    assert observation.values == (2.0, 4.0)
    assert observation.evidence_status is EvidenceStatus.OBSERVED
    assert observation.observation_id == "observation-0"


def test_observe_is_read_only_and_uses_contract_object() -> None:
    adapter = make_adapter()
    first = adapter.observe()
    second = adapter.observe()
    assert isinstance(first, Observation)
    assert first == second
    assert adapter.state == (0.0, 4.0)
    assert first.environment_id == adapter.environment_id
    assert first.environment_version == adapter.environment_version


def test_execute_accepts_an_allowed_action_and_applies_generic_transition() -> None:
    adapter = make_adapter()
    outcome = adapter.execute(make_action(adapter, 2))
    assert isinstance(outcome, Outcome)
    assert adapter.state == (2.0, 4.0)
    assert outcome.observation_after is not None
    assert outcome.observation_after.values == (2.0, 4.0)


def test_execute_is_unverified_and_observed_never_self_verified() -> None:
    adapter = make_adapter()
    outcome = adapter.execute(make_action(adapter))
    assert outcome.verification_status is VerificationStatus.UNVERIFIED
    assert outcome.evidence_status is EvidenceStatus.OBSERVED
    assert outcome.terminal is False
    assert outcome.evidence_refs == ()


def test_execute_rejects_action_outside_action_space_without_mutation() -> None:
    adapter = make_adapter(action_space=(2,))
    outcome = adapter.execute(make_action(adapter, 1))
    assert outcome.verification_status is VerificationStatus.FAILED
    assert outcome.evidence_status is EvidenceStatus.INCONCLUSIVE
    assert outcome.reason == "action_not_allowed"
    assert adapter.state == (0.0, 4.0)


def test_execute_rejects_environment_mismatch_without_mutation() -> None:
    adapter = make_adapter()
    outcome = adapter.execute(make_action(adapter, environment_id="other"))
    assert outcome.verification_status is VerificationStatus.FAILED
    assert outcome.reason == "environment_mismatch"
    assert adapter.state == (0.0, 4.0)


def test_execute_rejects_action_space_reference_mismatch() -> None:
    adapter = make_adapter()
    outcome = adapter.execute(make_action(adapter, action_space_ref="other-actions"))
    assert outcome.verification_status is VerificationStatus.FAILED
    assert outcome.reason == "action_space_mismatch"
    assert adapter.state == (0.0, 4.0)


def test_execute_requires_an_action_contract_object() -> None:
    with pytest.raises(TypeError, match="action must be an Action"):
        make_adapter().execute(object())  # type: ignore[arg-type]


def test_interrupt_blocks_execute_and_resume_restores_it() -> None:
    adapter = make_adapter()
    adapter.interrupt()
    blocked = adapter.execute(make_action(adapter))
    assert adapter.adapter_state.value == "INTERRUPTED"
    assert blocked.verification_status is VerificationStatus.INCONCLUSIVE
    assert adapter.state == (0.0, 4.0)
    adapter.resume()
    resumed = adapter.execute(make_action(adapter))
    assert adapter.adapter_state.value == "READY"
    assert resumed.verification_status is VerificationStatus.UNVERIFIED
    assert adapter.state == (1.0, 4.0)


def test_verify_success_returns_verified_action_evidence_and_reference() -> None:
    adapter = make_adapter()
    action = make_action(adapter)
    executed = adapter.execute(action)
    verified = adapter.verify(action, executed)
    assert verified.verification_status is VerificationStatus.VERIFIED
    assert verified.evidence_status is EvidenceStatus.ACTION_VERIFIED
    assert verified.terminal is True
    assert verified.evidence_refs == (f"transition:{executed.outcome_id}",)
    assert verified.observation_after == executed.observation_after


def test_verify_rejects_non_outcome_as_inconclusive() -> None:
    result = make_adapter().verify(make_action(make_adapter()), object())  # type: ignore[arg-type]
    assert result.verification_status is VerificationStatus.INCONCLUSIVE
    assert result.evidence_status is EvidenceStatus.INCONCLUSIVE


def test_verify_rejects_wrong_environment_identity() -> None:
    adapter = make_adapter()
    action = make_action(adapter)
    executed = adapter.execute(action)
    object.__setattr__(executed, "environment_id", "other")
    result = adapter.verify(action, executed)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.reason == "outcome_environment_mismatch"


def test_verify_rejects_wrong_action_identity() -> None:
    adapter = make_adapter()
    action = make_action(adapter)
    executed = adapter.execute(action)
    result = adapter.verify(make_action(adapter, action_id="other"), executed)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.reason == "action_id_mismatch"


def test_verify_rejects_tampered_observation_values() -> None:
    adapter = make_adapter()
    action = make_action(adapter)
    executed = adapter.execute(action)
    assert executed.observation_after is not None
    tampered_observation = Observation(
        observation_id=executed.observation_after.observation_id,
        environment_id=adapter.environment_id,
        environment_version=adapter.environment_version,
        values=(999.0, 4.0),
        metadata={"state_revision": 1},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    tampered = tamper_outcome(executed, observation_after=tampered_observation)
    result = adapter.verify(action, tampered)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.reason == "state_observation_mismatch"


def test_verify_rejects_tampered_execution_status_and_evidence() -> None:
    adapter = make_adapter()
    action = make_action(adapter)
    executed = adapter.execute(action)
    tampered = tamper_outcome(
        executed,
        verification_status=VerificationStatus.VERIFIED,
        evidence_status=EvidenceStatus.ACTION_VERIFIED,
    )
    result = adapter.verify(action, tampered)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.reason == "execution_status_mismatch"


def test_verify_rejects_tampered_action_id_on_outcome() -> None:
    adapter = make_adapter()
    action = make_action(adapter)
    executed = adapter.execute(action)
    tampered = tamper_outcome(executed, action_id="tampered-action")
    result = adapter.verify(action, tampered)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.reason == "action_id_mismatch"


def test_verify_rejects_stale_outcome_after_a_later_transition() -> None:
    adapter = make_adapter()
    action = make_action(adapter)
    executed = adapter.execute(action)
    adapter.execute(make_action(adapter, action_id="action-2"))
    result = adapter.verify(action, executed)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.reason == "observation_id_mismatch"


def test_verify_is_blocked_while_interrupted() -> None:
    adapter = make_adapter()
    action = make_action(adapter)
    executed = adapter.execute(action)
    adapter.interrupt()
    result = adapter.verify(action, executed)
    assert result.verification_status is VerificationStatus.INCONCLUSIVE
    assert result.reason == "interrupted"


def test_reset_clears_interruption_and_restores_revision() -> None:
    adapter = make_adapter()
    adapter.execute(make_action(adapter))
    adapter.interrupt()
    observation = adapter.reset()
    assert adapter.interrupted is False
    assert adapter.adapter_state.value == "READY"
    assert observation.observation_id == "observation-0"
    assert adapter.state == (0.0, 4.0)


def test_same_configuration_is_deterministic_in_state_and_json_contracts() -> None:
    first = make_adapter()
    second = make_adapter()
    first_action = make_action(first)
    second_action = make_action(second)
    first_outcome = first.execute(first_action)
    second_outcome = second.execute(second_action)
    assert first.observe() == second.observe()
    assert first_outcome == second_outcome
    assert first_outcome.canonical_json() == second_outcome.canonical_json()
    assert first.verify(first_action, first_outcome).canonical_json() == (
        second.verify(second_action, second_outcome).canonical_json()
    )


def test_two_different_configured_instances_are_isolated() -> None:
    first = make_adapter("alpha", "a-v1", (1,), (0.0, 10.0))
    second = make_adapter("beta", "b-v2", (8,), (100.0, 20.0))
    first.execute(make_action(first, 1))
    assert first.state == (1.0, 10.0)
    assert second.state == (100.0, 20.0)
    assert second.observe().environment_id == "beta"
    assert second.observe().environment_version == "b-v2"


def test_same_agent_core_class_runs_with_two_memory_configurations() -> None:
    first = make_adapter("alpha", "a-v1", (1,), (0.0,))
    second = make_adapter("beta", "b-v1", (8,), (0.0,))
    calls: list[tuple[str, str]] = []

    def selector(observation, goal, action_space):
        assert observation.environment_id in {"alpha", "beta"}
        return make_action(
            first if observation.environment_id == "alpha" else second,
            action_space[0],
            action_id=f"{observation.environment_id}-action",
        )

    def authorizer(action, observation, goal):
        calls.append((action.environment_id, observation.environment_id))
        return action.environment_id == observation.environment_id

    first_report = AgentCore(
        first,
        CognitiveWorkspace(capacity=10),
        action_selector=selector,
        authorizer=authorizer,
    ).cycle()
    second_report = AgentCore(
        second,
        CognitiveWorkspace(capacity=10),
        action_selector=selector,
        authorizer=authorizer,
    ).cycle()
    assert type(first_report) is type(second_report)
    assert first_report.outcome is not None
    assert second_report.outcome is not None
    assert first_report.learned is True
    assert second_report.learned is True
    assert calls == [("alpha", "alpha"), ("beta", "beta")]


def test_nonterminal_verified_final_result_is_retained_but_never_learned() -> None:
    adapter = make_adapter()
    workspace = CognitiveWorkspace(capacity=10)

    def selector(observation, goal, action_space):
        return make_action(adapter, action_space[0])

    def authorizer(action, observation, goal):
        return True

    original_verify = adapter.verify

    def return_nonterminal_verified(action, outcome):
        verified = original_verify(action, outcome)
        return Outcome(
            outcome_id=verified.outcome_id,
            environment_id=verified.environment_id,
            action_id=verified.action_id,
            observation_after=verified.observation_after,
            verification_status=verified.verification_status,
            evidence_status=verified.evidence_status,
            terminal=False,
            reason=verified.reason,
            evidence_refs=verified.evidence_refs,
        )

    adapter.verify = return_nonterminal_verified  # type: ignore[method-assign]
    report = AgentCore(
        adapter,
        workspace,
        action_selector=selector,
        authorizer=authorizer,
    ).cycle()
    assert report.outcome is not None
    assert report.outcome.verification_status is VerificationStatus.VERIFIED
    assert report.outcome.evidence_status is EvidenceStatus.ACTION_VERIFIED
    assert report.outcome.terminal is False
    assert report.learned is False
    learn_audit = next(entry for entry in report.audit if entry["stage"] == "learn")
    assert learn_audit["reason_code"] == "nonterminal_verified"


def test_agent_core_audit_json_is_stable_and_excludes_contract_payload() -> None:
    def run_once() -> str:
        adapter = make_adapter()

        def selector(observation, goal, action_space):
            return make_action(adapter, action_space[0])

        def authorizer(action, observation, goal):
            return True

        report = AgentCore(
            adapter,
            CognitiveWorkspace(capacity=10),
            action_selector=selector,
            authorizer=authorizer,
        ).cycle()
        audit_json = json.dumps(
            report.to_dict()["audit"],
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        assert "contract-test" not in audit_json
        return audit_json

    assert run_once() == run_once()


def test_outcome_and_observation_are_json_serializable() -> None:
    adapter = make_adapter()
    action = make_action(adapter)
    outcome = adapter.execute(action)
    encoded = json.dumps(outcome.to_dict(), sort_keys=True, ensure_ascii=False)
    assert "UNVERIFIED" in encoded
    assert "observation_after" in encoded
