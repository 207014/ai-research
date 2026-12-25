"""Contract tests for the fail-closed file environment adapter."""

from __future__ import annotations

import json
from pathlib import Path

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
from environment_adapter import AdapterState, EnvironmentAdapter, validate_adapter
from file_environment_adapter import FileEnvironmentAdapter


def make_adapter(
    tmp_path: Path,
    *,
    allow_delete: bool = False,
    environment_id: str = "file-test",
    environment_version: str = "v1",
    action_space: tuple[int, ...] = (0, 1, 2, 3),
) -> FileEnvironmentAdapter:
    return FileEnvironmentAdapter(
        environment_id=environment_id,
        environment_version=environment_version,
        workdir=tmp_path,
        allow_delete=allow_delete,
        action_space=action_space,
    )


def make_action(
    adapter: FileEnvironmentAdapter,
    code: int,
    *,
    action_id: str = "action-1",
    path: str = "file.txt",
    content: str = "hello",
    environment_id: str | None = None,
    action_space_ref: str | None = None,
    parameters: dict[str, object] | None = None,
) -> Action:
    return Action(
        action_id=action_id,
        action_code=code,
        parameters=(
            {"path": path, "content": content}
            if parameters is None and code == adapter.WRITE
            else ({"path": path} if parameters is None else parameters)
        ),
        environment_id=adapter.environment_id if environment_id is None else environment_id,
        reversible=code != adapter.DELETE,
        permission_level="test",
        action_space_ref=(
            adapter.action_space_ref
            if action_space_ref is None
            else action_space_ref
        ),
    )


def tamper_outcome(outcome: Outcome, **changes: object) -> Outcome:
    for field, value in changes.items():
        object.__setattr__(outcome, field, value)
    return outcome


# Protocol, initialization, and lifecycle


def test_adapter_conforms_to_runtime_protocol(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    assert isinstance(adapter, EnvironmentAdapter)
    validate_adapter(adapter)


def test_identity_version_action_space_and_ref_are_exposed(tmp_path: Path) -> None:
    adapter = make_adapter(
        tmp_path,
        environment_id="files-a",
        environment_version="2026.09",
        action_space=(1, 3),
    )
    assert adapter.environment_id == "files-a"
    assert adapter.environment_version == "2026.09"
    assert adapter.action_space == (1, 3)
    assert adapter.action_space_ref == "file-actions"
    assert adapter.workdir == tmp_path.resolve()


@pytest.mark.parametrize(
    "kwargs,error,match",
    [
        ({"environment_id": ""}, ValueError, "environment_id"),
        ({"environment_id": 1}, TypeError, "environment_id"),
        ({"environment_version": " "}, ValueError, "environment_version"),
        ({"environment_version": 1}, TypeError, "environment_version"),
        ({"action_space": []}, TypeError, "action_space"),
        ({"action_space": ()}, ValueError, "action_space"),
        ({"action_space": (1, 1)}, ValueError, "duplicate"),
        ({"action_space": (True,)}, TypeError, "int"),
        ({"action_space": (-1,)}, ValueError, "non-negative"),
        ({"allow_delete": "yes"}, TypeError, "allow_delete"),
    ],
)
def test_constructor_rejects_invalid_configuration(
    tmp_path: Path,
    kwargs: dict[str, object],
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        make_adapter(tmp_path, **kwargs)  # type: ignore[arg-type]


def test_reset_returns_safe_observation_without_deleting_files(tmp_path: Path) -> None:
    target = tmp_path / "preexisting.txt"
    target.write_text("private body", encoding="utf-8")
    adapter = make_adapter(tmp_path)
    adapter.interrupt()
    observation = adapter.reset()
    assert isinstance(observation, Observation)
    assert adapter.adapter_state is AdapterState.READY
    assert target.read_text(encoding="utf-8") == "private body"
    assert observation.evidence_status is EvidenceStatus.OBSERVED


def test_observe_is_stable_without_filesystem_change(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    first = adapter.observe()
    second = adapter.observe()
    assert first == second
    assert first.observation_id == second.observation_id
    assert first.values == (0.0, 0.0, 0.0, 0.0)


def test_observation_has_only_numeric_summary_and_safe_metadata(tmp_path: Path) -> None:
    secret = "DO_NOT_EXPOSE_THIS_BODY"
    (tmp_path / "secret.txt").write_text(secret, encoding="utf-8")
    adapter = make_adapter(tmp_path)
    observation = adapter.observe()
    serialized = json.dumps(observation.to_dict(), ensure_ascii=False)
    assert secret not in serialized
    assert all(isinstance(value, float) for value in observation.values)
    assert observation.metadata["file_count"] == 1
    assert observation.metadata["total_size_bytes"] == len(secret.encode("utf-8"))
    assert "content" not in observation.metadata


# Action mapping, executor boundary, and permissions


def test_write_execute_uses_executor_and_is_unverified(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    outcome = adapter.execute(make_action(adapter, adapter.WRITE, content="abc"))
    assert (tmp_path / "file.txt").read_text(encoding="utf-8") == "abc"
    assert outcome.verification_status is VerificationStatus.UNVERIFIED
    assert outcome.evidence_status is EvidenceStatus.OBSERVED
    assert outcome.terminal is False
    assert outcome.evidence_refs == ()
    assert outcome.observation_after is not None


def test_read_execute_succeeds_without_returning_file_body(tmp_path: Path) -> None:
    (tmp_path / "file.txt").write_text("read-secret", encoding="utf-8")
    adapter = make_adapter(tmp_path)
    outcome = adapter.execute(make_action(adapter, adapter.READ))
    assert outcome.verification_status is VerificationStatus.UNVERIFIED
    assert outcome.evidence_status is EvidenceStatus.OBSERVED
    assert outcome.terminal is False
    assert outcome.observation_after is not None
    assert "read-secret" not in json.dumps(outcome.to_dict(), ensure_ascii=False)


def test_list_execute_succeeds_with_summary_observation(tmp_path: Path) -> None:
    (tmp_path / "one.txt").write_text("1", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    adapter = make_adapter(tmp_path)
    outcome = adapter.execute(make_action(adapter, adapter.LIST, path=""))
    assert outcome.verification_status is VerificationStatus.UNVERIFIED
    assert outcome.evidence_status is EvidenceStatus.OBSERVED
    assert outcome.terminal is False
    assert outcome.observation_after is not None
    assert outcome.observation_after.values == (1.0, 1.0, 0.0, 1.0)


def test_delete_is_denied_by_default_without_mutation(tmp_path: Path) -> None:
    target = tmp_path / "keep.txt"
    target.write_text("keep", encoding="utf-8")
    adapter = make_adapter(tmp_path)
    outcome = adapter.execute(make_action(adapter, adapter.DELETE, path="keep.txt"))
    assert target.exists()
    assert outcome.verification_status in (
        VerificationStatus.FAILED,
        VerificationStatus.INCONCLUSIVE,
    )
    assert "delete" in outcome.reason


def test_delete_requires_explicit_permission_and_can_execute(tmp_path: Path) -> None:
    target = tmp_path / "remove.txt"
    target.write_text("remove", encoding="utf-8")
    adapter = make_adapter(tmp_path, allow_delete=True)
    outcome = adapter.execute(make_action(adapter, adapter.DELETE, path="remove.txt"))
    assert not target.exists()
    assert outcome.verification_status is VerificationStatus.UNVERIFIED
    assert outcome.evidence_status is EvidenceStatus.OBSERVED
    assert outcome.terminal is False


def test_execute_rejects_non_action_contract(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="action must be an Action"):
        make_adapter(tmp_path).execute(object())  # type: ignore[arg-type]


@pytest.mark.parametrize("code", [99, 4, 1000])
def test_execute_rejects_action_code_not_in_space(tmp_path: Path, code: int) -> None:
    adapter = make_adapter(tmp_path)
    outcome = adapter.execute(make_action(adapter, code))
    assert outcome.verification_status is VerificationStatus.FAILED
    assert outcome.reason == "action_not_allowed"
    assert not list(tmp_path.iterdir())


def test_execute_rejects_environment_mismatch(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    outcome = adapter.execute(
        make_action(adapter, adapter.WRITE, environment_id="other")
    )
    assert outcome.verification_status is VerificationStatus.FAILED
    assert outcome.reason == "environment_mismatch"
    assert not (tmp_path / "file.txt").exists()


def test_execute_rejects_action_space_reference_mismatch(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    outcome = adapter.execute(
        make_action(adapter, adapter.WRITE, action_space_ref="other-actions")
    )
    assert outcome.verification_status is VerificationStatus.FAILED
    assert outcome.reason == "action_space_mismatch"
    assert not (tmp_path / "file.txt").exists()


@pytest.mark.parametrize("path", ["../outside.txt", "nested/../../outside.txt"])
def test_execute_rejects_directory_traversal(tmp_path: Path, path: str) -> None:
    adapter = make_adapter(tmp_path)
    outcome = adapter.execute(make_action(adapter, adapter.WRITE, path=path))
    assert outcome.verification_status in (
        VerificationStatus.FAILED,
        VerificationStatus.INCONCLUSIVE,
    )
    assert not (tmp_path.parent / "outside.txt").exists()


def test_execute_rejects_absolute_path_outside_workdir(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    outside = tmp_path.parent / "outside-absolute.txt"
    outcome = adapter.execute(
        make_action(adapter, adapter.WRITE, path=str(outside))
    )
    assert outcome.verification_status in (
        VerificationStatus.FAILED,
        VerificationStatus.INCONCLUSIVE,
    )
    assert not outside.exists()


def test_execute_rejects_missing_path_and_non_string_content(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    missing_path = adapter.execute(
        make_action(adapter, adapter.WRITE, parameters={"content": "x"})
    )
    bad_content = adapter.execute(
        make_action(adapter, adapter.WRITE, parameters={"path": "x", "content": 1})
    )
    assert missing_path.reason == "invalid_parameters"
    assert bad_content.reason == "invalid_parameters"


# Independent verification and fail-closed result handling


def test_verify_write_success_uses_real_state_and_action_evidence(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    action = make_action(adapter, adapter.WRITE, content="expected")
    executed = adapter.execute(action)
    verified = adapter.verify(action, executed)
    assert verified.verification_status is VerificationStatus.VERIFIED
    assert verified.evidence_status is EvidenceStatus.ACTION_VERIFIED
    assert verified.terminal is True
    assert verified.evidence_refs
    assert verified.observation_after is not None
    assert verified.observation_after.environment_version == adapter.environment_version


def test_verify_read_success_is_independent_of_executor_status(tmp_path: Path) -> None:
    (tmp_path / "file.txt").write_text("body", encoding="utf-8")
    adapter = make_adapter(tmp_path)
    action = make_action(adapter, adapter.READ)
    executed = adapter.execute(action)
    tamper_outcome(executed, verification_status=VerificationStatus.FAILED)
    failed = adapter.verify(action, executed)
    assert failed.verification_status is VerificationStatus.FAILED
    assert failed.terminal is True
    assert failed.reason == "execution_status_mismatch"


def test_verify_write_detects_filesystem_tampering(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    action = make_action(adapter, adapter.WRITE, content="expected")
    executed = adapter.execute(action)
    (tmp_path / "file.txt").write_text("tampered", encoding="utf-8")
    result = adapter.verify(action, executed)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.evidence_status is EvidenceStatus.INCONCLUSIVE
    assert result.terminal is True


def test_verify_delete_failure_when_path_still_exists(tmp_path: Path) -> None:
    target = tmp_path / "still-here.txt"
    target.write_text("body", encoding="utf-8")
    adapter = make_adapter(tmp_path, allow_delete=True)
    action = make_action(adapter, adapter.DELETE, path="still-here.txt")
    # Build an authentic unverified execute outcome, then restore the file.
    executed = adapter.execute(action)
    assert not target.exists()
    target.write_text("restored", encoding="utf-8")
    result = adapter.verify(action, executed)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.terminal is True


def test_verify_list_success_checks_real_directory_state(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    action = make_action(adapter, adapter.LIST, path="")
    executed = adapter.execute(action)
    result = adapter.verify(action, executed)
    assert result.verification_status is VerificationStatus.VERIFIED
    assert result.evidence_status is EvidenceStatus.ACTION_VERIFIED
    assert result.terminal is True
    assert result.evidence_refs


def test_verify_rejects_wrong_action_id(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    action = make_action(adapter, adapter.WRITE)
    executed = adapter.execute(action)
    wrong = make_action(adapter, adapter.WRITE, action_id="different")
    result = adapter.verify(wrong, executed)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.terminal is True
    assert result.reason == "action_id_mismatch"


def test_verify_rejects_wrong_outcome_environment(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    action = make_action(adapter, adapter.WRITE)
    executed = adapter.execute(action)
    tamper_outcome(executed, environment_id="other")
    result = adapter.verify(action, executed)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.terminal is True
    assert result.reason == "outcome_environment_mismatch"


def test_verify_rejects_wrong_observation_environment_and_version(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    action = make_action(adapter, adapter.WRITE)
    executed = adapter.execute(action)
    assert executed.observation_after is not None
    wrong_observation = Observation(
        observation_id=executed.observation_after.observation_id,
        environment_id=adapter.environment_id,
        environment_version="wrong-version",
        values=executed.observation_after.values,
        metadata=dict(executed.observation_after.metadata),
        evidence_status=EvidenceStatus.OBSERVED,
    )
    tamper_outcome(executed, observation_after=wrong_observation)
    result = adapter.verify(action, executed)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.terminal is True
    assert result.reason == "observation_version_mismatch"


def test_verify_rejects_tampered_execution_claims(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    action = make_action(adapter, adapter.WRITE)
    executed = adapter.execute(action)
    tamper_outcome(
        executed,
        verification_status=VerificationStatus.VERIFIED,
        evidence_status=EvidenceStatus.ACTION_VERIFIED,
    )
    result = adapter.verify(action, executed)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.terminal is True
    assert result.reason == "execution_status_mismatch"


def test_verify_rejects_stale_outcome_after_new_action(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    first_action = make_action(adapter, adapter.WRITE, action_id="first")
    first = adapter.execute(first_action)
    adapter.execute(make_action(adapter, adapter.WRITE, action_id="second", path="two.txt"))
    result = adapter.verify(first_action, first)
    assert result.verification_status is VerificationStatus.FAILED
    assert result.terminal is True
    assert result.reason == "observation_not_current"


def test_verify_unknown_outcome_is_fail_closed(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    action = make_action(adapter, adapter.WRITE)
    unknown = Outcome(
        outcome_id="unknown",
        environment_id=adapter.environment_id,
        action_id=action.action_id,
        observation_after=adapter.observe(),
        verification_status=VerificationStatus.UNVERIFIED,
        evidence_status=EvidenceStatus.OBSERVED,
        terminal=False,
        reason="executed",
        evidence_refs=(),
    )
    result = adapter.verify(action, unknown)
    assert result.verification_status is VerificationStatus.INCONCLUSIVE
    assert result.evidence_status is EvidenceStatus.INCONCLUSIVE
    assert result.terminal is False
    assert result.reason == "unknown_outcome"


def test_nonterminal_verified_outcome_cannot_be_learned_by_agent_core(
    tmp_path: Path,
) -> None:
    adapter = make_adapter(tmp_path)
    action = make_action(adapter, adapter.WRITE, content="expected")
    original_verify = adapter.verify

    def return_nonterminal_verified(action: Action, outcome: Outcome) -> Outcome:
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
        CognitiveWorkspace(capacity=12),
        action_selector=lambda observation, goal, action_space: action,
        authorizer=lambda selected_action, observation, goal: True,
    ).cycle()

    assert report.outcome is not None
    assert report.outcome.verification_status is VerificationStatus.VERIFIED
    assert report.outcome.evidence_status is EvidenceStatus.ACTION_VERIFIED
    assert report.outcome.evidence_refs
    assert report.outcome.terminal is False
    assert report.learned is False
    learn_audit = next(entry for entry in report.audit if entry["stage"] == "learn")
    assert learn_audit["status"] == "SUPPRESSED"
    assert learn_audit["reason_code"] == "nonterminal_verified"


# Interrupt, resume, and isolation


def test_interrupt_blocks_execute_fail_closed(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    adapter.interrupt()
    outcome = adapter.execute(make_action(adapter, adapter.WRITE))
    assert adapter.adapter_state is AdapterState.INTERRUPTED
    assert outcome.verification_status is VerificationStatus.INCONCLUSIVE
    assert outcome.reason == "interrupted"
    assert not (tmp_path / "file.txt").exists()


def test_interrupt_blocks_verify_fail_closed(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    action = make_action(adapter, adapter.WRITE)
    executed = adapter.execute(action)
    adapter.interrupt()
    result = adapter.verify(action, executed)
    assert result.verification_status is VerificationStatus.INCONCLUSIVE
    assert result.evidence_status is EvidenceStatus.INCONCLUSIVE
    assert result.terminal is False
    assert result.reason == "interrupted"


def test_resume_restores_execution_without_resetting_files(tmp_path: Path) -> None:
    adapter = make_adapter(tmp_path)
    adapter.interrupt()
    adapter.resume()
    outcome = adapter.execute(make_action(adapter, adapter.WRITE))
    assert adapter.adapter_state is AdapterState.READY
    assert outcome.verification_status is VerificationStatus.UNVERIFIED
    assert (tmp_path / "file.txt").exists()


def test_two_adapters_have_directory_isolation(tmp_path: Path) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first = make_adapter(first_root, environment_id="first")
    second = make_adapter(second_root, environment_id="second")
    first.execute(make_action(first, first.WRITE, content="one"))
    assert (first_root / "file.txt").read_text(encoding="utf-8") == "one"
    assert not (second_root / "file.txt").exists()
    assert second.observe().values == (0.0, 0.0, 0.0, 0.0)


def test_symlink_or_nested_escape_is_not_allowed_when_supported(tmp_path: Path) -> None:
    outside = tmp_path.parent / "symlink-outside.txt"
    outside.write_text("outside", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform")
    adapter = make_adapter(tmp_path)
    outcome = adapter.execute(make_action(adapter, adapter.WRITE, path="link.txt"))
    assert outcome.verification_status in (
        VerificationStatus.FAILED,
        VerificationStatus.INCONCLUSIVE,
    )
    assert outside.read_text(encoding="utf-8") == "outside"


def test_observation_metadata_does_not_include_executor_receipt_or_content(
    tmp_path: Path,
) -> None:
    adapter = make_adapter(tmp_path)
    outcome = adapter.execute(
        make_action(adapter, adapter.WRITE, content="receipt-secret")
    )
    payload = json.dumps(outcome.to_dict(), ensure_ascii=False)
    assert "receipt-secret" not in payload
    assert "executor_status" not in payload
    assert "executor_data" not in payload
