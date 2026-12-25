"""Focused contract tests for the environment-independent skill lifecycle."""

from __future__ import annotations

import dataclasses
import json

import pytest

from cognitive_contracts import Action, LifecycleStatus, SkillCandidate
from skill_lifecycle import CandidateSkillRecord, SkillLifecycleRegistry


def make_candidate(
    skill_id: str = "skill-a",
    revision: int = 1,
    *,
    scope: tuple[str, ...] = ("alpha",),
    action_environment_id: str | None = None,
    generated_by: str = "human",
    evidence_refs: tuple[str, ...] = (),
) -> SkillCandidate:
    action_environments = (
        (action_environment_id,)
        if action_environment_id is not None
        else (scope if scope else ("unscoped",))
    )
    actions = tuple(
        Action(
            action_id=f"{skill_id}-action-{revision}-{index}",
            action_code=index + 1,
            parameters={"value": index + 1},
            environment_id=environment_id,
            reversible=True,
            permission_level="shadow-only",
            action_space_ref="test-space",
        )
        for index, environment_id in enumerate(action_environments)
    )
    return SkillCandidate(
        skill_id=skill_id,
        revision=revision,
        preconditions=("ready",),
        postconditions=("done",),
        parameter_slots=(),
        steps=actions,
        failure_modes=("uncertain",),
        environment_scope=scope,
        evidence_refs=evidence_refs,
        status=LifecycleStatus.CANDIDATE,
        generated_by=generated_by,
    )


def to_shadow(
    registry: SkillLifecycleRegistry, candidate: SkillCandidate
) -> CandidateSkillRecord:
    registry.register(candidate)
    return registry.transition(
        candidate.skill_id,
        candidate.revision,
        LifecycleStatus.SHADOW,
        (f"start-evidence-{candidate.revision}",),
    )


def add_pass(
    registry: SkillLifecycleRegistry,
    candidate: SkillCandidate,
    *,
    unseen_case: bool = False,
    environment_id: str = "alpha",
    reason: str = "ok",
    case_fingerprint: str | None = None,
    verifier_ref: str | None = None,
    authority_ref: str | None = None,
    execution_ref: str | None = None,
    evidence_ref: str | None = None,
    environment_version: str = "version-1",
    environment_identity: str | None = None,
) -> CandidateSkillRecord:
    next_run = registry.get(candidate.skill_id, candidate.revision).shadow_runs + 1
    verifier_ref = verifier_ref or f"shadow-verifier-{next_run}"
    authority_ref = authority_ref or f"shadow-authority-{next_run}"
    return registry.record_shadow_result(
        candidate.skill_id,
        candidate.revision,
        True,
        unseen_case,
        environment_id,
        {"reason": reason, "probe": "deterministic"},
        case_fingerprint or f"case-{next_run}",
        verifier_ref,
        authority_ref,
        execution_ref or f"execution-{next_run}",
        evidence_ref or f"shadow-evidence-{next_run}",
        environment_version,
        environment_identity or f"{environment_id}-instance-1",
    )


def add_failure(
    registry: SkillLifecycleRegistry,
    candidate: SkillCandidate,
    *,
    unseen_case: bool = False,
    environment_id: str = "alpha",
    reason: str = "mismatch",
    case_fingerprint: str | None = None,
    execution_ref: str | None = None,
    evidence_ref: str | None = None,
    environment_version: str = "version-1",
    environment_identity: str | None = None,
) -> CandidateSkillRecord:
    next_run = registry.get(candidate.skill_id, candidate.revision).shadow_runs + 1
    return registry.record_shadow_result(
        candidate.skill_id,
        candidate.revision,
        False,
        unseen_case,
        environment_id,
        {"reason": reason, "probe": "deterministic"},
        case_fingerprint or f"failed-case-{next_run}",
        execution_ref=execution_ref or f"failed-execution-{next_run}",
        evidence_ref=evidence_ref or f"failed-evidence-{next_run}",
        environment_version=environment_version,
        environment_identity=environment_identity or f"{environment_id}-instance-1",
    )


def verify(
    registry: SkillLifecycleRegistry,
    candidate: SkillCandidate,
    **kwargs: str,
) -> CandidateSkillRecord:
    current = registry.get(candidate.skill_id, candidate.revision)
    passing_results = [
        event
        for event in current.history
        if event["event"] == "shadow_result" and event["passed"] is True
    ]
    approval = passing_results[-1]
    return registry.transition(
        candidate.skill_id,
        candidate.revision,
        LifecycleStatus.VERIFIED,
        (f"verify-evidence-{candidate.revision}",),
        verifier_ref=kwargs.pop("verifier_ref", approval["verifier_ref"]),
        authority_ref=kwargs.pop("authority_ref", approval["authority_ref"]),
        **kwargs,
    )


def test_register_returns_candidate_record():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    record = registry.register(candidate)
    assert isinstance(record, CandidateSkillRecord)
    assert record.candidate == candidate
    assert record.status is LifecycleStatus.CANDIDATE
    assert record.revision == 1
    assert record.shadow_runs == record.pass_runs == record.fail_runs == 0


def test_duplicate_revision_is_rejected():
    registry = SkillLifecycleRegistry()
    registry.register(make_candidate())
    with pytest.raises(ValueError, match="already registered"):
        registry.register(make_candidate())


def test_same_skill_new_revision_does_not_overwrite_old():
    registry = SkillLifecycleRegistry()
    first = registry.register(make_candidate(revision=1))
    second = registry.register(make_candidate(revision=2))
    assert registry.get("skill-a", 1) == first
    assert registry.get("skill-a", 2) == second
    assert registry.get("skill-a").revision == 2
    assert [item.revision for item in registry.candidates()] == [1, 2]


def test_get_unknown_exact_revision_returns_none():
    registry = SkillLifecycleRegistry()
    registry.register(make_candidate())
    assert registry.get("missing") is None
    assert registry.get("skill-a", 99) is None


def test_register_rejects_non_candidate_status():
    registry = SkillLifecycleRegistry()
    shadow = make_candidate().with_status(LifecycleStatus.SHADOW)
    with pytest.raises(ValueError, match="only a CANDIDATE"):
        registry.register(shadow)


def test_register_rejects_wrong_input_type():
    with pytest.raises(TypeError, match="SkillCandidate"):
        SkillLifecycleRegistry().register("not-a-candidate")  # type: ignore[arg-type]


def test_candidate_to_shadow_requires_evidence():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    registry.register(candidate)
    with pytest.raises(ValueError, match="evidence_refs cannot be empty"):
        registry.transition(candidate.skill_id, 1, LifecycleStatus.SHADOW)


def test_candidate_to_shadow_succeeds_with_evidence():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    updated = to_shadow(registry, candidate)
    assert updated.status is LifecycleStatus.SHADOW
    assert updated.candidate.status is LifecycleStatus.SHADOW
    assert updated.history[-1]["to_status"] == "SHADOW"


def test_invalid_status_is_rejected():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    registry.register(candidate)
    with pytest.raises(ValueError, match="Unknown LifecycleStatus"):
        registry.transition(candidate.skill_id, 1, "NOT_A_STATUS", ("e",))


def test_unknown_revision_transition_is_rejected():
    with pytest.raises(KeyError, match="unknown skill revision"):
        SkillLifecycleRegistry().transition("missing", 1, LifecycleStatus.SHADOW, ("e",))


def test_candidate_to_verified_is_rejected():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    registry.register(candidate)
    with pytest.raises(ValueError, match="only be reached from SHADOW"):
        registry.transition(candidate.skill_id, 1, LifecycleStatus.VERIFIED, ("e",))
    assert registry.get("skill-a").status is LifecycleStatus.CANDIDATE


def test_shadow_to_shadow_is_rejected():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    with pytest.raises(ValueError, match="invalid transition"):
        registry.transition(candidate.skill_id, 1, LifecycleStatus.SHADOW, ("e-2",))


def test_shadow_to_verified_requires_two_passes():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    with pytest.raises(ValueError, match="at least two"):
        verify(registry, candidate)


def test_shadow_to_verified_requires_unseen_passing_case():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_pass(registry, candidate)
    add_pass(registry, candidate)
    with pytest.raises(ValueError, match="unseen_case"):
        verify(registry, candidate)


def test_shadow_to_verified_requires_transition_evidence():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(registry, candidate)
    with pytest.raises(ValueError, match="evidence_refs cannot be empty"):
        registry.transition(candidate.skill_id, 1, LifecycleStatus.VERIFIED)


def test_shadow_to_verified_requires_both_independent_approval_refs():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(generated_by="model")
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(registry, candidate)
    with pytest.raises(PermissionError, match="both verifier_ref and authority_ref"):
        registry.transition(
            candidate.skill_id,
            candidate.revision,
            LifecycleStatus.VERIFIED,
            ("e-verify",),
            verifier_ref="independent-verifier",
        )


def test_model_cannot_self_approve_by_matching_verifier_ref():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(generated_by="model")
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(registry, candidate)
    with pytest.raises(PermissionError, match="independent"):
        verify(registry, candidate, verifier_ref=" MODEL ")


def test_human_generated_skill_cannot_self_approve_by_matching_authority_ref():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(generated_by="researcher")
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(registry, candidate)
    with pytest.raises(PermissionError, match="independent"):
        verify(registry, candidate, authority_ref="RESEARCHER")


def test_shadow_to_verified_rejects_same_verifier_and_authority_ref():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(registry, candidate)
    with pytest.raises(PermissionError, match="independent"):
        verify(
            registry,
            candidate,
            verifier_ref="independent-principal",
            authority_ref=" INDEPENDENT-PRINCIPAL ",
        )


def test_model_skill_accepts_two_independent_approval_refs():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(generated_by="model")
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(
        registry,
        candidate,
        verifier_ref="independent-verifier",
        authority_ref="review-board",
    )
    result = verify(
        registry,
        candidate,
        verifier_ref="independent-verifier",
        authority_ref="review-board",
    )
    assert result.status is LifecycleStatus.VERIFIED
    assert result.history[-1]["verifier_ref"] == "independent-verifier"
    assert result.history[-1]["authority_ref"] == "review-board"


def test_passing_shadow_result_requires_case_fingerprint_and_verifier_ref():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    with pytest.raises(ValueError, match="case_fingerprint"):
        registry.record_shadow_result(candidate.skill_id, 1, True, False, "alpha", {})
    with pytest.raises(ValueError, match="verifier_ref"):
        registry.record_shadow_result(
            candidate.skill_id,
            1,
            True,
            False,
            "alpha",
            {},
            "case-without-verifier",
            execution_ref="execution-without-verifier",
            evidence_ref="evidence-without-verifier",
            environment_version="version-1",
            environment_identity="alpha-instance-1",
        )


def test_unseen_shadow_result_requires_case_fingerprint():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    with pytest.raises(ValueError, match="case_fingerprint"):
        registry.record_shadow_result(candidate.skill_id, 1, False, True, "alpha", {})


def test_shadow_result_accepts_audit_fields_from_details():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    result = registry.record_shadow_result(
        candidate.skill_id,
        candidate.revision,
        True,
        True,
        "alpha",
        {
            "case_fingerprint": "details-case",
            "verifier_ref": "details-verifier",
            "authority_ref": "details-authority",
            "execution_ref": "details-execution",
            "evidence_identity": "details-evidence",
            "environment_version": "details-version",
            "environment_instance_ref": "details-environment",
        },
    )
    assert result.history[-1]["case_fingerprint"] == "details-case"
    assert result.history[-1]["verifier_ref"] == "details-verifier"
    assert result.history[-1]["authority_ref"] == "details-authority"
    assert result.history[-1]["execution_ref"] == "details-execution"
    assert result.history[-1]["evidence_ref"] == "details-evidence"
    assert result.history[-1]["environment_version"] == "details-version"
    assert result.history[-1]["environment_identity"] == "details-environment"


def test_passing_case_fingerprint_cannot_be_replayed_in_another_environment():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(scope=("alpha", "beta"))
    to_shadow(registry, candidate)
    add_pass(
        registry,
        candidate,
        unseen_case=True,
        case_fingerprint="shared-case",
        verifier_ref="verifier-alpha",
    )
    with pytest.raises(ValueError, match="case_fingerprint can only be recorded once"):
        add_pass(
            registry,
            candidate,
            environment_id="beta",
            case_fingerprint="shared-case",
            verifier_ref="verifier-beta",
        )


def test_passing_verifier_ref_cannot_be_reused_for_same_revision():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_pass(
        registry,
        candidate,
        unseen_case=True,
        case_fingerprint="case-one",
        verifier_ref="shared-verifier",
    )
    with pytest.raises(ValueError, match="verifier_ref can only be counted once"):
        add_pass(
            registry,
            candidate,
            case_fingerprint="case-two",
            verifier_ref=" SHARED-VERIFIER ",
        )


def test_passing_shadow_verifier_cannot_match_candidate_generator():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(generated_by="model")
    to_shadow(registry, candidate)
    with pytest.raises(PermissionError, match="independent of generated_by"):
        add_pass(
            registry,
            candidate,
            unseen_case=True,
            case_fingerprint="case-one",
            verifier_ref=" MODEL ",
        )


def test_shadow_to_verified_rejects_blank_approval_refs():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(registry, candidate)
    with pytest.raises(ValueError, match="verifier_ref cannot be empty"):
        registry.transition(
            candidate.skill_id,
            candidate.revision,
            LifecycleStatus.VERIFIED,
            ("e-verify",),
            verifier_ref=" ",
            authority_ref="review-authority",
        )
    with pytest.raises(ValueError, match="authority_ref cannot be empty"):
        registry.transition(
            candidate.skill_id,
            candidate.revision,
            LifecycleStatus.VERIFIED,
            ("e-verify",),
            verifier_ref="final-verifier",
            authority_ref=" ",
        )


def test_failed_shadow_result_blocks_verified():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_failure(registry, candidate, reason="bad")
    add_pass(registry, candidate)
    with pytest.raises(ValueError, match="blocked by failed"):
        verify(registry, candidate)


def test_verified_can_degrade_and_then_retire():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(registry, candidate)
    verify(registry, candidate)
    degraded = registry.transition(candidate.skill_id, 1, LifecycleStatus.DEGRADED, ("e-d",))
    retired = registry.transition(candidate.skill_id, 1, LifecycleStatus.RETIRED, ("e-r",))
    assert degraded.status is LifecycleStatus.DEGRADED
    assert retired.status is LifecycleStatus.RETIRED
    assert len(retired.history) == 7


def test_no_rollback_from_verified_or_retired():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(registry, candidate)
    verify(registry, candidate)
    with pytest.raises(ValueError, match="invalid transition"):
        registry.transition(candidate.skill_id, 1, LifecycleStatus.SHADOW, ("e-back",))
    registry.transition(candidate.skill_id, 1, LifecycleStatus.RETIRED, ("e-r",))
    with pytest.raises(ValueError, match="only be reached from SHADOW"):
        registry.transition(candidate.skill_id, 1, LifecycleStatus.VERIFIED, ("e-back-2",))


def test_failed_shadow_result_can_be_quarantined():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    failed = add_failure(registry, candidate)
    assert failed.fail_runs == 1
    quarantined = registry.transition(candidate.skill_id, 1, LifecycleStatus.QUARANTINED, ("e-q",))
    assert quarantined.status is LifecycleStatus.QUARANTINED


def test_failed_shadow_result_can_be_degraded():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_failure(registry, candidate)
    degraded = registry.transition(candidate.skill_id, 1, LifecycleStatus.DEGRADED, ("e-d",))
    assert degraded.status is LifecycleStatus.DEGRADED


def test_shadow_result_does_not_auto_upgrade():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(registry, candidate)
    current = registry.get("skill-a")
    assert current.status is LifecycleStatus.SHADOW
    assert current.pass_runs == 2


def test_shadow_statistics_and_last_reason_are_audited():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True, reason="first")
    failed = registry.record_shadow_result(
        candidate.skill_id,
        1,
        False,
        True,
        "alpha",
        {"reason": "second-failed", "nested": {"n": 1}},
        "failed-unseen-case",
        execution_ref="failed-execution-statistics",
        evidence_ref="failed-evidence-statistics",
        environment_version="version-1",
        environment_identity="alpha-instance-1",
    )
    assert (failed.shadow_runs, failed.pass_runs, failed.fail_runs) == (2, 1, 1)
    assert failed.last_reason == "second-failed"
    assert failed.history[-1]["details"]["nested"]["n"] == 1


def test_environment_filter_uses_only_explicit_scope():
    registry = SkillLifecycleRegistry()
    alpha = registry.register(make_candidate(skill_id="alpha-skill", scope=("alpha",)))
    beta = registry.register(make_candidate(skill_id="beta-skill", scope=("beta",)))
    assert registry.candidates("alpha") == [alpha]
    assert registry.candidates("beta") == [beta]
    assert registry.candidates("gamma") == []


def test_register_rejects_empty_environment_scope():
    registry = SkillLifecycleRegistry()
    with pytest.raises(ValueError, match="environment_scope cannot be empty"):
        registry.register(make_candidate(skill_id="generic", scope=()))


def test_register_rejects_step_outside_environment_scope():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(
        scope=("alpha",),
        action_environment_id="beta",
    )
    with pytest.raises(ValueError, match="step environment_id"):
        registry.register(candidate)


def test_shadow_result_rejects_out_of_scope_environment():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(scope=("alpha",))
    to_shadow(registry, candidate)
    with pytest.raises(ValueError, match="outside"):
        registry.record_shadow_result(candidate.skill_id, 1, True, True, "beta", {})


def test_multiple_explicit_environments_have_no_special_names():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(scope=("arbitrary-1", "arbitrary-2"))
    to_shadow(registry, candidate)
    first = add_pass(
        registry,
        candidate,
        unseen_case=True,
        environment_id="arbitrary-1",
        case_fingerprint="case-arbitrary-1",
        verifier_ref="verifier-arbitrary-1",
        authority_ref="authority-arbitrary-1",
        execution_ref="execution-arbitrary-1",
        evidence_ref="evidence-arbitrary-1",
        environment_version="version-arbitrary-1",
        environment_identity="instance-arbitrary-1",
    )
    second = add_pass(
        registry,
        candidate,
        environment_id="arbitrary-2",
        case_fingerprint="case-arbitrary-2",
        verifier_ref="verifier-arbitrary-2",
        authority_ref="authority-arbitrary-2",
        execution_ref="execution-arbitrary-2",
        evidence_ref="evidence-arbitrary-2",
        environment_version="version-arbitrary-2",
        environment_identity="instance-arbitrary-2",
    )
    assert first.shadow_runs == 1
    assert second.shadow_runs == 2
    assert {
        item["environment_id"]
        for item in second.history
        if item["event"] == "shadow_result"
    } == {"arbitrary-1", "arbitrary-2"}


def test_record_is_immutable_and_defensively_copies_details():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    details = {"nested": {"values": [1]}}
    record = registry.record_shadow_result(
        candidate.skill_id,
        1,
        True,
        True,
        "alpha",
        details,
        "immutable-case",
        "immutable-verifier",
        "immutable-authority",
        "immutable-execution",
        "immutable-evidence",
        "version-1",
        "alpha-instance-1",
    )
    details["nested"]["values"].append(2)
    assert record.history[-1]["details"]["nested"]["values"] == (1,)
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.status = LifecycleStatus.VERIFIED
    with pytest.raises(TypeError):
        record.history[0]["new"] = "value"


def test_to_dict_is_json_safe_and_detached():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    record = registry.record_shadow_result(
        candidate.skill_id,
        1,
        True,
        True,
        "alpha",
        {"ok": [1]},
        "dict-case",
        "dict-verifier",
        "dict-authority",
        "dict-execution",
        "dict-evidence",
        "version-1",
        "alpha-instance-1",
    )
    payload = record.to_dict()
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload
    payload["history"].append({"event": "caller-mutation"})
    assert len(record.history) == 3


def test_canonical_json_is_stable_and_sorted():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(evidence_refs=("candidate-evidence",))
    to_shadow(registry, candidate)
    record = registry.record_shadow_result(
        candidate.skill_id,
        1,
        True,
        True,
        "alpha",
        {"b": 2, "a": 1},
        "canonical-case",
        "canonical-verifier",
        "canonical-authority",
        "canonical-execution",
        "canonical-evidence",
        "version-1",
        "alpha-instance-1",
    )
    assert record.canonical_json() == record.canonical_json()
    encoded = record.canonical_json()
    assert encoded.find('"candidate"') < encoded.find('"fail_runs"')
    assert json.loads(encoded) == record.to_dict()


def test_empty_or_wrong_evidence_is_rejected():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    registry.register(candidate)
    with pytest.raises(TypeError, match="tuple"):
        registry.transition(candidate.skill_id, 1, LifecycleStatus.SHADOW, ["e"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be empty"):
        registry.transition(candidate.skill_id, 1, LifecycleStatus.SHADOW, (" ",))


def test_invalid_shadow_result_inputs_are_rejected():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    with pytest.raises(TypeError, match="passed must be bool"):
        registry.record_shadow_result(candidate.skill_id, 1, 1, False, "alpha", {})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="unseen_case must be bool"):
        registry.record_shadow_result(candidate.skill_id, 1, True, 1, "alpha", {})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="details must be a mapping"):
        registry.record_shadow_result(candidate.skill_id, 1, True, False, "alpha", [])  # type: ignore[arg-type]


def test_non_json_details_are_rejected():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    with pytest.raises(TypeError, match="non-JSON-compatible"):
        registry.record_shadow_result(
            candidate.skill_id, 1, True, False, "alpha", {"bad": object()}
        )
    with pytest.raises(ValueError, match="finite"):
        registry.record_shadow_result(
            candidate.skill_id, 1, True, False, "alpha", {"bad": float("nan")}
        )


def test_shadow_results_only_apply_to_registered_shadow_revision():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    registry.register(candidate)
    with pytest.raises(ValueError, match="only be recorded in SHADOW"):
        registry.record_shadow_result(candidate.skill_id, 1, True, True, "alpha", {})
    with pytest.raises(KeyError, match="unknown skill revision"):
        registry.record_shadow_result(candidate.skill_id, 2, True, True, "alpha", {})


def test_transition_and_result_history_is_append_only():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    original = registry.register(candidate)
    shadow = registry.transition(candidate.skill_id, 1, LifecycleStatus.SHADOW, ("e-s",))
    result = add_pass(registry, candidate, unseen_case=True)
    assert len(original.history) == 1
    assert len(shadow.history) == 2
    assert len(result.history) == 3
    assert original.status is LifecycleStatus.CANDIDATE
    assert shadow.status is LifecycleStatus.SHADOW
    assert result.status is LifecycleStatus.SHADOW


def test_human_generated_skill_verifies_with_shadow_audited_authority_ref():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(generated_by="researcher")
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(registry, candidate)
    result = verify(registry, candidate)
    assert result.status is LifecycleStatus.VERIFIED


def test_transition_verifier_must_appear_in_passing_shadow_history():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(generated_by="model")
    to_shadow(registry, candidate)
    add_pass(registry, candidate, unseen_case=True)
    add_pass(registry, candidate)
    audited_authority = registry.get(candidate.skill_id, candidate.revision).history[-1][
        "authority_ref"
    ]
    with pytest.raises(PermissionError, match="must match one passing shadow_result"):
        verify(
            registry,
            candidate,
            verifier_ref="unseen-verifier",
            authority_ref=audited_authority,
        )


def test_transition_authority_cannot_equal_model_generator():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(generated_by="model")
    to_shadow(registry, candidate)
    add_pass(
        registry,
        candidate,
        unseen_case=True,
        verifier_ref="shadow-verifier-a",
        authority_ref="shadow-authority-a",
    )
    add_pass(
        registry,
        candidate,
        verifier_ref="shadow-verifier-b",
        authority_ref="shadow-authority-b",
    )
    with pytest.raises(PermissionError, match="independent"):
        verify(
            registry,
            candidate,
            verifier_ref="shadow-verifier-b",
            authority_ref=" MODEL ",
        )


def test_case_execution_and_evidence_identities_reject_case_variants():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    add_failure(
        registry,
        candidate,
        case_fingerprint="Case-Identity",
        execution_ref="Execution-Identity",
        evidence_ref="Evidence-Identity",
    )
    with pytest.raises(ValueError, match="case_fingerprint"):
        add_pass(
            registry,
            candidate,
            unseen_case=True,
            case_fingerprint=" case-identity ",
            execution_ref="execution-new",
            evidence_ref="evidence-new",
        )
    with pytest.raises(ValueError, match="execution_ref"):
        add_pass(
            registry,
            candidate,
            unseen_case=True,
            case_fingerprint="case-new",
            execution_ref=" EXECUTION-IDENTITY ",
            evidence_ref="evidence-new",
        )
    with pytest.raises(ValueError, match="evidence_ref"):
        add_pass(
            registry,
            candidate,
            unseen_case=True,
            case_fingerprint="case-new",
            execution_ref="execution-new",
            evidence_ref=" evidence-identity ",
        )


def test_new_revision_rejects_old_revision_candidate_and_shadow_evidence():
    registry = SkillLifecycleRegistry()
    first = make_candidate(
        revision=1,
        evidence_refs=("candidate-evidence-v1",),
    )
    to_shadow(registry, first)
    add_pass(
        registry,
        first,
        unseen_case=True,
        case_fingerprint="case-v1",
        execution_ref="execution-v1",
        evidence_ref="shadow-evidence-v1",
    )
    with pytest.raises(ValueError, match="candidate evidence_refs cannot reuse"):
        registry.register(
            make_candidate(
                revision=2,
                evidence_refs=(" CANDIDATE-EVIDENCE-V1 ",),
            )
        )

    second = make_candidate(revision=2, evidence_refs=("candidate-evidence-v2",))
    to_shadow(registry, second)
    for field, value in (
        ("case_fingerprint", " CASE-V1 "),
        ("execution_ref", " EXECUTION-V1 "),
        ("evidence_ref", " SHADOW-EVIDENCE-V1 "),
    ):
        kwargs = {
            "case_fingerprint": "case-v2",
            "execution_ref": "execution-v2",
            "evidence_ref": "shadow-evidence-v2",
        }
        kwargs[field] = value
        with pytest.raises(ValueError, match=field):
            add_pass(registry, second, unseen_case=True, **kwargs)
    with pytest.raises(ValueError, match="transition evidence_refs cannot reuse"):
        registry.transition(
            second.skill_id,
            second.revision,
            LifecycleStatus.QUARANTINED,
            ("START-EVIDENCE-1",),
        )


def test_shadow_result_rejects_mismatched_environment_report_or_missing_step():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(scope=("alpha",))
    to_shadow(registry, candidate)
    with pytest.raises(ValueError, match="details.environment_id"):
        registry.record_shadow_result(
            candidate.skill_id,
            candidate.revision,
            True,
            True,
            "alpha",
            {
                "environment_id": "beta",
                "case_fingerprint": "case-environment-report",
                "verifier_ref": "verifier-environment-report",
                "authority_ref": "authority-environment-report",
                "execution_ref": "execution-environment-report",
                "evidence_ref": "evidence-environment-report",
                "environment_version": "version-alpha",
                "environment_identity": "instance-alpha",
            },
        )

    scoped_without_step = make_candidate(
        skill_id="missing-step",
        scope=("alpha", "beta"),
        action_environment_id="alpha",
    )
    with pytest.raises(ValueError, match="Action step environment_ids"):
        registry.register(scoped_without_step)


def test_environment_version_and_identity_are_required_audited_values():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    with pytest.raises(ValueError, match="environment_version"):
        registry.record_shadow_result(
            candidate.skill_id,
            candidate.revision,
            True,
            True,
            "alpha",
            {
                "case_fingerprint": "case-environment-version",
                "verifier_ref": "verifier-environment-version",
                "authority_ref": "authority-environment-version",
                "execution_ref": "execution-environment-version",
                "evidence_ref": "evidence-environment-version",
                "environment_identity": "instance-alpha",
            },
        )


def test_shadow_result_rejects_conflicting_environment_version_metadata():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    to_shadow(registry, candidate)
    with pytest.raises(ValueError, match="environment_version must match"):
        registry.record_shadow_result(
            candidate.skill_id,
            candidate.revision,
            True,
            True,
            "alpha",
            {
                "case_fingerprint": "case-version-conflict",
                "verifier_ref": "verifier-version-conflict",
                "authority_ref": "authority-version-conflict",
                "execution_ref": "execution-version-conflict",
                "evidence_ref": "evidence-version-conflict",
                "environment_version": "version-two",
                "environment_identity": "instance-alpha",
            },
            environment_version="version-one",
        )


def test_environment_id_comparisons_are_normalized_against_scope_and_steps():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate(scope=("Alpha",))
    to_shadow(registry, candidate)
    recorded = add_pass(
        registry,
        candidate,
        unseen_case=True,
        environment_id=" alpha ",
        environment_identity="instance-alpha",
    )
    assert recorded.history[-1]["environment_id"] == "alpha"
    assert registry.candidates(" ALPHA ") == [recorded]


def test_revision_and_skill_id_inputs_are_strictly_validated():
    registry = SkillLifecycleRegistry()
    candidate = make_candidate()
    registry.register(candidate)
    with pytest.raises(ValueError, match="skill_id cannot be empty"):
        registry.get(" ")
    with pytest.raises(TypeError, match="revision must be int"):
        registry.get("skill-a", "1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        registry.get("skill-a", 0)
