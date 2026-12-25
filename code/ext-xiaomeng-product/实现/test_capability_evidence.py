"""Tests for the pure capability evidence and declaration gate."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from capability_evidence import (
    MIN_INDEPENDENT_VERIFIERS,
    MIN_UNSEEN_CASE_PASSES,
    MIN_VERIFIED_EVIDENCE,
    CapabilityEvidenceStore,
    CapabilityLevel,
    CapabilityRecord,
    EvidenceItem,
)
from cognitive_contracts import (
    Action,
    EvidenceStatus,
    Observation,
    Outcome,
    SkillCandidate,
    VerificationStatus,
)


NOW = "2026-09-04T00:00:00Z"
CURRENT_TIMESTAMP = "2026-09-01T00:00:00Z"
OLD_TIMESTAMP = "2026-01-01T00:00:00Z"


def make_item(**changes):
    bound = changes.pop("bound", True)
    raw_verifier = changes.pop("raw_verifier", False)
    values = {
        "evidence_id": "evidence-1",
        "capability_id": "capability-a",
        "environment_id": "environment-a",
        "environment_version": "v1",
        "claim": "Capability candidate can satisfy a bounded task",
        "outcome_status": VerificationStatus.VERIFIED,
        "evidence_status": EvidenceStatus.TOOL_VERIFIED,
        "evidence_refs": ("artifact-evidence-1",),
        "unseen_case": False,
        "independent_verifier_ref": "verifier:verifier-a",
        "timestamp": CURRENT_TIMESTAMP,
    }
    values.update(changes)
    if "evidence_refs" not in changes and not any(
        field in changes for field in ("evidence_fingerprint", "artifact_ref", "execution_ref")
    ):
        values["evidence_refs"] = (f"artifact-{values['evidence_id']}",)
    values.setdefault("outcome_ref", f"outcome-{values['evidence_id']}")
    claim = values["claim"]
    if isinstance(claim, SkillCandidate):
        values.setdefault("action_ref", claim.steps[0].action_id)
        values.setdefault("independent_authority_ref", f"authority:{values['evidence_id']}")
    else:
        values.setdefault("action_ref", f"action-{values['evidence_id']}")
    verifier = values["independent_verifier_ref"]
    if not raw_verifier and isinstance(verifier, str) and ":" not in verifier:
        values["independent_verifier_ref"] = f"verifier:{verifier}"
    if not bound:
        return EvidenceItem(**values)

    outcome_status = VerificationStatus.validate(values["outcome_status"])
    evidence_status = EvidenceStatus.validate(values["evidence_status"])
    observation_after = None
    if outcome_status is VerificationStatus.VERIFIED:
        observation_after = Observation(
            observation_id=f"observation-{values['outcome_ref']}",
            environment_id=values["environment_id"],
            environment_version=values["environment_version"],
            values=(1.0,),
            metadata={},
            evidence_status=EvidenceStatus.OBSERVED,
        )
    outcome = Outcome(
        outcome_id=values["outcome_ref"],
        environment_id=values["environment_id"],
        action_id=values["action_ref"],
        observation_after=observation_after,
        verification_status=outcome_status,
        evidence_status=evidence_status,
        terminal=False,
        reason="test outcome",
        evidence_refs=values["evidence_refs"],
    )
    return EvidenceItem.from_outcome(
        evidence_id=values["evidence_id"],
        capability_id=values["capability_id"],
        environment_version=values["environment_version"],
        claim=values["claim"],
        outcome=outcome,
        unseen_case=values["unseen_case"],
        independent_verifier_ref=values["independent_verifier_ref"],
        timestamp=values["timestamp"],
        evidence_fingerprint=values.get("evidence_fingerprint"),
        artifact_ref=values.get("artifact_ref"),
        execution_ref=values.get("execution_ref"),
        unseen_case_ref=values.get("unseen_case_ref"),
        independent_authority_ref=values.get("independent_authority_ref"),
        revision=values.get("revision"),
        outcome_ref=values["outcome_ref"],
        action_ref=values["action_ref"],
    )


def make_store(**changes):
    values = {"now": NOW}
    values.update(changes)
    return CapabilityEvidenceStore(**values)


def make_verified_set(store, *, capability_id="capability-a", unseen=False):
    records = []
    for index, verifier in enumerate(("verifier-a", "verifier-b", "verifier-c"), start=1):
        records.append(
            store.record(
                make_item(
                    evidence_id=f"evidence-{index}",
                    capability_id=capability_id,
                    environment_id="environment-a" if unseen else f"environment-{index}",
                    environment_version="v1",
                    independent_verifier_ref=verifier,
                    unseen_case=unseen,
                )
            )
        )
    return records[-1]


def make_skill(generated_by="generator-a"):
    action = Action(
        action_id="action-a",
        action_code=1,
        parameters={},
        environment_id="environment-a",
        reversible=True,
        permission_level="operator",
        action_space_ref="action-space-a",
    )
    return SkillCandidate(
        skill_id="skill-a",
        revision=1,
        preconditions=("ready",),
        postconditions=("done",),
        parameter_slots=(),
        steps=(action,),
        failure_modes=(),
        environment_scope=("environment-a",),
        evidence_refs=("candidate-reference",),
        status="CANDIDATE",
        generated_by=generated_by,
    )


def test_capability_levels_are_string_enums_and_validate():
    for level in CapabilityLevel:
        assert isinstance(level, str)
        assert CapabilityLevel.validate(level.value) is level


@pytest.mark.parametrize("value", ("not-a-level", "", 1, None))
def test_capability_level_rejects_invalid_values(value):
    with pytest.raises((TypeError, ValueError)):
        CapabilityLevel.validate(value)


def test_unknown_record_has_no_claim_permission_except_unknown():
    store = make_store()
    record = store.evaluate("new-capability")

    assert record.level is CapabilityLevel.UNKNOWN
    assert record.evidence_count == 0
    assert store.get("new-capability") is None
    assert store.can_claim("new-capability", "UNKNOWN") is True
    assert store.can_claim("new-capability", "CANDIDATE") is False


def test_record_returns_candidate_for_non_promotable_evidence():
    store = make_store()
    record = store.record(
        make_item(
            outcome_status="UNVERIFIED",
            evidence_status="OBSERVED",
            evidence_refs=(),
        )
    )

    assert record.level is CapabilityLevel.CANDIDATE
    assert record.evidence_count == 0
    assert not store.can_claim("capability-a", CapabilityLevel.PARTIAL)


@pytest.mark.parametrize(
    "evidence_status",
    (
        EvidenceStatus.MODEL_PROPOSED,
        EvidenceStatus.SIM_ONLY,
        EvidenceStatus.UNVERIFIED if hasattr(EvidenceStatus, "UNVERIFIED") else EvidenceStatus.OBSERVED,
    ),
)
def test_proposals_simulations_and_non_verified_evidence_cannot_promote(evidence_status):
    store = make_store()
    status = evidence_status
    if status is EvidenceStatus.OBSERVED:
        outcome_status = VerificationStatus.UNVERIFIED
    else:
        outcome_status = VerificationStatus.UNVERIFIED
    record = store.record(
        make_item(
            evidence_status=status,
            outcome_status=outcome_status,
            evidence_refs=(),
        )
    )

    assert record.level is CapabilityLevel.CANDIDATE
    assert record.evidence_count == 0
    assert not store.can_claim("capability-a", "PARTIAL")


def test_verified_item_requires_allowed_evidence_status():
    with pytest.raises(ValueError, match="requires ACTION_VERIFIED or TOOL_VERIFIED"):
        make_item(evidence_status="OBSERVED")


def test_verified_item_requires_evidence_reference():
    with pytest.raises(ValueError, match="at least one evidence_ref"):
        make_item(evidence_refs=())


def test_single_qualifying_item_is_partial_never_verified():
    store = make_store()
    record = store.record(make_item())

    assert record.level is CapabilityLevel.PARTIAL
    assert record.evidence_count == 1
    assert store.can_claim("capability-a", "PARTIAL") is True
    assert store.can_claim("capability-a", "VERIFIED") is False


def test_insufficient_verified_evidence_never_reaches_verified():
    store = make_store()
    for index, verifier in enumerate(("verifier-a", "verifier-b"), start=1):
        record = store.record(
            make_item(
                evidence_id=f"evidence-{index}",
                environment_id=f"environment-{index}",
                independent_verifier_ref=verifier,
            )
        )

    assert MIN_VERIFIED_EVIDENCE == 3
    assert record.level is CapabilityLevel.PARTIAL


def test_repeated_same_independent_verifier_cannot_upgrade():
    store = make_store()
    for index in range(1, 4):
        record = store.record(
            make_item(
                evidence_id=f"evidence-{index}",
                environment_id=f"environment-{index}",
                independent_verifier_ref="verifier-a",
            )
        )

    assert record.independent_count == 1
    assert record.level is CapabilityLevel.PARTIAL


@pytest.mark.parametrize("identity_field", ("artifact_ref", "execution_ref"))
def test_repeated_same_artifact_or_execution_cannot_upgrade(identity_field):
    store = make_store()
    for index in range(1, 4):
        identity = f"shared-{identity_field}"
        record = store.record(
            make_item(
                evidence_id=f"evidence-{index}",
                evidence_refs=(f"proof-{index}",),
                artifact_ref=identity if identity_field == "artifact_ref" else f"artifact-{index}",
                execution_ref=identity if identity_field == "execution_ref" else f"execution-{index}",
                environment_id=f"environment-{index}",
                independent_verifier_ref=f"verifier-{index}",
            )
        )

    assert record.evidence_count == 1
    assert record.level is CapabilityLevel.PARTIAL


def test_missing_independent_verifier_cannot_upgrade():
    store = make_store()
    for index in range(1, 4):
        record = store.record(
            make_item(
                evidence_id=f"evidence-{index}",
                environment_id=f"environment-{index}",
                independent_verifier_ref=None,
            )
        )

    assert record.independent_count == 0
    assert record.level is CapabilityLevel.CANDIDATE


def test_self_declaration_for_skill_candidate_is_not_independent_verification():
    store = make_store()
    skill = make_skill("generator-a")
    for index, verifier in enumerate(("generator-a", "generator-a", "verifier-b"), start=1):
        record = store.record(
            make_item(
                evidence_id=f"evidence-{index}",
                environment_id=f"environment-{index}",
                claim=skill,
                independent_verifier_ref=verifier,
            )
        )

    assert record.independent_count == 1
    assert record.level is CapabilityLevel.PARTIAL


def test_multiple_environment_scopes_and_independent_verifiers_reach_verified():
    record = make_verified_set(make_store())

    assert MIN_INDEPENDENT_VERIFIERS == 2
    assert record.level is CapabilityLevel.VERIFIED
    assert record.independent_count == 3
    assert len(record.environment_scopes) == 3
    assert record.unseen_pass_count == 0


def test_two_unseen_cases_allow_verified_with_one_environment_scope():
    record = make_verified_set(make_store(), unseen=True)

    assert MIN_UNSEEN_CASE_PASSES == 2
    assert record.level is CapabilityLevel.VERIFIED
    assert len(record.environment_scopes) == 1
    assert record.unseen_pass_count == 3


def test_one_unseen_case_and_one_environment_scope_cannot_upgrade():
    store = make_store()
    for index, unseen in enumerate((True, False, False), start=1):
        record = store.record(
            make_item(
                evidence_id=f"evidence-{index}",
                independent_verifier_ref=f"verifier-{index}",
                unseen_case=unseen,
                unseen_case_ref=f"case-{index}" if unseen else None,
            )
        )

    assert record.level is CapabilityLevel.PARTIAL
    assert len(record.environment_scopes) == 1
    assert record.unseen_pass_count == 1


def test_future_evidence_is_retained_but_not_counted_as_current():
    store = make_store()
    for index, timestamp in enumerate(
        (CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, "2026-09-05T00:00:00Z"), start=1
    ):
        record = store.record(
            make_item(
                evidence_id=f"evidence-{index}",
                environment_id=f"environment-{index}",
                independent_verifier_ref=f"verifier-{index}",
                timestamp=timestamp,
            )
        )

    assert record.level is CapabilityLevel.PARTIAL
    assert record.evidence_count == 2
    assert len(record.history) == 3


def test_different_revision_groups_cannot_mix_for_verified():
    store = make_store()
    for index in range(1, 3):
        store.record(
            make_item(
                evidence_id=f"revision-one-{index}",
                revision=1,
                environment_id=f"environment-old-{index}",
                independent_verifier_ref=f"verifier-old-{index}",
            )
        )

    record = store.record(
        make_item(
            evidence_id="revision-two-1",
            revision=2,
            environment_id="environment-new",
            independent_verifier_ref="verifier-new",
        )
    )

    assert record.active_revision == 2
    assert record.evidence_count == 1
    assert record.level is CapabilityLevel.PARTIAL


def test_environment_versions_are_retained_but_do_not_count_as_multiple_environments():
    store = make_store()
    for index, version in enumerate(("v1", "v2", "v2"), start=1):
        record = store.record(
            make_item(
                evidence_id=f"evidence-{index}",
                environment_id="a-previously-unseen-name",
                environment_version=version,
                independent_verifier_ref=f"verifier-{index}",
            )
        )

    assert record.level is CapabilityLevel.PARTIAL
    assert record.environment_scopes == (
        ("a-previously-unseen-name", "v1"),
        ("a-previously-unseen-name", "v2"),
    )


def test_capabilities_remain_isolated_by_capability_id():
    store = make_store()
    verified = make_verified_set(store, capability_id="capability-a")
    other = store.record(
        make_item(
            evidence_id="evidence-other",
            capability_id="capability-b",
            independent_verifier_ref=None,
        )
    )

    assert verified.level is CapabilityLevel.VERIFIED
    assert other.level is CapabilityLevel.CANDIDATE
    assert len(store.get("capability-a").history) == 3
    assert len(store.get("capability-b").history) == 1


def test_credible_failure_degrades_without_removing_history():
    store = make_store()
    make_verified_set(store)
    record = store.record(
        make_item(
            evidence_id="evidence-failure",
            outcome_status="FAILED",
            evidence_status="ACTION_VERIFIED",
            evidence_refs=("failure-artifact",),
            independent_verifier_ref="verifier-failure",
        )
    )

    assert record.level is CapabilityLevel.DEGRADED
    assert record.evidence_count == 3
    assert len(record.history) == 4
    assert record.history[-1].outcome_status is VerificationStatus.FAILED
    assert "failure" in record.last_reason


def test_unverified_failure_does_not_degrade_qualified_evidence():
    store = make_store()
    make_verified_set(store)
    record = store.record(
        make_item(
            evidence_id="evidence-unverified-failure",
            outcome_status="FAILED",
            evidence_status="INCONCLUSIVE",
            evidence_refs=(),
            independent_verifier_ref=None,
        )
    )

    assert record.level is CapabilityLevel.VERIFIED
    assert len(record.history) == 4


def test_expired_evidence_degrades_but_keeps_audit_history():
    store = make_store(max_evidence_age_days=30)
    record = store.record(make_item(timestamp=OLD_TIMESTAMP))

    assert record.level is CapabilityLevel.DEGRADED
    assert record.evidence_count == 0
    assert len(record.history) == 1
    assert "expired" in record.last_reason


def test_new_environment_adds_scope_without_overwriting_old_evidence():
    store = make_store()
    first = store.record(make_item())
    second = store.record(
        make_item(
            evidence_id="evidence-2",
            environment_id="environment-b",
            environment_version="v9",
            independent_verifier_ref="verifier-b",
        )
    )

    assert first.environment_scopes == (("environment-a", "v1"),)
    assert second.environment_scopes == (("environment-a", "v1"), ("environment-b", "v9"))
    assert [item.environment_id for item in second.history] == ["environment-a", "environment-b"]


def test_record_history_is_append_only_and_record_snapshots_are_immutable():
    store = make_store()
    first = store.record(make_item())
    second = store.record(make_item(evidence_id="evidence-2", independent_verifier_ref="verifier-b"))

    assert len(first.history) == 1
    assert len(second.history) == 2
    with pytest.raises(FrozenInstanceError):
        second.level = CapabilityLevel.VERIFIED
    with pytest.raises(FrozenInstanceError):
        second.history += (make_item(evidence_id="evidence-3"),)


def test_duplicate_evidence_id_is_rejected_across_capabilities():
    store = make_store()
    store.record(make_item())
    with pytest.raises(ValueError, match="already recorded"):
        store.record(make_item(capability_id="capability-b"))


def test_evidence_item_is_immutable_and_serializes_to_fresh_json_data():
    item = make_item()
    with pytest.raises(FrozenInstanceError):
        item.capability_id = "changed"
    payload = item.to_dict()
    payload["evidence_refs"].append("mutated")
    assert item.evidence_refs == ("artifact-evidence-1",)


def test_from_outcome_preserves_contract_fields():
    observation = Observation(
        observation_id="observation-a",
        environment_id="environment-a",
        environment_version="v1",
        values=(1.0,),
        metadata={},
        evidence_status="OBSERVED",
    )
    outcome = Outcome(
        outcome_id="outcome-a",
        environment_id="environment-a",
        action_id="action-a",
        observation_after=observation,
        verification_status="VERIFIED",
        evidence_status="TOOL_VERIFIED",
        terminal=False,
        reason="verified result",
        evidence_refs=("outcome-artifact",),
    )

    item = EvidenceItem.from_outcome(
        evidence_id="evidence-from-outcome",
        capability_id="capability-a",
        environment_version="v1",
        claim="claim",
        outcome=outcome,
        unseen_case=True,
        independent_verifier_ref="verifier-a",
        timestamp=CURRENT_TIMESTAMP,
    )

    assert item.environment_id == outcome.environment_id
    assert item.outcome_status is VerificationStatus.VERIFIED
    assert item.evidence_refs == outcome.evidence_refs


def test_from_outcome_rejects_non_outcome_value():
    with pytest.raises(TypeError, match="outcome must be an Outcome"):
        EvidenceItem.from_outcome(
            evidence_id="evidence-a",
            capability_id="capability-a",
            environment_version="v1",
            claim="claim",
            outcome=object(),
            unseen_case=False,
            independent_verifier_ref=None,
            timestamp=CURRENT_TIMESTAMP,
        )


def make_outcome(*, outcome_id="outcome-a", action_id="action-a", environment_version="v1", evidence_refs=("outcome-evidence",)):
    observation = Observation(
        observation_id=f"observation-{outcome_id}",
        environment_id="environment-a",
        environment_version=environment_version,
        values=(1.0,),
        metadata={},
        evidence_status="OBSERVED",
    )
    return Outcome(
        outcome_id=outcome_id,
        environment_id="environment-a",
        action_id=action_id,
        observation_after=observation,
        verification_status="VERIFIED",
        evidence_status="TOOL_VERIFIED",
        terminal=False,
        reason="verified result",
        evidence_refs=evidence_refs,
    )


def test_fingerprint_is_derived_and_spoofing_is_rejected():
    with pytest.raises(ValueError, match="fingerprint"):
        make_item(evidence_fingerprint="caller-chosen-id")


def test_same_provenance_cannot_be_counted_by_changing_evidence_id():
    store = make_store()
    provenance = {
        "artifact_ref": "artifact-shared",
        "execution_ref": "execution-shared",
        "outcome_ref": "outcome-shared",
        "action_ref": "action-shared",
        "evidence_refs": ("evidence-shared",),
    }
    first = make_item(evidence_id="provenance-one", **provenance)
    second = make_item(evidence_id="provenance-two", **provenance)
    store.record(first)
    record = store.record(second)
    assert record.evidence_count == 1
    assert len(record.history) == 2


def test_verifier_case_variants_count_once():
    store = make_store()
    for index, verifier in enumerate(("verifier:reviewer", " VERIFIER:REVIEWER ", "verifier:other"), start=1):
        record = store.record(
            make_item(
                evidence_id=f"variant-{index}",
                environment_id=f"environment-{index}",
                independent_verifier_ref=verifier,
            )
        )
    assert record.independent_count == 2
    assert record.level is CapabilityLevel.VERIFIED


def test_from_outcome_rejects_environment_version_mismatch():
    with pytest.raises(ValueError, match="environment_version"):
        EvidenceItem.from_outcome(
            evidence_id="evidence-version",
            capability_id="capability-a",
            environment_version="v2",
            claim="claim",
            outcome=make_outcome(environment_version="v1"),
            unseen_case=False,
            independent_verifier_ref="verifier:reviewer",
            timestamp=CURRENT_TIMESTAMP,
        )


def test_bare_verifier_is_untrusted_without_authority_for_string_claim():
    store = make_store()
    for index in range(3):
        record = store.record(
            make_item(
                evidence_id=f"bare-verifier-{index}",
                environment_id=f"environment-{index}",
                independent_verifier_ref=f"reviewer-{index}",
                raw_verifier=True,
                bound=True,
            )
        )
    assert record.evidence_count == 0
    assert record.independent_count == 0
    assert record.level is CapabilityLevel.CANDIDATE


def test_skill_candidate_requires_authority_ref_to_qualify():
    store = make_store()
    skill = make_skill()
    for index in range(3):
        record = store.record(
            make_item(
                evidence_id=f"skill-without-authority-{index}",
                claim=skill,
                environment_id=f"environment-{index}",
                independent_verifier_ref=f"verifier:reviewer-{index}",
                independent_authority_ref=None,
            )
        )
    assert record.evidence_count == 0
    assert record.level is CapabilityLevel.CANDIDATE


def test_future_timestamp_is_excluded_by_injected_clock_and_as_of():
    store = CapabilityEvidenceStore(clock=lambda: NOW)
    store.record(make_item(timestamp="2026-09-05T00:00:00Z"))
    assert store.get("capability-a").evidence_count == 0
    assert store.evaluate("capability-a", as_of="2026-09-06T00:00:00Z").evidence_count == 1


def test_injected_clock_is_read_on_each_evaluation():
    current = [NOW]
    store = CapabilityEvidenceStore(clock=lambda: current[0])
    store.record(make_item(timestamp=CURRENT_TIMESTAMP))
    assert store.get("capability-a").evidence_count == 1
    current[0] = "2027-01-01T00:00:00Z"
    assert store.get("capability-a").level is CapabilityLevel.DEGRADED


def test_old_revision_failure_does_not_degrade_new_revision():
    store = make_store()
    for index in range(3):
        store.record(
            make_item(
                evidence_id=f"old-pass-{index}",
                revision=1,
                environment_id=f"old-env-{index}",
                independent_verifier_ref=f"old-verifier-{index}",
            )
        )
    store.record(
        make_item(
            evidence_id="old-failure",
            revision=1,
            outcome_status="FAILED",
            evidence_status="ACTION_VERIFIED",
            independent_verifier_ref="old-failure-verifier",
        )
    )
    record = store.record(
        make_item(
            evidence_id="new-pass",
            revision=2,
            environment_id="new-env",
            independent_verifier_ref="new-verifier",
        )
    )
    assert record.active_revision == 2
    assert record.level is CapabilityLevel.PARTIAL
    assert record.evidence_count == 1


def test_same_claim_different_action_or_outcome_is_not_qualifying():
    store = make_store()
    for index in range(3):
        record = store.record(
            make_item(
                evidence_id=f"unbound-{index}",
                action_ref=f"action-unbound-{index}",
                outcome_ref=f"outcome-unbound-{index}",
                independent_verifier_ref=f"verifier-unbound-{index}",
                bound=False,
            )
        )
    assert record.evidence_count == 0
    assert record.level is CapabilityLevel.CANDIDATE


def test_from_outcome_rejects_claim_action_not_in_skill_revision():
    skill = make_skill()
    with pytest.raises(ValueError, match="not bound"):
        EvidenceItem.from_outcome(
            evidence_id="skill-unbound",
            capability_id="capability-a",
            environment_version="v1",
            claim=skill,
            outcome=make_outcome(action_id="action-other"),
            unseen_case=False,
            independent_verifier_ref="verifier:reviewer",
            independent_authority_ref="authority:reviewer-board",
            timestamp=CURRENT_TIMESTAMP,
        )


@pytest.mark.parametrize(
    "field,value,error",
    (
        ("evidence_id", "", ValueError),
        ("environment_id", 1, TypeError),
        ("evidence_refs", ["artifact"], TypeError),
        ("unseen_case", 1, TypeError),
        ("timestamp", "2026-09-04", ValueError),
        ("claim", object(), TypeError),
    ),
)
def test_evidence_item_rejects_illegal_values(field, value, error):
    with pytest.raises(error):
        make_item(**{field: value})


def test_capability_record_rejects_illegal_history_and_counts():
    with pytest.raises(TypeError, match="history must be a tuple"):
        CapabilityRecord("capability-a", "UNKNOWN", 0, 0, 0, (), [], "none")
    with pytest.raises(ValueError, match="evidence_count cannot be negative"):
        CapabilityRecord("capability-a", "UNKNOWN", -1, 0, 0, (), (), "none")
    with pytest.raises(TypeError, match="environment_scopes must be a tuple"):
        CapabilityRecord("capability-a", "UNKNOWN", 0, 0, 0, [], (), "none")


def test_claim_permissions_are_strict_across_promoted_and_degraded_states():
    store = make_store()
    make_verified_set(store)
    assert store.can_claim("capability-a", "CANDIDATE") is True
    assert store.can_claim("capability-a", "PARTIAL") is True
    assert store.can_claim("capability-a", "VERIFIED") is True
    assert store.can_claim("capability-a", "DEGRADED") is False

    store.record(
        make_item(
            evidence_id="credible-failure",
            outcome_status="FAILED",
            evidence_status="TOOL_VERIFIED",
            evidence_refs=("failure",),
        )
    )
    assert store.can_claim("capability-a", "DEGRADED") is True
    assert store.can_claim("capability-a", "PARTIAL") is False
    assert store.can_claim("capability-a", "VERIFIED") is False


def test_serialization_is_stable_json_safe_and_deterministically_sorted():
    store = make_store()
    make_verified_set(store, capability_id="capability-z")
    store.record(
        make_item(
            evidence_id="capability-a-evidence",
            capability_id="capability-a",
            independent_verifier_ref=None,
        )
    )

    payload = store.to_dict()
    encoded = store.canonical_json()
    assert encoded == store.canonical_json()
    assert json.loads(encoded) == payload
    assert [record["capability_id"] for record in payload["records"]] == ["capability-a", "capability-z"]
    payload["records"][0]["history"][0]["evidence_refs"].append("changed")
    assert store.get("capability-a").history[0].evidence_refs == ("artifact-capability-a-evidence",)


def test_module_has_no_environment_or_external_side_effect_imports():
    source = Path(__file__).with_name("capability_evidence.py").read_text(encoding="utf-8")

    assert "environment_adapter" not in source
    assert "real_verifiers" not in source
    assert "body_outcome" not in source
    assert "subprocess" not in source
    assert "requests" not in source
    assert "socket" not in source
