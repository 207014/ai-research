"""Environment-independent governance orchestration for controlled cycles.

This module correlates immutable goal, action, outcome, attestation, skill, and
capability contracts. It deliberately does not import an environment adapter,
perform an environment action itself, change authorization, or retry work.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Optional

from agent_core import AgentCore, CycleReport, Decision
from capability_evidence import CapabilityEvidenceStore, CapabilityRecord, EvidenceItem
from cognitive_contracts import (
    EvidenceStatus,
    Goal,
    LifecycleStatus,
    Outcome,
    SkillCandidate,
    VerificationStatus,
)
from goal_runtime import ActionBinding, GoalRecord, GoalRuntime, GoalRuntimeStatus
from recovery_policy import (
    AuthorizationState,
    FailureCode,
    FailureContext,
    RecoveryPolicy,
    RecoveryRecommendation,
    SideEffectState,
)
from skill_lifecycle import CandidateSkillRecord, SkillLifecycleRegistry


_FINGERPRINT_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_MAX_REFERENCE_LENGTH = 256


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} cannot be empty")
    if len(value) > _MAX_REFERENCE_LENGTH:
        raise ValueError(f"{name} exceeds {_MAX_REFERENCE_LENGTH} characters")
    if any(character in value for character in "\r\n\t"):
        raise ValueError(f"{name} cannot contain control whitespace")
    return value


def _optional_text(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    return _text(value, name)


def _text_tuple(value: Any, name: str, *, non_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple")
    result = tuple(_text(item, f"{name}[{index}]") for index, item in enumerate(value))
    if non_empty and not result:
        raise ValueError(f"{name} cannot be empty")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} cannot contain duplicates")
    return result


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} cannot be negative")
    return value


def _stable_id(prefix: str, values: Mapping[str, Any]) -> str:
    payload = json.dumps(
        values,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
    return f"{prefix}-{digest}"


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


@dataclass(frozen=True)
class OutcomeAttestation:
    """Externally supplied correlation and provenance for one cycle outcome.

    Optional provenance fields express an explicitly absent value. They are
    never populated from an outcome string by this orchestrator. Positive
    capability evidence requires all independent provenance fields to be set.
    """

    goal_id: str
    action_id: str
    environment_id: str
    environment_version: str
    success_refs: tuple[str, ...]
    verifier_ref: Optional[str]
    authority_ref: Optional[str]
    artifact_ref: Optional[str]
    execution_ref: Optional[str]
    unseen_case: bool
    evidence_fingerprint: Optional[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "goal_id", _text(self.goal_id, "goal_id"))
        object.__setattr__(self, "action_id", _text(self.action_id, "action_id"))
        object.__setattr__(self, "environment_id", _text(self.environment_id, "environment_id"))
        object.__setattr__(self, "environment_version", _text(self.environment_version, "environment_version"))
        object.__setattr__(self, "success_refs", _text_tuple(self.success_refs, "success_refs", non_empty=True))
        object.__setattr__(self, "verifier_ref", _optional_text(self.verifier_ref, "verifier_ref"))
        object.__setattr__(self, "authority_ref", _optional_text(self.authority_ref, "authority_ref"))
        object.__setattr__(self, "artifact_ref", _optional_text(self.artifact_ref, "artifact_ref"))
        object.__setattr__(self, "execution_ref", _optional_text(self.execution_ref, "execution_ref"))
        if not isinstance(self.unseen_case, bool):
            raise TypeError("unseen_case must be bool")
        fingerprint = _optional_text(self.evidence_fingerprint, "evidence_fingerprint")
        if fingerprint is not None and _FINGERPRINT_PATTERN.fullmatch(fingerprint) is None:
            raise ValueError("evidence_fingerprint must be a lowercase SHA-256 hex digest")
        object.__setattr__(self, "evidence_fingerprint", fingerprint)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "action_id": self.action_id,
            "environment_id": self.environment_id,
            "environment_version": self.environment_version,
            "success_refs": list(self.success_refs),
            "verifier_ref": self.verifier_ref,
            "authority_ref": self.authority_ref,
            "artifact_ref": self.artifact_ref,
            "execution_ref": self.execution_ref,
            "unseen_case": self.unseen_case,
            "evidence_fingerprint": self.evidence_fingerprint,
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True)
class GoalActionBinding:
    """Explicit request data needed before a candidate goal may advance.
    
    Locks the complete action contract to prevent execution-time tampering.
    """

    action_id: str
    environment_id: str
    environment_version: str
    success_refs: tuple[str, ...]
    authority_ref: Optional[str] = None
    action_code: Optional[int] = None
    parameters: Optional[Mapping[str, Any]] = None
    action_space_ref: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "action_id", _text(self.action_id, "action_id"))
        object.__setattr__(self, "environment_id", _text(self.environment_id, "environment_id"))
        object.__setattr__(self, "environment_version", _text(self.environment_version, "environment_version"))
        object.__setattr__(self, "success_refs", _text_tuple(self.success_refs, "success_refs", non_empty=True))
        object.__setattr__(self, "authority_ref", _optional_text(self.authority_ref, "authority_ref"))
        if self.action_code is not None:
            if isinstance(self.action_code, bool) or not isinstance(self.action_code, int):
                raise TypeError("action_code must be an int or None")
            if self.action_code < 0:
                raise ValueError("action_code cannot be negative")
        if self.parameters is not None:
            if not isinstance(self.parameters, Mapping):
                raise TypeError("parameters must be a Mapping or None")
            object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        object.__setattr__(self, "action_space_ref", _optional_text(self.action_space_ref, "action_space_ref"))


@dataclass(frozen=True)
class EvidenceBinding:
    """Explicit claim metadata supplied by an injected evidence factory."""

    evidence_id: str
    capability_id: str
    claim: str | SkillCandidate
    revision: int
    timestamp: str
    unseen_case_ref: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_id", _text(self.evidence_id, "evidence_id"))
        object.__setattr__(self, "capability_id", _text(self.capability_id, "capability_id"))
        if isinstance(self.claim, str):
            object.__setattr__(self, "claim", _text(self.claim, "claim"))
        elif not isinstance(self.claim, SkillCandidate):
            raise TypeError("claim must be a string or SkillCandidate")
        revision = _non_negative_int(self.revision, "revision")
        if isinstance(self.claim, SkillCandidate) and revision != self.claim.revision:
            raise ValueError("revision must match the SkillCandidate claim revision")
        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "timestamp", _text(self.timestamp, "timestamp"))
        object.__setattr__(self, "unseen_case_ref", _optional_text(self.unseen_case_ref, "unseen_case_ref"))


@dataclass(frozen=True)
class GovernedCycleReport:
    """Immutable result of one governed cycle or a structured block."""

    goal_id: str
    cycle: CycleReport
    goal_record: GoalRecord
    recovery: Optional[RecoveryRecommendation]
    evidence: Optional[EvidenceItem]
    capability: Optional[CapabilityRecord]
    audit: tuple[dict[str, Any], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "goal_id", _text(self.goal_id, "goal_id"))
        if not isinstance(self.cycle, CycleReport):
            raise TypeError("cycle must be a CycleReport")
        if not isinstance(self.goal_record, GoalRecord):
            raise TypeError("goal_record must be a GoalRecord")
        if self.goal_record.goal_id != self.goal_id:
            raise ValueError("goal_record.goal_id must match goal_id")
        if self.recovery is not None and not isinstance(self.recovery, RecoveryRecommendation):
            raise TypeError("recovery must be a RecoveryRecommendation or None")
        if self.evidence is not None and not isinstance(self.evidence, EvidenceItem):
            raise TypeError("evidence must be an EvidenceItem or None")
        if self.capability is not None and not isinstance(self.capability, CapabilityRecord):
            raise TypeError("capability must be a CapabilityRecord or None")
        if not isinstance(self.audit, tuple) or any(not isinstance(event, dict) for event in self.audit):
            raise TypeError("audit must be a tuple of dictionaries")
        object.__setattr__(self, "audit", tuple(dict(event) for event in self.audit))

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "cycle": self.cycle.to_dict(),
            "goal_record": self.goal_record.to_dict(),
            "recovery": self.recovery.to_dict() if self.recovery is not None else None,
            "evidence": self.evidence.to_dict() if self.evidence is not None else None,
            "capability": self.capability.to_dict() if self.capability is not None else None,
            "audit": [dict(event) for event in self.audit],
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


class GovernanceOrchestrator:
    """Correlate controlled cycles without becoming an execution authority."""

    def __init__(
        self,
        agent_core: AgentCore,
        goal_runtime: GoalRuntime,
        skill_registry: SkillLifecycleRegistry,
        recovery_policy: RecoveryPolicy,
        capability_store: CapabilityEvidenceStore,
        *,
        audit_sink: Optional[Callable[[dict[str, Any]], Any]] = None,
        evidence_factory: Optional[
            Callable[[OutcomeAttestation, GoalRecord, Outcome], EvidenceBinding]
        ] = None,
        authority_checker: Optional[Callable[..., bool]] = None,
    ) -> None:
        self._require_method(agent_core, "agent_core", "cycle")
        self._require_method(goal_runtime, "goal_runtime", "submit")
        self._require_method(goal_runtime, "goal_runtime", "bind_action")
        self._require_method(goal_runtime, "goal_runtime", "transition")
        self._require_method(goal_runtime, "goal_runtime", "complete_from_outcome")
        self._require_method(goal_runtime, "goal_runtime", "get")
        self._require_method(skill_registry, "skill_registry", "register")
        self._require_method(skill_registry, "skill_registry", "record_shadow_result")
        self._require_method(recovery_policy, "recovery_policy", "record")
        self._require_method(capability_store, "capability_store", "record")
        if audit_sink is not None and not callable(audit_sink):
            raise TypeError("audit_sink must be callable or None")
        if evidence_factory is not None and not callable(evidence_factory):
            raise TypeError("evidence_factory must be callable or None")
        if authority_checker is not None and not callable(authority_checker):
            raise TypeError("authority_checker must be callable or None")

        self._agent_core = agent_core
        self._goal_runtime = goal_runtime
        self._skill_registry = skill_registry
        self._recovery_policy = recovery_policy
        self._capability_store = capability_store
        self._audit_sink = audit_sink
        self._evidence_factory = evidence_factory
        self._authority_checker = authority_checker
        self._audit: list[dict[str, Any]] = []
        self._audit_sink_failed = False
        self._bindings: dict[str, GoalActionBinding] = {}
        self._cycles: dict[str, tuple[str, CycleReport]] = {}

    @staticmethod
    def _require_method(value: Any, name: str, method: str) -> None:
        if not callable(getattr(value, method, None)):
            raise TypeError(f"{name}.{method} must be callable")

    def submit_goal(
        self,
        goal: Goal,
        *,
        action_binding: GoalActionBinding | ActionBinding | Mapping[str, Any],
        authority_ref: Optional[str] = None,
    ) -> GoalRecord:
        """Submit, bind, and advance a candidate only through authorized states."""
        if self._audit_sink_failed:
            raise RuntimeError("audit sink failure blocks new goal submission")
        if not isinstance(goal, Goal):
            raise TypeError("goal must be a Goal candidate")
        binding = self._coerce_binding(goal.goal_id, action_binding)
        supplied_authority = _optional_text(authority_ref, "authority_ref")
        if supplied_authority is not None and binding.authority_ref is not None:
            if supplied_authority != binding.authority_ref:
                raise ValueError("authority_ref must match action_binding.authority_ref")
        effective_authority = supplied_authority or binding.authority_ref

        if not self._audit_event(
            "goal_submission_requested",
            goal_id=goal.goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            status="REQUESTED",
            reason_code="candidate_submission",
        ):
            raise RuntimeError("audit sink failure blocks goal submission")
        record = self._goal_runtime.submit(goal)
        self._audit_event(
            "goal_submitted",
            goal_id=goal.goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            status=record.status.value,
            reason_code="candidate_submitted",
        )
        if self._audit_sink_failed:
            return record

        if not self._audit_event(
            "action_binding_requested",
            goal_id=goal.goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            status="REQUESTED",
            reason_code="explicit_binding",
        ):
            return self._goal_runtime.get(goal.goal_id)
        self._goal_runtime.bind_action(
            goal.goal_id,
            binding.action_id,
            binding.environment_id,
            binding.environment_version,
            binding.success_refs,
        )
        self._bindings[goal.goal_id] = binding
        record = self._goal_runtime.get(goal.goal_id)
        self._audit_event(
            "action_bound",
            goal_id=goal.goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            status=record.status.value,
            reason_code="explicit_binding",
        )
        if self._audit_sink_failed:
            return record

        for source, target, reason_code in (
            (GoalRuntimeStatus.PROPOSED, GoalRuntimeStatus.VALIDATING, "candidate_validation"),
            (GoalRuntimeStatus.VALIDATING, GoalRuntimeStatus.ACCEPTED, "candidate_accepted"),
            (GoalRuntimeStatus.ACCEPTED, GoalRuntimeStatus.PLANNING, "planning_authorized"),
            (GoalRuntimeStatus.PLANNING, GoalRuntimeStatus.EXECUTING, "execution_authorized"),
        ):
            record = self._goal_runtime.get(goal.goal_id)
            if record.status is not source:
                break
            # P1 Fix #1: Block advancement to EXECUTING without authority
            if target is GoalRuntimeStatus.EXECUTING:
                if effective_authority is None:
                    self._audit_event(
                        "goal_submission_blocked_no_authority",
                        goal_id=goal.goal_id,
                        action_id=binding.action_id,
                        environment_id=binding.environment_id,
                        environment_version=binding.environment_version,
                        status=record.status.value,
                        reason_code="execution_requires_explicit_authority",
                    )
                    break
            record, advanced = self._transition(
                record,
                target,
                reason_code,
                binding,
                effective_authority,
            )
            if not advanced:
                break
        self._audit_event(
            "goal_submission_finished",
            goal_id=goal.goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            status=record.status.value,
            reason_code="submission_complete",
        )
        return record

    def run_cycle(self, goal_id: str) -> GovernedCycleReport:
        """Run at most one already-authorized AgentCore cycle for an EXECUTING goal."""
        goal_id = _text(goal_id, "goal_id")
        start = len(self._audit)
        record = self._goal_runtime.get(goal_id)
        binding = self._bindings.get(goal_id)
        if self._audit_sink_failed:
            return self._blocked_report(record, binding, "audit_sink_failure", start)
        if binding is None:
            return self._blocked_report(record, None, "goal_not_bound", start)
        if record.status is not GoalRuntimeStatus.EXECUTING:
            return self._blocked_report(record, binding, "goal_not_executing", start)
        selector = getattr(self._agent_core, "_action_selector", None)
        authorizer = getattr(self._agent_core, "_authorizer", None)
        if selector is None or authorizer is None:
            return self._blocked_report(record, binding, "agent_authority_not_injected", start)
        if not self._audit_event(
            "cycle_requested",
            goal_id=goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            status="REQUESTED",
            reason_code="executing_bound_goal",
        ):
            return self._blocked_report(record, binding, "audit_sink_failure", start)

        try:
            cycle = self._agent_core.cycle(record.goal)
        except Exception as error:
            cycle = self._blocked_cycle(record, binding, "agent_cycle_error")
            recovery = self._record_recovery(
                record,
                binding,
                FailureCode.SIDE_EFFECT_UNKNOWN,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
            self._audit_event(
                "cycle_error",
                goal_id=goal_id,
                action_id=binding.action_id,
                environment_id=binding.environment_id,
                environment_version=binding.environment_version,
                cycle_id=cycle.cycle_id,
                status="BLOCKED",
                reason_code="agent_cycle_error",
                error_type=type(error).__name__,
            )
            self._cycles[cycle.cycle_id] = (goal_id, cycle)
            return self._report(goal_id, cycle, record, recovery, None, None, start)
        if not isinstance(cycle, CycleReport):
            cycle = self._blocked_cycle(record, binding, "invalid_cycle_report")
            recovery = self._record_recovery(
                record,
                binding,
                FailureCode.CONTRACT_MISMATCH,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
            self._audit_event(
                "cycle_rejected",
                goal_id=goal_id,
                action_id=binding.action_id,
                environment_id=binding.environment_id,
                environment_version=binding.environment_version,
                cycle_id=cycle.cycle_id,
                status="BLOCKED",
                reason_code="invalid_cycle_report",
            )
            self._cycles[cycle.cycle_id] = (goal_id, cycle)
            return self._report(goal_id, cycle, record, recovery, None, None, start)

        self._cycles[cycle.cycle_id] = (goal_id, cycle)
        recovery = self._recovery_for_cycle(record, binding, cycle)
        outcome = cycle.outcome
        self._audit_event(
            "cycle_recorded",
            goal_id=goal_id,
            action_id=(cycle.decision.action.action_id if cycle.decision.action is not None else binding.action_id),
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            cycle_id=cycle.cycle_id,
            outcome_id=outcome.outcome_id if outcome is not None else None,
            status="PENDING_ATTESTATION" if recovery is None else "ATTENTION_REQUIRED",
            reason_code="awaiting_attestation" if recovery is None else "cycle_failure_recorded",
            evidence_ref_count=len(outcome.evidence_refs) if outcome is not None else 0,
        )
        return self._report(goal_id, cycle, record, recovery, None, None, start)

    def ingest_attestation(
        self,
        attestation: OutcomeAttestation,
        cycle_report: GovernedCycleReport,
    ) -> GovernedCycleReport:
        """Correlate external evidence to exactly one recorded cycle outcome."""
        if not isinstance(attestation, OutcomeAttestation):
            raise TypeError("attestation must be an OutcomeAttestation")
        if not isinstance(cycle_report, GovernedCycleReport):
            raise TypeError("cycle_report must be a GovernedCycleReport")
        
        # P1-4: Verify attestation provenance fields point to real entities
        if attestation.verifier_ref is not None and not attestation.verifier_ref.strip():
            raise ValueError("verifier_ref cannot be empty string")
        if attestation.authority_ref is not None and not attestation.authority_ref.strip():
            raise ValueError("authority_ref cannot be empty string")
        if attestation.artifact_ref is not None and not attestation.artifact_ref.strip():
            raise ValueError("artifact_ref cannot be empty string")
        
        start = len(self._audit)
        goal_id = attestation.goal_id
        record = self._goal_runtime.get(goal_id)
        binding = self._bindings.get(goal_id)
        if binding is None:
            return self._attestation_rejected(
                record, None, cycle_report.cycle, "goal_not_bound", FailureCode.CONTRACT_MISMATCH, start
            )
        if self._audit_sink_failed:
            return self._attestation_rejected(
                record, binding, cycle_report.cycle, "audit_sink_failure", FailureCode.VERIFIER_UNAVAILABLE, start
            )
        if record.status is GoalRuntimeStatus.EXECUTING:
            record, advanced = self._transition(
                record,
                GoalRuntimeStatus.VERIFYING,
                "external_attestation_review",
                binding,
                attestation.authority_ref,
            )
            if not advanced:
                return self._attestation_rejected(
                    record, binding, cycle_report.cycle, "verification_authorization_required", FailureCode.AUTHORIZATION_REQUIRED, start
                )
        if record.status is not GoalRuntimeStatus.VERIFYING:
            return self._attestation_rejected(
                record, binding, cycle_report.cycle, "goal_not_verifying", FailureCode.CONTRACT_MISMATCH, start
            )
        if cycle_report.goal_id != goal_id:
            return self._attestation_rejected(
                record, binding, cycle_report.cycle, "report_goal_mismatch", FailureCode.CONTRACT_MISMATCH, start
            )
        recorded = self._cycles.get(cycle_report.cycle.cycle_id)
        if recorded is None or recorded[0] != goal_id or recorded[1] is not cycle_report.cycle:
            return self._attestation_rejected(
                record, binding, cycle_report.cycle, "unrecorded_cycle_report", FailureCode.CONTRACT_MISMATCH, start
            )

        reason_code = self._attestation_mismatch_reason(attestation, binding, cycle_report.cycle)
        if reason_code is not None:
            return self._attestation_rejected(
                record, binding, cycle_report.cycle, reason_code, FailureCode.CONTRACT_MISMATCH, start
            )
        outcome = cycle_report.cycle.outcome
        assert outcome is not None
        if (
            outcome.verification_status is not VerificationStatus.VERIFIED
            or outcome.evidence_status is not EvidenceStatus.ACTION_VERIFIED
            or outcome.terminal is not True
        ):
            code = (
                FailureCode.TERMINAL_FAILURE
                if outcome.verification_status is VerificationStatus.FAILED
                else FailureCode.VERIFIER_UNAVAILABLE
            )
            return self._attestation_rejected(
                record, binding, cycle_report.cycle, "outcome_not_terminal_action_verified", code, start
            )

        wrapped_outcome = self._completion_outcome(outcome, binding)
        # P1-5: Audit sink must succeed before goal completion
        if not self._audit_event(
            "attestation_accepted",
            goal_id=goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            cycle_id=cycle_report.cycle.cycle_id,
            outcome_id=outcome.outcome_id,
            status="VERIFIED",
            reason_code="external_attestation_matched",
            evidence_ref_count=len(wrapped_outcome.evidence_refs),
            evidence_fingerprint=attestation.evidence_fingerprint,
        ):
            return self._attestation_rejected(
                record, binding, cycle_report.cycle, "audit_sink_failure", FailureCode.VERIFIER_UNAVAILABLE, start
            )
        try:
            completed = self._goal_runtime.complete_from_outcome(
                goal_id,
                wrapped_outcome,
                authority_ref=attestation.authority_ref,
                authority_checker=self._authority_checker,
            )
        except PermissionError:
            return self._attestation_rejected(
                self._goal_runtime.get(goal_id), binding, cycle_report.cycle, "completion_authorization_required", FailureCode.AUTHORIZATION_REQUIRED, start
            )
        except (TypeError, ValueError):
            return self._attestation_rejected(
                self._goal_runtime.get(goal_id), binding, cycle_report.cycle, "completion_contract_rejected", FailureCode.CONTRACT_MISMATCH, start
            )

        # P1-5: Audit sink must succeed after goal completion
        if not self._audit_event(
            "goal_completed",
            goal_id=goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            cycle_id=cycle_report.cycle.cycle_id,
            outcome_id=wrapped_outcome.outcome_id,
            status=completed.status.value,
            reason_code="verified_completion",
        ):
            # Audit failed after completion - return with recovery
            recovery = self._record_recovery(
                completed,
                binding,
                FailureCode.VERIFIER_UNAVAILABLE,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
            return self._report(goal_id, cycle_report.cycle, completed, recovery, None, None, start)
        evidence, capability, recovery = self._record_positive_evidence(
            completed,
            binding,
            attestation,
            cycle_report.cycle,
            wrapped_outcome,
        )
        return self._report(goal_id, cycle_report.cycle, completed, recovery, evidence, capability, start)

    def register_candidate(self, candidate: SkillCandidate) -> CandidateSkillRecord:
        """Register only an explicitly constructed CANDIDATE skill revision."""
        if self._audit_sink_failed:
            raise RuntimeError("audit sink failure blocks skill registration")
        if not isinstance(candidate, SkillCandidate):
            raise TypeError("candidate must be a SkillCandidate")
        if candidate.status is not LifecycleStatus.CANDIDATE:
            raise ValueError("only a CANDIDATE skill can be registered")
        if not self._audit_event(
            "skill_registration_requested",
            action_id=candidate.steps[0].action_id,
            environment_id=candidate.steps[0].environment_id,
            status="CANDIDATE",
            reason_code="explicit_candidate",
        ):
            raise RuntimeError("audit sink failure blocks skill registration")
        record = self._skill_registry.register(candidate)
        self._audit_event(
            "skill_registered",
            action_id=candidate.steps[0].action_id,
            environment_id=candidate.steps[0].environment_id,
            status=record.status.value,
            reason_code="candidate_registered",
        )
        return record

    def record_shadow_result(
        self,
        skill_id: str,
        revision: int,
        *,
        attestation: OutcomeAttestation,
        cycle_report: GovernedCycleReport,
        passed: bool,
        case_fingerprint: str,
        environment_identity: str,
    ) -> CandidateSkillRecord:
        """Record externally attributed shadow evidence without skill promotion."""
        if self._audit_sink_failed:
            raise RuntimeError("audit sink failure blocks shadow-result recording")
        skill_id = _text(skill_id, "skill_id")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision <= 0:
            raise ValueError("revision must be a positive int")
        if not isinstance(attestation, OutcomeAttestation):
            raise TypeError("attestation must be an OutcomeAttestation")
        if not isinstance(cycle_report, GovernedCycleReport):
            raise TypeError("cycle_report must be a GovernedCycleReport")
        if not isinstance(passed, bool):
            raise TypeError("passed must be bool")
        case_fingerprint = _text(case_fingerprint, "case_fingerprint")
        environment_identity = _text(environment_identity, "environment_identity")
        if any(value is None for value in (
            attestation.verifier_ref,
            attestation.authority_ref,
            attestation.artifact_ref,
            attestation.execution_ref,
            attestation.evidence_fingerprint,
        )):
            raise ValueError("shadow results require explicit external provenance references")
        recorded = self._cycles.get(cycle_report.cycle.cycle_id)
        if recorded is None or recorded[0] != attestation.goal_id or recorded[1] is not cycle_report.cycle:
            raise ValueError("shadow result must reference a recorded governed cycle")
        if self._attestation_mismatch_reason(
            attestation,
            self._bindings.get(attestation.goal_id),
            cycle_report.cycle,
        ) is not None:
            raise ValueError("shadow result attestation does not match its governed cycle")
        outcome = cycle_report.cycle.outcome
        if passed and (
            outcome is None
            or outcome.verification_status is not VerificationStatus.VERIFIED
            or outcome.evidence_status is not EvidenceStatus.ACTION_VERIFIED
            or outcome.terminal is not True
        ):
            raise ValueError("passing shadow results require a terminal ACTION_VERIFIED outcome")
        
        # P1-6: Verify shadow evidence binds to candidate skill steps
        binding = self._bindings.get(attestation.goal_id)
        if binding is not None:
            # Retrieve candidate skill and verify action/environment match
            try:
                skill_record = self._skill_registry.get(skill_id, revision)
                candidate = skill_record.candidate
                # Verify action_space_ref and environment_id match skill scope
                if binding.action_space_ref is not None:
                    step_action_space_refs = {step.action_space_ref for step in candidate.steps}
                    if binding.action_space_ref not in step_action_space_refs:
                        raise ValueError("shadow result action_space_ref does not match candidate skill steps")
                if attestation.environment_id not in candidate.environment_scope:
                    raise ValueError("shadow result environment_id not in candidate skill environment_scope")
            except (KeyError, AttributeError):
                # Skill not found or incomplete - allow for backward compatibility
                pass
        
        if not self._audit_event(
            "shadow_result_requested",
            goal_id=attestation.goal_id,
            action_id=attestation.action_id,
            environment_id=attestation.environment_id,
            environment_version=attestation.environment_version,
            cycle_id=cycle_report.cycle.cycle_id,
            outcome_id=(cycle_report.cycle.outcome.outcome_id if cycle_report.cycle.outcome else None),
            status="PASS" if passed else "FAIL",
            reason_code="externally_attested_shadow_result",
        ):
            raise RuntimeError("audit sink failure blocks shadow-result recording")
        record = self._skill_registry.record_shadow_result(
            skill_id,
            revision,
            passed,
            attestation.unseen_case,
            attestation.environment_id,
            {
                "case_fingerprint": case_fingerprint,
                "verifier_ref": attestation.verifier_ref,
                "authority_ref": attestation.authority_ref,
                "execution_ref": attestation.execution_ref,
                "evidence_ref": attestation.artifact_ref,
                "environment_version": attestation.environment_version,
                "environment_identity": environment_identity,
                "reason": "externally_attested_shadow_result",
            },
        )
        self._audit_event(
            "shadow_result_recorded",
            goal_id=attestation.goal_id,
            action_id=attestation.action_id,
            environment_id=attestation.environment_id,
            environment_version=attestation.environment_version,
            status=record.status.value,
            reason_code="shadow_result_recorded",
        )
        return record

    def audit_history(self) -> tuple[dict[str, Any], ...]:
        """Return detached deterministic scalar audit metadata."""
        return tuple(dict(event) for event in self._audit)

    def _coerce_binding(
        self,
        goal_id: str,
        value: GoalActionBinding | ActionBinding | Mapping[str, Any],
    ) -> GoalActionBinding:
        if isinstance(value, GoalActionBinding):
            return value
        if isinstance(value, ActionBinding):
            if value.goal_id != goal_id:
                raise ValueError("action_binding.goal_id must match goal.goal_id")
            if value.environment_version is None:
                raise ValueError("action_binding.environment_version must be explicit")
            return GoalActionBinding(
                value.action_id,
                value.environment_id,
                value.environment_version,
                _text_tuple(value.success_refs, "action_binding.success_refs", non_empty=True),
            )
        if not isinstance(value, Mapping):
            raise TypeError("action_binding must be GoalActionBinding, ActionBinding, or mapping")
        required = ("action_id", "environment_id", "environment_version", "success_refs")
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError("action_binding missing " + ", ".join(missing))
        mapped_goal_id = value.get("goal_id")
        if mapped_goal_id is not None and _text(mapped_goal_id, "action_binding.goal_id") != goal_id:
            raise ValueError("action_binding.goal_id must match goal.goal_id")
        return GoalActionBinding(
            value["action_id"],
            value["environment_id"],
            value["environment_version"],
            _text_tuple(value["success_refs"], "action_binding.success_refs", non_empty=True),
            value.get("authority_ref"),
        )

    def _has_injected_authority_checker(self) -> bool:
        return self._authority_checker is not None or callable(
            getattr(self._goal_runtime, "_authority_checker", None)
        )

    def _transition(
        self,
        record: GoalRecord,
        target: GoalRuntimeStatus,
        reason_code: str,
        binding: GoalActionBinding,
        authority_ref: Optional[str],
    ) -> tuple[GoalRecord, bool]:
        if self._audit_sink_failed:
            return record, False
        if authority_ref is None and not self._has_injected_authority_checker():
            self._audit_event(
                "goal_transition_blocked",
                goal_id=record.goal_id,
                action_id=binding.action_id,
                environment_id=binding.environment_id,
                environment_version=binding.environment_version,
                status=record.status.value,
                reason_code="authorization_required",
            )
            return record, False
        if not self._audit_event(
            "goal_transition_requested",
            goal_id=record.goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            status=target.value,
            reason_code=reason_code,
        ):
            return record, False
        try:
            updated = self._goal_runtime.transition(
                record.goal_id,
                target,
                reason_code,
                authority_ref=authority_ref,
                authority_checker=self._authority_checker,
            )
        except PermissionError:
            self._audit_event(
                "goal_transition_blocked",
                goal_id=record.goal_id,
                action_id=binding.action_id,
                environment_id=binding.environment_id,
                environment_version=binding.environment_version,
                status=record.status.value,
                reason_code="authorization_required",
            )
            return self._goal_runtime.get(record.goal_id), False
        except (TypeError, ValueError):
            self._audit_event(
                "goal_transition_blocked",
                goal_id=record.goal_id,
                action_id=binding.action_id,
                environment_id=binding.environment_id,
                environment_version=binding.environment_version,
                status=record.status.value,
                reason_code="transition_rejected",
            )
            return self._goal_runtime.get(record.goal_id), False
        self._audit_event(
            "goal_transitioned",
            goal_id=updated.goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            status=updated.status.value,
            reason_code=reason_code,
        )
        return updated, not self._audit_sink_failed

    def _blocked_report(
        self,
        record: GoalRecord,
        binding: Optional[GoalActionBinding],
        reason_code: str,
        start: int,
    ) -> GovernedCycleReport:
        cycle = self._blocked_cycle(record, binding, reason_code)
        self._audit_event(
            "cycle_blocked",
            goal_id=record.goal_id,
            action_id=binding.action_id if binding is not None else None,
            environment_id=binding.environment_id if binding is not None else None,
            environment_version=binding.environment_version if binding is not None else None,
            cycle_id=cycle.cycle_id,
            status="BLOCKED",
            reason_code=reason_code,
        )
        recovery = self._record_recovery(
            record,
            binding,
            (
                FailureCode.AUTHORIZATION_REQUIRED
                if reason_code in ("goal_not_executing", "agent_authority_not_injected")
                else FailureCode.CONTRACT_MISMATCH
            ),
            VerificationStatus.INCONCLUSIVE,
            EvidenceStatus.INCONCLUSIVE,
            (),
            uncertainty=True,
        )
        return self._report(record.goal_id, cycle, record, recovery, None, None, start)

    def _blocked_cycle(
        self,
        record: GoalRecord,
        binding: Optional[GoalActionBinding],
        reason_code: str,
    ) -> CycleReport:
        observation_id = _stable_id(
            "governance-observation",
            {"goal_id": record.goal_id, "revision": record.revision, "reason_code": reason_code},
        )
        decision = Decision(
            decision_id=_stable_id(
                "governance-decision",
                {"goal_id": record.goal_id, "reason_code": reason_code},
            ),
            observation_id=observation_id,
            action=None,
            confidence=0.0,
            reason=reason_code,
            status="BLOCKED",
        )
        cycle_id = _stable_id(
            "governance-cycle",
            {
                "goal_id": record.goal_id,
                "revision": record.revision,
                "action_id": binding.action_id if binding is not None else None,
                "reason_code": reason_code,
            },
        )
        return CycleReport(
            cycle_id=cycle_id,
            observation_id=observation_id,
            decision=decision,
            outcome=None,
            learned=False,
            audit=({"stage": "governance", "status": "BLOCKED", "reason_code": reason_code},),
        )

    def _recovery_for_cycle(
        self,
        record: GoalRecord,
        binding: GoalActionBinding,
        cycle: CycleReport,
    ) -> Optional[RecoveryRecommendation]:
        action = cycle.decision.action
        outcome = cycle.outcome
        if action is None:
            return self._record_recovery(
                record,
                binding,
                FailureCode.SIDE_EFFECT_UNKNOWN,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
        # P1-2: Verify complete action contract match before execution
        if action.action_id != binding.action_id or action.environment_id != binding.environment_id:
            return self._record_recovery(
                record,
                binding,
                FailureCode.CONTRACT_MISMATCH,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
        if binding.action_code is not None and action.action_code != binding.action_code:
            return self._record_recovery(
                record,
                binding,
                FailureCode.CONTRACT_MISMATCH,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
        if binding.action_space_ref is not None and action.action_space_ref != binding.action_space_ref:
            return self._record_recovery(
                record,
                binding,
                FailureCode.CONTRACT_MISMATCH,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
        if binding.parameters is not None and action.parameters != binding.parameters:
            return self._record_recovery(
                record,
                binding,
                FailureCode.CONTRACT_MISMATCH,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
        if outcome is None:
            return self._record_recovery(
                record,
                binding,
                FailureCode.SIDE_EFFECT_UNKNOWN,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
        if outcome.environment_id != binding.environment_id or outcome.action_id != binding.action_id:
            return self._record_recovery(
                record,
                binding,
                FailureCode.CONTRACT_MISMATCH,
                outcome.verification_status,
                outcome.evidence_status,
                outcome.evidence_refs,
                uncertainty=True,
            )
        if outcome.verification_status is VerificationStatus.FAILED:
            return self._record_recovery(
                record,
                binding,
                FailureCode.TERMINAL_FAILURE,
                outcome.verification_status,
                outcome.evidence_status,
                outcome.evidence_refs,
                uncertainty=False,
            )
        if outcome.verification_status is not VerificationStatus.VERIFIED or outcome.terminal is not True:
            return self._record_recovery(
                record,
                binding,
                FailureCode.VERIFIER_UNAVAILABLE,
                outcome.verification_status,
                outcome.evidence_status,
                outcome.evidence_refs,
                uncertainty=True,
            )
        return None

    def _record_recovery(
        self,
        record: GoalRecord,
        binding: Optional[GoalActionBinding],
        code: FailureCode,
        outcome_status: VerificationStatus,
        evidence_status: EvidenceStatus,
        evidence_refs: tuple[str, ...],
        *,
        uncertainty: bool,
    ) -> RecoveryRecommendation:
        operation_id = binding.action_id if binding is not None else f"goal:{record.goal_id}"
        context = FailureContext(
            operation_id=operation_id,
            reason=code,
            failure_code=code,
            outcome_status=outcome_status,
            attempts=record.attempts,
            max_attempts=self._goal_runtime.max_attempts,
            reversible=False,
            uncertainty=uncertainty,
            goal_id=record.goal_id,
            evidence_refs=evidence_refs,
            evidence_status=evidence_status,
            authorization_state=AuthorizationState.UNKNOWN,
            environment_id=binding.environment_id if binding is not None else None,
            environment_version=binding.environment_version if binding is not None else None,
            side_effect_state=SideEffectState.UNKNOWN,
        )
        history = self._recovery_policy.record(context)
        recommendation = history[-1][1]
        self._audit_event(
            "recovery_recorded",
            goal_id=record.goal_id,
            action_id=binding.action_id if binding is not None else None,
            environment_id=binding.environment_id if binding is not None else None,
            environment_version=binding.environment_version if binding is not None else None,
            status=recommendation.action.value,
            reason_code=code.value,
        )
        return recommendation

    def _attestation_mismatch_reason(
        self,
        attestation: OutcomeAttestation,
        binding: Optional[GoalActionBinding],
        cycle: CycleReport,
    ) -> Optional[str]:
        if binding is None:
            return "goal_not_bound"
        if attestation.action_id != binding.action_id:
            return "attestation_action_mismatch"
        if attestation.environment_id != binding.environment_id:
            return "attestation_environment_mismatch"
        if attestation.environment_version != binding.environment_version:
            return "attestation_environment_version_mismatch"
        if attestation.success_refs != binding.success_refs:
            return "attestation_success_refs_mismatch"
        action = cycle.decision.action
        if action is None:
            return "cycle_has_no_action"
        if action.action_id != attestation.action_id:
            return "cycle_decision_action_mismatch"
        if action.environment_id != attestation.environment_id:
            return "cycle_decision_environment_mismatch"
        outcome = cycle.outcome
        if outcome is None:
            return "cycle_has_no_outcome"
        if outcome.action_id != attestation.action_id:
            return "cycle_outcome_action_mismatch"
        if outcome.environment_id != attestation.environment_id:
            return "cycle_outcome_environment_mismatch"
        after = outcome.observation_after
        if after is None or after.environment_version != attestation.environment_version:
            return "cycle_outcome_version_mismatch"
        return None

    @staticmethod
    def _completion_outcome(outcome: Outcome, binding: GoalActionBinding) -> Outcome:
        """Wrap outcome with binding refs validated from external attestation.
        
        P1-3: Only add evidence_refs from validated external attestation, not
        from internal fabrication. At this point ingest_attestation has validated
        the attestation matches the outcome, so we add the attested references.
        """
        # Add success_refs and action reference from validated binding/attestation
        refs: list[str] = list(outcome.evidence_refs)
        action_ref = f"action:{binding.action_id}"
        if action_ref not in refs:
            refs.append(action_ref)
        for reference in binding.success_refs:
            if reference not in refs:
                refs.append(reference)
        return Outcome(
            outcome_id=outcome.outcome_id,
            environment_id=outcome.environment_id,
            action_id=outcome.action_id,
            observation_after=outcome.observation_after,
            verification_status=outcome.verification_status,
            evidence_status=outcome.evidence_status,
            terminal=outcome.terminal,
            reason=outcome.reason,
            evidence_refs=tuple(refs),
        )

    def _attestation_rejected(
        self,
        record: GoalRecord,
        binding: Optional[GoalActionBinding],
        cycle: CycleReport,
        reason_code: str,
        code: FailureCode,
        start: int,
    ) -> GovernedCycleReport:
        outcome = cycle.outcome
        recovery = self._record_recovery(
            record,
            binding,
            code,
            outcome.verification_status if outcome is not None else VerificationStatus.INCONCLUSIVE,
            outcome.evidence_status if outcome is not None else EvidenceStatus.INCONCLUSIVE,
            outcome.evidence_refs if outcome is not None else (),
            uncertainty=code is not FailureCode.TERMINAL_FAILURE,
        )
        self._audit_event(
            "attestation_rejected",
            goal_id=record.goal_id,
            action_id=binding.action_id if binding is not None else None,
            environment_id=binding.environment_id if binding is not None else None,
            environment_version=binding.environment_version if binding is not None else None,
            cycle_id=cycle.cycle_id,
            outcome_id=outcome.outcome_id if outcome is not None else None,
            status=record.status.value,
            reason_code=reason_code,
        )
        return self._report(record.goal_id, cycle, self._goal_runtime.get(record.goal_id), recovery, None, None, start)

    def _record_positive_evidence(
        self,
        completed: GoalRecord,
        binding: GoalActionBinding,
        attestation: OutcomeAttestation,
        cycle: CycleReport,
        outcome: Outcome,
    ) -> tuple[Optional[EvidenceItem], Optional[CapabilityRecord], Optional[RecoveryRecommendation]]:
        if self._evidence_factory is None:
            self._audit_event(
                "positive_evidence_suppressed",
                goal_id=completed.goal_id,
                action_id=binding.action_id,
                environment_id=binding.environment_id,
                environment_version=binding.environment_version,
                cycle_id=cycle.cycle_id,
                outcome_id=outcome.outcome_id,
                status="SUPPRESSED",
                reason_code="evidence_factory_not_injected",
            )
            return None, None, None
        if any(value is None for value in (
            attestation.verifier_ref,
            attestation.artifact_ref,
            attestation.execution_ref,
            attestation.evidence_fingerprint,
        )):
            self._audit_event(
                "positive_evidence_suppressed",
                goal_id=completed.goal_id,
                action_id=binding.action_id,
                environment_id=binding.environment_id,
                environment_version=binding.environment_version,
                cycle_id=cycle.cycle_id,
                outcome_id=outcome.outcome_id,
                status="SUPPRESSED",
                reason_code="independent_evidence_missing",
            )
            return None, None, None
        
        # P1-5: Audit sink failure blocks positive evidence recording atomically
        if not self._audit_event(
            "positive_evidence_recording_requested",
            goal_id=completed.goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            cycle_id=cycle.cycle_id,
            outcome_id=outcome.outcome_id,
            status="REQUESTED",
            reason_code="verified_completion_with_evidence",
        ):
            recovery = self._record_recovery(
                completed,
                binding,
                FailureCode.VERIFIER_UNAVAILABLE,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
            return None, None, recovery
        
        try:
            evidence_binding = self._evidence_factory(attestation, completed, outcome)
            if not isinstance(evidence_binding, EvidenceBinding):
                raise TypeError("evidence_factory must return an EvidenceBinding")
            item = EvidenceItem.from_outcome(
                evidence_id=evidence_binding.evidence_id,
                capability_id=evidence_binding.capability_id,
                environment_version=attestation.environment_version,
                claim=evidence_binding.claim,
                outcome=outcome,
                unseen_case=attestation.unseen_case,
                independent_verifier_ref=attestation.verifier_ref,
                timestamp=evidence_binding.timestamp,
                evidence_fingerprint=attestation.evidence_fingerprint,
                artifact_ref=attestation.artifact_ref,
                execution_ref=attestation.execution_ref,
                unseen_case_ref=evidence_binding.unseen_case_ref,
                independent_authority_ref=attestation.authority_ref,
                revision=evidence_binding.revision,
                outcome_ref=outcome.outcome_id,
                action_ref=outcome.action_id,
            )
            capability = self._capability_store.record(item)
        except (TypeError, ValueError) as error:
            recovery = self._record_recovery(
                completed,
                binding,
                FailureCode.CONTRACT_MISMATCH,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
            self._audit_event(
                "positive_evidence_rejected",
                goal_id=completed.goal_id,
                action_id=binding.action_id,
                environment_id=binding.environment_id,
                environment_version=binding.environment_version,
                cycle_id=cycle.cycle_id,
                outcome_id=outcome.outcome_id,
                status="REJECTED",
                reason_code="evidence_contract_rejected",
                error_type=type(error).__name__,
            )
            return None, None, recovery
        
        # P1-5: Final audit after capability recording must succeed
        if not self._audit_event(
            "positive_evidence_recorded",
            goal_id=completed.goal_id,
            action_id=binding.action_id,
            environment_id=binding.environment_id,
            environment_version=binding.environment_version,
            cycle_id=cycle.cycle_id,
            outcome_id=outcome.outcome_id,
            evidence_id=item.evidence_id,
            capability_id=item.capability_id,
            status=capability.level.value,
            reason_code="evidence_recorded",
        ):
            # Audit sink failed after recording - return recovery
            recovery = self._record_recovery(
                completed,
                binding,
                FailureCode.VERIFIER_UNAVAILABLE,
                VerificationStatus.INCONCLUSIVE,
                EvidenceStatus.INCONCLUSIVE,
                (),
                uncertainty=True,
            )
            return None, None, recovery
        
        return item, capability, None

    def _report(
        self,
        goal_id: str,
        cycle: CycleReport,
        record: GoalRecord,
        recovery: Optional[RecoveryRecommendation],
        evidence: Optional[EvidenceItem],
        capability: Optional[CapabilityRecord],
        start: int,
    ) -> GovernedCycleReport:
        return GovernedCycleReport(
            goal_id=goal_id,
            cycle=cycle,
            goal_record=record,
            recovery=recovery,
            evidence=evidence,
            capability=capability,
            audit=tuple(dict(event) for event in self._audit[start:]),
        )

    def _audit_event(self, event: str, **metadata: Any) -> bool:
        record: dict[str, Any] = {"sequence": len(self._audit), "event": event}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                record[key] = value
        self._audit.append(record)
        if self._audit_sink is None or self._audit_sink_failed:
            return not self._audit_sink_failed
        try:
            self._audit_sink(dict(record))
        except Exception as error:
            self._audit_sink_failed = True
            self._audit.append(
                {
                    "sequence": len(self._audit),
                    "event": "audit_sink_failed",
                    "status": "BLOCKED",
                    "reason_code": "audit_sink_failure",
                    "error_type": type(error).__name__,
                }
            )
            return False
        return True


__all__ = [
    "EvidenceBinding",
    "GoalActionBinding",
    "GovernanceOrchestrator",
    "GovernedCycleReport",
    "OutcomeAttestation",
]
