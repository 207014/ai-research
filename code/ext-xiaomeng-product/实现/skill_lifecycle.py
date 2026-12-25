"""Environment-independent lifecycle registry for candidate skills.

The registry is an in-memory, audit-oriented boundary. It records candidate
metadata and shadow evidence only; it never executes an Action or talks to an
environment.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Optional

from cognitive_contracts import Action, LifecycleStatus, SkillCandidate


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} cannot be empty")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} cannot be negative, got {value}")
    return value


def _freeze_json(value: Any, path: str = "root") -> Any:
    """Validate JSON-compatible data and return an immutable copy."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite, got {value}")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{path} key must be string, got {type(key).__name__}"
                )
            frozen[key] = _freeze_json(item, f"{path}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (tuple, list)):
        return tuple(
            _freeze_json(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        )
    raise TypeError(
        f"{path} contains non-JSON-compatible type: {type(value).__name__}"
    )


def _thaw_json(value: Any) -> Any:
    """Return a fresh, ordinary JSON-shaped value."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw_json(item) for item in value]
    return value


def _evidence_refs(value: Any) -> tuple[str, ...]:
    """Validate tuple-shaped, non-empty evidence references."""
    if not isinstance(value, tuple):
        raise TypeError("evidence_refs must be a tuple")
    if not value:
        raise ValueError("evidence_refs cannot be empty")
    return tuple(
        _text(item, f"evidence_refs[{index}]")
        for index, item in enumerate(value)
    )


def _optional_ref(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    return _text(value, name).strip()


def _principal_id(value: str) -> str:
    """Canonicalize a principal reference for lifecycle independence checks."""
    return value.strip().casefold()


def _identity(value: str) -> str:
    """Canonicalize a case-insensitive lifecycle identity."""
    return value.strip().casefold()


def _resolve_detail_ref(
    value: Any,
    details: Mapping[str, Any],
    name: str,
    aliases: tuple[str, ...] = (),
) -> Optional[str]:
    """Resolve a reference from an argument or details, rejecting ambiguity."""
    detail_values: list[str] = []
    for key in (name, *aliases):
        detail_value = details.get(key)
        if detail_value is not None:
            resolved = _optional_ref(detail_value, f"details.{key}")
            if resolved is not None:
                detail_values.append(resolved)
    if detail_values and any(
        _identity(item) != _identity(detail_values[0])
        for item in detail_values[1:]
    ):
        raise ValueError(f"{name} aliases must identify the same value")
    resolved_value = _optional_ref(value, name)
    if resolved_value is not None and detail_values:
        if _identity(resolved_value) != _identity(detail_values[0]):
            raise ValueError(f"{name} must match its details value")
        return resolved_value
    return resolved_value if resolved_value is not None else (
        detail_values[0] if detail_values else None
    )


def _case_fingerprint(
    value: Any,
    details: Mapping[str, Any],
) -> Optional[str]:
    """Resolve one explicit or detail-carried case fingerprint fail-closed."""
    detail_value = details.get("case_fingerprint")
    if detail_value is not None:
        detail_value = _text(detail_value, "details.case_fingerprint")
    if value is None:
        return detail_value.strip() if detail_value is not None else None
    fingerprint = _text(value, "case_fingerprint").strip()
    if detail_value is not None and _identity(fingerprint) != _identity(detail_value):
        raise ValueError(
            "case_fingerprint must match details.case_fingerprint when both are supplied"
        )
    return fingerprint


def _result_verifier_ref(
    value: Any,
    details: Mapping[str, Any],
) -> Optional[str]:
    """Resolve one explicit or detail-carried shadow-result verifier."""
    detail_value = details.get("verifier_ref")
    if detail_value is not None:
        detail_value = _text(detail_value, "details.verifier_ref")
    if value is None:
        return detail_value.strip() if detail_value is not None else None
    verifier_ref = _text(value, "verifier_ref").strip()
    if detail_value is not None and _identity(verifier_ref) != _identity(detail_value):
        raise ValueError(
            "verifier_ref must match details.verifier_ref when both are supplied"
        )
    return verifier_ref


def _result_authority_ref(
    value: Any,
    details: Mapping[str, Any],
) -> Optional[str]:
    return _resolve_detail_ref(value, details, "authority_ref")


def _result_execution_ref(
    value: Any,
    details: Mapping[str, Any],
) -> Optional[str]:
    return _resolve_detail_ref(value, details, "execution_ref")


def _result_evidence_ref(
    value: Any,
    details: Mapping[str, Any],
) -> Optional[str]:
    return _resolve_detail_ref(value, details, "evidence_ref", ("evidence_identity",))


def _result_environment_value(
    value: Any,
    details: Mapping[str, Any],
    name: str,
    aliases: tuple[str, ...] = (),
) -> Optional[str]:
    return _resolve_detail_ref(value, details, name, aliases)


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        _thaw_json(value),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


@dataclass(frozen=True)
class CandidateSkillRecord:
    """Immutable current state plus append-only lifecycle audit history."""

    candidate: SkillCandidate
    status: LifecycleStatus
    revision: int
    shadow_runs: int
    pass_runs: int
    fail_runs: int
    last_reason: Optional[str]
    history: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, SkillCandidate):
            raise TypeError("candidate must be a SkillCandidate")
        status = LifecycleStatus.validate(self.status)
        object.__setattr__(self, "status", status)
        if status is not self.candidate.status:
            raise ValueError("status must match candidate.status")
        revision = _positive_int(self.revision, "revision")
        if revision != self.candidate.revision:
            raise ValueError("revision must match candidate.revision")
        object.__setattr__(self, "revision", revision)
        object.__setattr__(
            self, "shadow_runs", _non_negative_int(self.shadow_runs, "shadow_runs")
        )
        object.__setattr__(
            self, "pass_runs", _non_negative_int(self.pass_runs, "pass_runs")
        )
        object.__setattr__(
            self, "fail_runs", _non_negative_int(self.fail_runs, "fail_runs")
        )
        if self.pass_runs + self.fail_runs > self.shadow_runs:
            raise ValueError("pass_runs plus fail_runs cannot exceed shadow_runs")
        if self.last_reason is not None:
            object.__setattr__(
                self, "last_reason", _text(self.last_reason, "last_reason")
            )
        if not isinstance(self.history, tuple):
            raise TypeError("history must be a tuple")
        frozen_history: list[Mapping[str, Any]] = []
        for index, item in enumerate(self.history):
            if not isinstance(item, Mapping):
                raise TypeError(f"history[{index}] must be a mapping")
            frozen = _freeze_json(item, f"history[{index}]")
            if not isinstance(frozen, Mapping):
                raise TypeError(f"history[{index}] must be a mapping")
            frozen_history.append(frozen)
        object.__setattr__(self, "history", tuple(frozen_history))

    def to_dict(self) -> dict[str, Any]:
        return _thaw_json(
            {
                "candidate": self.candidate.to_dict(),
                "status": self.status,
                "revision": self.revision,
                "shadow_runs": self.shadow_runs,
                "pass_runs": self.pass_runs,
                "fail_runs": self.fail_runs,
                "last_reason": self.last_reason,
                "history": self.history,
            }
        )

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


class SkillLifecycleRegistry:
    """In-memory, fail-closed lifecycle registry for immutable candidates."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, int], CandidateSkillRecord] = {}
        self._lock = threading.RLock()

    def register(self, candidate: SkillCandidate) -> CandidateSkillRecord:
        """Register one CANDIDATE revision without replacing prior revisions."""
        if not isinstance(candidate, SkillCandidate):
            raise TypeError("candidate must be a SkillCandidate")
        if candidate.status is not LifecycleStatus.CANDIDATE:
            raise ValueError("only a CANDIDATE skill can be registered")
        if not candidate.environment_scope:
            raise ValueError("candidate.environment_scope cannot be empty")
        normalized_scope = {_identity(item) for item in candidate.environment_scope}
        if len(normalized_scope) != len(candidate.environment_scope):
            raise ValueError(
                "candidate.environment_scope must be unique after normalization"
            )
        step_environment_ids = {_identity(step.environment_id) for step in candidate.steps}
        if step_environment_ids != normalized_scope:
            raise ValueError(
                "candidate Action step environment_ids must exactly match "
                "candidate.environment_scope"
            )
        candidate_evidence_ids = {_identity(item) for item in candidate.evidence_refs}
        if len(candidate_evidence_ids) != len(candidate.evidence_refs):
            raise ValueError(
                "candidate evidence_refs must be unique after normalization"
            )
        key = (candidate.skill_id, candidate.revision)
        history = ({
            "event": "registered",
            "status": LifecycleStatus.CANDIDATE.value,
            "revision": candidate.revision,
            "evidence_refs": tuple(candidate.evidence_refs),
        },)
        record = CandidateSkillRecord(
            candidate=candidate,
            status=LifecycleStatus.CANDIDATE,
            revision=candidate.revision,
            shadow_runs=0,
            pass_runs=0,
            fail_runs=0,
            last_reason=None,
            history=history,
        )
        with self._lock:
            if key in self._records:
                raise ValueError(
                    f"skill revision already registered: "
                    f"{candidate.skill_id}@{candidate.revision}"
                )
            if candidate_evidence_ids & self._other_revision_evidence_ids(
                candidate.skill_id, candidate.revision
            ):
                raise ValueError(
                    "candidate evidence_refs cannot reuse evidence from another revision"
                )
            self._records[key] = record
        return record

    def get(
        self, skill_id: str, revision: Optional[int] = None
    ) -> Optional[CandidateSkillRecord]:
        """Get an exact revision, or the highest revision by default."""
        skill_id = _text(skill_id, "skill_id")
        if revision is not None:
            revision = _positive_int(revision, "revision")
        with self._lock:
            if revision is not None:
                return self._records.get((skill_id, revision))
            matching = [
                (key_revision, record)
                for (key_skill, key_revision), record in self._records.items()
                if key_skill == skill_id
            ]
            if not matching:
                return None
            return max(matching, key=lambda item: item[0])[1]

    def candidates(
        self, environment_id: Optional[str] = None
    ) -> list[CandidateSkillRecord]:
        """List records, optionally matching an explicitly scoped environment."""
        if environment_id is not None:
            environment_id = _text(environment_id, "environment_id")
        with self._lock:
            records = sorted(
                self._records.values(),
                key=lambda item: (item.candidate.skill_id, item.revision),
            )
        if environment_id is None:
            return records
        normalized_environment_id = _identity(environment_id)
        return [
            record
            for record in records
            if normalized_environment_id
            in {_identity(item) for item in record.candidate.environment_scope}
        ]

    @staticmethod
    def _candidate_with_status(
        candidate: SkillCandidate,
        new_status: LifecycleStatus,
    ) -> SkillCandidate:
        if LifecycleStatus.can_transition(candidate.status, new_status):
            return candidate.with_status(new_status)
        # The registry adds SHADOW->DEGRADED as a failure-isolation path while
        # retaining the contract's one-way lifecycle semantics.
        return SkillCandidate(
            skill_id=candidate.skill_id,
            revision=candidate.revision,
            preconditions=candidate.preconditions,
            postconditions=candidate.postconditions,
            parameter_slots=candidate.parameter_slots,
            steps=tuple(candidate.steps),
            failure_modes=candidate.failure_modes,
            environment_scope=candidate.environment_scope,
            evidence_refs=candidate.evidence_refs,
            status=new_status,
            generated_by=candidate.generated_by,
        )

    @staticmethod
    def _transition_allowed(
        record: CandidateSkillRecord,
        target: LifecycleStatus,
    ) -> bool:
        source = record.status
        if LifecycleStatus.can_transition(source, target):
            return True
        return (
            source is LifecycleStatus.SHADOW
            and target is LifecycleStatus.DEGRADED
            and record.fail_runs > 0
        )

    @staticmethod
    def _shadow_results(record: CandidateSkillRecord) -> tuple[Mapping[str, Any], ...]:
        return tuple(
            event
            for event in record.history
            if event.get("event") == "shadow_result"
        )

    @classmethod
    def _verification_has_unseen_pass(cls, record: CandidateSkillRecord) -> bool:
        return any(
            event.get("passed") is True
            and event.get("unseen_case") is True
            and isinstance(event.get("case_fingerprint"), str)
            and bool(event["case_fingerprint"].strip())
            for event in cls._shadow_results(record)
        )

    @classmethod
    def _has_result_identity(
        cls,
        record: CandidateSkillRecord,
        field: str,
        value: str,
    ) -> bool:
        identity = _identity(value)
        return any(
            isinstance(event.get(field), str)
            and _identity(event[field]) == identity
            for event in cls._shadow_results(record)
        )

    @classmethod
    def _has_passing_verifier_ref(
        cls,
        record: CandidateSkillRecord,
        verifier_ref: str,
    ) -> bool:
        verifier_id = _principal_id(verifier_ref)
        return any(
            event.get("passed") is True
            and isinstance(event.get("verifier_ref"), str)
            and _principal_id(event["verifier_ref"]) == verifier_id
            for event in cls._shadow_results(record)
        )

    @classmethod
    def _has_passing_approval_pair(
        cls,
        record: CandidateSkillRecord,
        verifier_ref: str,
        authority_ref: str,
    ) -> bool:
        verifier_id = _principal_id(verifier_ref)
        authority_id = _principal_id(authority_ref)
        return any(
            event.get("passed") is True
            and isinstance(event.get("verifier_ref"), str)
            and isinstance(event.get("authority_ref"), str)
            and _principal_id(event["verifier_ref"]) == verifier_id
            and _principal_id(event["authority_ref"]) == authority_id
            for event in cls._shadow_results(record)
        )

    @staticmethod
    def _record_evidence_ids(record: CandidateSkillRecord) -> set[str]:
        identities = {_identity(item) for item in record.candidate.evidence_refs}
        for event in record.history:
            if event.get("event") == "shadow_result":
                value = event.get("evidence_ref")
                if isinstance(value, str):
                    identities.add(_identity(value))
            for value in event.get("evidence_refs", ()):
                if isinstance(value, str):
                    identities.add(_identity(value))
        return identities

    def _other_revision_has_identity(
        self,
        skill_id: str,
        revision: int,
        field: str,
        value: str,
    ) -> bool:
        return any(
            key_skill == skill_id
            and key_revision != revision
            and self._has_result_identity(record, field, value)
            for (key_skill, key_revision), record in self._records.items()
        )

    def _other_revision_evidence_ids(self, skill_id: str, revision: int) -> set[str]:
        identities: set[str] = set()
        for (key_skill, key_revision), record in self._records.items():
            if key_skill == skill_id and key_revision != revision:
                identities.update(self._record_evidence_ids(record))
        return identities

    @staticmethod
    def _require_independent_approval(
        record: CandidateSkillRecord,
        verifier_ref: Optional[str],
        authority_ref: Optional[str],
    ) -> None:
        """Require two distinct, explicitly attributed approval principals."""
        if verifier_ref is None or authority_ref is None:
            raise PermissionError(
                "SHADOW->VERIFIED requires both verifier_ref and authority_ref"
            )
        generator_id = _principal_id(record.candidate.generated_by)
        verifier_id = _principal_id(verifier_ref)
        authority_id = _principal_id(authority_ref)
        if len({generator_id, verifier_id, authority_id}) != 3:
            raise PermissionError(
                "verifier_ref and authority_ref must each be independent of "
                "generated_by and of one another"
            )
        if not SkillLifecycleRegistry._has_passing_approval_pair(
            record, verifier_ref, authority_ref
        ):
            raise PermissionError(
                "SHADOW->VERIFIED verifier_ref and authority_ref must match "
                "one passing shadow_result audit record"
            )

    def transition(
        self,
        skill_id: str,
        revision: int,
        new_status: str | LifecycleStatus,
        evidence_refs: tuple[str, ...] = (),
        verifier_ref: Optional[str] = None,
        authority_ref: Optional[str] = None,
    ) -> CandidateSkillRecord:
        """Apply one legal, evidence-backed, append-only lifecycle transition."""
        skill_id = _text(skill_id, "skill_id")
        revision = _positive_int(revision, "revision")
        target = LifecycleStatus.validate(new_status)
        evidence_refs = _evidence_refs(evidence_refs)
        verifier_ref = _optional_ref(verifier_ref, "verifier_ref")
        authority_ref = _optional_ref(authority_ref, "authority_ref")

        with self._lock:
            key = (skill_id, revision)
            current = self._records.get(key)
            if current is None:
                raise KeyError(f"unknown skill revision: {skill_id}@{revision}")
            transition_evidence_ids = {_identity(item) for item in evidence_refs}
            if len(transition_evidence_ids) != len(evidence_refs):
                raise ValueError(
                    "transition evidence_refs must be unique after normalization"
                )
            if transition_evidence_ids & self._other_revision_evidence_ids(
                skill_id, revision
            ):
                raise ValueError(
                    "transition evidence_refs cannot reuse evidence from another revision"
                )
            if transition_evidence_ids & self._record_evidence_ids(current):
                raise ValueError(
                    "transition evidence_refs cannot be reused within a revision"
                )
            if target is LifecycleStatus.VERIFIED and current.status is not LifecycleStatus.SHADOW:
                raise ValueError("VERIFIED can only be reached from SHADOW")
            if not self._transition_allowed(current, target):
                raise ValueError(
                    f"invalid transition from {current.status.value} to {target.value}"
                )

            if current.status is LifecycleStatus.SHADOW and target is LifecycleStatus.VERIFIED:
                if current.pass_runs < 2:
                    raise ValueError(
                        "SHADOW->VERIFIED requires at least two passing shadow results"
                    )
                if not self._verification_has_unseen_pass(current):
                    raise ValueError(
                        "SHADOW->VERIFIED requires a passing unseen_case result"
                    )
                if current.fail_runs > 0:
                    raise ValueError(
                        "SHADOW->VERIFIED is blocked by failed shadow results"
                    )
                self._require_independent_approval(
                    current, verifier_ref, authority_ref
                )
                reason = "transition:SHADOW->VERIFIED"
            else:
                reason = f"transition:{current.status.value}->{target.value}"

            event: dict[str, Any] = {
                "event": "transition",
                "from_status": current.status.value,
                "to_status": target.value,
                "evidence_refs": evidence_refs,
                "verifier_ref": verifier_ref,
                "authority_ref": authority_ref,
                "reason": reason,
            }
            updated_candidate = self._candidate_with_status(current.candidate, target)
            updated = CandidateSkillRecord(
                candidate=updated_candidate,
                status=target,
                revision=current.revision,
                shadow_runs=current.shadow_runs,
                pass_runs=current.pass_runs,
                fail_runs=current.fail_runs,
                last_reason=reason,
                history=current.history + (event,),
            )
            self._records[key] = updated
            return updated

    def record_shadow_result(
        self,
        skill_id: str,
        revision: int,
        passed: bool,
        unseen_case: bool,
        environment_id: str,
        details: Mapping[str, Any],
        case_fingerprint: Optional[str] = None,
        verifier_ref: Optional[str] = None,
        authority_ref: Optional[str] = None,
        execution_ref: Optional[str] = None,
        evidence_ref: Optional[str] = None,
        environment_version: Optional[str] = None,
        environment_identity: Optional[str] = None,
    ) -> CandidateSkillRecord:
        """Record one shadow result without changing lifecycle status."""
        skill_id = _text(skill_id, "skill_id")
        revision = _positive_int(revision, "revision")
        if not isinstance(passed, bool):
            raise TypeError(f"passed must be bool, got {type(passed).__name__}")
        if not isinstance(unseen_case, bool):
            raise TypeError(
                f"unseen_case must be bool, got {type(unseen_case).__name__}"
            )
        environment_id = _text(environment_id, "environment_id").strip()
        if not isinstance(details, Mapping):
            raise TypeError(f"details must be a mapping, got {type(details).__name__}")
        frozen_details = _freeze_json(details, "details")
        if not isinstance(frozen_details, Mapping):
            raise TypeError("details must be a mapping")

        with self._lock:
            key = (skill_id, revision)
            current = self._records.get(key)
            if current is None:
                raise KeyError(f"unknown skill revision: {skill_id}@{revision}")
            if current.status is not LifecycleStatus.SHADOW:
                raise ValueError("shadow results can only be recorded in SHADOW status")
            normalized_environment_id = _identity(environment_id)
            if normalized_environment_id not in {
                _identity(item) for item in current.candidate.environment_scope
            }:
                raise ValueError(
                    "environment_id is outside the candidate environment_scope"
                )
            if not any(
                _identity(step.environment_id) == normalized_environment_id
                for step in current.candidate.steps
            ):
                raise ValueError(
                    "environment_id must match a candidate Action step environment_id"
                )

            case_fingerprint = _case_fingerprint(case_fingerprint, frozen_details)
            result_verifier_ref = _result_verifier_ref(verifier_ref, frozen_details)
            result_authority_ref = _result_authority_ref(authority_ref, frozen_details)
            result_execution_ref = _result_execution_ref(execution_ref, frozen_details)
            result_evidence_ref = _result_evidence_ref(evidence_ref, frozen_details)
            result_environment_version = _result_environment_value(
                environment_version, frozen_details, "environment_version"
            )
            result_environment_identity = _result_environment_value(
                environment_identity,
                frozen_details,
                "environment_identity",
                ("environment_instance_ref",),
            )
            reported_environment_id = _result_environment_value(
                None, frozen_details, "environment_id"
            )
            if (
                reported_environment_id is not None
                and _identity(reported_environment_id) != normalized_environment_id
            ):
                raise ValueError(
                    "details.environment_id must match the shadow result environment_id"
                )
            missing = [
                name
                for name, value in (
                    ("case_fingerprint", case_fingerprint),
                    ("execution_ref", result_execution_ref),
                    ("evidence_ref", result_evidence_ref),
                    ("environment_version", result_environment_version),
                    ("environment_identity", result_environment_identity),
                )
                if value is None
            ]
            if missing:
                raise ValueError(
                    "shadow results require non-empty " + ", ".join(missing)
                )
            if passed and result_verifier_ref is None:
                raise ValueError("passing shadow results require a non-empty verifier_ref")
            if passed and result_authority_ref is None:
                raise ValueError("passing shadow results require a non-empty authority_ref")
            if passed:
                generator_id = _principal_id(current.candidate.generated_by)
                verifier_id = _principal_id(result_verifier_ref)
                authority_id = _principal_id(result_authority_ref)
                if len({generator_id, verifier_id, authority_id}) != 3:
                    raise PermissionError(
                        "passing shadow results require verifier_ref and authority_ref "
                        "independent of generated_by and of one another"
                    )

            for field, value in (
                ("case_fingerprint", case_fingerprint),
                ("execution_ref", result_execution_ref),
                ("evidence_ref", result_evidence_ref),
            ):
                if self._has_result_identity(current, field, value):
                    raise ValueError(
                        f"{field} can only be recorded once per skill revision"
                    )
                if self._other_revision_has_identity(
                    skill_id, revision, field, value
                ):
                    raise ValueError(
                        f"{field} cannot be reused from another revision"
                    )
            evidence_identity = _identity(result_evidence_ref)
            if evidence_identity in self._record_evidence_ids(current):
                raise ValueError(
                    "evidence_ref cannot be reused within a revision"
                )
            if evidence_identity in self._other_revision_evidence_ids(
                skill_id, revision
            ):
                raise ValueError(
                    "evidence_ref cannot be reused from another revision"
                )
            if passed and self._has_passing_verifier_ref(
                current, result_verifier_ref
            ):
                raise ValueError(
                    "a passing verifier_ref can only be counted once per skill revision"
                )

            supplied_reason = frozen_details.get("reason")
            reason = (
                supplied_reason
                if isinstance(supplied_reason, str) and supplied_reason.strip()
                else ("shadow_pass" if passed else "shadow_fail")
            )
            event = {
                "event": "shadow_result",
                "passed": passed,
                "unseen_case": unseen_case,
                "environment_id": environment_id,
                "environment_version": result_environment_version,
                "environment_identity": result_environment_identity,
                "case_fingerprint": case_fingerprint,
                "verifier_ref": result_verifier_ref,
                "authority_ref": result_authority_ref,
                "execution_ref": result_execution_ref,
                "evidence_ref": result_evidence_ref,
                "details": frozen_details,
            }
            updated = CandidateSkillRecord(
                candidate=current.candidate,
                status=current.status,
                revision=current.revision,
                shadow_runs=current.shadow_runs + 1,
                pass_runs=current.pass_runs + (1 if passed else 0),
                fail_runs=current.fail_runs + (0 if passed else 1),
                last_reason=reason,
                history=current.history + (event,),
            )
            self._records[key] = updated
            return updated


__all__ = ["CandidateSkillRecord", "SkillLifecycleRegistry"]
