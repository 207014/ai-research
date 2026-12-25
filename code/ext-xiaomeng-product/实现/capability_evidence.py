"""Environment-independent capability evidence and declaration gates.

This module only records claims and evaluates their supporting evidence. It
never executes a capability or accesses a concrete environment.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Optional

from cognitive_contracts import EvidenceStatus, Outcome, SkillCandidate, VerificationStatus


# These deliberately conservative thresholds are part of the public policy.
MIN_VERIFIED_EVIDENCE = 3
MIN_INDEPENDENT_VERIFIERS = 2
MIN_ENVIRONMENT_SCOPES = 2
MIN_UNSEEN_CASE_PASSES = 2
DEFAULT_MAX_EVIDENCE_AGE_DAYS = 90


class CapabilityLevel(str, Enum):
    """The evidence-backed state of a capability claim."""

    UNKNOWN = "UNKNOWN"
    CANDIDATE = "CANDIDATE"
    PARTIAL = "PARTIAL"
    VERIFIED = "VERIFIED"
    DEGRADED = "DEGRADED"

    @classmethod
    def validate(cls, level: str | "CapabilityLevel") -> "CapabilityLevel":
        if isinstance(level, cls):
            return level
        if not isinstance(level, str):
            raise TypeError("level must be a CapabilityLevel or string")
        try:
            return cls(level)
        except ValueError as exc:
            raise ValueError(f"Unknown CapabilityLevel: {level}") from exc


def _validate_text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} cannot be empty")
    return value


def _validate_optional_text(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    return _validate_text(value, name)


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be bool, got {type(value).__name__}")
    return value


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} cannot be negative")
    return value


def _validate_optional_non_negative_int(value: Any, name: str) -> Optional[int]:
    if value is None:
        return None
    return _validate_non_negative_int(value, name)


def _validate_text_tuple(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple")
    normalized = tuple(_validate_text(item, f"{name}[{index}]") for index, item in enumerate(value))
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} cannot contain duplicates")
    return normalized


def _normalize_identity(value: str) -> str:
    """Normalize an identity only for equality and counting decisions."""
    return value.strip().casefold()


def _identity_subject(value: str) -> str:
    normalized = _normalize_identity(value)
    for prefix in ("verifier:", "authority:"):
        if normalized.startswith(prefix):
            return normalized[len(prefix):]
    return normalized


def _parse_timestamp(value: Any, name: str = "timestamp") -> datetime:
    text = _validate_text(value, name)
    normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _thaw(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    if isinstance(value, list):
        return [_thaw(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _thaw(item) for key, item in value.items()}
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _thaw(value),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _claim_to_dict(claim: str | SkillCandidate) -> Any:
    return claim.to_dict() if isinstance(claim, SkillCandidate) else claim


def _claim_hash(claim: str | SkillCandidate) -> str:
    payload = _canonical_json({"claim": _claim_to_dict(claim)})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# A verifier may use the strict ``verifier:name`` form without an authority
# field. Legacy-looking names are accepted only when authority-backed.
_REFERENCE_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9._/-]{0,127}$")
_VERIFIER_REFERENCE_PATTERN = re.compile(r"^verifier:[a-z][a-z0-9._/-]{0,127}$")
_AUTHORITY_REFERENCE_PATTERN = re.compile(r"^authority:[a-z][a-z0-9._/-]{0,127}$")


@dataclass(frozen=True)
class EvidenceItem:
    """An immutable, JSON-safe item in the evidence history.

    ``evidence_fingerprint`` is the stable identity used by the gate. It is
    always derived from the complete provenance tuple. A caller may repeat the
    derived value for transport, but cannot choose a different identity.
    """

    evidence_id: str
    capability_id: str
    environment_id: str
    environment_version: str
    claim: str | SkillCandidate
    outcome_status: VerificationStatus
    evidence_status: EvidenceStatus
    evidence_refs: tuple[str, ...]
    unseen_case: bool
    independent_verifier_ref: Optional[str]
    timestamp: str
    evidence_fingerprint: Optional[str] = None
    artifact_ref: Optional[str] = None
    execution_ref: Optional[str] = None
    unseen_case_ref: Optional[str] = None
    independent_authority_ref: Optional[str] = None
    revision: Optional[int] = None
    outcome_ref: Optional[str] = None
    action_ref: Optional[str] = None
    _outcome_bound: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_id", _validate_text(self.evidence_id, "evidence_id"))
        object.__setattr__(self, "capability_id", _validate_text(self.capability_id, "capability_id"))
        object.__setattr__(self, "environment_id", _validate_text(self.environment_id, "environment_id"))
        object.__setattr__(self, "environment_version", _validate_text(self.environment_version, "environment_version"))
        if isinstance(self.claim, str):
            object.__setattr__(self, "claim", _validate_text(self.claim, "claim"))
        elif not isinstance(self.claim, SkillCandidate):
            raise TypeError("claim must be a string or SkillCandidate")
        object.__setattr__(self, "outcome_status", VerificationStatus.validate(self.outcome_status))
        object.__setattr__(self, "evidence_status", EvidenceStatus.validate(self.evidence_status))
        object.__setattr__(self, "evidence_refs", _validate_text_tuple(self.evidence_refs, "evidence_refs"))
        object.__setattr__(self, "unseen_case", _validate_bool(self.unseen_case, "unseen_case"))
        object.__setattr__(
            self,
            "independent_verifier_ref",
            _validate_optional_text(self.independent_verifier_ref, "independent_verifier_ref"),
        )
        object.__setattr__(self, "evidence_fingerprint", _validate_optional_text(
            self.evidence_fingerprint, "evidence_fingerprint"
        ))
        object.__setattr__(self, "artifact_ref", _validate_optional_text(self.artifact_ref, "artifact_ref"))
        object.__setattr__(self, "execution_ref", _validate_optional_text(self.execution_ref, "execution_ref"))
        object.__setattr__(self, "unseen_case_ref", _validate_optional_text(
            self.unseen_case_ref, "unseen_case_ref"
        ))
        object.__setattr__(self, "independent_authority_ref", _validate_optional_text(
            self.independent_authority_ref, "independent_authority_ref"
        ))
        object.__setattr__(self, "outcome_ref", _validate_optional_text(self.outcome_ref, "outcome_ref"))
        object.__setattr__(self, "action_ref", _validate_optional_text(self.action_ref, "action_ref"))
        normalized_revision = _validate_optional_non_negative_int(self.revision, "revision")
        if isinstance(self.claim, SkillCandidate):
            if normalized_revision is not None and normalized_revision != self.claim.revision:
                raise ValueError("revision must match claim.revision for SkillCandidate claims")
            normalized_revision = self.claim.revision
        object.__setattr__(self, "revision", normalized_revision)
        _parse_timestamp(self.timestamp)
        object.__setattr__(self, "timestamp", _validate_text(self.timestamp, "timestamp"))

        if self.outcome_status is VerificationStatus.VERIFIED:
            if self.evidence_status not in _VERIFIED_EVIDENCE_STATUSES:
                raise ValueError(
                    "VERIFIED outcome requires ACTION_VERIFIED or TOOL_VERIFIED evidence"
                )
            if not self.evidence_refs:
                raise ValueError("VERIFIED outcome must have at least one evidence_ref")

        derived_fingerprint = self._derive_fingerprint()
        if self.evidence_fingerprint is not None and self.evidence_fingerprint != derived_fingerprint:
            raise ValueError("evidence_fingerprint does not match canonical evidence provenance")
        object.__setattr__(self, "evidence_fingerprint", derived_fingerprint)

    def _derive_fingerprint(self) -> Optional[str]:
        if not any((self.artifact_ref, self.execution_ref, self.evidence_refs, self.outcome_ref, self.action_ref)):
            return None
        source = {
            "action_ref": self.action_ref,
            "artifact_ref": self.artifact_ref,
            "evidence_refs": tuple(sorted(self.evidence_refs)),
            "execution_ref": self.execution_ref,
            "outcome_ref": self.outcome_ref,
        }
        payload = _canonical_json(source).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @property
    def claim_hash(self) -> str:
        return _claim_hash(self.claim)

    @property
    def claim_revision(self) -> int:
        if self.revision is not None:
            return self.revision
        if isinstance(self.claim, SkillCandidate):
            return self.claim.revision
        return 0

    @property
    def claim_group_key(self) -> tuple[str, int]:
        return self.claim_hash, self.claim_revision

    @classmethod
    def from_outcome(
        cls,
        *,
        evidence_id: str,
        capability_id: str,
        environment_version: str,
        claim: str | SkillCandidate,
        outcome: Outcome,
        unseen_case: bool,
        independent_verifier_ref: Optional[str],
        timestamp: str,
        evidence_fingerprint: Optional[str] = None,
        artifact_ref: Optional[str] = None,
        execution_ref: Optional[str] = None,
        unseen_case_ref: Optional[str] = None,
        independent_authority_ref: Optional[str] = None,
        revision: Optional[int] = None,
        outcome_ref: Optional[str] = None,
        action_ref: Optional[str] = None,
    ) -> "EvidenceItem":
        """Build evidence directly from an immutable outcome contract."""
        if not isinstance(outcome, Outcome):
            raise TypeError("outcome must be an Outcome")
        if outcome.observation_after is not None:
            if environment_version != outcome.observation_after.environment_version:
                raise ValueError(
                    "environment_version must match outcome.observation_after.environment_version"
                )
            if outcome.environment_id != outcome.observation_after.environment_id:
                raise ValueError(
                    "outcome environment_id must match observation_after.environment_id"
                )
        if outcome_ref is not None and outcome_ref != outcome.outcome_id:
            raise ValueError("outcome_ref must match outcome.outcome_id")
        if action_ref is not None and action_ref != outcome.action_id:
            raise ValueError("action_ref must match outcome.action_id")
        if isinstance(claim, SkillCandidate):
            if revision is not None and revision != claim.revision:
                raise ValueError("revision must match claim.revision for SkillCandidate claims")
            if outcome.action_id not in {step.action_id for step in claim.steps}:
                raise ValueError("outcome.action_id is not bound to the SkillCandidate claim")
        item = cls(
            evidence_id=evidence_id,
            capability_id=capability_id,
            environment_id=outcome.environment_id,
            environment_version=environment_version,
            claim=claim,
            outcome_status=outcome.verification_status,
            evidence_status=outcome.evidence_status,
            evidence_refs=outcome.evidence_refs,
            unseen_case=unseen_case,
            independent_verifier_ref=independent_verifier_ref,
            timestamp=timestamp,
            evidence_fingerprint=evidence_fingerprint,
            artifact_ref=artifact_ref,
            execution_ref=(execution_ref if execution_ref is not None else outcome.outcome_id),
            unseen_case_ref=unseen_case_ref,
            independent_authority_ref=independent_authority_ref,
            revision=revision,
            outcome_ref=outcome.outcome_id,
            action_ref=outcome.action_id,
        )
        object.__setattr__(item, "_outcome_bound", True)
        return item

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "capability_id": self.capability_id,
            "environment_id": self.environment_id,
            "environment_version": self.environment_version,
            "claim": _claim_to_dict(self.claim),
            "outcome_status": self.outcome_status.value,
            "evidence_status": self.evidence_status.value,
            "evidence_refs": list(self.evidence_refs),
            "unseen_case": self.unseen_case,
            "independent_verifier_ref": self.independent_verifier_ref,
            "timestamp": self.timestamp,
            "evidence_fingerprint": self.evidence_fingerprint,
            "artifact_ref": self.artifact_ref,
            "execution_ref": self.execution_ref,
            "unseen_case_ref": self.unseen_case_ref,
            "independent_authority_ref": self.independent_authority_ref,
            "revision": self.revision,
            "outcome_ref": self.outcome_ref,
            "action_ref": self.action_ref,
            "claim_hash": self.claim_hash,
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True)
class CapabilityRecord:
    """An immutable snapshot of a capability's complete evidence history."""

    capability_id: str
    level: CapabilityLevel
    evidence_count: int
    independent_count: int
    unseen_pass_count: int
    environment_scopes: tuple[tuple[str, str], ...]
    history: tuple[EvidenceItem, ...]
    last_reason: str
    active_claim_hash: Optional[str] = None
    active_revision: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "capability_id", _validate_text(self.capability_id, "capability_id"))
        object.__setattr__(self, "level", CapabilityLevel.validate(self.level))
        object.__setattr__(self, "evidence_count", _validate_non_negative_int(self.evidence_count, "evidence_count"))
        object.__setattr__(self, "independent_count", _validate_non_negative_int(self.independent_count, "independent_count"))
        object.__setattr__(self, "unseen_pass_count", _validate_non_negative_int(self.unseen_pass_count, "unseen_pass_count"))
        if not isinstance(self.environment_scopes, tuple):
            raise TypeError("environment_scopes must be a tuple")
        normalized_scopes: list[tuple[str, str]] = []
        for index, scope in enumerate(self.environment_scopes):
            if not isinstance(scope, tuple) or len(scope) != 2:
                raise TypeError("environment_scopes entries must be (environment_id, environment_version) tuples")
            normalized_scopes.append(
                (
                    _validate_text(scope[0], f"environment_scopes[{index}][0]"),
                    _validate_text(scope[1], f"environment_scopes[{index}][1]"),
                )
            )
        if len(set(normalized_scopes)) != len(normalized_scopes):
            raise ValueError("environment_scopes cannot contain duplicates")
        object.__setattr__(self, "environment_scopes", tuple(normalized_scopes))
        if not isinstance(self.history, tuple):
            raise TypeError("history must be a tuple")
        if any(not isinstance(item, EvidenceItem) for item in self.history):
            raise TypeError("history must contain only EvidenceItem instances")
        if any(item.capability_id != self.capability_id for item in self.history):
            raise ValueError("history evidence must match capability_id")
        evidence_ids = tuple(item.evidence_id for item in self.history)
        if len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("history cannot contain duplicate evidence_id values")
        object.__setattr__(self, "history", tuple(self.history))
        object.__setattr__(self, "last_reason", _validate_text(self.last_reason, "last_reason"))
        object.__setattr__(self, "active_claim_hash", _validate_optional_text(
            self.active_claim_hash, "active_claim_hash"
        ))
        object.__setattr__(self, "active_revision", _validate_optional_non_negative_int(
            self.active_revision, "active_revision"
        ))

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "level": self.level.value,
            "evidence_count": self.evidence_count,
            "independent_count": self.independent_count,
            "unseen_pass_count": self.unseen_pass_count,
            "environment_scopes": [
                {"environment_id": environment_id, "environment_version": environment_version}
                for environment_id, environment_version in self.environment_scopes
            ],
            "history": [item.to_dict() for item in self.history],
            "last_reason": self.last_reason,
            "active_claim_hash": self.active_claim_hash,
            "active_revision": self.active_revision,
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


_VERIFIED_EVIDENCE_STATUSES = frozenset((EvidenceStatus.ACTION_VERIFIED, EvidenceStatus.TOOL_VERIFIED))


class CapabilityEvidenceStore:
    """Append-only evidence store with conservative fail-closed claim gates.

    Only the newest ``(claim canonical hash, revision)`` group is eligible for
    a positive declaration. A qualifying item must be current, independently
    verifier-backed, and have a stable identity. Duplicate fingerprints,
    artifacts, executions, and evidence references are retained in history but
    count at most once.
    """

    def __init__(
        self,
        *,
        max_evidence_age_days: int = DEFAULT_MAX_EVIDENCE_AGE_DAYS,
        now: str | datetime | None = None,
        clock: Callable[[], str | datetime] | None = None,
    ) -> None:
        if isinstance(max_evidence_age_days, bool) or not isinstance(max_evidence_age_days, int):
            raise TypeError("max_evidence_age_days must be int")
        if max_evidence_age_days <= 0:
            raise ValueError("max_evidence_age_days must be positive")
        if now is not None and clock is not None:
            raise ValueError("now and clock cannot both be provided")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable")
        self._max_evidence_age = timedelta(days=max_evidence_age_days)
        self._fixed_now = self._coerce_now(now)
        self._clock = clock
        self._items_by_capability: dict[str, tuple[EvidenceItem, ...]] = {}
        self._evidence_ids: set[str] = set()

    @staticmethod
    def _coerce_now(value: str | datetime | None) -> Optional[datetime]:
        if value is None:
            return None
        if isinstance(value, datetime):
            if value.tzinfo is None:
                raise ValueError("now must include a timezone")
            return value.astimezone(timezone.utc)
        return _parse_timestamp(value, "now")

    def _as_of(self, as_of: str | datetime | None = None) -> datetime:
        if as_of is not None:
            return self._coerce_now(as_of)  # type: ignore[arg-type]
        if self._fixed_now is not None:
            return self._fixed_now
        if self._clock is not None:
            current = self._coerce_now(self._clock())  # type: ignore[arg-type]
            if current is None:
                raise TypeError("clock must return an ISO-8601 timestamp or datetime")
            return current
        return datetime.now(timezone.utc)

    def record(self, item: EvidenceItem) -> CapabilityRecord:
        """Append an evidence item and return a freshly evaluated snapshot."""
        if not isinstance(item, EvidenceItem):
            raise TypeError("item must be an EvidenceItem")
        if item.evidence_id in self._evidence_ids:
            raise ValueError(f"evidence_id already recorded: {item.evidence_id}")
        prior = self._items_by_capability.get(item.capability_id, ())
        self._items_by_capability[item.capability_id] = prior + (item,)
        self._evidence_ids.add(item.evidence_id)
        return self.evaluate(item.capability_id)

    def get(self, capability_id: str) -> Optional[CapabilityRecord]:
        """Return the current snapshot, or ``None`` when no evidence exists."""
        capability_id = _validate_text(capability_id, "capability_id")
        if capability_id not in self._items_by_capability:
            return None
        return self.evaluate(capability_id)

    def evaluate(
        self,
        capability_id: str,
        *,
        as_of: str | datetime | None = None,
    ) -> CapabilityRecord:
        """Evaluate stored evidence without changing its append-only history."""
        capability_id = _validate_text(capability_id, "capability_id")
        history = self._items_by_capability.get(capability_id, ())
        if not history:
            return CapabilityRecord(
                capability_id=capability_id,
                level=CapabilityLevel.UNKNOWN,
                evidence_count=0,
                independent_count=0,
                unseen_pass_count=0,
                environment_scopes=(),
                history=(),
                last_reason="no evidence recorded",
            )

        as_of = self._as_of(as_of)
        active_group = self._active_group(history, as_of)
        group_history = tuple(item for item in history if item.claim_group_key == active_group)
        qualifying = tuple(item for item in group_history if self._is_qualifying_verified(item))
        current = self._unique_current(qualifying, as_of)
        current_failures = tuple(
            item
            for item in group_history
            if self._is_credible_failure(item) and self._is_current(item, as_of)
        )
        scopes = tuple(sorted({(item.environment_id, item.environment_version) for item in current}))
        independent_refs = {
            _normalize_identity(item.independent_verifier_ref)
            for item in current
            if item.independent_verifier_ref is not None
        }
        case_refs = {
            self._case_identity(item)
            for item in current
            if item.unseen_case
        }
        unseen_pass_count = len(case_refs)
        past_qualifying = tuple(
            item for item in qualifying
            if not self._is_future(item, as_of)
        )

        if current_failures:
            level = CapabilityLevel.DEGRADED
            last_reason = "credible current verification failure recorded; capability claim degraded"
        elif past_qualifying and not current:
            level = CapabilityLevel.DEGRADED
            last_reason = "all qualifying evidence expired; capability claim degraded"
        elif self._meets_verified_thresholds(
            current,
            len(independent_refs),
            {item.environment_id for item in current},
            unseen_pass_count,
        ):
            level = CapabilityLevel.VERIFIED
            last_reason = "conservative multi-verifier and generalization thresholds satisfied"
        elif current:
            level = CapabilityLevel.PARTIAL
            last_reason = "qualifying evidence exists but verified thresholds are not yet satisfied"
        elif qualifying and not past_qualifying:
            level = CapabilityLevel.CANDIDATE
            last_reason = "future-dated evidence is retained but cannot be counted"
        else:
            level = CapabilityLevel.CANDIDATE
            last_reason = "evidence recorded but no current qualifying verified evidence"

        return CapabilityRecord(
            capability_id=capability_id,
            level=level,
            evidence_count=len(current),
            independent_count=len(independent_refs),
            unseen_pass_count=unseen_pass_count,
            environment_scopes=scopes,
            history=history,
            last_reason=last_reason,
            active_claim_hash=active_group[0],
            active_revision=active_group[1],
        )

    def can_claim(self, capability_id: str, level: str | CapabilityLevel) -> bool:
        """Return whether current evidence permits declaring ``level``."""
        requested = CapabilityLevel.validate(level)
        actual = self.evaluate(capability_id).level
        if requested is CapabilityLevel.UNKNOWN:
            return actual is CapabilityLevel.UNKNOWN
        if actual is CapabilityLevel.DEGRADED:
            return requested is CapabilityLevel.DEGRADED
        if requested is CapabilityLevel.DEGRADED:
            return False
        claim_rank = {
            CapabilityLevel.UNKNOWN: 0,
            CapabilityLevel.CANDIDATE: 1,
            CapabilityLevel.PARTIAL: 2,
            CapabilityLevel.VERIFIED: 3,
        }
        return claim_rank[actual] >= claim_rank[requested]

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, deterministically ordered JSON-shaped snapshot."""
        capability_ids = sorted(self._items_by_capability)
        return {
            "policy": {
                "min_verified_evidence": MIN_VERIFIED_EVIDENCE,
                "min_independent_verifiers": MIN_INDEPENDENT_VERIFIERS,
                "min_environment_scopes": MIN_ENVIRONMENT_SCOPES,
                "min_unseen_case_passes": MIN_UNSEEN_CASE_PASSES,
                "max_evidence_age_days": self._max_evidence_age.days,
            },
            "records": [self.evaluate(capability_id).to_dict() for capability_id in capability_ids],
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())

    @staticmethod
    def _active_group(
        history: tuple[EvidenceItem, ...], as_of: datetime
    ) -> tuple[str, int]:
        groups: dict[tuple[str, int], list[EvidenceItem]] = {}
        for item in history:
            groups.setdefault(item.claim_group_key, []).append(item)
        eligible = {
            group: items
            for group, items in groups.items()
            if any(not CapabilityEvidenceStore._is_future(item, as_of) for item in items)
        }
        if not eligible:
            eligible = groups
        return max(
            eligible,
            key=lambda group: (
                group[1],
                max(_parse_timestamp(item.timestamp) for item in eligible[group]),
            ),
        )

    @staticmethod
    def _is_future(item: EvidenceItem, as_of: datetime) -> bool:
        return _parse_timestamp(item.timestamp) > as_of

    def _is_current(self, item: EvidenceItem, as_of: datetime) -> bool:
        timestamp = _parse_timestamp(item.timestamp)
        return timestamp <= as_of and not self._is_expired(item, as_of)

    def _is_expired(self, item: EvidenceItem, as_of: datetime) -> bool:
        timestamp = _parse_timestamp(item.timestamp)
        return timestamp <= as_of and as_of - timestamp > self._max_evidence_age

    @staticmethod
    def _artifact_identity(item: EvidenceItem) -> frozenset[str]:
        identities = {_normalize_identity(ref) for ref in item.evidence_refs}
        if item.artifact_ref is not None:
            identities.add(_normalize_identity(item.artifact_ref))
        return frozenset(identities)

    @staticmethod
    def _case_identity(item: EvidenceItem) -> str:
        return _normalize_identity(
            item.unseen_case_ref
            or item.execution_ref
            or item.artifact_ref
            or item.evidence_fingerprint
            or item.evidence_id
        )

    def _unique_current(
        self,
        evidence: tuple[EvidenceItem, ...],
        as_of: datetime,
    ) -> tuple[EvidenceItem, ...]:
        """Count each evidence fingerprint, artifact, execution, and ref once."""
        selected: list[EvidenceItem] = []
        seen_fingerprints: set[str] = set()
        seen_artifacts: set[str] = set()
        seen_executions: set[str] = set()
        seen_outcomes: set[str] = set()
        for item in evidence:
            if not self._is_current(item, as_of):
                continue
            fingerprint = _normalize_identity(item.evidence_fingerprint)
            if not fingerprint or fingerprint in seen_fingerprints:
                continue
            artifacts = self._artifact_identity(item)
            executions = (
                {_normalize_identity(item.execution_ref)}
                if item.execution_ref is not None
                else set()
            )
            outcomes = {_normalize_identity(item.outcome_ref)}
            if (
                artifacts & seen_artifacts
                or executions & seen_executions
                or outcomes & seen_outcomes
            ):
                continue
            selected.append(item)
            seen_fingerprints.add(fingerprint)
            seen_artifacts.update(artifacts)
            seen_executions.update(executions)
            seen_outcomes.update(outcomes)
        return tuple(selected)

    @staticmethod
    def _has_provenance_binding(item: EvidenceItem) -> bool:
        """Require a contract-derived claim-to-outcome/action/evidence association."""
        if not item._outcome_bound or not item.evidence_refs or not item.outcome_ref or not item.action_ref:
            return False
        if isinstance(item.claim, SkillCandidate):
            if item.claim_revision != item.claim.revision:
                return False
            action_ids = {_normalize_identity(step.action_id) for step in item.claim.steps}
            if _normalize_identity(item.action_ref) not in action_ids:
                return False
        return True

    @staticmethod
    def _is_qualifying_verified(item: EvidenceItem) -> bool:
        return (
            item.outcome_status is VerificationStatus.VERIFIED
            and item.evidence_status in _VERIFIED_EVIDENCE_STATUSES
            and bool(item.evidence_fingerprint)
            and CapabilityEvidenceStore._has_provenance_binding(item)
            and CapabilityEvidenceStore._has_independent_verifier(item)
        )

    @staticmethod
    def _is_credible_failure(item: EvidenceItem) -> bool:
        return (
            item.outcome_status is VerificationStatus.FAILED
            and item.evidence_status in _VERIFIED_EVIDENCE_STATUSES
            and bool(item.evidence_fingerprint)
            and CapabilityEvidenceStore._has_provenance_binding(item)
            and CapabilityEvidenceStore._has_independent_verifier(item)
        )

    @staticmethod
    def _has_independent_verifier(item: EvidenceItem) -> bool:
        verifier = item.independent_verifier_ref
        if verifier is None or not verifier.strip():
            return False
        normalized_verifier = _normalize_identity(verifier)
        authority = item.independent_authority_ref
        normalized_authority = (
            _normalize_identity(authority) if authority is not None else None
        )
        strict_verifier = _VERIFIER_REFERENCE_PATTERN.fullmatch(normalized_verifier) is not None
        authority_backed = (
            normalized_authority is not None
            and _AUTHORITY_REFERENCE_PATTERN.fullmatch(normalized_authority) is not None
            and _REFERENCE_PATTERN.fullmatch(normalized_verifier) is not None
        )
        if isinstance(item.claim, SkillCandidate):
            if (
                normalized_authority is None
                or _AUTHORITY_REFERENCE_PATTERN.fullmatch(normalized_authority) is None
            ):
                return False
        if not strict_verifier and not authority_backed:
            return False
        verifier_subject = _identity_subject(normalized_verifier)
        authority_subject = (
            _identity_subject(normalized_authority)
            if normalized_authority is not None
            else None
        )
        if authority_subject is not None and verifier_subject == authority_subject:
            return False
        if isinstance(item.claim, SkillCandidate):
            generated_by = _identity_subject(item.claim.generated_by)
            if generated_by in (verifier_subject, authority_subject):
                return False
        return True

    @staticmethod
    def _meets_verified_thresholds(
        evidence: tuple[EvidenceItem, ...],
        independent_count: int,
        environment_ids: set[str],
        unseen_pass_count: int,
    ) -> bool:
        return (
            len(evidence) >= MIN_VERIFIED_EVIDENCE
            and independent_count >= MIN_INDEPENDENT_VERIFIERS
            and (
                len(environment_ids) >= MIN_ENVIRONMENT_SCOPES
                or unseen_pass_count >= MIN_UNSEEN_CASE_PASSES
            )
        )


__all__ = [
    "DEFAULT_MAX_EVIDENCE_AGE_DAYS",
    "MIN_ENVIRONMENT_SCOPES",
    "MIN_INDEPENDENT_VERIFIERS",
    "MIN_UNSEEN_CASE_PASSES",
    "MIN_VERIFIED_EVIDENCE",
    "CapabilityEvidenceStore",
    "CapabilityLevel",
    "CapabilityRecord",
    "EvidenceItem",
]
