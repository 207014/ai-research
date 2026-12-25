"""Fail-closed, environment-independent recovery recommendations.

This module only classifies failure data and records recommendations. It does
not import executors, access an environment, or perform a recovery action.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, TypeVar

from cognitive_contracts import Action, EvidenceStatus, Goal, Outcome, VerificationStatus


class RecoveryAction(str, Enum):
    RETRY = "RETRY"
    REPLAN = "REPLAN"
    CLARIFY = "CLARIFY"
    REQUEST_AUTHORIZATION = "REQUEST_AUTHORIZATION"
    ROLLBACK = "ROLLBACK"
    QUARANTINE = "QUARANTINE"
    ABSTAIN = "ABSTAIN"
    STOP = "STOP"

    @classmethod
    def validate(cls, action: str | "RecoveryAction") -> "RecoveryAction":
        return _coerce_enum(cls, action, "action")


EnumT = TypeVar("EnumT", bound=Enum)


def _coerce_enum(enum_type: type[EnumT], value: Any, name: str) -> EnumT:
    if isinstance(value, enum_type):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a {enum_type.__name__} or string")
    try:
        return enum_type(value)
    except ValueError as exc:
        raise ValueError(f"Unknown {enum_type.__name__}: {value}") from exc


class FailureCode(str, Enum):
    """Closed vocabulary used for failure classification.

    ``details`` is the place for untrusted free text. A reason is classified
    only when its complete normalized value is one of the exact code values or
    one of the explicitly documented exact aliases below.
    """

    TRANSIENT_EXECUTION_ERROR = "transient_execution_error"
    PERMISSION_DENIED = "permission_denied"
    GOAL_AMBIGUOUS = "goal_ambiguous"
    ENVIRONMENT_MISMATCH = "environment_mismatch"
    CONTRACT_MISMATCH = "contract_mismatch"
    SIDE_EFFECT_UNKNOWN = "side_effect_unknown"
    TERMINAL_FAILURE = "terminal_failure"
    PLAN_INVALID = "plan_invalid"
    VERIFIER_UNAVAILABLE = "verifier_unavailable"
    AUTHORIZATION_REQUIRED = "authorization_required"
    ROLLBACK_REQUIRED = "rollback_required"
    IRREVERSIBLE_SIDE_EFFECT_UNKNOWN = "irreversible_side_effect_unknown"

    @classmethod
    def normalize(cls, value: Any) -> "FailureCode | None":
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            return None
        return _FAILURE_CODE_ALIASES.get(_normalize_code(value))

    @classmethod
    def validate(cls, value: str | "FailureCode") -> "FailureCode":
        if not isinstance(value, (str, cls)):
            raise TypeError(f"failure_code must be a {cls.__name__} or string")
        normalized = cls.normalize(value)
        if normalized is None:
            raise ValueError(f"Unknown FailureCode: {value}")
        return normalized


class AuthorizationState(str, Enum):
    AUTHORIZED = "AUTHORIZED"
    NOT_AUTHORIZED = "NOT_AUTHORIZED"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def validate(cls, value: str | "AuthorizationState") -> "AuthorizationState":
        return _coerce_enum(cls, value, "authorization_state")


class SideEffectState(str, Enum):
    """Explicit side-effect state used by the automatic retry safety gate."""

    NONE = "NONE"
    NO_SIDE_EFFECT = "NO_SIDE_EFFECT"
    SAFE_TO_RETRY = "SAFE_TO_RETRY"
    IDEMPOTENT = "IDEMPOTENT"
    UNKNOWN = "UNKNOWN"
    PENDING = "PENDING"
    COMMITTED = "COMMITTED"
    ROLLED_BACK = "ROLLED_BACK"

    @classmethod
    def validate(cls, value: str | "SideEffectState") -> "SideEffectState":
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"side_effect_state must be a {cls.__name__} or string")
        normalized = _normalize_code(value)
        aliases = {
            "none": cls.NONE,
            "no_side_effect": cls.NO_SIDE_EFFECT,
            "no_unknown_side_effect": cls.NO_SIDE_EFFECT,
            "no_unknown_side_effects": cls.NO_SIDE_EFFECT,
            "side_effect_free": cls.NO_SIDE_EFFECT,
            "safe_to_retry": cls.SAFE_TO_RETRY,
            "idempotent": cls.IDEMPOTENT,
            "unknown": cls.UNKNOWN,
            "pending": cls.PENDING,
            "committed": cls.COMMITTED,
            "rolled_back": cls.ROLLED_BACK,
        }
        try:
            return aliases[normalized]
        except KeyError as exc:
            raise ValueError(f"Unknown SideEffectState: {value}") from exc


def _normalize_code(value: str) -> str:
    """Normalize separators only; never search within a reason string."""
    return "_".join(value.casefold().strip().replace("-", " ").split())


_FAILURE_CODE_ALIASES: dict[str, FailureCode] = {
    member.value: member for member in FailureCode
}
_FAILURE_CODE_ALIASES.update(
    {
        "transient_error": FailureCode.TRANSIENT_EXECUTION_ERROR,
        "temporary_failure": FailureCode.TRANSIENT_EXECUTION_ERROR,
        "insufficient_permission": FailureCode.PERMISSION_DENIED,
        "ambiguous_goal": FailureCode.GOAL_AMBIGUOUS,
        "goal_ambiguity": FailureCode.GOAL_AMBIGUOUS,
        "fatal_failure": FailureCode.TERMINAL_FAILURE,
        "precondition_failed": FailureCode.PLAN_INVALID,
        "strategy_exhausted": FailureCode.PLAN_INVALID,
        "rollback_needed": FailureCode.ROLLBACK_REQUIRED,
    }
)


def _validate_text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} cannot be empty")
    return value


def _validate_optional_text(value: Any, name: str) -> str | None:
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
        raise ValueError(f"{name} cannot be negative, got {value}")
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    value = _validate_non_negative_int(value, name)
    if value == 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _freeze_json(value: Any, path: str = "root") -> Any:
    """Return an immutable, independent copy of JSON-compatible data."""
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
                raise TypeError(f"{path} key must be string, got {type(key).__name__}")
            frozen[key] = _freeze_json(item, f"{path}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, f"{path}[{index}]") for index, item in enumerate(value))
    raise TypeError(f"{path} contains non-JSON-compatible type: {type(value).__name__}")


def _freeze_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    return _freeze_json(value, name)


def _freeze_text_tuple(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple")
    return tuple(_validate_text(item, f"{name}[{index}]") for index, item in enumerate(value))


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    if isinstance(value, list):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        _thaw_json(value),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


@dataclass(frozen=True)
class FailureContext:
    operation_id: str
    reason: str | FailureCode
    outcome_status: VerificationStatus
    attempts: int
    max_attempts: int
    reversible: bool
    uncertainty: bool
    goal_id: str
    evidence_refs: tuple[str, ...]
    evidence_status: EvidenceStatus | None = None
    authorization_state: AuthorizationState = AuthorizationState.UNKNOWN
    environment_id: str | None = None
    environment_version: str | None = None
    idempotency_key: str | None = None
    side_effect_state: SideEffectState | str | None = None
    failure_code: FailureCode | str | None = None
    details: str | None = None
    authority_ref: str | None = None
    evidence_ref: str | None = None
    receipt_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "operation_id", _validate_text(self.operation_id, "operation_id"))
        if isinstance(self.reason, FailureCode):
            normalized_reason = self.reason.value
        else:
            normalized_reason = _validate_text(self.reason, "reason")
        object.__setattr__(self, "reason", normalized_reason)
        object.__setattr__(self, "outcome_status", VerificationStatus.validate(self.outcome_status))
        object.__setattr__(self, "attempts", _validate_non_negative_int(self.attempts, "attempts"))
        object.__setattr__(self, "max_attempts", _validate_positive_int(self.max_attempts, "max_attempts"))
        object.__setattr__(self, "reversible", _validate_bool(self.reversible, "reversible"))
        object.__setattr__(self, "uncertainty", _validate_bool(self.uncertainty, "uncertainty"))
        object.__setattr__(self, "goal_id", _validate_text(self.goal_id, "goal_id"))
        object.__setattr__(self, "evidence_refs", _freeze_text_tuple(self.evidence_refs, "evidence_refs"))

        if self.evidence_status is not None:
            object.__setattr__(self, "evidence_status", EvidenceStatus.validate(self.evidence_status))
        object.__setattr__(self, "authorization_state", AuthorizationState.validate(self.authorization_state))

        environment_id = _validate_optional_text(self.environment_id, "environment_id")
        environment_version = _validate_optional_text(self.environment_version, "environment_version")
        object.__setattr__(self, "environment_id", environment_id if environment_id is not None else "UNKNOWN")
        object.__setattr__(self, "environment_version", environment_version if environment_version is not None else "UNKNOWN")
        object.__setattr__(self, "idempotency_key", _validate_optional_text(self.idempotency_key, "idempotency_key"))
        object.__setattr__(self, "authority_ref", _validate_optional_text(self.authority_ref, "authority_ref"))
        object.__setattr__(self, "evidence_ref", _validate_optional_text(self.evidence_ref, "evidence_ref"))
        object.__setattr__(self, "receipt_ref", _validate_optional_text(self.receipt_ref, "receipt_ref"))

        if self.side_effect_state is None:
            side_effect_state = SideEffectState.UNKNOWN
        else:
            side_effect_state = SideEffectState.validate(self.side_effect_state)
        object.__setattr__(self, "side_effect_state", side_effect_state)

        if self.failure_code is not None:
            object.__setattr__(self, "failure_code", FailureCode.validate(self.failure_code))
        object.__setattr__(self, "details", _validate_optional_text(self.details, "details"))

    @classmethod
    def from_contracts(
        cls,
        *,
        operation_id: str,
        reason: str | FailureCode,
        outcome: Outcome,
        attempts: int,
        max_attempts: int,
        action: Action,
        goal: Goal,
        uncertainty: bool,
        authorization_state: AuthorizationState = AuthorizationState.UNKNOWN,
        environment_version: str | None = None,
        idempotency_key: str | None = None,
        authority_ref: str | None = None,
        evidence_ref: str | None = None,
        receipt_ref: str | None = None,
        side_effect_state: SideEffectState | str | None = None,
        details: str | None = None,
    ) -> "FailureContext":
        """Build a data-only context from existing immutable contracts.

        Contract identity or environment mismatches become an explicit failure
        code. No environment is accessed or selected.
        """
        if not isinstance(outcome, Outcome):
            raise TypeError("outcome must be an Outcome")
        if not isinstance(action, Action):
            raise TypeError("action must be an Action")
        if not isinstance(goal, Goal):
            raise TypeError("goal must be a Goal")

        mismatch = (
            outcome.environment_id != action.environment_id
            or outcome.action_id != action.action_id
        )
        failure_code = FailureCode.CONTRACT_MISMATCH if mismatch else FailureCode.normalize(reason)
        normalized_reason = failure_code.value if failure_code is not None else str(reason)
        resolved_environment_version = environment_version
        if resolved_environment_version is None and outcome.observation_after is not None:
            resolved_environment_version = outcome.observation_after.environment_version
        return cls(
            operation_id=operation_id,
            reason=normalized_reason,
            outcome_status=outcome.verification_status,
            attempts=attempts,
            max_attempts=max_attempts,
            reversible=action.reversible,
            uncertainty=uncertainty,
            goal_id=goal.goal_id,
            evidence_refs=outcome.evidence_refs,
            evidence_status=outcome.evidence_status,
            authorization_state=authorization_state,
            environment_id=outcome.environment_id,
            environment_version=resolved_environment_version,
            idempotency_key=idempotency_key,
            authority_ref=authority_ref,
            evidence_ref=evidence_ref,
            receipt_ref=receipt_ref,
            side_effect_state=side_effect_state,
            failure_code=failure_code,
            details=details if details is not None else (None if mismatch else str(reason)),
        )

    def resolved_failure_code(self) -> FailureCode | None:
        """Resolve exact reasons, or an explicit code with an auditable authority reference."""
        reason_code = FailureCode.normalize(self.reason)
        if reason_code is not None:
            if self.failure_code is not None and self.failure_code is not reason_code:
                return None
            return reason_code
        if self.failure_code is not None and self.authority_ref is not None:
            return self.failure_code
        return None

    def to_dict(self) -> dict[str, Any]:
        return _thaw_json(
            {
                "operation_id": self.operation_id,
                "reason": self.reason,
                "outcome_status": self.outcome_status,
                "attempts": self.attempts,
                "max_attempts": self.max_attempts,
                "reversible": self.reversible,
                "uncertainty": self.uncertainty,
                "goal_id": self.goal_id,
                "evidence_refs": self.evidence_refs,
                "evidence_status": self.evidence_status,
                "authorization_state": self.authorization_state,
                "environment_id": self.environment_id,
                "environment_version": self.environment_version,
                "idempotency_key": self.idempotency_key,
                "authority_ref": self.authority_ref,
                "evidence_ref": self.evidence_ref,
                "receipt_ref": self.receipt_ref,
                "side_effect_state": self.side_effect_state,
                "failure_code": self.failure_code,
                "details": self.details,
            }
        )

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True)
class RecoveryRecommendation:
    action: RecoveryAction
    reason: str
    safe: bool
    requires_user: bool
    next_attempt_allowed: bool
    audit: Mapping[str, Any]

    def __post_init__(self) -> None:
        action = RecoveryAction.validate(self.action)
        safe = _validate_bool(self.safe, "safe")
        if action is RecoveryAction.RETRY and safe:
            raise ValueError("RETRY recommendations must not be marked safe")
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "reason", _validate_text(self.reason, "reason"))
        object.__setattr__(self, "safe", safe)
        object.__setattr__(self, "requires_user", _validate_bool(self.requires_user, "requires_user"))
        object.__setattr__(self, "next_attempt_allowed", _validate_bool(self.next_attempt_allowed, "next_attempt_allowed"))
        object.__setattr__(self, "audit", _freeze_mapping(self.audit, "audit"))

    def to_dict(self) -> dict[str, Any]:
        return _thaw_json(
            {
                "action": self.action,
                "reason": self.reason,
                "safe": self.safe,
                "requires_user": self.requires_user,
                "next_attempt_allowed": self.next_attempt_allowed,
                "audit": self.audit,
            }
        )

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True)
class ResetMarker:
    """An append-only audit record for a logical operation reset."""

    operation_id: str
    record_type: str = "reset_marker"
    reset_event: str = "RESET"
    original_operation_id: str | None = None

    def __post_init__(self) -> None:
        operation_id = _validate_text(self.operation_id, "operation_id")
        original_operation_id = self.original_operation_id
        if original_operation_id is None:
            original_operation_id = operation_id
        else:
            original_operation_id = _validate_text(original_operation_id, "original_operation_id")
            if original_operation_id != operation_id:
                raise ValueError("original_operation_id must match operation_id")
        record_type = _validate_text(self.record_type, "record_type")
        reset_event = _validate_text(self.reset_event, "reset_event")
        if record_type != "reset_marker":
            raise ValueError("record_type must be reset_marker")
        if reset_event != "RESET":
            raise ValueError("reset_event must be RESET")
        object.__setattr__(self, "operation_id", operation_id)
        object.__setattr__(self, "record_type", record_type)
        object.__setattr__(self, "reset_event", reset_event)
        object.__setattr__(self, "original_operation_id", original_operation_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_type": self.record_type,
            "operation_id": self.operation_id,
            "original_operation_id": self.original_operation_id,
            "reset_event": self.reset_event,
            "execution_performed": False,
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


HistoryEntry = tuple[FailureContext, RecoveryRecommendation] | ResetMarker


_RETRY_EVIDENCE_STATUSES = frozenset(
    (
        EvidenceStatus.TOOL_VERIFIED,
        EvidenceStatus.ACTION_VERIFIED,
    )
)

_RETRY_SAFE_SIDE_EFFECT_STATES = frozenset(
    (
        SideEffectState.NO_SIDE_EFFECT,
        SideEffectState.SAFE_TO_RETRY,
    )
)


class RecoveryPolicy:
    """Recommend bounded, non-executing recovery steps from failure data."""

    def __init__(self, max_attempts: int = 3) -> None:
        self.max_attempts = _validate_positive_int(max_attempts, "max_attempts")
        self._history: list[HistoryEntry] = []

    @property
    def history(self) -> tuple[HistoryEntry, ...]:
        """Return an immutable chronological snapshot of all audit records."""
        return tuple(self._history)

    def recommend(self, context: FailureContext) -> RecoveryRecommendation:
        if not isinstance(context, FailureContext):
            raise TypeError("context must be a FailureContext")

        limit = min(self.max_attempts, context.max_attempts)
        action, reason, requires_user, safe = self._classify(context, limit)
        next_attempt_allowed = action is RecoveryAction.RETRY
        resolved_code = context.resolved_failure_code()
        audit = {
            "operation_id": context.operation_id,
            "goal_id": context.goal_id,
            "outcome_status": context.outcome_status.value,
            "attempts": context.attempts,
            "context_max_attempts": context.max_attempts,
            "policy_max_attempts": self.max_attempts,
            "effective_max_attempts": limit,
            "evidence_refs": context.evidence_refs,
            "reason": context.reason,
            "failure_code": resolved_code.value if resolved_code is not None else None,
            "details": context.details,
            "evidence_status": (
                context.evidence_status.value if context.evidence_status is not None else "UNKNOWN"
            ),
            "authorization_state": context.authorization_state.value,
            "environment_id": context.environment_id,
            "environment_version": context.environment_version,
            "idempotency_key": context.idempotency_key,
            "authority_ref": context.authority_ref,
            "evidence_ref": context.evidence_ref,
            "receipt_ref": context.receipt_ref,
            "side_effect_state": context.side_effect_state.value,
            "decision": action.value,
            "decision_reason": reason,
            "safe": safe,
            "execution_performed": False,
        }
        return RecoveryRecommendation(
            action=action,
            reason=reason,
            safe=safe,
            requires_user=requires_user,
            next_attempt_allowed=next_attempt_allowed,
            audit=audit,
        )

    def record(self, context: FailureContext) -> tuple[HistoryEntry, ...]:
        """Append a recommendation; prior entries are never replaced."""
        recommendation = self.recommend(context)
        self._history.append((context, recommendation))
        return self.history

    def reset(self, operation_id: str) -> tuple[HistoryEntry, ...]:
        """Append a reset marker without deleting any prior records."""
        operation_id = _validate_text(operation_id, "operation_id")
        self._history.append(ResetMarker(operation_id))
        return self.history

    def query_history(
        self,
        operation_id: str | None = None,
        *,
        include_reset_markers: bool = True,
    ) -> tuple[HistoryEntry, ...]:
        """Query immutable append-only history without mutating it."""
        if operation_id is not None:
            operation_id = _validate_text(operation_id, "operation_id")
        _validate_bool(include_reset_markers, "include_reset_markers")
        entries: list[HistoryEntry] = []
        for entry in self._history:
            if isinstance(entry, ResetMarker):
                if include_reset_markers and (
                    operation_id is None or entry.operation_id == operation_id
                ):
                    entries.append(entry)
            elif operation_id is None or entry[0].operation_id == operation_id:
                entries.append(entry)
        return tuple(entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_attempts": self.max_attempts,
            "history": [
                entry.to_dict()
                if isinstance(entry, ResetMarker)
                else {
                    "record_type": "recommendation",
                    "context": entry[0].to_dict(),
                    "recommendation": entry[1].to_dict(),
                }
                for entry in self._history
            ],
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())

    @staticmethod
    def _classify(
        context: FailureContext,
        limit: int,
    ) -> tuple[RecoveryAction, str, bool, bool]:
        if context.uncertainty:
            return RecoveryAction.ABSTAIN, "uncertainty prevents automatic recovery", True, False
        if context.outcome_status is VerificationStatus.VERIFIED:
            return RecoveryAction.STOP, "verified outcome is not a failure and cannot be retried", True, False
        if context.outcome_status in (
            VerificationStatus.UNVERIFIED,
            VerificationStatus.INCONCLUSIVE,
        ):
            return RecoveryAction.ABSTAIN, "verification is missing or inconclusive", True, False

        code = context.resolved_failure_code()
        if code is None:
            return RecoveryAction.ABSTAIN, "unclassified failure defaults to abstention", True, False
        if code in (FailureCode.ENVIRONMENT_MISMATCH, FailureCode.CONTRACT_MISMATCH):
            return RecoveryAction.STOP, "environment or contract mismatch requires stop", True, False
        if code in (
            FailureCode.IRREVERSIBLE_SIDE_EFFECT_UNKNOWN,
            FailureCode.SIDE_EFFECT_UNKNOWN,
        ):
            return RecoveryAction.STOP, "unknown irreversible side effects require stop", True, False
        if code is FailureCode.GOAL_AMBIGUOUS:
            return RecoveryAction.CLARIFY, "goal ambiguity requires user clarification", True, True
        if code in (FailureCode.AUTHORIZATION_REQUIRED, FailureCode.PERMISSION_DENIED):
            return RecoveryAction.REQUEST_AUTHORIZATION, "authorization is required", True, True
        if code is FailureCode.ROLLBACK_REQUIRED:
            if context.reversible and context.evidence_refs:
                return RecoveryAction.ROLLBACK, "reversible rollback is supported by evidence", True, True
            return RecoveryAction.STOP, "rollback is not safely evidenced", True, False
        if code is FailureCode.TERMINAL_FAILURE:
            return RecoveryAction.STOP, "terminal failure requires stop", True, False
        if code is FailureCode.PLAN_INVALID:
            return RecoveryAction.REPLAN, "the plan requires revision", True, True
        if code is FailureCode.VERIFIER_UNAVAILABLE:
            return RecoveryAction.ABSTAIN, "verifier is unavailable", True, False
        if code is FailureCode.TRANSIENT_EXECUTION_ERROR:
            if not context.reversible:
                return RecoveryAction.STOP, "irreversible operation cannot be retried automatically", True, False
            if context.authorization_state is not AuthorizationState.AUTHORIZED:
                return RecoveryAction.ABSTAIN, "authorization is not confirmed", True, False
            if not context.authority_ref:
                return RecoveryAction.ABSTAIN, "authorization authority is not evidenced", True, False
            if not context.evidence_ref or not context.receipt_ref:
                return RecoveryAction.ABSTAIN, "evidence and receipt references are required", True, False
            if context.evidence_status not in _RETRY_EVIDENCE_STATUSES:
                return RecoveryAction.ABSTAIN, "evidence is insufficient for automatic retry", True, False
            if context.environment_id == "UNKNOWN" or context.environment_version == "UNKNOWN":
                return RecoveryAction.ABSTAIN, "environment identity is unknown", True, False
            if context.side_effect_state not in _RETRY_SAFE_SIDE_EFFECT_STATES:
                return RecoveryAction.STOP, "side-effect state is unknown or unsafe", True, False
            if context.attempts < limit:
                return RecoveryAction.RETRY, "bounded authorized reversible transient failure; retry may only be requested", False, False
            return RecoveryAction.STOP, "retry limit reached for transient failure", True, False
        return RecoveryAction.ABSTAIN, "unclassified failure defaults to abstention", True, False


__all__ = [
    "RecoveryAction",
    "FailureCode",
    "EvidenceStatus",
    "AuthorizationState",
    "SideEffectState",
    "FailureContext",
    "RecoveryRecommendation",
    "ResetMarker",
    "RecoveryPolicy",
]
