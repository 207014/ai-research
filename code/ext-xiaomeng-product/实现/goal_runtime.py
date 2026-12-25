"""Environment-independent goal lifecycle state management.

This module stores candidate goals and their explicit lifecycle state only.  It
never executes actions, observes an environment, or performs any I/O.
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from types import MappingProxyType
from typing import Any, Optional

from cognitive_contracts import Goal, Observation, Outcome, VerificationStatus


class GoalRuntimeStatus(str, Enum):
    """Explicit states for a goal candidate and its controlled lifecycle."""

    PROPOSED = "PROPOSED"
    VALIDATING = "VALIDATING"
    ACCEPTED = "ACCEPTED"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    FAILED = "FAILED"
    ABANDONED = "ABANDONED"
    EXPIRED = "EXPIRED"
    PAUSED = "PAUSED"

    @classmethod
    def validate(cls, value: Any) -> "GoalRuntimeStatus":
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(
                f"status must be a GoalRuntimeStatus or string, got {type(value).__name__}"
            )
        try:
            return cls(value)
        except ValueError as exc:
            raise ValueError(f"Unknown GoalRuntimeStatus: {value}") from exc


_ALLOWED_TRANSITIONS: dict[GoalRuntimeStatus, frozenset[GoalRuntimeStatus]] = {
    GoalRuntimeStatus.PROPOSED: frozenset(
        (GoalRuntimeStatus.VALIDATING, GoalRuntimeStatus.NEEDS_CLARIFICATION, GoalRuntimeStatus.BLOCKED)
    ),
    GoalRuntimeStatus.VALIDATING: frozenset(
        (GoalRuntimeStatus.ACCEPTED, GoalRuntimeStatus.NEEDS_CLARIFICATION, GoalRuntimeStatus.BLOCKED)
    ),
    GoalRuntimeStatus.ACCEPTED: frozenset(
        (GoalRuntimeStatus.PLANNING, GoalRuntimeStatus.BLOCKED)
    ),
    GoalRuntimeStatus.PLANNING: frozenset(
        (GoalRuntimeStatus.EXECUTING, GoalRuntimeStatus.BLOCKED)
    ),
    GoalRuntimeStatus.EXECUTING: frozenset(
        (
            GoalRuntimeStatus.VERIFYING,
            GoalRuntimeStatus.PAUSED,
            GoalRuntimeStatus.FAILED,
            GoalRuntimeStatus.ABANDONED,
        )
    ),
    GoalRuntimeStatus.VERIFYING: frozenset(
        (
            GoalRuntimeStatus.COMPLETED,
            GoalRuntimeStatus.FAILED,
            GoalRuntimeStatus.NEEDS_CLARIFICATION,
        )
    ),
    GoalRuntimeStatus.PAUSED: frozenset((GoalRuntimeStatus.EXECUTING, GoalRuntimeStatus.ABANDONED)),
    GoalRuntimeStatus.COMPLETED: frozenset(),
    GoalRuntimeStatus.BLOCKED: frozenset(),
    GoalRuntimeStatus.NEEDS_CLARIFICATION: frozenset(),
    GoalRuntimeStatus.FAILED: frozenset(),
    GoalRuntimeStatus.ABANDONED: frozenset(),
    GoalRuntimeStatus.EXPIRED: frozenset(),
}

_TERMINAL_STATUSES = frozenset(
    (
        GoalRuntimeStatus.COMPLETED,
        GoalRuntimeStatus.BLOCKED,
        GoalRuntimeStatus.NEEDS_CLARIFICATION,
        GoalRuntimeStatus.FAILED,
        GoalRuntimeStatus.ABANDONED,
        GoalRuntimeStatus.EXPIRED,
    )
)
_ACTIVE_STATUSES = frozenset(
    status for status in GoalRuntimeStatus if status not in _TERMINAL_STATUSES
)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} cannot be empty")
    return value


def _optional_text(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    return _text(value, name)


def _finite_progress(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"progress must be a finite number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"progress must be finite, got {value}")
    if not 0.0 <= numeric <= 1.0:
        raise ValueError(f"progress must be between 0 and 1, got {value}")
    return numeric


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} cannot be negative, got {value}")
    return value


def _thaw(value: Any) -> Any:
    """Return a fresh JSON-shaped value for a public serialization result."""
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_thaw(item) for item in value]
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _freeze_json(value: Any, path: str = "value") -> Any:
    """Freeze a JSON-shaped reference without retaining caller-owned data."""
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
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        )
    raise TypeError(
        f"{path} contains non-JSON-compatible type: {type(value).__name__}"
    )


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _thaw(value),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _fingerprint(value: Any) -> str:
    """Return a stable, non-content audit identifier."""
    if isinstance(value, str):
        payload = value
    else:
        payload = _canonical_json(value)
    return sha256(payload.encode("utf-8")).hexdigest()


def _reason_metadata(reason: str) -> dict[str, Any]:
    """Keep audit events bounded without copying user-provided prose."""
    return {
        "reason_fingerprint": _fingerprint(reason),
        "reason_length": len(reason),
    }


@dataclass(frozen=True)
class _ReferenceValues:
    action_ids: frozenset[str]
    environment_ids: frozenset[str]
    pairs: frozenset[tuple[str, str]]
    triples: frozenset[tuple[str, str, str]]

    @classmethod
    def empty(cls) -> "_ReferenceValues":
        return cls(frozenset(), frozenset(), frozenset(), frozenset())

    def merge(self, other: "_ReferenceValues") -> "_ReferenceValues":
        return _ReferenceValues(
            action_ids=self.action_ids | other.action_ids,
            environment_ids=self.environment_ids | other.environment_ids,
            pairs=self.pairs | other.pairs,
            triples=self.triples | other.triples,
        )


def _reference_values(value: Any) -> _ReferenceValues:
    """Extract explicit action/environment pairs and version triples."""
    action_ids: set[str] = set()
    environment_ids: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    triples: set[tuple[str, str, str]] = set()

    def add_binding(action: Any, environment: Any, version: Any) -> None:
        if not isinstance(action, str) or not action.strip():
            return
        if not isinstance(environment, str) or not environment.strip():
            return
        action_ids.add(action)
        environment_ids.add(environment)
        pairs.add((action, environment))
        if isinstance(version, str) and version.strip():
            triples.add((action, environment, version))

    def visit(node: Any, inherited_environment: Optional[str] = None) -> None:
        if isinstance(node, Mapping):
            raw_environment = node.get("environment_id", inherited_environment)
            environment = (
                raw_environment
                if isinstance(raw_environment, str) and raw_environment.strip()
                else None
            )
            raw_version = node.get("environment_version")
            if environment is not None:
                environment_ids.add(environment)
            add_binding(node.get("action_id"), environment, raw_version)

            operation_ref = node.get("operation_ref")
            if isinstance(operation_ref, str) and operation_ref.strip():
                add_binding(operation_ref, environment, raw_version)
            elif isinstance(operation_ref, Mapping):
                add_binding(
                    operation_ref.get("action_id", operation_ref.get("id")),
                    operation_ref.get("environment_id", environment),
                    operation_ref.get("environment_version", raw_version),
                )

            for key, child in node.items():
                if key != "operation_ref":
                    visit(child, environment)
        elif isinstance(node, (tuple, list)):
            for child in node:
                visit(child, inherited_environment)

    visit(value)
    return _ReferenceValues(
        action_ids=frozenset(action_ids),
        environment_ids=frozenset(environment_ids),
        pairs=frozenset(pairs),
        triples=frozenset(triples),
    )


def _reference_tokens(value: Any) -> frozenset[str]:
    """Return exact identities for a JSON-shaped success reference."""
    tokens: set[str] = {_canonical_json(value)}
    if isinstance(value, str):
        tokens.update(
            {
                value,
                f"success:{value}",
                f"success_ref:{value}",
                f"criterion:{value}",
                f"desired_state:{value}",
            }
        )
    return frozenset(tokens)


def _goal_success_tokens(goal: Goal) -> frozenset[str]:
    """Index complete values rooted only in success criteria or desired state."""
    tokens: set[str] = set()

    def visit(node: Any) -> None:
        tokens.update(_reference_tokens(node))
        if isinstance(node, Mapping):
            for child in node.values():
                visit(child)
        elif isinstance(node, (tuple, list)):
            for child in node:
                visit(child)

    visit(goal.success_criteria)
    visit(goal.desired_state)
    return frozenset(tokens)


def _evidence_action_matches(evidence_refs: Any, action_id: str) -> bool:
    """Require an exact action identity in evidence; prose cannot substitute."""
    if not isinstance(evidence_refs, (tuple, list)):
        return False
    accepted = {
        action_id,
        f"action:{action_id}",
        f"action_id:{action_id}",
        f"action_id={action_id}",
    }
    return any(isinstance(ref, str) and ref in accepted for ref in evidence_refs)


def _evidence_success_matches(
    evidence_refs: Any,
    goal: Goal,
    binding: ActionBinding,
) -> bool:
    if not isinstance(evidence_refs, (tuple, list)):
        return False
    allowed = set(_goal_success_tokens(goal))
    if binding.success_refs:
        allowed &= {
            token
            for success_ref in binding.success_refs
            for token in _reference_tokens(success_ref)
        }
    return any(isinstance(ref, str) and ref in allowed for ref in evidence_refs)


@dataclass(frozen=True)
class GoalRecord:
    """Immutable current state for one submitted Goal."""

    goal: Goal
    status: GoalRuntimeStatus
    progress: float
    attempts: int
    last_reason: str
    parent_goal_id: Optional[str]
    revision: int

    def __post_init__(self) -> None:
        if not isinstance(self.goal, Goal):
            raise TypeError(f"goal must be a Goal, got {type(self.goal).__name__}")
        object.__setattr__(self, "status", GoalRuntimeStatus.validate(self.status))
        object.__setattr__(self, "progress", _finite_progress(self.progress))
        object.__setattr__(self, "attempts", _non_negative_int(self.attempts, "attempts"))
        object.__setattr__(self, "last_reason", _text(self.last_reason, "last_reason"))
        parent_goal_id = _optional_text(self.parent_goal_id, "parent_goal_id")
        if parent_goal_id != self.goal.parent_goal_id:
            raise ValueError("parent_goal_id must match goal.parent_goal_id")
        object.__setattr__(self, "parent_goal_id", parent_goal_id)
        object.__setattr__(self, "revision", _non_negative_int(self.revision, "revision"))

    @property
    def goal_id(self) -> str:
        """Convenience identity accessor without duplicating identity state."""
        return self.goal.goal_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal.to_dict(),
            "status": self.status.value,
            "progress": self.progress,
            "attempts": self.attempts,
            "last_reason": self.last_reason,
            "parent_goal_id": self.parent_goal_id,
            "revision": self.revision,
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True)
class ActionBinding:
    """Explicit operation, environment, and success references for one goal."""

    goal_id: str
    action_id: str
    environment_id: str
    environment_version: Optional[str] = None
    success_refs: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "goal_id", _text(self.goal_id, "goal_id"))
        object.__setattr__(self, "action_id", _text(self.action_id, "action_id"))
        object.__setattr__(self, "environment_id", _text(self.environment_id, "environment_id"))
        object.__setattr__(
            self,
            "environment_version",
            _optional_text(self.environment_version, "environment_version"),
        )
        if not isinstance(self.success_refs, tuple):
            raise TypeError("success_refs must be a tuple")
        object.__setattr__(
            self,
            "success_refs",
            tuple(_freeze_json(ref, f"success_refs[{index}]") for index, ref in enumerate(self.success_refs)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "action_id": self.action_id,
            "environment_id": self.environment_id,
            "environment_version": self.environment_version,
            "success_refs": _thaw(self.success_refs),
        }


_AUTHORITY_REQUIRED_TARGETS = frozenset(GoalRuntimeStatus)


class GoalRuntime:
    """In-memory goal state machine with bounded attempts and audit events."""

    def __init__(
        self,
        max_attempts: int = 3,
        authority_checker: Optional[Callable[..., bool]] = None,
        authority_ref: Optional[str] = None,
    ) -> None:
        self._max_attempts = _non_negative_int(max_attempts, "max_attempts")
        if self._max_attempts == 0:
            raise ValueError("max_attempts must be positive")
        if authority_checker is not None and not callable(authority_checker):
            raise TypeError("authority_checker must be callable or None")
        self._authority_checker = authority_checker
        self._authority_ref = _optional_text(authority_ref, "authority_ref")
        self._records: dict[str, GoalRecord] = {}
        self._history: dict[str, list[GoalRecord]] = {}
        self._bindings: dict[str, ActionBinding] = {}
        self._audit: list[dict[str, Any]] = []

    @property
    def max_attempts(self) -> int:
        return self._max_attempts

    def submit(self, goal: Goal) -> GoalRecord:
        """Store a candidate as PROPOSED; never infer acceptance or completion."""
        if not isinstance(goal, Goal):
            raise TypeError(f"goal must be a Goal, got {type(goal).__name__}")
        submitted_fingerprint = _fingerprint(goal.to_dict())
        existing = self._records.get(goal.goal_id)
        if existing is not None:
            existing_fingerprint = _fingerprint(existing.goal.to_dict())
            event = {
                "event": "duplicate_submit",
                "goal_id": goal.goal_id,
                "existing_revision": existing.revision,
                "existing_status": existing.status.value,
                "existing_goal_fingerprint": existing_fingerprint,
                "submitted_goal_fingerprint": submitted_fingerprint,
            }
            if submitted_fingerprint != existing_fingerprint:
                event["event"] = "duplicate_submit_conflict"
                self._append_audit(event)
                raise ValueError(
                    f"Conflicting duplicate goal_id: {goal.goal_id}"
                )
            self._append_audit(event)
            return existing

        record = GoalRecord(
            goal=goal,
            status=GoalRuntimeStatus.PROPOSED,
            progress=0.0,
            attempts=0,
            last_reason="submitted as candidate",
            parent_goal_id=goal.parent_goal_id,
            revision=0,
        )
        self._records[goal.goal_id] = record
        self._history[goal.goal_id] = [record]
        self._append_audit(
            {
                "event": "submit",
                "goal_id": goal.goal_id,
                "status": record.status.value,
                "revision": record.revision,
                "goal_fingerprint": submitted_fingerprint,
            }
        )
        return record

    def transition(
        self,
        goal_id: str,
        new_status: GoalRuntimeStatus | str,
        reason: str,
        *,
        authority_ref: Optional[str] = None,
        authority_checker: Optional[Callable[..., bool]] = None,
    ) -> GoalRecord:
        """Apply one explicitly allowed lifecycle transition with authorization."""
        record = self._get_record(goal_id)
        target = GoalRuntimeStatus.validate(new_status)
        reason = _text(reason, "reason")

        if target is GoalRuntimeStatus.COMPLETED:
            raise ValueError("COMPLETED requires complete_from_outcome with verified evidence")
        if target not in _ALLOWED_TRANSITIONS[record.status]:
            raise ValueError(
                f"Invalid transition from {record.status.value} to {target.value}"
            )
        attempts = record.attempts
        if target is GoalRuntimeStatus.EXECUTING:
            if attempts >= self._max_attempts:
                raise ValueError(
                    f"attempts limit reached ({self._max_attempts}) for goal {record.goal_id}"
                )
            attempts += 1
        self._authorize(record, target, authority_ref, authority_checker)
        updated = GoalRecord(
            goal=record.goal,
            status=target,
            progress=record.progress,
            attempts=attempts,
            last_reason=reason,
            parent_goal_id=record.parent_goal_id,
            revision=record.revision + 1,
        )
        self._store_record(updated)
        self._append_audit(
            {
                "event": "transition",
                "goal_id": record.goal_id,
                "from_status": record.status.value,
                "to_status": target.value,
                "revision": updated.revision,
                **_reason_metadata(reason),
            }
        )
        return updated

    def update_progress(self, goal_id: str, progress: float, reason: str) -> GoalRecord:
        """Update progress monotonically without changing lifecycle state."""
        record = self._get_record(goal_id)
        value = _finite_progress(progress)
        reason = _text(reason, "reason")
        if record.status in _TERMINAL_STATUSES:
            raise ValueError(f"Cannot update progress in terminal status {record.status.value}")
        if record.status is GoalRuntimeStatus.PAUSED:
            raise ValueError("Cannot update progress while goal is PAUSED")
        if value < record.progress:
            raise ValueError(
                f"progress cannot decrease from {record.progress} to {value}"
            )
        updated = GoalRecord(
            goal=record.goal,
            status=record.status,
            progress=value,
            attempts=record.attempts,
            last_reason=reason,
            parent_goal_id=record.parent_goal_id,
            revision=record.revision + 1,
        )
        self._store_record(updated)
        self._append_audit(
            {
                "event": "progress",
                "goal_id": record.goal_id,
                "from_progress": record.progress,
                "to_progress": value,
                "revision": updated.revision,
                **_reason_metadata(reason),
            }
        )
        return updated

    def get(self, goal_id: str) -> GoalRecord:
        goal_id = _text(goal_id, "goal_id")
        try:
            return self._records[goal_id]
        except KeyError as exc:
            raise KeyError(f"Unknown goal_id: {goal_id}") from exc

    def history(self, goal_id: str) -> tuple[GoalRecord, ...]:
        """Return immutable historical snapshots, including the current record."""
        goal_id = _text(goal_id, "goal_id")
        try:
            return tuple(self._history[goal_id])
        except KeyError as exc:
            raise KeyError(f"Unknown goal_id: {goal_id}") from exc

    def bind_action(
        self,
        goal_id: str,
        action_id: str,
        environment_id: str,
        environment_version: Optional[str] = None,
        success_refs: tuple[Any, ...] = (),
    ) -> ActionBinding:
        """Register the sole auditable action/environment/success binding."""
        record = self._get_record(goal_id)
        binding = ActionBinding(
            goal_id,
            action_id,
            environment_id,
            environment_version,
            success_refs,
        )
        goal_refs = self._goal_references(record.goal)
        completion_refs = self._completion_references(record.goal)
        if not self._binding_matches_goal(binding, goal_refs):
            raise ValueError(
                "action/environment binding is absent from goal success_criteria or desired_state"
            )
        if environment_version is not None and (
            action_id,
            environment_id,
            environment_version,
        ) not in completion_refs.triples:
            raise ValueError(
                "environment_version binding is absent from goal success_criteria or desired_state"
            )
        if not success_refs:
            raise ValueError("success_refs cannot be empty")
        goal_tokens = _goal_success_tokens(record.goal)
        if any(
            not set(_reference_tokens(success_ref)) & goal_tokens
            for success_ref in binding.success_refs
        ):
            raise ValueError(
                "success_refs must reference success_criteria or desired_state"
            )
        existing = self._bindings.get(record.goal_id)
        if existing is not None and existing != binding:
            self._append_audit(
                {
                    "event": "bind_action_conflict",
                    "goal_id": record.goal_id,
                    "existing_binding_fingerprint": _fingerprint(existing.to_dict()),
                    "submitted_binding_fingerprint": _fingerprint(binding.to_dict()),
                }
            )
            raise ValueError(f"Conflicting action binding for goal_id: {record.goal_id}")
        self._bindings[record.goal_id] = binding
        self._append_audit(
            {
                "event": "bind_action",
                "goal_id": record.goal_id,
                "action_id": binding.action_id,
                "environment_id": binding.environment_id,
                "environment_version": binding.environment_version,
                "success_refs_fingerprint": _fingerprint(binding.success_refs),
            }
        )
        return binding

    def active(self) -> tuple[GoalRecord, ...]:
        """Return active records in deterministic submission order."""
        return tuple(record for record in self._records.values() if record.status in _ACTIVE_STATUSES)

    def _store_record(self, record: GoalRecord) -> None:
        self._records[record.goal_id] = record
        self._history.setdefault(record.goal_id, []).append(record)

    def _goal_references(self, goal: Goal) -> _ReferenceValues:
        """Collect explicit operation references from all goal governance fields."""
        return (
            _reference_values(goal.success_criteria)
            .merge(_reference_values(goal.desired_state))
            .merge(_reference_values(goal.constraints))
        )

    def _completion_references(self, goal: Goal) -> _ReferenceValues:
        """Require success/desired state to carry the completion binding."""
        return _reference_values(goal.success_criteria).merge(
            _reference_values(goal.desired_state)
        )

    @staticmethod
    def _binding_matches_goal(binding: ActionBinding, refs: _ReferenceValues) -> bool:
        pair = (binding.action_id, binding.environment_id)
        if pair not in refs.pairs:
            return False
        versions = {
            version
            for action, environment, version in refs.triples
            if (action, environment) == pair
        }
        if versions and binding.environment_version not in versions:
            return False
        return True

    def _authorize(
        self,
        record: GoalRecord,
        target: GoalRuntimeStatus,
        authority_ref: Optional[str],
        authority_checker: Optional[Callable[..., bool]] = None,
    ) -> None:
        if target not in _AUTHORITY_REQUIRED_TARGETS:
            return
        supplied = _optional_text(authority_ref, "authority_ref")
        if supplied is None:
            supplied = self._authority_ref
        checker = authority_checker if authority_checker is not None else self._authority_checker
        if checker is not None:
            try:
                signature = inspect.signature(checker)
                if len(signature.parameters) >= 3:
                    allowed = checker(record.goal_id, target, supplied)
                elif len(signature.parameters) == 2:
                    allowed = checker(record.goal_id, target)
                else:
                    allowed = checker(supplied)
            except (TypeError, ValueError) as exc:
                raise PermissionError("authority_checker rejected the transition") from exc
            if allowed is not True:
                self._append_audit(
                    {
                        "event": "authority_denied",
                        "goal_id": record.goal_id,
                        "from_status": record.status.value,
                        "to_status": target.value,
                    }
                )
                raise PermissionError(
                    f"authority denied transition to {target.value} for goal {record.goal_id}"
                )
            return
        if self._authority_ref is not None and supplied == self._authority_ref:
            return
        self._append_audit(
            {
                "event": "authority_denied",
                "goal_id": record.goal_id,
                "from_status": record.status.value,
                "to_status": target.value,
            }
        )
        raise PermissionError(
            f"authority required for transition to {target.value}; provide an authorized authority_ref"
        )

    def complete_from_outcome(
        self,
        goal_id: str,
        outcome: Outcome,
        *,
        authority_ref: Optional[str] = None,
        authority_checker: Optional[Callable[..., bool]] = None,
    ) -> GoalRecord:
        """Apply an outcome only after explicit goal/action/environment association."""
        record = self._get_record(goal_id)
        if not isinstance(outcome, Outcome):
            raise TypeError(f"outcome must be an Outcome, got {type(outcome).__name__}")
        if record.status is not GoalRuntimeStatus.VERIFYING:
            raise ValueError(
                f"complete_from_outcome requires VERIFYING, got {record.status.value}"
            )
        outcome_id = _text(getattr(outcome, "outcome_id", None), "outcome.outcome_id")
        outcome_goal_id = getattr(outcome, "goal_id", None)
        if outcome_goal_id is not None and outcome_goal_id != record.goal_id:
            raise ValueError("outcome goal_id does not match requested goal_id")
        binding = self._bindings.get(record.goal_id)
        if binding is None:
            raise ValueError("goal has no explicit action/environment binding")
        completion_refs = self._completion_references(record.goal)
        if not self._binding_matches_goal(binding, completion_refs):
            raise ValueError(
                "goal binding is not verifiable from success_criteria or desired_state"
            )
        outcome_environment = getattr(outcome, "environment_id", None)
        if outcome_environment != binding.environment_id:
            raise ValueError("outcome environment_id does not match goal binding")
        outcome_action = getattr(outcome, "action_id", None)
        if outcome_action != binding.action_id:
            raise ValueError("outcome action_id does not match goal binding")
        outcome_evidence_refs = getattr(outcome, "evidence_refs", ())
        verification_status = VerificationStatus.validate(
            getattr(outcome, "verification_status", None)
        )
        evidence_status = getattr(
            getattr(outcome, "evidence_status", None),
            "value",
            getattr(outcome, "evidence_status", None),
        )
        verified_evidence = evidence_status in {"ACTION_VERIFIED", "TOOL_VERIFIED"}
        if verification_status is VerificationStatus.VERIFIED:
            # A VERIFIED claim is fail-closed: malformed or unrelated evidence
            # must be rejected instead of being downgraded to clarification.
            if getattr(outcome, "terminal", False) is not True:
                raise ValueError("VERIFIED outcome must be terminal")
            if not verified_evidence:
                raise ValueError(
                    "VERIFIED outcome requires ACTION_VERIFIED or TOOL_VERIFIED evidence"
                )
            if not isinstance(outcome_evidence_refs, (tuple, list)) or not outcome_evidence_refs:
                raise ValueError("VERIFIED outcome must have evidence_refs")
            if not _evidence_action_matches(outcome_evidence_refs, binding.action_id):
                raise ValueError("evidence_refs do not contain the bound action_id")
            if not _evidence_success_matches(
                outcome_evidence_refs, record.goal, binding
            ):
                raise ValueError(
                    "evidence_refs do not contain a bound success reference"
                )
            observation_after = getattr(outcome, "observation_after", None)
            if not isinstance(observation_after, Observation):
                raise ValueError("VERIFIED outcome must have an Observation")
            if observation_after.environment_id != binding.environment_id:
                raise ValueError("outcome observation environment_id does not match goal binding")
            if (
                binding.environment_version is not None
                and observation_after.environment_version != binding.environment_version
            ):
                raise ValueError("outcome environment_version does not match goal binding")
            self._authorize(
                record,
                GoalRuntimeStatus.COMPLETED,
                authority_ref,
                authority_checker,
            )
            updated = GoalRecord(
                goal=record.goal,
                status=GoalRuntimeStatus.COMPLETED,
                progress=1.0,
                attempts=record.attempts,
                last_reason=_text(getattr(outcome, "reason", None), "outcome.reason"),
                parent_goal_id=record.parent_goal_id,
                revision=record.revision + 1,
            )
            self._store_record(updated)
            self._append_audit(
                {
                    "event": "complete_from_outcome",
                    "goal_id": record.goal_id,
                    "outcome_id": outcome_id,
                    "verification_status": verification_status.value,
                    "evidence_status": evidence_status,
                    "to_status": updated.status.value,
                    "revision": updated.revision,
                }
            )
            return updated

        if verification_status is VerificationStatus.FAILED:
            target = GoalRuntimeStatus.FAILED
        else:
            target = GoalRuntimeStatus.NEEDS_CLARIFICATION
        return self._transition_from_outcome(
            record,
            target,
            outcome,
            verification_status,
            evidence_status,
            authority_ref,
            authority_checker,
        )

    def pause(
        self,
        goal_id: str,
        reason: str = "paused",
        *,
        authority_ref: Optional[str] = None,
        authority_checker: Optional[Callable[..., bool]] = None,
    ) -> GoalRecord:
        return self.transition(
            goal_id,
            GoalRuntimeStatus.PAUSED,
            reason,
            authority_ref=authority_ref,
            authority_checker=authority_checker,
        )

    def resume(
        self,
        goal_id: str,
        reason: str = "resumed",
        *,
        authority_ref: Optional[str] = None,
        authority_checker: Optional[Callable[..., bool]] = None,
    ) -> GoalRecord:
        return self.transition(
            goal_id,
            GoalRuntimeStatus.EXECUTING,
            reason,
            authority_ref=authority_ref,
            authority_checker=authority_checker,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_attempts": self._max_attempts,
            "records": {
                goal_id: record.to_dict() for goal_id, record in self._records.items()
            },
            "history": {
                goal_id: [record.to_dict() for record in records]
                for goal_id, records in self._history.items()
            },
            "bindings": {
                goal_id: binding.to_dict()
                for goal_id, binding in self._bindings.items()
            },
            "audit": [_thaw(event) for event in self._audit],
        }

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())

    def _get_record(self, goal_id: str) -> GoalRecord:
        return self.get(goal_id)

    def _transition_from_outcome(
        self,
        record: GoalRecord,
        target: GoalRuntimeStatus,
        outcome: Outcome,
        verification_status: VerificationStatus,
        evidence_status: Any,
        authority_ref: Optional[str],
        authority_checker: Optional[Callable[..., bool]] = None,
    ) -> GoalRecord:
        reason = _text(getattr(outcome, "reason", None), "outcome.reason")
        self._authorize(record, target, authority_ref, authority_checker)
        updated = GoalRecord(
            goal=record.goal,
            status=target,
            progress=record.progress,
            attempts=record.attempts,
            last_reason=reason,
            parent_goal_id=record.parent_goal_id,
            revision=record.revision + 1,
        )
        self._store_record(updated)
        self._append_audit(
            {
                "event": "complete_from_outcome",
                "goal_id": record.goal_id,
                "outcome_id": _text(
                    getattr(outcome, "outcome_id", None), "outcome.outcome_id"
                ),
                "verification_status": verification_status.value,
                "evidence_status": evidence_status,
                "to_status": updated.status.value,
                "revision": updated.revision,
                **_reason_metadata(reason),
            }
        )
        return updated

    def _append_audit(self, event: dict[str, Any]) -> None:
        event_with_sequence = {"sequence": len(self._audit), **event}
        self._audit.append(event_with_sequence)
