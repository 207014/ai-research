"""Environment-independent, immutable cognitive contracts.

This module contains only data validation and serialization.  It has no
knowledge of files, games, screens, devices, or any other concrete
environment.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Optional, TypeVar


class EvidenceStatus(str, Enum):
    OBSERVED = "OBSERVED"
    INFERRED = "INFERRED"
    MODEL_PROPOSED = "MODEL_PROPOSED"
    SIM_ONLY = "SIM_ONLY"
    TOOL_VERIFIED = "TOOL_VERIFIED"
    ACTION_VERIFIED = "ACTION_VERIFIED"
    INCONCLUSIVE = "INCONCLUSIVE"
    QUARANTINED = "QUARANTINED"

    @classmethod
    def validate(cls, status: str | "EvidenceStatus") -> "EvidenceStatus":
        return _coerce_enum(cls, status, "evidence_status")


class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    INCONCLUSIVE = "INCONCLUSIVE"
    UNVERIFIED = "UNVERIFIED"

    @classmethod
    def validate(cls, status: str | "VerificationStatus") -> "VerificationStatus":
        return _coerce_enum(cls, status, "verification_status")


class LifecycleStatus(str, Enum):
    CANDIDATE = "CANDIDATE"
    SHADOW = "SHADOW"
    VERIFIED = "VERIFIED"
    DEGRADED = "DEGRADED"
    RETIRED = "RETIRED"
    QUARANTINED = "QUARANTINED"

    @classmethod
    def validate(cls, status: str | "LifecycleStatus") -> "LifecycleStatus":
        return _coerce_enum(cls, status, "status")

    @classmethod
    def can_transition(
        cls,
        from_status: str | "LifecycleStatus",
        to_status: str | "LifecycleStatus",
    ) -> bool:
        source = cls.validate(from_status)
        target = cls.validate(to_status)
        return target in _SAFE_LIFECYCLE_TRANSITIONS[source]


_SAFE_LIFECYCLE_TRANSITIONS: dict[LifecycleStatus, frozenset[LifecycleStatus]] = {
    LifecycleStatus.CANDIDATE: frozenset((
        LifecycleStatus.SHADOW,
        LifecycleStatus.QUARANTINED,
    )),
    LifecycleStatus.SHADOW: frozenset((
        LifecycleStatus.VERIFIED,
        LifecycleStatus.QUARANTINED,
    )),
    LifecycleStatus.VERIFIED: frozenset((
        LifecycleStatus.DEGRADED,
        LifecycleStatus.RETIRED,
    )),
    LifecycleStatus.DEGRADED: frozenset((
        LifecycleStatus.RETIRED,
        LifecycleStatus.QUARANTINED,
    )),
    LifecycleStatus.RETIRED: frozenset(),
    LifecycleStatus.QUARANTINED: frozenset(),
}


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


def _validate_text(value: Any, name: str, *, non_empty: bool = True) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if non_empty and not value.strip():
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
        raise ValueError(f"{name} cannot be negative, got {value}")
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    value = _validate_non_negative_int(value, name)
    if value == 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _freeze_json(value: Any, path: str = "root") -> Any:
    """Validate JSON-compatible data and return an independent immutable copy."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite, got {value}")
        return value
    if isinstance(value, Mapping):
        copied: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{path} key must be string, got {type(key).__name__}"
                )
            copied[key] = _freeze_json(item, f"{path}.{key}")
        return MappingProxyType(copied)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        )
    raise TypeError(
        f"{path} contains non-JSON-compatible type: {type(value).__name__}"
    )


def _freeze_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    frozen = _freeze_json(value, name)
    return frozen


def _freeze_tuple(value: Any, name: str) -> tuple[Any, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple")
    return tuple(_freeze_json(item, f"{name}[{index}]") for index, item in enumerate(value))


def _freeze_text_tuple(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple")
    return tuple(_validate_text(item, f"{name}[{index}]") for index, item in enumerate(value))


def _thaw_json(value: Any) -> Any:
    """Return a fresh ordinary JSON-shaped structure."""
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
class Observation:
    observation_id: str
    environment_id: str
    environment_version: str
    values: tuple[float, ...]
    metadata: Mapping[str, Any]
    evidence_status: EvidenceStatus
    source_ref: Optional[str] = None
    wall_time: Optional[str] = None
    mono_ns: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "observation_id", _validate_text(self.observation_id, "observation_id"))
        object.__setattr__(self, "environment_id", _validate_text(self.environment_id, "environment_id"))
        object.__setattr__(self, "environment_version", _validate_text(self.environment_version, "environment_version"))
        object.__setattr__(self, "evidence_status", EvidenceStatus.validate(self.evidence_status))
        if not isinstance(self.values, tuple):
            raise TypeError("values must be a tuple")
        normalized_values: list[float] = []
        for index, value in enumerate(self.values):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"values[{index}] must be numeric")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"values[{index}] must be finite, got {value}")
            normalized_values.append(numeric)
        object.__setattr__(self, "values", tuple(normalized_values))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata, "metadata"))
        object.__setattr__(self, "source_ref", _validate_optional_text(self.source_ref, "source_ref"))
        object.__setattr__(self, "wall_time", _validate_optional_text(self.wall_time, "wall_time"))
        if self.mono_ns is not None:
            object.__setattr__(self, "mono_ns", _validate_non_negative_int(self.mono_ns, "mono_ns"))

    def to_dict(self) -> dict[str, Any]:
        return _thaw_json(
            {
                "observation_id": self.observation_id,
                "environment_id": self.environment_id,
                "environment_version": self.environment_version,
                "values": self.values,
                "metadata": self.metadata,
                "evidence_status": self.evidence_status,
                "source_ref": self.source_ref,
                "wall_time": self.wall_time,
                "mono_ns": self.mono_ns,
            }
        )

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True)
class Action:
    action_id: str
    action_code: int
    parameters: Mapping[str, Any]
    environment_id: str
    reversible: bool
    permission_level: str
    action_space_ref: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "action_id", _validate_text(self.action_id, "action_id"))
        object.__setattr__(self, "action_code", _validate_non_negative_int(self.action_code, "action_code"))
        object.__setattr__(self, "parameters", _freeze_mapping(self.parameters, "parameters"))
        object.__setattr__(self, "environment_id", _validate_text(self.environment_id, "environment_id"))
        object.__setattr__(self, "reversible", _validate_bool(self.reversible, "reversible"))
        object.__setattr__(self, "permission_level", _validate_text(self.permission_level, "permission_level"))
        object.__setattr__(self, "action_space_ref", _validate_text(self.action_space_ref, "action_space_ref"))

    def to_dict(self) -> dict[str, Any]:
        return _thaw_json(
            {
                "action_id": self.action_id,
                "action_code": self.action_code,
                "parameters": self.parameters,
                "environment_id": self.environment_id,
                "reversible": self.reversible,
                "permission_level": self.permission_level,
                "action_space_ref": self.action_space_ref,
            }
        )

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True)
class Goal:
    goal_id: str
    description: str
    desired_state: Mapping[str, Any]
    avoid_state: Mapping[str, Any]
    success_criteria: tuple[Any, ...]
    constraints: Mapping[str, Any]
    budget: Mapping[str, Any]
    user_control_ref: Optional[str] = None
    parent_goal_id: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "goal_id", _validate_text(self.goal_id, "goal_id"))
        object.__setattr__(self, "description", _validate_text(self.description, "description"))
        object.__setattr__(self, "desired_state", _freeze_mapping(self.desired_state, "desired_state"))
        object.__setattr__(self, "avoid_state", _freeze_mapping(self.avoid_state, "avoid_state"))
        object.__setattr__(self, "success_criteria", _freeze_tuple(self.success_criteria, "success_criteria"))
        object.__setattr__(self, "constraints", _freeze_mapping(self.constraints, "constraints"))
        object.__setattr__(self, "budget", _freeze_mapping(self.budget, "budget"))
        object.__setattr__(self, "user_control_ref", _validate_optional_text(self.user_control_ref, "user_control_ref"))
        object.__setattr__(self, "parent_goal_id", _validate_optional_text(self.parent_goal_id, "parent_goal_id"))

    def to_dict(self) -> dict[str, Any]:
        return _thaw_json(
            {
                "goal_id": self.goal_id,
                "description": self.description,
                "desired_state": self.desired_state,
                "avoid_state": self.avoid_state,
                "success_criteria": self.success_criteria,
                "constraints": self.constraints,
                "budget": self.budget,
                "user_control_ref": self.user_control_ref,
                "parent_goal_id": self.parent_goal_id,
            }
        )

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True)
class Outcome:
    outcome_id: str
    environment_id: str
    action_id: str
    observation_after: Optional[Observation]
    verification_status: VerificationStatus
    evidence_status: EvidenceStatus
    terminal: bool
    reason: str
    evidence_refs: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcome_id", _validate_text(self.outcome_id, "outcome_id"))
        object.__setattr__(self, "environment_id", _validate_text(self.environment_id, "environment_id"))
        object.__setattr__(self, "action_id", _validate_text(self.action_id, "action_id"))
        if self.observation_after is not None and not isinstance(self.observation_after, Observation):
            raise TypeError("observation_after must be an Observation or None")
        object.__setattr__(self, "verification_status", VerificationStatus.validate(self.verification_status))
        object.__setattr__(self, "evidence_status", EvidenceStatus.validate(self.evidence_status))
        object.__setattr__(self, "terminal", _validate_bool(self.terminal, "terminal"))
        object.__setattr__(self, "reason", _validate_text(self.reason, "reason"))
        object.__setattr__(self, "evidence_refs", _freeze_text_tuple(self.evidence_refs, "evidence_refs"))

        if self.verification_status is VerificationStatus.VERIFIED:
            if self.observation_after is None:
                raise ValueError("VERIFIED outcome must have observation_after")
            if self.evidence_status not in (
                EvidenceStatus.ACTION_VERIFIED,
                EvidenceStatus.TOOL_VERIFIED,
            ):
                raise ValueError(
                    "VERIFIED outcome requires ACTION_VERIFIED or TOOL_VERIFIED evidence"
                )
            if not self.evidence_refs:
                raise ValueError("VERIFIED outcome must have at least one evidence_ref")

    def to_dict(self) -> dict[str, Any]:
        return _thaw_json(
            {
                "outcome_id": self.outcome_id,
                "environment_id": self.environment_id,
                "action_id": self.action_id,
                "observation_after": (
                    self.observation_after.to_dict()
                    if self.observation_after is not None
                    else None
                ),
                "verification_status": self.verification_status,
                "evidence_status": self.evidence_status,
                "terminal": self.terminal,
                "reason": self.reason,
                "evidence_refs": self.evidence_refs,
            }
        )

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True)
class SkillCandidate:
    skill_id: str
    revision: int
    preconditions: tuple[str, ...]
    postconditions: tuple[str, ...]
    parameter_slots: tuple[str, ...]
    steps: tuple[Action, ...]
    failure_modes: tuple[str, ...]
    environment_scope: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    status: LifecycleStatus
    generated_by: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "skill_id", _validate_text(self.skill_id, "skill_id"))
        object.__setattr__(self, "revision", _validate_positive_int(self.revision, "revision"))
        object.__setattr__(self, "preconditions", _freeze_text_tuple(self.preconditions, "preconditions"))
        object.__setattr__(self, "postconditions", _freeze_text_tuple(self.postconditions, "postconditions"))
        object.__setattr__(self, "parameter_slots", _freeze_text_tuple(self.parameter_slots, "parameter_slots"))
        if not isinstance(self.steps, tuple):
            raise TypeError("steps must be a tuple")
        if not self.steps:
            raise ValueError("steps cannot be empty")
        if any(not isinstance(step, Action) for step in self.steps):
            raise TypeError("steps must contain only Action instances")
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "failure_modes", _freeze_text_tuple(self.failure_modes, "failure_modes"))
        object.__setattr__(self, "environment_scope", _freeze_text_tuple(self.environment_scope, "environment_scope"))
        object.__setattr__(self, "evidence_refs", _freeze_text_tuple(self.evidence_refs, "evidence_refs"))
        object.__setattr__(self, "status", LifecycleStatus.validate(self.status))
        object.__setattr__(self, "generated_by", _validate_text(self.generated_by, "generated_by"))

    def with_status(self, new_status: str | LifecycleStatus) -> "SkillCandidate":
        target = LifecycleStatus.validate(new_status)
        if not LifecycleStatus.can_transition(self.status, target):
            raise ValueError(f"Invalid transition from {self.status.value} to {target.value}")
        return SkillCandidate(
            skill_id=self.skill_id,
            revision=self.revision,
            preconditions=self.preconditions,
            postconditions=self.postconditions,
            parameter_slots=self.parameter_slots,
            steps=self.steps,
            failure_modes=self.failure_modes,
            environment_scope=self.environment_scope,
            evidence_refs=self.evidence_refs,
            status=target,
            generated_by=self.generated_by,
        )

    def to_dict(self) -> dict[str, Any]:
        return _thaw_json(
            {
                "skill_id": self.skill_id,
                "revision": self.revision,
                "preconditions": self.preconditions,
                "postconditions": self.postconditions,
                "parameter_slots": self.parameter_slots,
                "steps": tuple(step.to_dict() for step in self.steps),
                "failure_modes": self.failure_modes,
                "environment_scope": self.environment_scope,
                "evidence_refs": self.evidence_refs,
                "status": self.status,
                "generated_by": self.generated_by,
            }
        )

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


__all__ = [
    "EvidenceStatus",
    "VerificationStatus",
    "LifecycleStatus",
    "Observation",
    "Action",
    "Goal",
    "Outcome",
    "SkillCandidate",
]
