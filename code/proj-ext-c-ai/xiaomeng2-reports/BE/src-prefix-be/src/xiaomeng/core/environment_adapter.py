"""Environment-independent adapter protocol for cognitive contracts.

This module defines an interface and structural validation only.  It does not
implement, inspect, or special-case any concrete environment.
"""

from __future__ import annotations

from enum import Enum
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Protocol, runtime_checkable

from .contracts import Action, Observation, Outcome, VerificationStatus
from xiaomeng.environments.screen_contracts import FramePacket


@dataclass(frozen=True)
class ActionIntent:
    """Environment-neutral intent emitted by the subject.

    The subject describes an observable input operation.  An attached body
    decides how that intent maps to its native controls; no environment state
    or game-specific enum is allowed to cross this boundary.
    """

    action_type: str
    parameters: Mapping[str, Any]
    # These fields are deliberately generic.  A body may use them for
    # authorization and causal bookkeeping, but the subject never needs to
    # know whether the body is a game, desktop, file system, or another
    # environment.
    expected_effect: Mapping[str, Any] = field(default_factory=dict)
    target_id: str | None = None
    reversible: bool = True
    permission_level: str = "P1"
    issued_mono_ns: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.action_type, str) or not self.action_type.strip():
            raise ValueError("action_type must be a non-empty string")
        if not isinstance(self.parameters, Mapping):
            raise TypeError("parameters must be a mapping")
        if not all(isinstance(key, str) and key.strip() for key in self.parameters):
            raise TypeError("parameter keys must be non-empty strings")
        if not isinstance(self.expected_effect, Mapping):
            raise TypeError("expected_effect must be a mapping")
        if not all(isinstance(key, str) and key.strip() for key in self.expected_effect):
            raise TypeError("expected_effect keys must be non-empty strings")
        if self.target_id is not None and (
            not isinstance(self.target_id, str) or not self.target_id.strip()
        ):
            raise ValueError("target_id must be a non-empty string or None")
        if not isinstance(self.reversible, bool):
            raise TypeError("reversible must be a bool")
        if not isinstance(self.permission_level, str) or not self.permission_level.strip():
            raise ValueError("permission_level must be a non-empty string")
        if self.issued_mono_ns is not None and (
            isinstance(self.issued_mono_ns, bool)
            or not isinstance(self.issued_mono_ns, int)
            or self.issued_mono_ns < 0
        ):
            raise ValueError("issued_mono_ns must be a non-negative integer or None")
        # Prevent a provider from mutating the intent after authorization.
        # Values remain opaque to the generic subject; concrete bodies own any
        # deeper schema validation.
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        object.__setattr__(self, "expected_effect", MappingProxyType(dict(self.expected_effect)))


@dataclass(frozen=True)
class TransitionEvidence:
    """Environment-neutral result of one observed action."""

    before: FramePacket
    after: FramePacket
    action: str
    verification_status: str
    reason: str
    reward: float = 0.0
    terminal: bool = False
    terminal_reason: str | None = None
    evidence_refs: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.before, FramePacket) or not isinstance(self.after, FramePacket):
            raise TypeError("transition frames must be FramePacket instances")
        if not isinstance(self.action, str) or not self.action.strip():
            raise ValueError("transition action must be a non-empty string")
        status = VerificationStatus.validate(self.verification_status)
        object.__setattr__(self, "verification_status", status.value)
        if not isinstance(self.reason, str):
            raise TypeError("transition reason must be a string")
        if isinstance(self.reward, bool) or not isinstance(self.reward, (int, float)):
            raise TypeError("transition reward must be numeric")
        if not isinstance(self.terminal, bool):
            raise TypeError("transition terminal must be bool")
        if self.terminal_reason is not None and not isinstance(self.terminal_reason, str):
            raise TypeError("terminal_reason must be a string or None")
        if not isinstance(self.evidence_refs, tuple) or any(not isinstance(ref, str) or not ref for ref in self.evidence_refs):
            raise TypeError("evidence_refs must be a tuple of non-empty strings")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("transition metadata must be a mapping")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@runtime_checkable
class EnvironmentBody(Protocol):
    """Operational boundary between the persistent subject and an environment."""

    @property
    def action_domain(self) -> tuple[str, ...]: ...

    def dispatch_intent(self, intent: ActionIntent, *, action_id: str) -> bool: ...

    def continue_episode(self) -> bool: ...

    def verify_transition(self, transition: Any, *, before: FramePacket, after: FramePacket) -> TransitionEvidence: ...


def validate_body(body: object) -> None:
    """Validate the environment-body boundary without invoking it."""
    if body is None:
        raise TypeError("body cannot be None")
    domain = getattr(body, "action_domain", None)
    if not isinstance(domain, tuple) or not domain:
        raise TypeError("body.action_domain must be a non-empty tuple")
    if any(not isinstance(item, str) or not item.strip() for item in domain):
        raise ValueError("body.action_domain must contain non-empty strings")
    if len(set(domain)) != len(domain):
        raise ValueError("body.action_domain cannot contain duplicates")
    for method_name in ("dispatch_intent", "continue_episode"):
        method = getattr(body, method_name, None)
        if not callable(method):
            raise TypeError(f"body.{method_name} must be callable")


class AdapterState(str, Enum):
    UNINITIALIZED = "UNINITIALIZED"
    READY = "READY"
    INTERRUPTED = "INTERRUPTED"
    ERROR = "ERROR"
    TERMINATED = "TERMINATED"

    @classmethod
    def validate(cls, state: str | "AdapterState") -> "AdapterState":
        if isinstance(state, cls):
            return state
        if not isinstance(state, str):
            raise TypeError("state must be an AdapterState or string")
        try:
            return cls(state)
        except ValueError as exc:
            raise ValueError(f"Unknown AdapterState: {state}") from exc


@runtime_checkable
class EnvironmentAdapter(Protocol):
    """Minimal environment-neutral interface consumed by a cognitive core."""

    @property
    def environment_id(self) -> str:
        """Stable identifier for the environment instance or domain."""
        ...

    @property
    def environment_version(self) -> str:
        """Version used to interpret observations and action spaces."""
        ...

    @property
    def action_space(self) -> tuple[int, ...]:
        """Non-empty tuple of permitted non-negative action codes."""
        ...

    def reset(self) -> Observation:
        ...

    def observe(self) -> Observation:
        ...

    def execute(self, action: Action) -> Outcome:
        ...

    def verify(self, action: Action, outcome: Outcome) -> Outcome:
        ...

    def interrupt(self) -> None:
        ...

    def resume(self) -> None:
        ...


def validate_adapter(adapter: object) -> None:
    """Validate adapter shape without invoking operational methods.

    The function intentionally checks only the documented structural contract:
    identity, version, action space, and method existence/callability.  It does
    not call reset, observe, execute, verify, interrupt, or resume.
    """
    if adapter is None:
        raise TypeError("adapter cannot be None")

    for attribute in ("environment_id", "environment_version", "action_space"):
        if not hasattr(adapter, attribute):
            raise TypeError(f"Adapter missing required attribute: {attribute}")

    environment_id = getattr(adapter, "environment_id")
    environment_version = getattr(adapter, "environment_version")
    action_space = getattr(adapter, "action_space")

    if not isinstance(environment_id, str) or not environment_id.strip():
        raise ValueError("environment_id must be a non-empty string")
    if not isinstance(environment_version, str) or not environment_version.strip():
        raise ValueError("environment_version must be a non-empty string")
    if not isinstance(action_space, tuple):
        raise TypeError(
            f"action_space must be a tuple, got {type(action_space).__name__}"
        )
    if not action_space:
        raise ValueError("action_space cannot be empty")

    for index, action_code in enumerate(action_space):
        if isinstance(action_code, bool) or not isinstance(action_code, int):
            raise TypeError(
                f"action_space[{index}] must be int, got "
                f"{type(action_code).__name__}"
            )
        if action_code < 0:
            raise ValueError(
                f"action_space[{index}] must be non-negative, got {action_code}"
            )

    for method_name in ("reset", "observe", "execute", "verify", "interrupt", "resume"):
        if not hasattr(adapter, method_name):
            raise TypeError(f"Adapter missing required method: {method_name}")
        if not callable(getattr(adapter, method_name)):
            raise TypeError(f"Adapter.{method_name} must be callable")


__all__ = ["ActionIntent", "AdapterState", "EnvironmentAdapter", "EnvironmentBody", "TransitionEvidence", "validate_adapter", "validate_body"]
