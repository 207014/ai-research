"""Environment-independent adapter protocol for cognitive contracts.

This module defines an interface and structural validation only.  It does not
implement, inspect, or special-case any concrete environment.
"""

from __future__ import annotations

from enum import Enum
from typing import Protocol, runtime_checkable

from cognitive_contracts import Action, Observation, Outcome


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


__all__ = ["AdapterState", "EnvironmentAdapter", "validate_adapter"]
