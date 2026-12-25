"""Deterministic, in-memory environment adapter for contract experiments.

The adapter deliberately models no concrete world.  Its entire mutable world
state is a finite numeric tuple.  An action code adds its numeric value to the
first state component and leaves all other components unchanged.  This is the
adapter's generic transition contract, not a file, screen, device, or game
semantics.
"""

from __future__ import annotations

import math
from typing import Any

from cognitive_contracts import (
    Action,
    EvidenceStatus,
    Observation,
    Outcome,
    VerificationStatus,
)
from environment_adapter import AdapterState, EnvironmentAdapter


class MemoryEnvironmentAdapter:
    """A bounded deterministic implementation of ``EnvironmentAdapter``.

    ``transition_state`` is the complete environment-independent action
    contract: for a non-empty numeric state, an allowed action code is added to
    the first component.  The adapter never treats execution as verification;
    only ``verify`` may produce an action-verified outcome.
    """

    ACTION_SPACE_REF = "memory-actions"

    def __init__(
        self,
        environment_id: str,
        environment_version: str,
        action_space: tuple[int, ...],
        initial_state: tuple[int | float, ...] | list[int | float] = (0.0,),
    ) -> None:
        self._environment_id = self._validate_text(environment_id, "environment_id")
        self._environment_version = self._validate_text(
            environment_version, "environment_version"
        )
        self._action_space = self._validate_action_space(action_space)
        self._initial_state = self._validate_numeric_state(initial_state, "initial_state")

        # The only mutable world state is this numeric tuple.  Revision and
        # interruption are protocol bookkeeping, not additional world state.
        self._state = self._initial_state
        self._revision = 0
        self._interrupted = False

    @staticmethod
    def _validate_text(value: Any, name: str) -> str:
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string")
        if not value.strip():
            raise ValueError(f"{name} cannot be empty")
        return value

    @classmethod
    def _validate_action_space(cls, value: Any) -> tuple[int, ...]:
        if not isinstance(value, tuple):
            raise TypeError("action_space must be a tuple")
        if not value:
            raise ValueError("action_space cannot be empty")
        normalized: list[int] = []
        for index, code in enumerate(value):
            if isinstance(code, bool) or not isinstance(code, int):
                raise TypeError(f"action_space[{index}] must be an int")
            if code < 0:
                raise ValueError(f"action_space[{index}] must be non-negative")
            normalized.append(code)
        if len(set(normalized)) != len(normalized):
            raise ValueError("action_space cannot contain duplicate action codes")
        return tuple(normalized)

    @staticmethod
    def _validate_numeric_state(value: Any, name: str) -> tuple[float, ...]:
        if not isinstance(value, (tuple, list)):
            raise TypeError(f"{name} must be a tuple or list")
        if not value:
            raise ValueError(f"{name} cannot be empty")
        normalized: list[float] = []
        for index, number in enumerate(value):
            if isinstance(number, bool) or not isinstance(number, (int, float)):
                raise TypeError(f"{name}[{index}] must be numeric")
            normalized_number = float(number)
            if not math.isfinite(normalized_number):
                raise ValueError(f"{name}[{index}] must be finite")
            normalized.append(normalized_number)
        return tuple(normalized)

    @property
    def environment_id(self) -> str:
        return self._environment_id

    @property
    def environment_version(self) -> str:
        return self._environment_version

    @property
    def action_space(self) -> tuple[int, ...]:
        return self._action_space

    @property
    def action_space_ref(self) -> str:
        return self.ACTION_SPACE_REF

    @property
    def state(self) -> tuple[float, ...]:
        """Return the immutable current numeric state."""
        return self._state

    @property
    def interrupted(self) -> bool:
        return self._interrupted

    @property
    def adapter_state(self) -> AdapterState:
        return AdapterState.INTERRUPTED if self._interrupted else AdapterState.READY

    @staticmethod
    def transition_state(
        state: tuple[float, ...], action_code: int
    ) -> tuple[float, ...]:
        """Return the generic next state for one validated action code."""
        if not isinstance(state, tuple) or not state:
            raise ValueError("state must be a non-empty tuple")
        if isinstance(action_code, bool) or not isinstance(action_code, int):
            raise TypeError("action_code must be an int")
        next_state = list(state)
        try:
            next_state[0] += float(action_code)
        except OverflowError as exc:
            raise ValueError("action transition is not finite") from exc
        if not math.isfinite(next_state[0]):
            raise ValueError("action transition is not finite")
        return tuple(next_state)

    # Alias with a descriptive name for callers that need to inspect the
    # adapter-defined transition contract without invoking an operation.
    expected_state_after_action = transition_state

    def _observation(self) -> Observation:
        return Observation(
            observation_id=f"observation-{self._revision}",
            environment_id=self.environment_id,
            environment_version=self.environment_version,
            values=self._state,
            metadata={"state_revision": self._revision},
            evidence_status=EvidenceStatus.OBSERVED,
        )

    def _failure_outcome(
        self,
        action_id: str,
        reason: str,
        *,
        inconclusive: bool = False,
    ) -> Outcome:
        status = (
            VerificationStatus.INCONCLUSIVE
            if inconclusive
            else VerificationStatus.FAILED
        )
        return Outcome(
            outcome_id=f"outcome-{status.value.lower()}-{reason}-{action_id}",
            environment_id=self.environment_id,
            action_id=action_id,
            observation_after=None,
            verification_status=status,
            evidence_status=EvidenceStatus.INCONCLUSIVE,
            terminal=False,
            reason=reason,
            evidence_refs=(),
        )

    def reset(self) -> Observation:
        """Restore the initial state and clear an interruption boundary."""
        self._state = self._initial_state
        self._revision = 0
        self._interrupted = False
        return self._observation()

    def observe(self) -> Observation:
        """Observe the current tuple without changing it."""
        return self._observation()

    def execute(self, action: Action) -> Outcome:
        """Apply one allowed action and return an unverified observation."""
        if not isinstance(action, Action):
            raise TypeError("action must be an Action")
        if self._interrupted:
            return self._failure_outcome(
                action.action_id, "interrupted", inconclusive=True
            )
        if action.environment_id != self.environment_id:
            return self._failure_outcome(action.action_id, "environment_mismatch")
        if action.action_space_ref != self.action_space_ref:
            return self._failure_outcome(action.action_id, "action_space_mismatch")
        if action.action_code not in self.action_space:
            return self._failure_outcome(action.action_id, "action_not_allowed")

        try:
            next_state = self.transition_state(self._state, action.action_code)
        except (TypeError, ValueError):
            return self._failure_outcome(action.action_id, "invalid_transition")

        self._state = next_state
        self._revision += 1
        observation = self._observation()
        return Outcome(
            outcome_id=f"outcome-{self._revision}-{action.action_id}",
            environment_id=self.environment_id,
            action_id=action.action_id,
            observation_after=observation,
            verification_status=VerificationStatus.UNVERIFIED,
            evidence_status=EvidenceStatus.OBSERVED,
            terminal=False,
            reason="executed",
            evidence_refs=(),
        )

    def verify(self, action: Action, outcome: Outcome) -> Outcome:
        """Independently validate the latest state transition.

        Verification is fail-closed.  It compares the supplied contract
        objects with the adapter's current state and deterministic revision;
        it does not trust the status or evidence claimed by ``outcome``.
        """
        if not isinstance(action, Action):
            return self._failure_outcome("invalid-action", "invalid_action", inconclusive=True)
        if self._interrupted:
            return self._failure_outcome(
                action.action_id, "interrupted", inconclusive=True
            )
        if not isinstance(outcome, Outcome):
            return self._failure_outcome(
                action.action_id, "invalid_outcome", inconclusive=True
            )

        failure_reason: str | None = None
        if action.environment_id != self.environment_id:
            failure_reason = "environment_mismatch"
        elif action.action_space_ref != self.action_space_ref:
            failure_reason = "action_space_mismatch"
        elif action.action_code not in self.action_space:
            failure_reason = "action_not_allowed"
        elif outcome.environment_id != self.environment_id:
            failure_reason = "outcome_environment_mismatch"
        elif outcome.action_id != action.action_id:
            failure_reason = "action_id_mismatch"
        elif outcome.verification_status is not VerificationStatus.UNVERIFIED:
            failure_reason = "execution_status_mismatch"
        elif outcome.evidence_status is not EvidenceStatus.OBSERVED:
            failure_reason = "execution_evidence_mismatch"
        elif outcome.observation_after is None:
            failure_reason = "missing_observation_after"
        else:
            after = outcome.observation_after
            if after.environment_id != self.environment_id:
                failure_reason = "observation_environment_mismatch"
            elif after.environment_version != self.environment_version:
                failure_reason = "observation_version_mismatch"
            elif after.observation_id != f"observation-{self._revision}":
                failure_reason = "observation_id_mismatch"
            elif after.values != self._state:
                failure_reason = "state_observation_mismatch"
            elif after.metadata.get("state_revision") != self._revision:
                failure_reason = "state_revision_mismatch"
            elif outcome.outcome_id != f"outcome-{self._revision}-{action.action_id}":
                failure_reason = "outcome_id_mismatch"
            elif outcome.terminal:
                failure_reason = "terminal_flag_mismatch"
            elif outcome.reason != "executed":
                failure_reason = "execution_reason_mismatch"
            elif outcome.evidence_refs:
                failure_reason = "execution_evidence_refs_mismatch"
            else:
                try:
                    expected_state = self.transition_state(
                        (
                            self._state[0] - float(action.action_code),
                            *self._state[1:],
                        ),
                        action.action_code,
                    )
                except (TypeError, ValueError, OverflowError):
                    failure_reason = "invalid_transition"
                else:
                    if expected_state != self._state:
                        failure_reason = "state_transition_mismatch"

        if failure_reason is not None:
            return self._failure_outcome(action.action_id, failure_reason)

        assert outcome.observation_after is not None
        return Outcome(
            outcome_id=f"verified-{outcome.outcome_id}",
            environment_id=self.environment_id,
            action_id=action.action_id,
            observation_after=outcome.observation_after,
            verification_status=VerificationStatus.VERIFIED,
            evidence_status=EvidenceStatus.ACTION_VERIFIED,
            terminal=True,
            reason="state_transition_verified",
            evidence_refs=(f"transition:{outcome.outcome_id}",),
        )

    def interrupt(self) -> None:
        """Enter a boundary at which execution and verification are blocked."""
        self._interrupted = True

    def resume(self) -> None:
        """Leave the interruption boundary without changing numeric state."""
        self._interrupted = False


__all__ = ["MemoryEnvironmentAdapter"]
