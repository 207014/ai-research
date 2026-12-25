"""NumberPuzzle environment adapter for testing universal cognition.

This adapter implements a simple but non-trivial puzzle environment:
- State: 4-digit sequence [0-9, 0-9, 0-9, 0-9]
- Goal: Reach target pattern through operations
- Actions: increment, decrement, swap, reset
- Purpose: Verify AgentCore can learn in a completely different domain

No file paths, no content, no permissions - only abstract numerical operations.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Optional

from cognitive_contracts import (
    Action,
    EvidenceStatus,
    Observation,
    Outcome,
    VerificationStatus,
)


class NumberPuzzleAdapter:
    """A deterministic puzzle environment for testing universal learning.
    
    Action codes:
    - 0-3: increment(position) - add 1 mod 10
    - 4-7: decrement(position) - subtract 1 mod 10
    - 8-13: swap(pos1, pos2) - exchange two positions
    - 14-17: reset(position) - set position to 0
    
    State representation: [digit0, digit1, digit2, digit3]
    Each digit is in range [0, 9]
    """
    
    # Action code ranges
    INCREMENT_BASE = 0  # 0-3
    DECREMENT_BASE = 4  # 4-7
    SWAP_BASE = 8       # 8-13 (6 combinations: 01,02,03,12,13,23)
    RESET_BASE = 14     # 14-17
    
    # Swap position pairs mapping
    SWAP_PAIRS = (
        (0, 1),  # code 8
        (0, 2),  # code 9
        (0, 3),  # code 10
        (1, 2),  # code 11
        (1, 3),  # code 12
        (2, 3),  # code 13
    )
    
    ACTION_SPACE_REF = "puzzle-operations"
    DEFAULT_ACTION_SPACE = tuple(range(18))  # All 18 actions
    
    def __init__(
        self,
        environment_id: str = "number-puzzle",
        environment_version: str = "1.0.0",
        target_pattern: tuple[int, int, int, int] = (1, 2, 3, 4),
        *,
        max_steps: int = 50,
        action_space: tuple[int, ...] = DEFAULT_ACTION_SPACE,
        action_space_ref: str = ACTION_SPACE_REF,
    ) -> None:
        self._environment_id = self._validate_text(environment_id, "environment_id")
        self._environment_version = self._validate_text(environment_version, "environment_version")
        self._action_space = self._validate_action_space(action_space)
        self._action_space_ref = self._validate_text(action_space_ref, "action_space_ref")
        
        # Validate target pattern
        if not isinstance(target_pattern, tuple) or len(target_pattern) != 4:
            raise ValueError("target_pattern must be a 4-element tuple")
        if not all(isinstance(d, int) and 0 <= d <= 9 for d in target_pattern):
            raise ValueError("target_pattern digits must be integers in [0, 9]")
        self._target = target_pattern
        
        if not isinstance(max_steps, int) or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        self._max_steps = max_steps
        
        # Current state
        self._state: list[int] = [0, 0, 0, 0]
        self._step_count = 0
        self._history: list[tuple[int, str, list[int]]] = []
        self._interrupted = False
        self._sequence = 0
        self._issued: dict[str, tuple[str, int, dict[str, Any]]] = {}
    
    @staticmethod
    def _validate_text(value: Any, name: str) -> str:
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string")
        if not value.strip():
            raise ValueError(f"{name} cannot be empty")
        return value
    
    @staticmethod
    def _validate_action_space(value: Any) -> tuple[int, ...]:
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
        return self._action_space_ref
    
    @property
    def interrupted(self) -> bool:
        return self._interrupted
    
    @property
    def current_state(self) -> tuple[int, int, int, int]:
        """Return current state as immutable tuple."""
        return tuple(self._state)  # type: ignore
    
    @property
    def target_pattern(self) -> tuple[int, int, int, int]:
        """Return target pattern."""
        return self._target
    
    @property
    def step_count(self) -> int:
        """Return number of steps taken."""
        return self._step_count
    
    def _state_matches_target(self) -> bool:
        """Check if current state matches target pattern."""
        return tuple(self._state) == self._target
    
    def _state_digest(self) -> str:
        """Compute stable digest of current state."""
        canonical = json.dumps(
            {
                "state": self._state,
                "target": list(self._target),
                "steps": self._step_count,
                "goal_reached": self._state_matches_target(),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("ascii")).hexdigest()
    
    def _make_observation(self) -> Observation:
        """Create observation from current state."""
        digest = self._state_digest()
        goal_reached = 1.0 if self._state_matches_target() else 0.0
        
        return Observation(
            observation_id=f"puzzle-obs-{digest[:16]}",
            environment_id=self.environment_id,
            environment_version=self.environment_version,
            values=(
                float(self._state[0]),
                float(self._state[1]),
                float(self._state[2]),
                float(self._state[3]),
                goal_reached,
                float(self._step_count),
            ),
            metadata={
                "state": list(self._state),
                "target": list(self._target),
                "step_count": self._step_count,
                "max_steps": self._max_steps,
                "goal_reached": self._state_matches_target(),
                "state_digest": digest,
                "action_space_ref": self.action_space_ref,
            },
            evidence_status=EvidenceStatus.OBSERVED,
        )
    
    def _failure_outcome(
        self,
        action_id: str,
        reason: str,
        *,
        inconclusive: bool = False,
        include_observation: bool = False,
        terminal: bool = False,
    ) -> Outcome:
        """Create a failure outcome."""
        status = (
            VerificationStatus.INCONCLUSIVE
            if inconclusive
            else VerificationStatus.FAILED
        )
        return Outcome(
            outcome_id=f"puzzle-outcome-{status.value.lower()}-{reason}-{action_id}",
            environment_id=self.environment_id,
            action_id=action_id,
            observation_after=self._make_observation() if include_observation else None,
            verification_status=status,
            evidence_status=EvidenceStatus.INCONCLUSIVE,
            terminal=terminal,
            reason=reason,
            evidence_refs=(),
        )
    
    def reset(self) -> Observation:
        """Reset to initial state [0, 0, 0, 0]."""
        self._state = [0, 0, 0, 0]
        self._step_count = 0
        self._history = []
        self._interrupted = False
        self._sequence = 0
        self._issued.clear()
        return self._make_observation()
    
    def observe(self) -> Observation:
        """Return current state observation."""
        return self._make_observation()
    
    def _parse_action(self, action: Action) -> tuple[str, dict[str, Any]] | None:
        """Parse action and extract operation details.
        
        Returns (operation_type, parameters) or None if invalid.
        """
        code = action.action_code
        params = action.parameters
        
        if not isinstance(params, Mapping):
            return None
        
        # Increment: codes 0-3
        if self.INCREMENT_BASE <= code < self.INCREMENT_BASE + 4:
            position = code - self.INCREMENT_BASE
            return "increment", {"position": position}
        
        # Decrement: codes 4-7
        if self.DECREMENT_BASE <= code < self.DECREMENT_BASE + 4:
            position = code - self.DECREMENT_BASE
            return "decrement", {"position": position}
        
        # Swap: codes 8-13
        if self.SWAP_BASE <= code < self.SWAP_BASE + 6:
            swap_index = code - self.SWAP_BASE
            pos1, pos2 = self.SWAP_PAIRS[swap_index]
            return "swap", {"pos1": pos1, "pos2": pos2}
        
        # Reset: codes 14-17
        if self.RESET_BASE <= code < self.RESET_BASE + 4:
            position = code - self.RESET_BASE
            return "reset", {"position": position}
        
        return None
    
    def _execute_operation(self, operation: str, params: dict[str, Any]) -> tuple[bool, str]:
        """Execute the operation on current state.
        
        Returns (success, reason).
        """
        try:
            if operation == "increment":
                pos = params["position"]
                self._state[pos] = (self._state[pos] + 1) % 10
                return True, "executed"
            
            elif operation == "decrement":
                pos = params["position"]
                self._state[pos] = (self._state[pos] - 1) % 10
                return True, "executed"
            
            elif operation == "swap":
                pos1 = params["pos1"]
                pos2 = params["pos2"]
                self._state[pos1], self._state[pos2] = self._state[pos2], self._state[pos1]
                return True, "executed"
            
            elif operation == "reset":
                pos = params["position"]
                self._state[pos] = 0
                return True, "executed"
            
            return False, "unknown_operation"
        
        except (KeyError, IndexError, TypeError) as e:
            return False, f"execution_error_{type(e).__name__}"
    
    def execute(self, action: Action) -> Outcome:
        """Execute action and return outcome."""
        if not isinstance(action, Action):
            raise TypeError("action must be an Action")
        
        if self._interrupted:
            return self._failure_outcome(action.action_id, "interrupted", inconclusive=True)
        
        if action.environment_id != self.environment_id:
            return self._failure_outcome(action.action_id, "environment_mismatch")
        
        if action.action_space_ref != self.action_space_ref:
            return self._failure_outcome(action.action_id, "action_space_mismatch")
        
        if action.action_code not in self.action_space:
            return self._failure_outcome(action.action_id, "action_not_allowed")
        
        # Parse action
        parsed = self._parse_action(action)
        if parsed is None:
            return self._failure_outcome(action.action_id, "invalid_parameters")
        
        operation, params = parsed
        
        # Save state before execution (for potential rollback in verification)
        state_before = list(self._state)
        
        # Execute operation
        success, reason = self._execute_operation(operation, params)
        
        if not success:
            # Restore state if execution failed
            self._state = state_before
            return self._failure_outcome(action.action_id, reason, include_observation=True)
        
        # Update step count
        self._step_count += 1
        
        # Record in history
        self._history.append((action.action_code, operation, list(self._state)))
        
        # Check terminal conditions
        terminal = False
        if self._state_matches_target():
            terminal = True
            reason = "goal_reached"
        elif self._step_count >= self._max_steps:
            terminal = True
            reason = "max_steps_reached"
        
        # Create outcome
        self._sequence += 1
        observation = self._make_observation()
        outcome_id = f"puzzle-outcome-{self._sequence}-{action.action_id}"
        
        # Store for verification
        self._issued[action.action_id] = (outcome_id, action.action_code, dict(params))
        
        return Outcome(
            outcome_id=outcome_id,
            environment_id=self.environment_id,
            action_id=action.action_id,
            observation_after=observation,
            verification_status=VerificationStatus.UNVERIFIED,
            evidence_status=EvidenceStatus.OBSERVED,
            terminal=terminal,
            reason=reason,
            evidence_refs=(),
        )
    
    def verify(self, action: Action, outcome: Outcome) -> Outcome:
        """Independently verify the outcome by re-executing."""
        if not isinstance(action, Action):
            return self._failure_outcome("invalid-action", "invalid_action", inconclusive=True)
        
        if self._interrupted:
            return self._failure_outcome(action.action_id, "interrupted", inconclusive=True)
        
        if not isinstance(outcome, Outcome):
            return self._failure_outcome(action.action_id, "invalid_outcome", inconclusive=True)
        
        # Structural validation
        if action.environment_id != self.environment_id:
            return self._failure_outcome(action.action_id, "environment_mismatch")
        
        if action.action_space_ref != self.action_space_ref:
            return self._failure_outcome(action.action_id, "action_space_mismatch")
        
        if action.action_code not in self.action_space:
            return self._failure_outcome(action.action_id, "action_not_allowed")
        
        if outcome.action_id != action.action_id:
            return self._failure_outcome(action.action_id, "action_id_mismatch")
        
        if outcome.environment_id != self.environment_id:
            return self._failure_outcome(action.action_id, "outcome_environment_mismatch")
        
        if outcome.verification_status is not VerificationStatus.UNVERIFIED:
            return self._failure_outcome(action.action_id, "execution_status_mismatch")
        
        if outcome.evidence_status is not EvidenceStatus.OBSERVED:
            return self._failure_outcome(action.action_id, "execution_evidence_mismatch")
        
        if outcome.observation_after is None:
            return self._failure_outcome(action.action_id, "missing_observation_after")
        
        # Check if this action was issued
        issued = self._issued.get(action.action_id)
        if issued is None:
            return self._failure_outcome(action.action_id, "unknown_outcome", inconclusive=True)
        
        expected_outcome_id, expected_code, expected_params = issued
        
        if outcome.outcome_id != expected_outcome_id:
            return self._failure_outcome(action.action_id, "outcome_id_mismatch")
        
        if expected_code != action.action_code:
            return self._failure_outcome(action.action_id, "action_code_mismatch")
        
        # Re-parse action to verify parameters
        parsed = self._parse_action(action)
        if parsed is None:
            return self._failure_outcome(action.action_id, "invalid_parameters")
        
        operation, params = parsed
        if params != expected_params:
            return self._failure_outcome(action.action_id, "action_parameters_mismatch")
        
        # Independent verification: check current observation matches claimed observation
        current_obs = self._make_observation()
        claimed_obs = outcome.observation_after
        
        # Compare observation values
        if current_obs.values != claimed_obs.values:
            return self._failure_outcome(
                action.action_id,
                "observation_state_mismatch",
                terminal=True,
            )
        
        # Compare metadata critical fields
        if current_obs.metadata.get("state") != claimed_obs.metadata.get("state"):
            return self._failure_outcome(
                action.action_id,
                "observation_metadata_mismatch",
                terminal=True,
            )
        
        # Verification successful
        verified_observation = self._make_observation()
        evidence_ref = (
            f"puzzle-verifier:1.0.0:{action.action_id}:VERIFIED"
        )
        
        return Outcome(
            outcome_id=f"verified-{outcome.outcome_id}",
            environment_id=self.environment_id,
            action_id=action.action_id,
            observation_after=verified_observation,
            verification_status=VerificationStatus.VERIFIED,
            evidence_status=EvidenceStatus.ACTION_VERIFIED,
            terminal=outcome.terminal,
            reason="puzzle_state_verified",
            evidence_refs=(evidence_ref,),
        )
    
    def interrupt(self) -> None:
        """Mark adapter as interrupted."""
        self._interrupted = True
    
    def resume(self) -> None:
        """Resume from interrupted state."""
        self._interrupted = False


__all__ = ["NumberPuzzleAdapter"]
