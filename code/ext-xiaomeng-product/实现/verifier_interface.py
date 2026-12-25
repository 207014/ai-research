"""P2 Verifier Interface: Protocol for independent action verification.

Independent verification is the cornerstone of P2 body feedback. The executor
reports what it did; the verifier reports what actually happened in the
environment.

Key principle: The executor and verifier must be independent. An executor
cannot verify its own success.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol

from body_outcome import VerificationResult, TerminalReason


@dataclass(frozen=True)
class ActionSpec:
    """Minimal action specification needed for verification."""
    action_id: str
    action_type: str
    parameters: dict[str, Any]
    expected_effect: dict[str, Any]
    target_entity: Optional[str] = None


@dataclass(frozen=True)
class Observation:
    """Observation data captured for verification.
    
    This represents what was observed in the environment after an action
    was executed. Different verifiers need different observations.
    """
    observation_id: str
    observation_type: str  # "visual", "state", "tool_result", "audio"
    captured_at_mono_ns: int
    data: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


class ActionVerifier(Protocol):
    """Protocol for independent action verifiers.
    
    A verifier examines observations of the environment and determines
    whether an action's expected effect was achieved.
    
    Verifiers must be independent of executors - they cannot trust the
    executor's report of success.
    """
    
    @property
    def verifier_id(self) -> str:
        """Unique identifier for this verifier."""
        ...
    
    @property
    def verifier_version(self) -> str:
        """Version string for this verifier implementation."""
        ...
    
    @property
    def supported_action_types(self) -> set[str]:
        """Action types this verifier can verify."""
        ...
    
    def can_verify(self, action_spec: ActionSpec) -> bool:
        """Check if this verifier can verify the given action.
        
        Args:
            action_spec: Action to potentially verify
            
        Returns:
            True if this verifier can handle this action type
        """
        ...
    
    def verify_outcome(
        self,
        action_spec: ActionSpec,
        observation: Observation,
        *,
        state_before: Optional[dict[str, Any]] = None,
        state_after: Optional[dict[str, Any]] = None,
    ) -> VerificationResult:
        """Verify whether an action achieved its expected effect.
        
        This is the core verification method. It examines observations and
        determines one of three outcomes:
        - VERIFIED: Expected effect confirmed with high confidence
        - FAILED: Action clearly did not achieve expected effect
        - INCONCLUSIVE: Cannot determine (missing/conflicting evidence)
        
        Args:
            action_spec: The action that was executed
            observation: Observation of the environment
            state_before: Optional state before action
            state_after: Optional state after action
            
        Returns:
            VerificationResult with status, evidence, and confidence
        """
        ...


class BaseVerifier:
    """Base implementation with common verifier functionality."""
    
    def __init__(self, verifier_id: str, verifier_version: str):
        self._verifier_id = verifier_id
        self._verifier_version = verifier_version
    
    @property
    def verifier_id(self) -> str:
        return self._verifier_id
    
    @property
    def verifier_version(self) -> str:
        return self._verifier_version
    
    def _make_result(
        self,
        status: Literal["VERIFIED", "FAILED", "INCONCLUSIVE"],
        confidence: float,
        evidence_type: str,
        reason: TerminalReason,
        details: str = "",
        *,
        evidence_refs: Optional[list[str]] = None,
        evidence_summary: Optional[dict[str, Any]] = None,
        verified_at_mono_ns: Optional[int] = None,
    ) -> VerificationResult:
        """Helper to create verification result."""
        import time
        
        return VerificationResult(
            status=status,
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            verified_at_mono_ns=verified_at_mono_ns or int(time.monotonic() * 1e9),
            confidence=confidence,
            evidence_type=evidence_type,
            evidence_refs=evidence_refs or [],
            evidence_summary=evidence_summary or {},
            reason=reason,
            details=details,
        )
    
    def _check_expected_keys(
        self,
        expected_effect: dict[str, Any],
        required_keys: set[str],
    ) -> tuple[bool, str]:
        """Check if expected_effect has required keys.
        
        Returns:
            (has_keys, missing_keys_message)
        """
        missing = required_keys - set(expected_effect.keys())
        if missing:
            return False, f"Missing required keys: {missing}"
        return True, ""
    
    def _extract_observation_data(
        self,
        observation: Observation,
        required_keys: set[str],
    ) -> tuple[Optional[dict[str, Any]], str]:
        """Extract and validate observation data.
        
        Returns:
            (data, error_message) - data is None if validation fails
        """
        if not isinstance(observation.data, dict):
            return None, "Observation data is not a dict"
        
        missing = required_keys - set(observation.data.keys())
        if missing:
            return None, f"Missing observation keys: {missing}"
        
        return observation.data, ""


class VerifierRegistry:
    """Registry for managing available verifiers."""
    
    def __init__(self):
        self._verifiers: dict[str, ActionVerifier] = {}
    
    def register(self, verifier: ActionVerifier) -> None:
        """Register a verifier."""
        self._verifiers[verifier.verifier_id] = verifier
    
    def unregister(self, verifier_id: str) -> None:
        """Unregister a verifier."""
        self._verifiers.pop(verifier_id, None)
    
    def get_verifier(self, verifier_id: str) -> Optional[ActionVerifier]:
        """Get a verifier by ID."""
        return self._verifiers.get(verifier_id)
    
    def find_verifier_for_action(self, action_spec: ActionSpec) -> Optional[ActionVerifier]:
        """Find a verifier capable of verifying this action.
        
        Returns the first matching verifier, or None if no verifier can
        handle this action.
        """
        for verifier in self._verifiers.values():
            if verifier.can_verify(action_spec):
                return verifier
        return None
    
    def list_verifiers(self) -> list[str]:
        """List all registered verifier IDs."""
        return list(self._verifiers.keys())
