"""P2 ActionGate: Authorization framework for real body actions.

This module implements the pre-execution authorization gate for P2 phase
(real body feedback), enforcing V0/V1/V2 safety boundaries before any
action reaches the execution layer.

V0 boundaries (fail-closed, cannot be overridden):
  - Emergency stop
  - User veto
  - Critical system safety

V1 boundaries (safety/survival):
  - Resource constraints
  - Reversibility requirements
  - Device health checks

V2 boundaries (user authorization):
  - Permission levels (P0/P1/P2/P3)
  - User confirmation for irreversible actions
  - Context binding and expiration

Design principles:
  - Independent verification: executor cannot self-report success
  - Immutable authorization: parameter hash binds the entire action spec
  - Fail-closed: any uncertainty blocks execution
  - Audit trail: every decision is logged
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Optional


class RiskLevel(str, Enum):
    """Risk classification for action authorization."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class PermissionLevel(str, Enum):
    """Permission levels aligned with DN-Growth 04 safety boundaries."""
    P0 = "P0"  # System safety reflex (stop, retract, VOR)
    P1 = "P1"  # Low impact, reversible
    P2 = "P2"  # Irreversible or high impact
    P3 = "P3"  # System-level, high-risk


class AuthorizationVerdict(str, Enum):
    """Authorization decision outcome."""
    GRANTED = "GRANTED"
    DENIED = "DENIED"
    NEEDS_CONFIRMATION = "NEEDS_CONFIRMATION"
    BLOCKED = "BLOCKED"


class BlockReason(str, Enum):
    """Reasons for blocking an action."""
    V0_EMERGENCY_STOP = "V0_EMERGENCY_STOP"
    V0_USER_VETO = "V0_USER_VETO"
    V0_CRITICAL_SAFETY = "V0_CRITICAL_SAFETY"
    V1_RESOURCE_EXHAUSTED = "V1_RESOURCE_EXHAUSTED"
    V1_DEVICE_UNAVAILABLE = "V1_DEVICE_UNAVAILABLE"
    V1_IRREVERSIBLE_NO_CONFIRM = "V1_IRREVERSIBLE_NO_CONFIRM"
    V2_PERMISSION_DENIED = "V2_PERMISSION_DENIED"
    V2_CONFIRMATION_EXPIRED = "V2_CONFIRMATION_EXPIRED"
    V2_CONTEXT_MISMATCH = "V2_CONTEXT_MISMATCH"
    UNKNOWN_ACTION_TYPE = "UNKNOWN_ACTION_TYPE"
    INVALID_PARAMETERS = "INVALID_PARAMETERS"


@dataclass(frozen=True)
class ActionSpec:
    """Immutable action specification for authorization.
    
    This is the canonical representation of what will be executed.
    The parameter_hash binds all mutable fields to prevent TOCTOU attacks.
    """
    action_id: str
    action_type: str
    parameters: dict[str, Any]
    expected_effect: dict[str, Any]
    prediction_id: Optional[str] = None
    target_entity: Optional[str] = None
    device_id: Optional[str] = None
    window_id: Optional[str] = None
    preconditions: dict[str, Any] = field(default_factory=dict)
    reversible: bool = False
    risk_level: RiskLevel = RiskLevel.MEDIUM
    permission_level: PermissionLevel = PermissionLevel.P1
    deadline_mono_ns: Optional[int] = None
    context_signature: Optional[str] = None
    
    def compute_parameter_hash(self) -> str:
        """Compute canonical hash of action parameters.
        
        This hash binds the action identity and must match at execution time.
        """
        canonical = {
            "action_type": self.action_type,
            "parameters": self.parameters,
            "target_entity": self.target_entity,
            "device_id": self.device_id,
            "window_id": self.window_id,
            "expected_effect": self.expected_effect,
        }
        canonical_json = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SafetyCheck:
    """Result of V0/V1 safety boundary checks."""
    passed: bool
    boundary: Literal["V0", "V1"]
    reason: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AuthorizationResult:
    """Complete authorization decision with audit trail."""
    action_id: str
    verdict: AuthorizationVerdict
    parameter_hash: str
    timestamp_mono_ns: int
    risk_level: RiskLevel
    permission_level: PermissionLevel
    
    # V0/V1/V2 check results
    v0_checks: list[SafetyCheck] = field(default_factory=list)
    v1_checks: list[SafetyCheck] = field(default_factory=list)
    v2_permission_granted: bool = False
    v2_confirmation_ref: Optional[str] = None
    
    # Blocking reasons (if denied/blocked)
    block_reason: Optional[BlockReason] = None
    block_details: str = ""
    
    # Authorization metadata
    expires_at_mono_ns: Optional[int] = None
    context_signature: Optional[str] = None
    audit_seq: Optional[int] = None
    
    def is_executable(self) -> bool:
        """Check if this authorization permits execution."""
        return self.verdict == AuthorizationVerdict.GRANTED


@dataclass
class UserConstraints:
    """User-configured authorization constraints."""
    emergency_stop: bool = False
    agentic_enabled: bool = True
    max_risk_level: RiskLevel = RiskLevel.MEDIUM
    require_confirmation_for_irreversible: bool = True
    allowed_devices: Optional[set[str]] = None
    forbidden_action_types: set[str] = field(default_factory=set)


class ActionGate:
    """Authorization gate for P2 real body actions.
    
    This is the single point of authorization for all actions that will
    interact with the real world. It enforces V0/V1/V2 boundaries and
    produces immutable authorization tokens.
    """
    
    def __init__(
        self,
        *,
        user_constraints: Optional[UserConstraints] = None,
        monotonic_clock: Optional[callable] = None,
        audit_callback: Optional[callable] = None,
    ):
        """Initialize ActionGate with safety configuration.
        
        Args:
            user_constraints: User-defined authorization constraints
            monotonic_clock: Function returning monotonic time in nanoseconds
            audit_callback: Function called for each authorization decision
        """
        self.user_constraints = user_constraints or UserConstraints()
        self._monotonic_clock = monotonic_clock or (lambda: int(time.monotonic() * 1e9))
        self._audit_callback = audit_callback
        self._audit_sequence = 0
    
    def authorize_action(
        self,
        action_spec: ActionSpec,
        *,
        confirmation_ref: Optional[str] = None,
        context_signature: Optional[str] = None,
    ) -> AuthorizationResult:
        """Authorize an action through V0/V1/V2 boundary checks.
        
        This is the main authorization entry point. It performs:
        1. V0 boundary checks (emergency stop, user veto, critical safety)
        2. V1 safety checks (resources, reversibility, device health)
        3. V2 permission checks (user authorization, confirmation, context)
        
        Args:
            action_spec: Immutable action specification
            confirmation_ref: User confirmation token (for P2/P3 actions)
            context_signature: Context binding for this authorization
            
        Returns:
            AuthorizationResult with verdict and audit trail
        """
        timestamp = self._monotonic_clock()
        parameter_hash = action_spec.compute_parameter_hash()
        
        # V0: Fail-closed emergency boundaries
        v0_checks = self._check_v0_boundaries(action_spec)
        for check in v0_checks:
            if not check.passed:
                return self._deny_action(
                    action_spec,
                    parameter_hash,
                    timestamp,
                    BlockReason.V0_EMERGENCY_STOP,
                    check.reason or "V0 boundary violation",
                    v0_checks=v0_checks,
                )
        
        # V1: Safety and survival checks
        v1_checks = self._check_v1_safety(action_spec)
        for check in v1_checks:
            if not check.passed:
                block_reason = self._map_v1_block_reason(check)
                return self._deny_action(
                    action_spec,
                    parameter_hash,
                    timestamp,
                    block_reason,
                    check.reason or "V1 safety check failed",
                    v0_checks=v0_checks,
                    v1_checks=v1_checks,
                )
        
        # V2: User authorization and permission checks
        v2_result = self._check_v2_permission(
            action_spec,
            confirmation_ref=confirmation_ref,
            context_signature=context_signature,
        )
        
        # Check if user confirmation is needed (before checking granted)
        if v2_result.get("needs_confirmation", False):
            result = AuthorizationResult(
                action_id=action_spec.action_id,
                verdict=AuthorizationVerdict.NEEDS_CONFIRMATION,
                parameter_hash=parameter_hash,
                timestamp_mono_ns=timestamp,
                risk_level=action_spec.risk_level,
                permission_level=action_spec.permission_level,
                v0_checks=v0_checks,
                v1_checks=v1_checks,
                v2_permission_granted=False,
                block_reason=None,  # Not blocked, just needs confirmation
                block_details=v2_result["details"],
                context_signature=context_signature,
                audit_seq=self._next_audit_seq(),
            )
            self._audit(result)
            return result
        
        # If not granted and doesn't need confirmation, it's blocked
        if not v2_result["granted"]:
            return self._deny_action(
                action_spec,
                parameter_hash,
                timestamp,
                v2_result["block_reason"],
                v2_result["details"],
                v0_checks=v0_checks,
                v1_checks=v1_checks,
                v2_permission_granted=False,
            )
        
        # All checks passed - grant authorization
        expires_at = timestamp + (300 * 1_000_000_000)  # 5 minutes default TTL
        if action_spec.deadline_mono_ns:
            expires_at = min(expires_at, action_spec.deadline_mono_ns)
        
        result = AuthorizationResult(
            action_id=action_spec.action_id,
            verdict=AuthorizationVerdict.GRANTED,
            parameter_hash=parameter_hash,
            timestamp_mono_ns=timestamp,
            risk_level=action_spec.risk_level,
            permission_level=action_spec.permission_level,
            v0_checks=v0_checks,
            v1_checks=v1_checks,
            v2_permission_granted=True,
            v2_confirmation_ref=confirmation_ref,
            expires_at_mono_ns=expires_at,
            context_signature=context_signature or action_spec.context_signature,
            audit_seq=self._next_audit_seq(),
        )
        
        self._audit(result)
        return result
    
    def check_safety(self, action_spec: ActionSpec) -> list[SafetyCheck]:
        """Check V0 + V1 safety boundaries without granting authorization.
        
        This is useful for pre-flight checks and risk assessment.
        """
        return self._check_v0_boundaries(action_spec) + self._check_v1_safety(action_spec)
    
    def check_reversibility(self, action_spec: ActionSpec) -> bool:
        """Check if an action is reversible.
        
        Returns:
            True if the action is reversible, False otherwise
        """
        return action_spec.reversible
    
    def check_permission(
        self,
        action_spec: ActionSpec,
        user_constraints: Optional[UserConstraints] = None,
    ) -> bool:
        """Check if an action meets permission requirements.
        
        Args:
            action_spec: Action to check
            user_constraints: Optional override of instance constraints
            
        Returns:
            True if permission would be granted, False otherwise
        """
        constraints = user_constraints or self.user_constraints
        
        # Check emergency stop
        if constraints.emergency_stop:
            return False
        
        # Check agentic mode
        if not constraints.agentic_enabled and action_spec.permission_level != PermissionLevel.P0:
            return False
        
        # Check risk level
        risk_order = {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1, RiskLevel.HIGH: 2, RiskLevel.CRITICAL: 3}
        if risk_order.get(action_spec.risk_level, 99) > risk_order.get(constraints.max_risk_level, 1):
            return False
        
        # Check forbidden actions
        if action_spec.action_type in constraints.forbidden_action_types:
            return False
        
        # Check device allowlist (only if devices are specified)
        if constraints.allowed_devices is not None:
            if action_spec.device_id and action_spec.device_id not in constraints.allowed_devices:
                return False
        
        return True
    
    def _check_v0_boundaries(self, action_spec: ActionSpec) -> list[SafetyCheck]:
        """V0 boundary: Emergency stop, user veto, critical safety."""
        checks = []
        
        # Emergency stop check
        if self.user_constraints.emergency_stop:
            checks.append(SafetyCheck(
                passed=False,
                boundary="V0",
                reason="Emergency stop is active",
                details={"constraint": "emergency_stop"},
            ))
            return checks  # Fail immediately
        
        checks.append(SafetyCheck(
            passed=True,
            boundary="V0",
            reason="Emergency stop check passed",
        ))
        
        # User veto (forbidden action types)
        if action_spec.action_type in self.user_constraints.forbidden_action_types:
            checks.append(SafetyCheck(
                passed=False,
                boundary="V0",
                reason=f"Action type '{action_spec.action_type}' is forbidden",
                details={"action_type": action_spec.action_type},
            ))
            return checks
        
        checks.append(SafetyCheck(
            passed=True,
            boundary="V0",
            reason="User veto check passed",
        ))
        
        return checks
    
    def _check_v1_safety(self, action_spec: ActionSpec) -> list[SafetyCheck]:
        """V1 boundary: Safety, reversibility, resource, device health."""
        checks = []
        
        # Reversibility check for high-risk actions
        # Note: This doesn't block, just records the need for higher permission level
        # The actual confirmation requirement is enforced in V2
        checks.append(SafetyCheck(
            passed=True,
            boundary="V1",
            reason="Reversibility check passed",
        ))
        
        # Device availability check
        if action_spec.device_id:
            # In real implementation, query device manager
            # For now, simulate basic check
            if action_spec.device_id.startswith("OFFLINE_"):
                checks.append(SafetyCheck(
                    passed=False,
                    boundary="V1",
                    reason=f"Device '{action_spec.device_id}' is offline",
                    details={"device_id": action_spec.device_id},
                ))
                return checks
            
            checks.append(SafetyCheck(
                passed=True,
                boundary="V1",
                reason="Device availability check passed",
            ))
        else:
            checks.append(SafetyCheck(
                passed=True,
                boundary="V1",
                reason="No device specified - check passed",
            ))
        
        return checks
    
    def _check_v2_permission(
        self,
        action_spec: ActionSpec,
        *,
        confirmation_ref: Optional[str],
        context_signature: Optional[str],
    ) -> dict[str, Any]:
        """V2 boundary: User authorization, permission level, context binding."""
        
        # Check agentic mode
        if not self.user_constraints.agentic_enabled:
            if action_spec.permission_level != PermissionLevel.P0:
                return {
                    "granted": False,
                    "needs_confirmation": False,
                    "block_reason": BlockReason.V2_PERMISSION_DENIED,
                    "details": "Agentic mode is disabled",
                }
        
        # Check device allowlist FIRST (before risk/permission checks)
        if self.user_constraints.allowed_devices is not None:
            if action_spec.device_id and action_spec.device_id not in self.user_constraints.allowed_devices:
                return {
                    "granted": False,
                    "needs_confirmation": False,
                    "block_reason": BlockReason.V2_PERMISSION_DENIED,
                    "details": f"Device '{action_spec.device_id}' not in allowed device list",
                }
        
        # Check risk level against user constraints
        risk_order = {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1, RiskLevel.HIGH: 2, RiskLevel.CRITICAL: 3}
        if risk_order.get(action_spec.risk_level, 99) > risk_order.get(self.user_constraints.max_risk_level, 1):
            return {
                "granted": False,
                "needs_confirmation": False,
                "block_reason": BlockReason.V2_PERMISSION_DENIED,
                "details": f"Risk level {action_spec.risk_level.value} exceeds maximum {self.user_constraints.max_risk_level.value}",
            }
        
        # Strict field validation: ``reversible`` must be a real bool.
        # Truthiness is never authority here - a truthy "false"/1/object must
        # not be read as reversible, and a falsy 0/"" must not be read as
        # irreversible either. A malformed spec is refused as invalid.
        reversible = action_spec.reversible
        if not isinstance(reversible, bool):
            return {
                "granted": False,
                "needs_confirmation": False,
                "block_reason": BlockReason.INVALID_PARAMETERS,
                "details": (
                    "ActionSpec.reversible must be a bool, got "
                    f"{type(reversible).__name__}; the field is refused "
                    "instead of being coerced by truthiness"
                ),
            }

        # An irreversible action is not auto-approved by permission level
        # alone. ``UserConstraints.require_confirmation_for_irreversible``
        # (default True) demands a confirmation this build cannot verify, so
        # the action is held at NEEDS_CONFIRMATION. The constraint is
        # authoritative only when it is exactly the bool False (an explicit
        # opt-out); any other value - including falsy non-bools such as 0,
        # "" or None - keeps the requirement instead of bypassing it.
        if (reversible is False
                and action_spec.permission_level in (PermissionLevel.P0, PermissionLevel.P1)
                and self.user_constraints.require_confirmation_for_irreversible is not False):
            details = (
                "Action is irreversible and require_confirmation_for_irreversible "
                "is enabled; this build has no trusted confirmation verification, "
                "so an irreversible action is not auto-approved by permission level"
            )
            if confirmation_ref is not None:
                details += (
                    "; the supplied confirmation reference is not verifiable by "
                    "this build and does not authorize execution"
                )
            return {
                "granted": False,
                "needs_confirmation": True,
                "block_reason": None,
                "details": details,
            }

        # P0 actions: whitelist only, always allowed
        if action_spec.permission_level == PermissionLevel.P0:
            return {"granted": True, "needs_confirmation": False}
        
        # P1 actions: low impact, reversible - auto-approve
        if action_spec.permission_level == PermissionLevel.P1:
            return {"granted": True, "needs_confirmation": False}
        
        # P2/P3 actions: require user confirmation.
        #
        # Fail-closed: this build has no trusted confirmation-credential
        # verification (no confirm binder, nonce, parameter-hash binding or
        # expiry check for a user confirmation). A caller-supplied
        # ``confirmation_ref`` is therefore an unverified claim and must not
        # authorize execution, no matter its value (empty string, arbitrary
        # string, or any object). P2/P3 stay NEEDS_CONFIRMATION until a real
        # verification mechanism exists; the unverified reference is not
        # recorded as a trusted ``v2_confirmation_ref`` on the result.
        if action_spec.permission_level in (PermissionLevel.P2, PermissionLevel.P3):
            details = (
                f"Permission level {action_spec.permission_level.value} "
                "requires user confirmation"
            )
            if confirmation_ref is not None:
                details += (
                    "; the supplied confirmation reference is not verifiable by "
                    "this build and does not authorize execution"
                )
            return {
                "granted": False,
                "needs_confirmation": True,
                "block_reason": None,
                "details": details,
            }
        
        # Unknown permission level - deny
        return {
            "granted": False,
            "needs_confirmation": False,
            "block_reason": BlockReason.V2_PERMISSION_DENIED,
            "details": f"Unknown permission level: {action_spec.permission_level}",
        }
    
    def _deny_action(
        self,
        action_spec: ActionSpec,
        parameter_hash: str,
        timestamp: int,
        block_reason: Optional[BlockReason],
        details: str,
        *,
        v0_checks: list[SafetyCheck] = [],
        v1_checks: list[SafetyCheck] = [],
        v2_permission_granted: bool = False,
    ) -> AuthorizationResult:
        """Create a denial authorization result."""
        result = AuthorizationResult(
            action_id=action_spec.action_id,
            verdict=AuthorizationVerdict.DENIED if (block_reason and block_reason.name.startswith("V0_")) else AuthorizationVerdict.BLOCKED,
            parameter_hash=parameter_hash,
            timestamp_mono_ns=timestamp,
            risk_level=action_spec.risk_level,
            permission_level=action_spec.permission_level,
            v0_checks=v0_checks,
            v1_checks=v1_checks,
            v2_permission_granted=v2_permission_granted,
            block_reason=block_reason,
            block_details=details,
            audit_seq=self._next_audit_seq(),
        )
        self._audit(result)
        return result
    
    def _map_v1_block_reason(self, check: SafetyCheck) -> BlockReason:
        """Map V1 safety check failure to block reason."""
        if "device" in check.reason.lower():
            return BlockReason.V1_DEVICE_UNAVAILABLE
        if "irreversible" in check.reason.lower():
            return BlockReason.V1_IRREVERSIBLE_NO_CONFIRM
        return BlockReason.V1_RESOURCE_EXHAUSTED
    
    def _next_audit_seq(self) -> int:
        """Get next audit sequence number."""
        self._audit_sequence += 1
        return self._audit_sequence
    
    def _audit(self, result: AuthorizationResult) -> None:
        """Record authorization decision to audit trail."""
        if self._audit_callback:
            self._audit_callback(result)
