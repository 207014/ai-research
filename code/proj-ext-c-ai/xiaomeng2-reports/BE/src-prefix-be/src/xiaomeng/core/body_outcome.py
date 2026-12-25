"""P2 BodyOutcome: Real action execution result contract.

This module implements the execution outcome contract for P2 phase (real
body feedback). It enforces the principle that "execution success != goal
success" and requires independent verification.

State machine (terminal states, write-once):
  SENT -> EXECUTED -> VERIFIED
       -> EXECUTED -> FAILED
       -> EXECUTED -> INCONCLUSIVE
  SENT -> FAILED
  SENT -> CANCELLED

Key principles:
  - Independent verification: executor cannot report VERIFIED
  - Terminal state immutability: VERIFIED/FAILED/INCONCLUSIVE written once
  - Evidence requirement: no evidence = INCONCLUSIVE, not VERIFIED
  - Simulation isolation: sim_only can never become VERIFIED
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Optional


class ExecutionStatus(str, Enum):
    """Action execution lifecycle status.
    
    Non-terminal states:
      SENT: Request delivered to executor
      EXECUTED: Executor reports completion (but not verified)
      
    Terminal states (write-once):
      VERIFIED: Independent verifier confirms expected effect
      FAILED: Verifier confirms failure or error
      INCONCLUSIVE: Insufficient evidence or conflicting signals
      CANCELLED: Explicitly cancelled before/during execution
    """
    SENT = "SENT"
    EXECUTED = "EXECUTED"
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    INCONCLUSIVE = "INCONCLUSIVE"
    CANCELLED = "CANCELLED"


class TerminalReason(str, Enum):
    """Reason codes for terminal execution states."""
    # VERIFIED reasons
    VERIFIED_BY_VISUAL = "VERIFIED_BY_VISUAL"
    VERIFIED_BY_STATE = "VERIFIED_BY_STATE"
    VERIFIED_BY_TOOL_RESULT = "VERIFIED_BY_TOOL_RESULT"
    VERIFIED_BY_AUDIO = "VERIFIED_BY_AUDIO"
    VERIFIED_MULTI_EVIDENCE = "VERIFIED_MULTI_EVIDENCE"
    
    # FAILED reasons
    FAILED_EXECUTOR_ERROR = "FAILED_EXECUTOR_ERROR"
    FAILED_PRECONDITION = "FAILED_PRECONDITION"
    FAILED_TIMEOUT = "FAILED_TIMEOUT"
    FAILED_DEVICE_ERROR = "FAILED_DEVICE_ERROR"
    FAILED_VERIFICATION_MISMATCH = "FAILED_VERIFICATION_MISMATCH"
    FAILED_UNEXPECTED_STATE = "FAILED_UNEXPECTED_STATE"
    
    # INCONCLUSIVE reasons
    INCONCLUSIVE_NO_EVIDENCE = "INCONCLUSIVE_NO_EVIDENCE"
    INCONCLUSIVE_CONFLICTING_EVIDENCE = "INCONCLUSIVE_CONFLICTING_EVIDENCE"
    INCONCLUSIVE_CONTEXT_CHANGED = "INCONCLUSIVE_CONTEXT_CHANGED"
    INCONCLUSIVE_VERIFIER_UNAVAILABLE = "INCONCLUSIVE_VERIFIER_UNAVAILABLE"
    INCONCLUSIVE_OBSERVATION_FAILED = "INCONCLUSIVE_OBSERVATION_FAILED"
    
    # CANCELLED reasons
    CANCELLED_USER = "CANCELLED_USER"
    CANCELLED_EMERGENCY_STOP = "CANCELLED_EMERGENCY_STOP"
    CANCELLED_TIMEOUT = "CANCELLED_TIMEOUT"
    CANCELLED_PRECONDITION_LOST = "CANCELLED_PRECONDITION_LOST"


@dataclass(frozen=True)
class ExecutionReceipt:
    """Receipt from executor (backend) when action is sent/executed.
    
    This is NOT verification - it's just confirmation that the executor
    attempted the action.
    """
    backend_type: str  # "real", "simulated", "tool"
    sent_at_mono_ns: int
    executed_at_mono_ns: Optional[int]
    executor_version: str
    executor_status: Literal["sent", "executed", "rejected", "error"]
    executor_message: str = ""
    executor_data: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return {
            "backend_type": self.backend_type,
            "sent_at_mono_ns": self.sent_at_mono_ns,
            "executed_at_mono_ns": self.executed_at_mono_ns,
            "executor_version": self.executor_version,
            "executor_status": self.executor_status,
            "executor_message": self.executor_message,
            "executor_data": self.executor_data,
        }


@dataclass(frozen=True)
class VerificationResult:
    """Result from independent verifier.
    
    This is the ONLY way to reach VERIFIED status. The executor's receipt
    is never sufficient for verification.
    """
    status: Literal["VERIFIED", "FAILED", "INCONCLUSIVE"]
    verifier_id: str
    verifier_version: str
    verified_at_mono_ns: int
    confidence: float  # 0.0 to 1.0
    
    # Evidence that supports this verification
    evidence_type: str  # "visual", "state_probe", "tool_result", "audio", "multi"
    evidence_refs: list[str] = field(default_factory=list)
    evidence_summary: dict[str, Any] = field(default_factory=dict)
    
    # Why this status was chosen
    reason: Optional[TerminalReason] = None
    details: str = ""
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return {
            "status": self.status,
            "verifier_id": self.verifier_id,
            "verifier_version": self.verifier_version,
            "verified_at_mono_ns": self.verified_at_mono_ns,
            "confidence": self.confidence,
            "evidence_type": self.evidence_type,
            "evidence_refs": self.evidence_refs,
            "evidence_summary": self.evidence_summary,
            "reason": self.reason.value if self.reason else None,
            "details": self.details,
        }


@dataclass
class BodyOutcome:
    """Complete outcome of a real body action.
    
    This is the authoritative record of what happened when an action was
    attempted in the real world. It progresses through states and ends in
    one of three terminal states: VERIFIED, FAILED, or INCONCLUSIVE.
    
    Terminal state immutability: once status reaches VERIFIED/FAILED/
    INCONCLUSIVE, it cannot be changed. Corrections require a new action.
    """
    action_id: str
    prediction_id: Optional[str]
    
    # Execution lifecycle
    execution_status: ExecutionStatus
    execution_receipt: Optional[ExecutionReceipt] = None
    
    # Independent verification (required for VERIFIED)
    verification_result: Optional[VerificationResult] = None
    
    # Terminal state information
    terminal_reason: Optional[TerminalReason] = None
    terminal_details: str = ""
    completed_at_mono_ns: Optional[int] = None
    
    # Context binding
    state_before_ref: Optional[str] = None
    state_after_ref: Optional[str] = None
    parameter_hash: Optional[str] = None
    
    # Resource accounting
    resource_delta: dict[str, Any] = field(default_factory=dict)
    
    # Metadata
    created_at_mono_ns: int = field(default_factory=lambda: int(time.monotonic() * 1e9))
    schema_version: str = "body-outcome-v1"
    
    def __post_init__(self):
        """Validate outcome consistency."""
        self._validate()
    
    def _validate(self) -> None:
        """Validate outcome state consistency."""
        # Terminal states must have terminal reason
        if self.execution_status in (ExecutionStatus.VERIFIED, ExecutionStatus.FAILED, 
                                     ExecutionStatus.INCONCLUSIVE, ExecutionStatus.CANCELLED):
            if self.terminal_reason is None:
                raise ValueError(f"Terminal status {self.execution_status.value} requires terminal_reason")
            if self.completed_at_mono_ns is None:
                raise ValueError(f"Terminal status {self.execution_status.value} requires completed_at_mono_ns")
        
        # VERIFIED requires verification result
        if self.execution_status == ExecutionStatus.VERIFIED:
            if self.verification_result is None:
                raise ValueError("VERIFIED status requires verification_result")
            if self.verification_result.status != "VERIFIED":
                raise ValueError("verification_result.status must be VERIFIED for VERIFIED outcome")
            if self.verification_result.confidence < 0.7:
                raise ValueError(f"VERIFIED requires confidence >= 0.7, got {self.verification_result.confidence}")
        
        # FAILED can have verification result (confirmed failure) or just executor error
        if self.execution_status == ExecutionStatus.FAILED:
            # If we have verification, it should confirm failure
            if self.verification_result is not None:
                if self.verification_result.status != "FAILED":
                    raise ValueError("verification_result.status should be FAILED for FAILED outcome")
        
        # INCONCLUSIVE requires verification result showing why we can't verify
        if self.execution_status == ExecutionStatus.INCONCLUSIVE:
            if self.verification_result is None:
                raise ValueError("INCONCLUSIVE status requires verification_result explaining why")
            if self.verification_result.status != "INCONCLUSIVE":
                raise ValueError("verification_result.status must be INCONCLUSIVE")
        
        # EXECUTED requires execution receipt
        if self.execution_status in (ExecutionStatus.EXECUTED, ExecutionStatus.VERIFIED, 
                                     ExecutionStatus.FAILED, ExecutionStatus.INCONCLUSIVE):
            if self.execution_receipt is None:
                raise ValueError(f"{self.execution_status.value} requires execution_receipt")
        
        # Simulation backend cannot produce VERIFIED
        if self.execution_receipt and self.execution_receipt.backend_type == "simulated":
            if self.execution_status == ExecutionStatus.VERIFIED:
                raise ValueError("Simulated backend cannot produce VERIFIED status")
    
    def is_terminal(self) -> bool:
        """Check if outcome has reached a terminal state."""
        return self.execution_status in (
            ExecutionStatus.VERIFIED,
            ExecutionStatus.FAILED,
            ExecutionStatus.INCONCLUSIVE,
            ExecutionStatus.CANCELLED,
        )
    
    def is_success(self) -> bool:
        """Check if outcome represents verified success."""
        return self.execution_status == ExecutionStatus.VERIFIED
    
    def advance_to_sent(self, receipt: ExecutionReceipt) -> BodyOutcome:
        """Advance to SENT state.
        
        Returns a new BodyOutcome with updated state.
        """
        if self.execution_status != ExecutionStatus.SENT:
            raise ValueError(f"Cannot advance to SENT from {self.execution_status.value}")
        
        return BodyOutcome(
            action_id=self.action_id,
            prediction_id=self.prediction_id,
            execution_status=ExecutionStatus.SENT,
            execution_receipt=receipt,
            state_before_ref=self.state_before_ref,
            parameter_hash=self.parameter_hash,
            created_at_mono_ns=self.created_at_mono_ns,
            schema_version=self.schema_version,
        )
    
    def advance_to_executed(self, receipt: ExecutionReceipt) -> BodyOutcome:
        """Advance to EXECUTED state.
        
        Returns a new BodyOutcome with updated state.
        """
        if self.execution_status not in (ExecutionStatus.SENT, ExecutionStatus.EXECUTED):
            raise ValueError(f"Cannot advance to EXECUTED from {self.execution_status.value}")
        
        return BodyOutcome(
            action_id=self.action_id,
            prediction_id=self.prediction_id,
            execution_status=ExecutionStatus.EXECUTED,
            execution_receipt=receipt,
            state_before_ref=self.state_before_ref,
            state_after_ref=self.state_after_ref,
            parameter_hash=self.parameter_hash,
            created_at_mono_ns=self.created_at_mono_ns,
            schema_version=self.schema_version,
        )
    
    def advance_to_terminal(
        self,
        status: Literal["VERIFIED", "FAILED", "INCONCLUSIVE", "CANCELLED"],
        reason: TerminalReason,
        details: str = "",
        *,
        verification_result: Optional[VerificationResult] = None,
        state_after_ref: Optional[str] = None,
        resource_delta: Optional[dict[str, Any]] = None,
        completed_at_mono_ns: Optional[int] = None,
    ) -> BodyOutcome:
        """Advance to a terminal state (write-once).
        
        Args:
            status: Terminal status to set
            reason: Why this terminal status was chosen
            details: Human-readable details
            verification_result: Independent verification (required for VERIFIED)
            state_after_ref: Reference to state after execution
            resource_delta: Resources consumed/affected
            completed_at_mono_ns: Completion timestamp
            
        Returns:
            New BodyOutcome with terminal state
            
        Raises:
            ValueError: If already terminal or validation fails
        """
        if self.is_terminal():
            raise ValueError(f"Cannot change terminal state {self.execution_status.value} to {status}")
        
        completed_at = completed_at_mono_ns or int(time.monotonic() * 1e9)
        
        outcome = BodyOutcome(
            action_id=self.action_id,
            prediction_id=self.prediction_id,
            execution_status=ExecutionStatus(status),
            execution_receipt=self.execution_receipt,
            verification_result=verification_result,
            terminal_reason=reason,
            terminal_details=details,
            completed_at_mono_ns=completed_at,
            state_before_ref=self.state_before_ref,
            state_after_ref=state_after_ref or self.state_after_ref,
            parameter_hash=self.parameter_hash,
            resource_delta=resource_delta or self.resource_delta,
            created_at_mono_ns=self.created_at_mono_ns,
            schema_version=self.schema_version,
        )
        
        # Validation happens in __post_init__
        return outcome
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict for persistence."""
        return {
            "action_id": self.action_id,
            "prediction_id": self.prediction_id,
            "execution_status": self.execution_status.value,
            "execution_receipt": self.execution_receipt.to_dict() if self.execution_receipt else None,
            "verification_result": self.verification_result.to_dict() if self.verification_result else None,
            "terminal_reason": self.terminal_reason.value if self.terminal_reason else None,
            "terminal_details": self.terminal_details,
            "completed_at_mono_ns": self.completed_at_mono_ns,
            "state_before_ref": self.state_before_ref,
            "state_after_ref": self.state_after_ref,
            "parameter_hash": self.parameter_hash,
            "resource_delta": self.resource_delta,
            "created_at_mono_ns": self.created_at_mono_ns,
            "schema_version": self.schema_version,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BodyOutcome:
        """Reconstruct from persisted dict."""
        execution_receipt = None
        if data.get("execution_receipt"):
            receipt_data = data["execution_receipt"]
            execution_receipt = ExecutionReceipt(
                backend_type=receipt_data["backend_type"],
                sent_at_mono_ns=receipt_data["sent_at_mono_ns"],
                executed_at_mono_ns=receipt_data.get("executed_at_mono_ns"),
                executor_version=receipt_data["executor_version"],
                executor_status=receipt_data["executor_status"],
                executor_message=receipt_data.get("executor_message", ""),
                executor_data=receipt_data.get("executor_data", {}),
            )
        
        verification_result = None
        if data.get("verification_result"):
            vr_data = data["verification_result"]
            verification_result = VerificationResult(
                status=vr_data["status"],
                verifier_id=vr_data["verifier_id"],
                verifier_version=vr_data["verifier_version"],
                verified_at_mono_ns=vr_data["verified_at_mono_ns"],
                confidence=vr_data["confidence"],
                evidence_type=vr_data["evidence_type"],
                evidence_refs=vr_data.get("evidence_refs", []),
                evidence_summary=vr_data.get("evidence_summary", {}),
                reason=TerminalReason(vr_data["reason"]) if vr_data.get("reason") else None,
                details=vr_data.get("details", ""),
            )
        
        return cls(
            action_id=data["action_id"],
            prediction_id=data.get("prediction_id"),
            execution_status=ExecutionStatus(data["execution_status"]),
            execution_receipt=execution_receipt,
            verification_result=verification_result,
            terminal_reason=TerminalReason(data["terminal_reason"]) if data.get("terminal_reason") else None,
            terminal_details=data.get("terminal_details", ""),
            completed_at_mono_ns=data.get("completed_at_mono_ns"),
            state_before_ref=data.get("state_before_ref"),
            state_after_ref=data.get("state_after_ref"),
            parameter_hash=data.get("parameter_hash"),
            resource_delta=data.get("resource_delta", {}),
            created_at_mono_ns=data["created_at_mono_ns"],
            schema_version=data.get("schema_version", "body-outcome-v1"),
        )


def create_initial_outcome(
    action_id: str,
    prediction_id: Optional[str] = None,
    *,
    state_before_ref: Optional[str] = None,
    parameter_hash: Optional[str] = None,
) -> BodyOutcome:
    """Create a new outcome in initial SENT state."""
    return BodyOutcome(
        action_id=action_id,
        prediction_id=prediction_id,
        execution_status=ExecutionStatus.SENT,
        state_before_ref=state_before_ref,
        parameter_hash=parameter_hash,
    )
