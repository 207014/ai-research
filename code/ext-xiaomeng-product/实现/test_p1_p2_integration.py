#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal P1→P2 Integration Test.

This is the simplest possible test proving P1 and P2 can work together.
No fancy demo, just the core loop.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from p1_ledger_core import PredictionLifecycleLedger, OutcomeFact
from action_gate import ActionGate, ActionSpec, PermissionLevel, RiskLevel
from body_outcome import BodyOutcome, ExecutionStatus, TerminalReason, VerificationResult, ExecutionReceipt


def test_p1_to_p2_minimal():
    """Minimal P1→P2 integration: prediction → outcome → feedback."""
    
    print("=" * 60)
    print("Minimal P1→P2 Integration Test")
    print("=" * 60)
    
    # Step 1: P1 Ledger
    print("\n[1/5] P1 Ledger...")
    ledger = PredictionLifecycleLedger(
        state_dim=2,
        n_actions=2,
        ledger_id="p1_p2_test",
    )
    print("    ✓ Ledger initialized")
    
    # Step 2: Issue Prediction
    print("\n[2/5] Issue prediction...")
    pred = ledger.issue_prediction(
        observation=[1.0, 0.0],
        action=0,
        decision='PREDICT',
    )
    print(f"    ✓ Prediction: {pred.prediction_id[:16]}...")
    
    # Step 3: ActionGate
    print("\n[3/5] ActionGate authorization...")
    gate = ActionGate()
    
    action_spec = ActionSpec(
        action_id=f"action_{pred.prediction_id[:8]}",
        action_type="test_action",
        parameters={"test": "minimal"},
        expected_effect={"success": True},
        prediction_id=pred.prediction_id,
        permission_level=PermissionLevel.P1,
        risk_level=RiskLevel.LOW,
        reversible=True,
    )
    
    auth_result = gate.authorize_action(action_spec)
    
    if auth_result.verdict.value != "GRANTED":
        print(f"    ✗ Authorization failed: {auth_result.block_reason}")
        return False
    
    print(f"    ✓ Authorization granted")
    
    # Step 4: BodyOutcome (simulated execution)
    print("\n[4/5] BodyOutcome construction...")
    
    now_ns = time.monotonic_ns()
    
    receipt = ExecutionReceipt(
        backend_type="test",
        sent_at_mono_ns=now_ns,
        executed_at_mono_ns=now_ns,
        executor_version="1.0",
        executor_status="executed",
        executor_message="Test execution",
    )
    
    verification = VerificationResult(
        status="VERIFIED",
        verifier_id="test_verifier",
        verifier_version="1.0",
        verified_at_mono_ns=now_ns,
        confidence=1.0,
        evidence_type="simulation",
        evidence_summary={"test": "passed"},
        reason=TerminalReason.VERIFIED_BY_STATE,
    )
    
    outcome = BodyOutcome(
        action_id=action_spec.action_id,
        prediction_id=pred.prediction_id,
        execution_status=ExecutionStatus.VERIFIED,
        terminal_reason=TerminalReason.VERIFIED_BY_STATE,
        completed_at_mono_ns=now_ns,
        execution_receipt=receipt,
        verification_result=verification,
    )
    
    # Use is_success() to determine credit
    credit = 1.0 if outcome.is_success() else 0.0
    print(f"    ✓ Outcome created, credit: {credit}")
    
    # Step 5: Feedback to P1
    print("\n[5/5] Submit to P1...")
    
    # Create OutcomeFact from BodyOutcome
    outcome_fact = OutcomeFact(
        raw_status="VERIFIED" if outcome.is_success() else "FAILED",
        prediction_id=pred.prediction_id,
        evidence=outcome.to_dict(),
    )
    
    ledger.submit_outcome(
        outcome=outcome_fact,
        prediction_id=pred.prediction_id,
    )
    
    history = ledger.get_history()
    
    if len(history) != 1:
        print(f"    ✗ Expected 1 history entry, got {len(history)}")
        return False
    
    print(f"    ✓ Feedback submitted")
    print(f"    ✓ History: {len(history)} entry")
    
    # Success
    print("\n" + "=" * 60)
    print("✓✓✓ P1→P2 INTEGRATION SUCCESS ✓✓✓")
    print("=" * 60)
    print("\nProof:")
    print("  1. P1 issued prediction ✓")
    print("  2. ActionGate authorized ✓")
    print("  3. BodyOutcome constructed ✓")
    print("  4. P1 received feedback ✓")
    print("  5. Complete loop closed ✓")
    print("\n🚀 P1+P2 connected successfully!")
    
    return True


if __name__ == "__main__":
    try:
        success = test_p1_to_p2_minimal()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Test failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
