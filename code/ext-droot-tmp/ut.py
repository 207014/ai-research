"""Test negative regression: feedback certificate rejects buffer_size expansion.

This test verifies that ordinary feedback certificates correctly reject semantic
changes (buffer_size expansion) as REPLAY_EVIDENCE_ONLY because past replay
evidence does not justify future deployment of a changed learning capacity.

Test chain:
1. Runtime accumulates learning through normal lifecycle
2. High error trend triggers adaptive capacity expansion candidate
3. Certificate verification correctly identifies this as semantic change
4. Rejection as REPLAY_EVIDENCE_ONLY (not INVALID_CERTIFICATE)
5. Core state unchanged after rejection

This is a negative regression test: it proves the certificate system is working
correctly by rejecting what it should reject, not by accepting improvements.

Evaluation isolation: measure_action_error() uses copy.deepcopy(runtime) so live
Runtime state (sequence, budget, organ, records, experience model) is fully
unchanged. This is a ToySignalOrgan-specific approach (pure-memory, stateful
organ, no checkpoints, no pending actions); general Runtime evaluation requires
proper isolation API (not yet implemented).

Red line acknowledgment: This test does NOT claim "通用智能 achieved", "autonomous
growth complete", or "sustained improvement proven". It only checks that the
certificate system correctly rejects semantic changes when only replay evidence
is available (the expected behavior per FORGETTING_CONTRACT.md).
"""

import math

from mind_seed.core import CoreConfig, SeedCore
from mind_seed.gate import GoalSpec
from mind_seed.organ import ToySignalOrgan
from mind_seed.runtime import SeedRuntime


def measure_action_error(runtime, test_cases):
    """Measure mean absolute action error over test cases.

    Returns mean absolute error between Runtime's chosen action and expected output.
    Uses deepcopy for fully isolated evaluation — live Runtime unchanged.

    SCOPE RESTRICTION: This deepcopy approach works only for ToySignalOrgan tests
    (pure-memory, stateful organ, no checkpoints, no pending actions). General
    Runtime evaluation requires a proper isolation API (not yet implemented).

    Each test case has "inputs" (dict of observations, e.g. {"obs.signal": 0.25})
    and "outputs" (dict of expected motor values, e.g. {"act.motor": 0.25}).
    """
    import copy
    errors = []
    for case in test_cases:
        # Create fully independent evaluation copy (ToySignalOrgan-specific)
        eval_runtime = copy.deepcopy(runtime)

        # Set organ's signal state to match test case input
        if "obs.signal" in case["inputs"]:
            eval_runtime.organ.signal = case["inputs"]["obs.signal"]

        # Tick without learning to measure current prediction quality
        # Note: tick(learn=False) still advances budget/sequence/organ in the eval copy
        result = eval_runtime.tick(learn=False)

        # tick returns settled action under ``actions``; require field so changed
        # result shape cannot silently turn measurement into empty list and inf.
        actions = result.get("actions")
        assert isinstance(actions, dict) and "act.motor" in actions, (
            f"tick result did not contain a settled act.motor action: {result}"
        )
        predicted_motor = actions["act.motor"]
        expected_motor = case["outputs"]["act.motor"]
        error = abs(predicted_motor - expected_motor)
        errors.append(error)

    return sum(errors) / len(errors) if errors else float("inf")


def test_rewrite_semantic_rejection():
    """Verify feedback certificate correctly rejects buffer_size expansion.

    Setup:
    - Runtime with feedback goal (ordinary feedback certificate path)
    - Small initial buffer_size (16) to make expansion likely
    - Training creates high error trend to trigger adaptive candidate

    Expected behavior:
    - Adaptive candidate proposes buffer_size expansion
    - Certificate verifies correctly: detects semantic change
    - Rejection as REPLAY_EVIDENCE_ONLY (deployment_admissible=False)
    - Core state unchanged after rejection

    This is a NEGATIVE REGRESSION TEST: it proves the certificate system works
    by correctly rejecting what it should reject, not by accepting improvements.
    """
    # Create Runtime with feedback goal (ordinary certificate path)
    config = CoreConfig(initial_nodes=4, initial_edges=4, seed=42)
    runtime = SeedRuntime.local(
        SeedCore(config), ToySignalOrgan(drift=0.0), budget=5000.0
    )
    runtime.set_goal(GoalSpec.feedback(), authority="owner")

    # Ensure experience model exists with small initial buffer_size
    runtime.core.ensure_experience()
    runtime.core.memory["experience_model"]["buffer_size"] = 16
    runtime.core.memory["experience_model"]["max_programs"] = 0

    # Training phase: create worsening error trend to trigger adaptive
    import random
    rng = random.Random(99)

    # First 16 iterations: consistent feedback → low error
    for i in range(16):
        tick_result = runtime.tick(learn=True)
        cmd = tick_result.get("command_id")
        if cmd:
            action = tick_result.get("actions", {}).get("act.motor", 0.0)
            runtime.feedback(
                evaluation_id=f"train_{i}",
                command_id=cmd,
                value=action,
                authority="owner",
                search=False
            )

    # Next 32 iterations: random feedback → high error, worsening trend
    for i in range(16, 48):
        tick_result = runtime.tick(learn=True)
        cmd = tick_result.get("command_id")
        if cmd:
            value = rng.random()
            runtime.feedback(
                evaluation_id=f"train_{i}",
                command_id=cmd,
                value=value,
                authority="owner",
                search=False
            )

    # Verify high error trend exists
    model = runtime.core.memory["experience_model"]
    recent_bits = model["recent_bits"][-16:]
    mean_error = sum(recent_bits) / len(recent_bits)

    print(f"\nMean error: {mean_error:.3f}")
    print(f"Recent bits: {[round(x, 2) for x in recent_bits[-5:]]}")

    # Verify adaptive candidate would be generated
    adaptive = runtime.core._prioritize_experience_rewrites()
    assert adaptive is not None, (
        f"High error should trigger adaptive candidates, got None. "
        f"mean_error={mean_error:.3f}"
    )
    print(f"Adaptive proposals: {adaptive}")

    # Generate candidate through normal path
    context = runtime._rewrite_context()
    assert context is not None, "Runtime should have feedback context"

    proposal = runtime.core.next_rewrite(context)

    # Proposal must be generated; None is test failure (not explicit negative result)
    assert proposal is not None, (
        "Expected adaptive candidate from high error trend, got None. "
        "This is a test failure (fixture did not trigger expected candidate)."
    )

    print(f"\nProposal operations: {proposal.operations}")
    print(f"Proposal source: {proposal.source}")
    print(f"Base digest: {proposal.base_digest}")

    # The candidate must really be an adaptive_experience capacity expansion.
    # Without this assertion a different semantic change could satisfy the
    # rejection checks below and the test would still claim to have verified
    # buffer_size expansion.
    assert proposal.source == "XXX", (
        f"Expected adaptive_experience proposal, got source={proposal.source!r}"
    )
    assert proposal.operations == [{"op": "experience", "field": "buffer_size", "value": 32}], (
        f"Expected buffer_size expansion to 32, got operations={proposal.operations!r}"
    )

    # Record pre-commit state
    pre_digest = runtime.core.state_digest()
    pre_buffer = runtime.core.memory["experience_model"]["buffer_size"]
    pre_rewrite_count = runtime.core.rewrite_count
    pre_audit_length = len(runtime.rewrite_audit)

    # Attempt commit (real certificate)
    result = runtime.commit_rewrite(proposal)

    print(f"\nCommit result: {result}")
    print(f"Accepted: {result.get('accepted')}, Status: {result.get('status')}")

    # Expected rejection: REPLAY_EVIDENCE_ONLY
    assert not result.get("accepted"), (
        "Feedback certificate should reject buffer_size expansion as semantic change"
    )
    assert result.get("status") == "REPLAY_EVIDENCE_ONLY", (
        f"Expected REPLAY_EVIDENCE_ONLY for semantic change, got {result.get('status')}"
    )

    # Verify certificate identified semantic change
    cert = result.get("certificate")
    assert cert is not None, "Certificate should be present in rejection result"
    assert cert.get("deployment_admissible") is False, (
        "deployment_admissible should be False for semantic change"
    )

    # Verify Core state unchanged after rejection
    post_digest = runtime.core.state_digest()
    assert post_digest == pre_digest, (
        "Rejected rewrite must not change Core state"
    )

    post_buffer = runtime.core.memory["experience_model"]["buffer_size"]
    assert post_buffer == pre_buffer, (
        f"buffer_size should remain {pre_buffer}, got {post_buffer}"
    )

    post_rewrite_count = runtime.core.rewrite_count
    assert post_rewrite_count == pre_rewrite_count, (
        f"Rewrite count should remain {pre_rewrite_count}, got {post_rewrite_count}"
    )
    post_audit_length = len(runtime.rewrite_audit)
    assert post_audit_length == pre_audit_length, (
        f"Rewrite audit length should remain {pre_audit_length}, got {post_audit_length}"
    )

    # Verify result contains source and operations_digest
    assert "source" in result, "Result should contain source"
    assert "operations_digest" in result, "Result should contain operations_digest"
    assert result["source"] == proposal.source, "Result source should match proposal"

    print(f"\n[RESULT] REPLAY_EVIDENCE_ONLY - Certificate correctly rejected semantic change")
    print(f"  deployment_admissible: {cert.get('deployment_admissible')}")
    print(f"  Core state unchanged")
    print(f"  buffer_size: {pre_buffer} (unchanged)")
    print(f"  source: {result['source']}")
    print("Test complete: certificate system enforced semantic rejection correctly.")


def test_isolated_evaluation_unchanged_state_toyorgan():
    """Verify the measurement helper leaves the live ToySignalOrgan Runtime unchanged.

    SCOPE RESTRICTION: This test is specific to ToySignalOrgan (pure-memory,
    stateful organ, no checkpoints, no pending actions). General Runtime evaluation
    requires a proper isolation API (not yet implemented).
    """
    runtime = SeedRuntime.local(
        SeedCore(CoreConfig(initial_nodes=4, initial_edges=4, seed=123)),
        ToySignalOrgan(drift=0.0),
        budget=1000.0
    )
    runtime.set_goal(GoalSpec.feedback(), authority="owner")

    # Assert the preconditions this measurement approach depends on.
    assert isinstance(runtime.organ, ToySignalOrgan), "measurement requires ToySignalOrgan"
    assert runtime.checkpoints is None, "measurement requires no checkpoint writer"
    assert runtime.pending_effect is None, "measurement requires no pending action"

    # Train a bit
    for i in range(8):
        tick_result = runtime.tick(learn=True)
        cmd = tick_result.get("command_id")
        if cmd:
            runtime.feedback(
                evaluation_id=f"train_{i}",
                command_id=cmd,
                value=0.5,
                authority="owner",
                search=False
            )

    test_cases = [
        {"inputs": {"obs.signal": 0.25}, "outputs": {"act.motor": 0.25}},
        {"inputs": {"obs.signal": 0.75}, "outputs": {"act.motor": 0.75}},
    ]

    # Full state before measurement
    state_before = runtime.state_dict()

    # Call the real measurement function, not a re-implementation.
    mae = measure_action_error(runtime, test_cases)

    # The measurement must return a finite, non-negative mean absolute error.
    assert isinstance(mae, float) and math.isfinite(mae), (
        f"Measurement must return a finite MAE, got {mae!r}"
    )
    assert mae >= 0.0, f"Measurement must be non-negative, got {mae!r}"

    # Live runtime state must be fully unchanged
    state_after = runtime.state_dict()
    assert state_before == state_after, (
        "Deepcopy evaluation must not affect live Runtime state"
    )

    print(f"[RESULT] Deepcopy evaluation preserves live Runtime state (ToySignalOrgan-specific), MAE={mae:.6f}")
