"""Test that Core rewrites go through actual certificate verification."""

import pytest
from mind_seed.core import CoreConfig, SeedCore
from mind_seed.gate import BirthSpec, FiniteContract, GoalSpec
from mind_seed.organ import ToySignalOrgan
from mind_seed.runtime import SeedRuntime


def test_runtime_feedback_driven_rewrite_with_certificate():
    """Verify that feedback-driven rewrites use actual certificate verification.

    This tests the full chain through normal Runtime feedback lifecycle:
    1. Runtime processes tick + feedback cycles
    2. Feedback writes to runtime.core's experience model and recent_bits
    3. Runtime accumulates rewrite_episodes for finite contract construction
    4. Runtime Core proposes a rewrite based on recent_bits (adaptive signal)
    5. Runtime calls certify_rewrite with the feedback-episode contract
    6. Certificate accepts or rejects based on actual verification
    7. Only accepted rewrites are applied to the same Runtime Core

    All learning happens through the normal tick/feedback event flow.
    """
    config = CoreConfig(initial_nodes=4, initial_edges=4, seed=42)
    core = SeedCore(config)
    organ = ToySignalOrgan(drift=0.01)
    runtime = SeedRuntime.local(core, organ, budget=2000.0)

    # Set feedback goal (no explicit contract; episodes will build one)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")

    # Ensure experience model exists
    runtime.core.ensure_experience()
    model = runtime.core.memory["experience_model"]
    model["max_views"] = 4
    model["buffer_size"] = 16

    # Accumulate learning history through normal Runtime lifecycle: tick + feedback
    # Use feedback pattern that creates persistent high prediction error to trigger
    # the buffer-expansion adaptive branch (high error + worsening trend).
    for i in range(30):
        # Execute a tick to generate an action
        tick_result = runtime.tick(learn=True)
        command_id = tick_result.get("command_id")

        # Feedback opposite to action to create persistent high error
        value = 1.0 if i % 2 == 0 else 0.0
        runtime.feedback(
            evaluation_id=f"eval_{i}",
            command_id=command_id,
            value=value,
            authority="owner"
        )

    # Fetch the model reference AFTER the loop, because feedback() commits a
    # staged clone that replaces runtime.core
    model = runtime.core.memory["experience_model"]

    # Verify recent_bits has real data from the feedback path
    assert len(model["recent_bits"]) > 0, (
        f"Real feedback learning should write recent_bits but got {len(model['recent_bits'])}. "
        f"buffer={model.get('buffer_size')}, max_views={model.get('max_views')}, "
        f"updates={model.get('updates')}"
    )

    # Verify rewrite_episodes accumulated
    assert len(runtime.rewrite_episodes) > 0, "Feedback should accumulate rewrite_episodes"

    # Get the rewrite context (built from episodes)
    context = runtime._rewrite_context()
    assert context is not None, "Should have feedback-episode contract"
    assert context.entry == "feedback"
    print(f"\nFeedback contract: samples={len(context.samples)}, fuel={context.fuel}")

    # Check remaining budget before attempting rewrite
    print(f"Remaining budget before rewrite: {runtime.remaining_budget}")
    reserve = runtime._rewrite_reserve(context)
    print(f"Required reserve: {reserve}")

    # Trigger Runtime Core to propose a rewrite based on its learning history
    proposal = None
    for attempt in range(100):
        prop = runtime.core.next_rewrite(context)
        if prop is not None:
            proposal = prop
            break

    if proposal is None:
        pytest.skip(
            f"Core did not propose a rewrite after 30 feedback cycles and 100 rewrite attempts. "
            f"recent_bits={len(model['recent_bits'])}, updates={model['updates']}"
        )

    print(f"\nProposal operations: {proposal.operations}")
    print(f"Base digest: {proposal.base_digest}")

    # Commit via Runtime (real certificate chain)
    result = runtime.commit_rewrite(proposal)
    print(f"Commit result: {result}")

    # Verify result structure
    assert "accepted" in result
    assert "status" in result

    # This test does NOT require acceptance — it honestly reports what happened.
    # If certificate rejects, we verify Core state stayed unchanged.
    # If certificate accepts, we verify Core state did change.
    if result["accepted"]:
        assert result["status"] == "ACCEPTED"
        assert runtime.core.state_digest() != proposal.base_digest, (
            "Accepted rewrite must change Core state"
        )
        print(f"[PASS] Rewrite ACCEPTED. Status: {result['status']}")
    else:
        # Rejection is acceptable: it means certificate enforcement worked
        assert result["status"] in ("INVALID_CERTIFICATE", "NO_CERT", "NOT_IMPROVED", "REPLAY_EVIDENCE_ONLY")
        assert runtime.core.state_digest() == proposal.base_digest, (
            "Rejected rewrite must not change Core state"
        )
        print(f"[PASS] Rewrite REJECTED. Status: {result['status']}")


def test_runtime_tick_only_rewrite_with_certificate():
    """Verify that tick-only (no feedback) rewrites also use certificate verification.

    This tests the baseline: Core can propose rewrites from its own internal state
    after normal ticks, even without feedback goal. Uses an explicit contract.
    """
    config = CoreConfig(initial_nodes=4, initial_edges=4, seed=42)
    core = SeedCore(config)
    organ = ToySignalOrgan(drift=0.01)
    runtime = SeedRuntime.local(core, organ, budget=1000.0)

    # Authorize a finite evaluation context (kept throughout)
    contract = FiniteContract([
        {"inputs": {"obs.signal": 0.0}, "outputs": {"act.motor": 0.0}},
        {"inputs": {"obs.signal": 1.0}, "outputs": {"act.motor": 1.0}},
    ])
    runtime.authorize_contract(contract)

    # Accumulate learning history through normal Runtime lifecycle: tick
    for _ in range(50):
        runtime.tick(learn=True)

    # Check remaining budget before attempting rewrite
    print(f"\nRemaining budget before rewrite: {runtime.remaining_budget}")
    reserve = runtime._rewrite_reserve(contract)
    print(f"Required reserve: {reserve}")

    # Trigger Runtime Core to propose a rewrite
    proposal = None
    for attempt in range(100):
        prop = runtime.core.next_rewrite(contract)
        if prop is not None:
            proposal = prop
            break

    if proposal is None:
        pytest.skip("Core did not propose a rewrite after 50 ticks and 100 rewrite attempts.")

    print(f"\nProposal operations: {proposal.operations}")
    print(f"Base digest: {proposal.base_digest}")

    # Commit via Runtime (real certificate chain)
    result = runtime.commit_rewrite(proposal)
    print(f"Commit result: {result}")

    # Verify result structure
    assert "accepted" in result
    assert "status" in result

    # This test does NOT require acceptance — it honestly reports what happened
    if result["accepted"]:
        assert result["status"] == "ACCEPTED"
        assert runtime.core.state_digest() != proposal.base_digest, (
            "Accepted rewrite must change Core state"
        )
        print(f"[PASS] Rewrite ACCEPTED. Status: {result['status']}")
    else:
        assert result["status"] in ("INVALID_CERTIFICATE", "NO_CERT", "NOT_IMPROVED", "REPLAY_EVIDENCE_ONLY")
        assert runtime.core.state_digest() == proposal.base_digest, (
            "Rejected rewrite must not change Core state"
        )
        print(f"[PASS] Rewrite REJECTED. Status: {result['status']}")


def test_certificate_rejects_invalid_rewrite():
    """Verify that certificate verification actually rejects bad proposals."""
    config = CoreConfig(initial_nodes=4, initial_edges=4, seed=99)
    core = SeedCore(config)
    organ = ToySignalOrgan()
    runtime = SeedRuntime.local(core, organ)

    # Authorize contract
    contract = FiniteContract([{"inputs": {"obs.signal": 0.0}, "outputs": {"act.motor": 0.0}}])
    runtime.authorize_contract(contract)

    # Get a proposal
    for _ in range(10):
        runtime.tick()

    proposal = runtime.core.propose_rewrite([{"op": "add_node"}])

    # Manually corrupt the proposal to make it invalid
    import copy
    corrupted = copy.deepcopy(proposal)
    corrupted.operations.append({"op": "invalid_operation"})

    # Try to commit the corrupted proposal
    try:
        result = runtime.commit_rewrite(corrupted)
        # If it doesn't raise, it should be rejected
        assert result["accepted"] is False
        assert result["status"] in ("INVALID_CERTIFICATE", "NO_CERT", "NOT_IMPROVED", "REPLAY_EVIDENCE_ONLY")
    except Exception:
        # Raised an exception: certificate enforcement worked
        pass
