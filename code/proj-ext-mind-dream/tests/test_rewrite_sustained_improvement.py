"""Strict replay rejection and isolated measurement, with fixed family generation.

Real feedback supplies the replay context. The capacity family is selected by its
declared inverse rank, independent of recent-error thresholds. Rejection preserves
the learned Core and records its real verification cost and growth outcome.
The ToySignalOrgan measurement helper remains limited to isolated test copies.
"""

import math
from fractions import Fraction

from mind_seed.core import CoreConfig, SeedCore
from mind_seed.gate import GoalSpec
from mind_seed.organ import ToySignalOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.schema import canonical_bytes, sha256_json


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
    """A generated capacity change still needs strict evidence for certified deployment."""
    config = CoreConfig(initial_nodes=2, initial_edges=1, exploration=0, seed=42)
    runtime = SeedRuntime.local(
        SeedCore(config), ToySignalOrgan(drift=0, action_gain=0), budget=5000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    model = runtime.core.ensure_experience()
    model["buffer_size"] = 16

    # One real scored action is enough to establish a replay context; no error
    # trend or repeated training is required to unlock this structural family.
    command = runtime.tick(learn=True)["command_id"]
    runtime.feedback("actual.feedback", command, 0.5, authority="owner", search=False)
    assert "actual.feedback" in runtime.evaluations
    assert runtime.core.ensure_experience()["updates"] > 0
    assert runtime.core.prediction_bias[runtime.goal.result_channel] > 0
    context = runtime._rewrite_context()
    assert context is not None and context.entry == "feedback"

    fields = ("max_views", "max_programs", "max_keys", "max_stream", "buffer_size", "refresh")
    values = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
    model = runtime.core.memory["experience_model"]
    choices = [(field, value) for field in fields for value in values if value != model[field]]
    # family=19, rank=index in the finite, unchanged-value-filtered capacity list.
    rank = choices.index(("buffer_size", 32))
    runtime.core.search_cursor = 4 * (23 * rank + 19)
    proposal = runtime.core.next_rewrite(context)
    assert proposal.source == "fixed_grammar"
    assert proposal.operations == [{"op": "experience", "field": "buffer_size", "value": 32}]
    assert runtime.core.memory["experience_model"]["buffer_size"] == 16

    pre_state = runtime.core.state_dict()
    pre_growth = pre_state.get("growth_state", {})
    pre_budget, pre_sequence = runtime.remaining_budget, runtime.sequence
    pre_audit_length = len(runtime.rewrite_audit)
    result = runtime.commit_rewrite(proposal)

    assert result["accepted"] is False
    assert result["status"] == "REPLAY_EVIDENCE_ONLY"
    assert result["certificate"]["deployment_admissible"] is False
    assert result["source"] == proposal.source
    assert result["operations_digest"] == sha256_json(proposal.operations)
    assert runtime.core.memory["experience_model"]["buffer_size"] == 16
    assert len(runtime.rewrite_audit) == pre_audit_length

    # The rejected computation is a real paid experience, not an installed edit.
    after_state = runtime.core.state_dict()
    after_growth = after_state.pop("growth_state")
    pre_state.pop("growth_state", None)
    assert canonical_bytes(after_state) == canonical_bytes(pre_state)
    assert after_growth["attempts"] == pre_growth.get("attempts", 0) + 1
    assert after_growth["accepted"] == pre_growth.get("accepted", 0)
    entry = after_growth["recent"][-1]
    assert entry["accepted"] is False
    assert entry["category"] == "experience"
    assert entry["reason"] == "REPLAY_EVIDENCE_ONLY"
    assert entry["cost"] == float(Fraction(result["verification_cost"]))
    assert runtime.remaining_budget == pre_budget - Fraction(result["verification_cost"])
    assert runtime.sequence == pre_sequence + 1
    restored = SeedCore.from_state_dict(runtime.core.state_dict())
    assert canonical_bytes(restored.state_dict()) == canonical_bytes(runtime.core.state_dict())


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
