"""Integration test: Core learns prior from experience and uses it for decisions."""

import pytest
from mind_seed.core import SeedCore
from mind_seed.runtime import SeedRuntime
from mind_seed.future import FutureQuantum
from mind_seed.gate import GateError
from mind_seed.organ import ToySignalOrgan


def _make_runtime():
    """A fresh ToySignalOrgan + Runtime with the default local birth contract."""
    runtime = SeedRuntime.local(SeedCore(), ToySignalOrgan(), budget=5000)
    return runtime


def test_learned_prior_refuses_without_experience():
    """Runtime refuses to learn prior when there are no evaluation events."""
    runtime = _make_runtime()
    quantum = FutureQuantum(models=4, opportunities=4, branches=32,
                            instructions=40000, bytes=4000000)
    with pytest.raises(GateError, match="no experience triplets"):
        runtime.learn_prior_from_experience(quantum)


def test_causal_hypotheses_generated_after_experience():
    """After a few (obs, act, feedback) events the prior has >= 3 models."""
    runtime = _make_runtime()

    # Use settled actual commands: the prior associates these records with
    # their authorized evaluations, including delayed/multi-command feedback.
    from mind_seed import GoalSpec
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    for i, score in enumerate((-1.0, 0.0, 1.0)):
        command = runtime.tick()["command_id"]
        runtime.feedback(f"prior.{i}", command, score,
                         authority="owner", search=False)

    quantum = FutureQuantum(models=4, opportunities=4, branches=32,
                            instructions=40000, bytes=4000000)
    result = runtime.learn_prior_from_experience(quantum, max_hypotheses=8)

    assert result["status"] == "AUTHORIZED"
    assert result["triplets_used"] >= 3
    assert result["models_count"] >= 3   # no-effect, obs.signal, act.motor
    assert runtime.future is not None
    assert runtime.future["prior"]["capability"] is not None
