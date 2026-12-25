"""Test that real learning process writes prediction errors to experience_model."""

import pytest
from mind_seed.core import SeedCore
from mind_seed.experience import new_state


def test_observe_evaluation_records_bits():
    """Verify that observe_evaluation writes bits to recent_bits."""
    state = new_state(buffer_size=16, max_programs=0)
    assert state["recent_bits"] == []

    # Simulate learning: observe evaluation with known distribution
    from mind_seed.experience import observe_evaluation
    result = observe_evaluation(
        state, value=1.0,
        observations={"x": 1.0}, actions={}
    )

    # Result should contain bits
    assert "bits" in result
    assert result["bits"] >= 0  # bits can be 0 for perfect prediction

    # recent_bits should now have one entry
    assert len(state["recent_bits"]) == 1
    assert state["recent_bits"][0] == result["bits"]


def test_recent_bits_bounded_window():
    """Verify recent_bits keeps only last 32 entries."""
    state = new_state(buffer_size=16, max_programs=0)

    from mind_seed.experience import observe_evaluation
    for i in range(50):
        observe_evaluation(state, value=float(i % 2),
                          observations={"x": float(i)}, actions={})

    # Should keep only last 32
    assert len(state["recent_bits"]) == 32


def test_core_feedback_writes_recent_bits():
    """Verify Core.experience_observe_evaluation writes recent_bits via real learning."""
    from mind_seed.core import CoreConfig
    core = SeedCore(config=CoreConfig(tick_cost=0.01))
    core.ensure_experience()

    assert "experience_model" in core.memory
    model = core.memory["experience_model"]
    assert model["recent_bits"] == []

    # Call experience_observe_evaluation (same path as runtime feedback)
    core.experience_observe_evaluation(
        value=0.5,
        observations={"sensor": 1.0},
        actions={"motor": 0.0}
    )

    # Should have recorded bits
    assert len(model["recent_bits"]) >= 1
    assert all(isinstance(b, float) for b in model["recent_bits"])
