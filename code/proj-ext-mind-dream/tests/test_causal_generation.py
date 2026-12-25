"""Test causal hypothesis generation from experience."""

from mind_seed.experience import causal_hypotheses_from_history
from mind_seed.future import PriorSpec


def test_causal_hypotheses_basic():
    """Generate hypotheses from a simple linear relationship."""
    # Experience: r = obs.context (perfect correlation)
    observations = [
        {"context": -1},
        {"context": 0},
        {"context": 1},
    ]
    actions = [
        {"choice": 0},
        {"choice": 0},
        {"choice": 0},
    ]
    feedbacks = [-1.0, 0.0, 1.0]

    capability = "a" * 64
    result = causal_hypotheses_from_history(
        observations, actions, feedbacks,
        capability=capability, max_hypotheses=8
    )

    # Should return a dict ready for PriorSpec
    assert "base" in result
    assert "models" in result
    assert "weights" in result
    assert result["capability"] == capability

    # Should contain at least: no-effect, obs.context, act.choice, plus base
    # (base is also included in models as the last item)
    assert len(result["models"]) >= 4

    # Weights should sum to exactly 1 (geometric series + remainder for base)
    from fractions import Fraction
    total = sum(Fraction(w) for w in result["weights"])
    assert total == 1

    # Base model should be valid
    assert "code" in result["base"]
    assert "default" in result["base"]
    assert "member" in result["base"]
    assert result["base"]["member"]["kernel"] == "data-only-causal-port/1"


def test_causal_hypotheses_interaction():
    """Generate hypotheses including interaction term."""
    # Experience: r = obs.stimulus * act.choice
    observations = [
        {"stimulus": -1},
        {"stimulus": -1},
        {"stimulus": 1},
        {"stimulus": 1},
    ]
    actions = [
        {"choice": -1},
        {"choice": 1},
        {"choice": -1},
        {"choice": 1},
    ]
    feedbacks = [1.0, -1.0, -1.0, 1.0]

    capability = "b" * 64
    result = causal_hypotheses_from_history(
        observations, actions, feedbacks,
        capability=capability, max_hypotheses=16
    )

    # Should include interaction hypothesis
    assert len(result["models"]) >= 4

    # Each model should be valid for PriorSpec
    for model in result["models"]:
        assert "code" in model
        assert "default" in model
        assert "member" in model


def test_prior_spec_construction():
    """Verify the result can construct a valid PriorSpec."""
    observations = [{"x": i} for i in range(-2, 3)]
    actions = [{"a": 0} for _ in range(5)]
    feedbacks = [float(i) for i in range(-2, 3)]

    capability = "c" * 64
    result = causal_hypotheses_from_history(
        observations, actions, feedbacks,
        capability=capability, max_hypotheses=6
    )

    # Should construct without error
    prior = PriorSpec(**result)
    assert prior.capability == capability
    assert len(prior.models) == len(result["models"])

    # Should be able to enumerate
    items, residual = prior.prefix(4)
    assert len(items) <= 4
    assert 0 <= residual <= 1
