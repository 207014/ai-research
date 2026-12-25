"""Test credit integration: run_trial_with_credit function.

Phase 3 deliverable: verify integration function returns correct structure
and all fields are present.

Design date: 2026-11-16
"""

import math

import pytest

from seed.core import SeedCore, CoreConfig
from seed.credit_integration import run_trial_with_credit


def test_run_trial_with_credit_basic():
    """Basic integration: run trial and get credit dict."""
    core = SeedCore(CoreConfig(
        seed=42,
        initial_nodes=4,
        initial_edges=4,
        learning_rate=0.1,
    ))

    # Prepare experience batch
    experience_batch = [
        {"input": {"obs.signal": 0.5}, "target": {"obs.signal": 0.8}},
        {"input": {"obs.signal": 0.3}, "target": {"obs.signal": 0.6}},
        {"input": {"obs.signal": 0.7}, "target": {"obs.signal": 0.4}},
    ]

    # Extract position
    edge = core.edges[0]
    position = (edge.source, edge.target, "edge")

    # Run trial
    metrics = run_trial_with_credit(core, experience_batch, position)

    # Verify structure
    assert isinstance(metrics, dict)
    assert "delta" in metrics
    assert "credit" in metrics
    assert "r_eff" in metrics
    assert "error" in metrics

    # Verify types
    assert isinstance(metrics["delta"], float)
    assert isinstance(metrics["credit"], float)
    assert isinstance(metrics["r_eff"], float)
    assert isinstance(metrics["error"], float)

    # Credit is signed (P1-3: Σ credit[k]·trace[k]) and finite
    assert math.isfinite(metrics["credit"])

    # Error should be non-negative (MAE)
    assert metrics["error"] >= 0.0

    # r_eff should be non-negative (state norm)
    assert metrics["r_eff"] >= 0.0


def test_run_trial_with_credit_empty_batch():
    """Empty batch raises ValueError."""
    core = SeedCore(CoreConfig(seed=42, initial_nodes=3, initial_edges=2))
    position = (0, 1, "edge")

    with pytest.raises(ValueError, match="must not be empty"):
        run_trial_with_credit(core, [], position)


def test_run_trial_with_credit_bias_position():
    """Trial with bias position."""
    core = SeedCore(CoreConfig(seed=123, initial_nodes=4, initial_edges=4))

    experience_batch = [
        {"input": {"obs.signal": 0.2}, "target": {"obs.signal": 0.7}},
        {"input": {"obs.signal": 0.4}, "target": {"obs.signal": 0.5}},
    ]

    position = (1, "bias")
    metrics = run_trial_with_credit(core, experience_batch, position)

    assert all(k in metrics for k in ["delta", "credit", "r_eff", "error"])
    # Credit is signed now (P1-3: Σ credit[k]·trace[k]) — either sign is legal.
    assert isinstance(metrics["credit"], float)


def test_run_trial_with_credit_multiple_calls():
    """Multiple trials on same core."""
    core = SeedCore(CoreConfig(
        seed=42,
        initial_nodes=4,
        initial_edges=4,
        learning_rate=0.1,
    ))

    experience_batch = [
        {"input": {"obs.signal": 0.5}, "target": {"obs.signal": 0.8}},
    ]

    edge = core.edges[0]
    position = (edge.source, edge.target, "edge")

    # Trial 1
    metrics_1 = run_trial_with_credit(core, experience_batch, position)

    # Trial 2 (core state has changed)
    metrics_2 = run_trial_with_credit(core, experience_batch, position)

    # Both should return valid dicts
    assert all(isinstance(m, dict) for m in [metrics_1, metrics_2])
    assert all(math.isfinite(m["credit"]) for m in [metrics_1, metrics_2])

    # Metrics may differ (core state evolved)
    # Not asserting equality, just validity


def test_run_trial_with_credit_invalid_position():
    """Invalid position returns zero credit."""
    core = SeedCore(CoreConfig(seed=42, initial_nodes=3, initial_edges=2))

    experience_batch = [
        {"input": {"obs.signal": 0.5}, "target": {"obs.signal": 0.8}},
    ]

    # Invalid position
    position = (999, 999, "edge")
    metrics = run_trial_with_credit(core, experience_batch, position)

    # Should not crash
    assert isinstance(metrics, dict)
    assert metrics["credit"] == 0.0  # Invalid position → zero credit


def test_run_trial_with_credit_realistic_scenario():
    """Realistic scenario: apply change, run trial, decide accept/reject.

    This mimics the full parameter-level proposal workflow.
    """
    # 1. Create core
    core = SeedCore(CoreConfig(
        seed=42,
        initial_nodes=4,
        initial_edges=3,  # Start with 3 edges
        learning_rate=0.1,
    ))

    # 2. Snapshot before change
    snapshot = core.state_dict()

    # 3. Propose change: add new edge (simulate "connect" proposal)
    # Find a non-existent edge
    existing_edges = {(e.source, e.target) for e in core.edges}
    new_edge = None
    for i in range(core.node_count):
        for j in range(core.node_count):
            if (i, j) not in existing_edges:
                new_edge = (i, j)
                break
        if new_edge:
            break

    assert new_edge is not None, "Could not find a non-existent edge"

    # Apply change (simplified: manually add edge)
    from seed.core import Edge
    core.edges.append(Edge(new_edge[0], new_edge[1], 0.01))

    # 4. Run trial
    experience_batch = [
        {"input": {"obs.signal": 0.5}, "target": {"obs.signal": 0.8}},
        {"input": {"obs.signal": 0.3}, "target": {"obs.signal": 0.6}},
    ]

    position = (new_edge[0], new_edge[1], "edge")
    metrics = run_trial_with_credit(core, experience_batch, position)

    # 5. Decision (simplified: accept if delta > 0)
    accepted = metrics["delta"] > 0.0

    # 6. If rejected, restore
    if not accepted:
        core.load_state_dict(snapshot)

    # 7. Verify workflow didn't crash
    assert isinstance(metrics, dict)
    assert all(k in metrics for k in ["delta", "credit", "r_eff", "error"])

    # 8. Verify core state consistency
    if accepted:
        assert len(core.edges) == 4  # 3 original + 1 new
    else:
        assert len(core.edges) == 3  # Restored to original
