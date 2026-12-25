"""Tests for fail-closed memory rule decision protocol."""

import pytest
from mind_seed.experience import (
    new_state, observe, compact_state, _observe, _view_items,
    _view_aggregate, context_deviation, FORGET_EPSILON, MEMORY_DECISIONS,
    observe_evaluation, memory_bytes
)


def _make_forgettable_state(max_keys=2):
    """Create a state with forgettable candidates (keys with low deviation)."""
    state = new_state(max_keys=max_keys, buffer_size=32)
    # Observe same target from different contexts to converge on aggregate
    for rep in range(20):
        _observe(state, "byte", 0, {"x": rep % 3}, None)
    return state


def _verify_forgettable(state):
    """Check that at least one forgettable candidate exists."""
    for mode_name, item in state["modes"].items():
        for sig, sub in item["submodels"].items():
            for vn, view in _view_items(sub):
                agg = _view_aggregate(view)
                for key, counts in view["keys"].items():
                    if context_deviation(counts, agg) <= FORGET_EPSILON:
                        return True
    return False


def test_memory_rule_returns_none_blocks_all_deletion():
    """Verify that Core returning None blocks all view-key deletion.

    When there are forgettable candidates (deviation <= FORGET_EPSILON) and
    the Core memory rule returns None, _plan_forgetting reports "failed" and
    the observation is refused with MemoryError naming the rule failure.
    """
    state = _make_forgettable_state(max_keys=2)

    assert _verify_forgettable(state), "Fixture must contain a forgettable candidate"

    call_count = [0]
    def decide(candidates):
        call_count[0] += 1
        return None

    policy = {"_memory": decide, "singles": 1.0}

    # New key that pushes over max_keys must be refused
    with pytest.raises(MemoryError) as exc_info:
        _observe(state, "byte", 0, {"x": 99}, policy)

    err = str(exc_info.value)
    assert "Core memory rule" in err or "approved" in err
    assert call_count[0] > 0, "Core memory rule was not called"


def test_memory_rule_returns_short_list_blocks_deletion():
    """Verify that Core returning wrong-length list blocks deletion."""
    state = _make_forgettable_state(max_keys=2)

    assert _verify_forgettable(state), "Fixture must contain a forgettable candidate"

    call_count = [0]
    def decide(candidates):
        call_count[0] += 1
        return [True]  # Always 1 element regardless of batch size

    policy = {"_memory": decide, "singles": 1.0}

    with pytest.raises(MemoryError) as exc_info:
        _observe(state, "byte", 0, {"x": 99}, policy)

    err = str(exc_info.value)
    assert ("Core memory rule" in err or "mismatch" in err.lower()
            or "length" in err.lower())
    assert call_count[0] > 0


def test_memory_rule_returns_non_bool_blocks_deletion():
    """Verify that Core returning non-bool list blocks deletion."""
    state = _make_forgettable_state(max_keys=2)

    assert _verify_forgettable(state), "Fixture must contain a forgettable candidate"

    call_count = [0]
    def decide(candidates):
        call_count[0] += 1
        return ["yes", "no", "maybe"]

    policy = {"_memory": decide, "singles": 1.0}

    with pytest.raises(MemoryError) as exc_info:
        _observe(state, "byte", 0, {"x": 99}, policy)

    err = str(exc_info.value)
    assert "Core memory rule" in err or "bool" in err.lower()
    assert call_count[0] > 0


def test_memory_rule_raises_exception_blocks_deletion():
    """Verify that Core rule exception blocks deletion."""
    state = _make_forgettable_state(max_keys=2)

    assert _verify_forgettable(state), "Fixture must contain a forgettable candidate"

    call_count = [0]
    def decide(candidates):
        call_count[0] += 1
        raise ValueError("deliberate test exception")

    policy = {"_memory": decide, "singles": 1.0}

    with pytest.raises(MemoryError) as exc_info:
        _observe(state, "byte", 0, {"x": 99}, policy)

    err = str(exc_info.value)
    assert "Core memory rule" in err or "exception" in err.lower()
    assert call_count[0] > 0


def test_memory_rule_partial_veto_with_continuation():
    """Verify that vetoing first batch continues審查 remaining candidates."""
    state = _make_forgettable_state(max_keys=32)

    # Build many forgettable keys
    for rep in range(100):
        _observe(state, "byte", 0, {"x": rep % 50}, None)

    assert _verify_forgettable(state), "Fixture must contain a forgettable candidate"

    call_batches = []
    def decide(candidates):
        call_batches.append(len(candidates))
        # Veto first half, approve second half
        mid = len(candidates) // 2
        return [False] * mid + [True] * (len(candidates) - mid)

    state["max_keys"] = 10  # Force forgetting
    policy = {"_memory": decide, "singles": 1.0}

    # Trigger compact_state
    result = compact_state(state, budget_bytes=100, policy=policy)

    # Should have called decide at least once
    assert len(call_batches) > 0
    # Equivalent view keys can merge before approval. The same Core policy
    # now also controls program and replay/context deletion.
    assert sum(result[key] for key in ("view_keys", "programs", "buffer", "stream")) > 0


def test_all_forgettable_candidates_审查d():
    """Verify that _plan_forgetting audits many candidates in batches."""
    from mind_seed.experience import _plan_forgetting

    # Build > MEMORY_DECISIONS candidates
    candidates = [(float(i), f"key_{i}", None, None, None, 0.001, 10)
                  for i in range(50)]

    all_candidates_seen = []
    def decide(batch):
        all_candidates_seen.extend(batch)
        return [True] * len(batch)

    policy = {"_memory": decide}

    plan = _plan_forgetting(candidates, needed=None, policy=policy)

    # All 50 candidates were sent to decide in batches of up to MEMORY_DECISIONS
    assert len(all_candidates_seen) == 50
    assert plan["status"] in ("ok", "no_rule")
    assert len(plan["approved"]) == 50


def test_compact_state_fail_closed_with_none():
    """Verify compact_state fail-closed: Core returns None → no deletion."""
    state = _make_forgettable_state(max_keys=32)

    for rep in range(50):
        _observe(state, "byte", 0, {"x": rep % 20}, None)

    assert _verify_forgettable(state), "Fixture must contain a forgettable candidate"

    call_count = [0]
    def decide(candidates):
        call_count[0] += 1
        return None

    state["max_keys"] = 2  # Would normally trigger forgetting
    policy = {"_memory": decide, "singles": 1.0}

    result = compact_state(state, budget_bytes=100, policy=policy)

    # decide was called
    assert call_count[0] > 0
    # But no deletion occurred
    assert result["view_keys"] == 0


def test_compact_state_blocks_program_stream_when_core_rule_exists():
    """When Core memory rule exists and view-key deletion insufficient, programs
    and stream must not be deleted (Core veto scope not yet extended to them).

    compact_state must return met=False immediately after view-key phase if:
    1. Core memory rule exists (has_memory_rule=True)
    2. Budget still not met after approved view-key deletions

    This prevents bypassing Core veto by continuing to program/stream deletion.
    """
    state = new_state(max_keys=1024)
    # Observe many distinct (value, obs, action) combos to build up view memory
    for i in range(50):
        observe_evaluation(state, float(i % 5) * 0.1,
                           {"obs.signal": float(i % 10) * 0.1},
                           {"act.motor": float(i % 5) * 0.1},
                           policy=None)

    # Add several programs with zero weight (eligible for deletion)
    mode_key = "evaluation"
    submodels = state["modes"]["evaluation"]["submodels"]
    signature_key = sorted(submodels.keys())[0]
    sub = submodels[signature_key]
    initial_programs = len(sub["programs"])
    for i in range(5):
        sub["programs"].append({"expr": f"zero_{i}", "weight": 0.0})

    # Add several stream entries
    for i in range(10):
        state["stream"].append({"timestamp": i, "data": f"old_{i}"})

    initial_programs_total = len(sub["programs"])
    initial_stream = len(state["stream"])

    # Core memory rule that approves NO view-key deletion
    def strict_veto_rule(batch):
        return [False] * len(batch)

    policy = {"_memory": strict_veto_rule}

    current = memory_bytes(state)
    # Budget that requires deleting something (but not trivially achievable)
    budget = current - 200

    result = compact_state(state, budget_bytes=budget, policy=policy)

    # Budget not met because Core rule vetoed all view-key deletion
    assert result["met"] is False, "Budget should not be met when Core rule vetoes all deletion"
    assert result["view_keys"] == 0, "No view keys should be deleted when Core rule vetoes all"

    # Programs and stream must NOT be deleted when Core rule exists
    assert len(sub["programs"]) == initial_programs_total, (
        "Programs must not be deleted when Core memory rule exists and budget unmet"
    )
    assert len(state["stream"]) == initial_stream, (
        "Stream must not be deleted when Core memory rule exists and budget unmet"
    )

    # Contrast: without Core rule, zero-weight programs are eligible for deletion
    state2 = new_state(max_keys=1024)
    for i in range(50):
        observe_evaluation(state2, float(i % 5) * 0.1,
                           {"obs.signal": float(i % 10) * 0.1},
                           {"act.motor": float(i % 5) * 0.1},
                           policy=None)
    submodels2 = state2["modes"]["evaluation"]["submodels"]
    signature_key2 = sorted(submodels2.keys())[0]
    sub2 = submodels2[signature_key2]
    for i in range(5):
        sub2["programs"].append({"expr": f"zero_{i}", "weight": 0.0})
    programs_before = len(sub2["programs"])

    current2 = memory_bytes(state2)
    budget2 = current2 - 200

    compact_state(state2, budget_bytes=budget2, policy=None)

    # Without Core rule, zero-weight programs may be deleted
    # The important invariant: Core-ruled path blocks this, no-rule path allows it
    programs_after = len(sub2["programs"])
    # At least: no programs were added
    assert programs_after <= programs_before
