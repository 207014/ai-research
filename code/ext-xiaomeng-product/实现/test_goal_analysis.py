"""Comprehensive tests for goal analysis and state space metrics.

Tests cover:
1. State space metrics and difference calculation
2. Goal decomposition
3. Priority ordering
4. Progress monitoring
5. Edge cases and error handling
"""

import pytest
import numpy as np

from cognitive_contracts import Goal, Observation, EvidenceStatus
from state_space_metrics import StateDifference, StateSpaceMetrics
from goal_analysis import (
    SubGoal,
    GoalDecomposition,
    GoalAnalyzer,
    ProgressSnapshot,
    ProgressMonitor,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def metrics():
    """Standard metrics calculator with tolerance 0.1"""
    return StateSpaceMetrics(tolerance=0.1)


@pytest.fixture
def analyzer(metrics):
    """Standard goal analyzer"""
    return GoalAnalyzer(metrics)


@pytest.fixture
def monitor(metrics):
    """Standard progress monitor"""
    return ProgressMonitor(metrics)


def make_observation(values, obs_id="test_obs", env_id="test_env"):
    """Helper to create observations"""
    return Observation(
        observation_id=obs_id,
        environment_id=env_id,
        environment_version="v1",
        values=tuple(values),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
        source_ref="test",
        wall_time="2026-09-04T00:00:00Z",
        mono_ns=0,
    )


def make_goal(goal_id, target_pattern, description="test goal"):
    """Helper to create goals"""
    return Goal(
        goal_id=goal_id,
        description=description,
        desired_state={"pattern": target_pattern},
        avoid_state={},
        success_criteria=(),
        constraints={},
        budget={},
    )


# ============================================================================
# State Space Metrics Tests
# ============================================================================

def test_compute_difference_simple(metrics):
    """Test basic difference calculation"""
    current = make_observation([0, 0, 0, 0])
    target = make_observation([3, 3, 3, 3])
    
    diff = metrics.compute_difference(current, target)
    
    # Check global metrics
    assert diff.euclidean_distance == pytest.approx(6.0)  # sqrt(3^2 * 4)
    assert diff.manhattan_distance == pytest.approx(12.0)  # |3| * 4
    assert diff.max_element_diff == pytest.approx(3.0)
    
    # Check element-wise
    assert diff.element_diffs == (3.0, 3.0, 3.0, 3.0)
    
    # Check structural
    assert diff.sign_pattern == (1, 1, 1, 1)  # All need increase
    assert diff.magnitude_pattern == (3.0, 3.0, 3.0, 3.0)
    
    # Check completion
    assert diff.completion_ratio == pytest.approx(0.0)  # Nothing completed
    assert len(diff.completed_dimensions) == 0


def test_compute_difference_mixed(metrics):
    """Test difference with mixed directions"""
    current = make_observation([0, 5, 2, 3])
    target = make_observation([3, 2, 2, 0])
    
    diff = metrics.compute_difference(current, target)
    
    # Element differences
    assert diff.element_diffs == (3.0, -3.0, 0.0, -3.0)
    
    # Sign pattern
    assert diff.sign_pattern == (1, -1, 0, -1)  # increase, decrease, same, decrease
    
    # Magnitude pattern
    assert diff.magnitude_pattern == (3.0, 3.0, 0.0, 3.0)
    
    # Completion: dimension 2 is already achieved
    assert 2 in diff.completed_dimensions
    assert diff.completion_ratio == pytest.approx(0.25)  # 1 out of 4


def test_priority_order(metrics):
    """Test priority ordering by magnitude"""
    current = make_observation([0, 1, 0, 0])
    target = make_observation([5, 2, 1, 0])  # pos0 has largest gap
    
    diff = metrics.compute_difference(current, target)
    
    # Priority order: [0, 1, 2, 3] sorted by magnitude
    assert diff.priority_order[0] == 0  # pos0 has diff=5 (highest)
    assert diff.priority_order[1] in [1, 2]  # pos1 and pos2 have diff=1
    assert diff.priority_order[-1] == 3  # pos3 has diff=0 (lowest)


def test_is_goal_achieved_true(metrics):
    """Test goal achievement detection - positive case"""
    current = make_observation([3.05, 2.98, 3.01, 3.02])
    target = make_observation([3.0, 3.0, 3.0, 3.0])
    
    # Should be achieved with tolerance 0.1
    assert metrics.is_goal_achieved(current, target) is True


def test_is_goal_achieved_false(metrics):
    """Test goal achievement detection - negative case"""
    current = make_observation([2.5, 3.0, 3.0, 3.0])
    target = make_observation([3.0, 3.0, 3.0, 3.0])
    
    # pos0 is 0.5 away, exceeds tolerance
    assert metrics.is_goal_achieved(current, target) is False


def test_most_urgent_dimension(metrics):
    """Test identification of most urgent dimension"""
    current = make_observation([0, 2, 2.9, 3])
    target = make_observation([3, 3, 3, 3])
    
    diff = metrics.compute_difference(current, target)
    urgent = metrics.get_most_urgent_dimension(diff)
    
    assert urgent == 0  # pos0 has largest gap (3.0)


def test_most_urgent_when_complete(metrics):
    """Test most urgent when all dimensions achieved"""
    current = make_observation([3.01, 2.99, 3.0, 3.02])
    target = make_observation([3.0, 3.0, 3.0, 3.0])
    
    diff = metrics.compute_difference(current, target)
    urgent = metrics.get_most_urgent_dimension(diff)
    
    assert urgent is None  # All within tolerance


def test_incomplete_dimensions(metrics):
    """Test getting incomplete dimensions"""
    current = make_observation([0, 3.05, 1, 3.01])
    target = make_observation([3, 3, 3, 3])
    
    diff = metrics.compute_difference(current, target)
    incomplete = metrics.get_incomplete_dimensions(diff)
    
    # pos1 and pos3 are within tolerance, pos0 and pos2 are not
    assert 0 in incomplete
    assert 2 in incomplete
    assert 1 not in incomplete
    assert 3 not in incomplete


def test_estimate_steps(metrics):
    """Test step estimation"""
    current = make_observation([0, 0, 0, 0])
    target = make_observation([3, 3, 3, 3])
    
    diff = metrics.compute_difference(current, target)
    
    # Manhattan distance = 12, with avg_step=1.0, should need 12 steps
    steps = metrics.estimate_steps_needed(diff, avg_step_distance=1.0)
    assert steps == 12
    
    # With faster progress
    steps = metrics.estimate_steps_needed(diff, avg_step_distance=2.0)
    assert steps == 6


def test_dimension_mismatch_error(metrics):
    """Test error on mismatched dimensions"""
    current = make_observation([0, 0, 0, 0])
    target = make_observation([3, 3, 3])  # Only 3 dimensions
    
    with pytest.raises(ValueError, match="Dimension mismatch"):
        metrics.compute_difference(current, target)


# ============================================================================
# Goal Analyzer Tests
# ============================================================================

def test_decompose_goal_simple(analyzer):
    """Test basic goal decomposition"""
    goal = make_goal("g1", (3, 3, 3, 3))
    current = make_observation([0, 0, 0, 0])
    
    decomp = analyzer.decompose_goal(goal, current)
    
    # Should have 4 subgoals (one per dimension)
    assert len(decomp.subgoals) == 4
    
    # All should need increase
    for sg in decomp.subgoals:
        assert sg.change_direction == 1
        assert sg.change_magnitude == pytest.approx(3.0)
        assert sg.target_value == 3.0
        assert sg.current_value == 0.0
    
    # Check metadata
    assert decomp.estimated_steps == 12  # Manhattan distance
    assert decomp.total_distance == pytest.approx(6.0)  # Euclidean
    assert 0.0 < decomp.difficulty < 1.0


def test_decompose_goal_partial_complete(analyzer):
    """Test decomposition when some dimensions already achieved"""
    goal = make_goal("g2", (3, 3, 3, 3))
    current = make_observation([3, 0, 3.05, 0])  # pos0 and pos2 achieved
    
    decomp = analyzer.decompose_goal(goal, current)
    
    # Should only have subgoals for incomplete dimensions
    assert len(decomp.subgoals) == 2
    
    # Check they're for the right dimensions
    dims = [sg.dimension for sg in decomp.subgoals]
    assert 1 in dims
    assert 3 in dims
    assert 0 not in dims  # Already achieved
    assert 2 not in dims  # Already achieved


def test_subgoal_priority_ordering(analyzer):
    """Test that subgoals are ordered by priority"""
    goal = make_goal("g3", (5, 1, 3, 0))
    current = make_observation([0, 0, 0, 0])
    
    decomp = analyzer.decompose_goal(goal, current)
    
    # Priorities should be descending
    priorities = [sg.priority for sg in decomp.subgoals]
    assert priorities == sorted(priorities, reverse=True)
    
    # Highest priority should be dimension with largest gap
    assert decomp.subgoals[0].dimension == 0  # Gap of 5
    assert decomp.subgoals[0].priority == pytest.approx(1.0)  # Normalized


def test_get_next_subgoal(analyzer):
    """Test getting next subgoal to work on"""
    goal = make_goal("g4", (3, 3, 3, 3))
    current = make_observation([0, 0, 0, 0])
    
    decomp = analyzer.decompose_goal(goal, current)
    next_sg = analyzer.get_next_subgoal(decomp)
    
    assert next_sg is not None
    # Should be first in list (highest priority)
    assert next_sg == decomp.subgoals[0]


def test_get_next_subgoal_when_complete(analyzer):
    """Test getting next subgoal when goal is complete"""
    goal = make_goal("g5", (3, 3, 3, 3))
    current = make_observation([3, 3, 3, 3])
    
    decomp = analyzer.decompose_goal(goal, current)
    next_sg = analyzer.get_next_subgoal(decomp)
    
    assert next_sg is None  # No subgoals remain


def test_update_progress(analyzer):
    """Test updating decomposition with new state"""
    goal = make_goal("g6", (3, 3, 3, 3))
    current = make_observation([0, 0, 0, 0])
    
    decomp1 = analyzer.decompose_goal(goal, current)
    assert len(decomp1.subgoals) == 4
    
    # Make progress
    new_state = make_observation([3, 0, 0, 0])  # pos0 achieved
    decomp2 = analyzer.update_progress(decomp1, new_state)
    
    # Should have fewer subgoals
    assert len(decomp2.subgoals) == 3
    assert 0 not in [sg.dimension for sg in decomp2.subgoals]


def test_is_goal_complete(analyzer):
    """Test goal completion check"""
    goal = make_goal("g7", (3, 3, 3, 3))
    
    # Not complete
    current1 = make_observation([2, 3, 3, 3])
    decomp1 = analyzer.decompose_goal(goal, current1)
    assert analyzer.is_goal_complete(decomp1) is False
    
    # Complete
    current2 = make_observation([3, 3, 3, 3])
    decomp2 = analyzer.decompose_goal(goal, current2)
    assert analyzer.is_goal_complete(decomp2) is True


def test_extract_target_values_various_formats(analyzer):
    """Test extraction of target values from different formats"""
    # Format 1: pattern
    goal1 = Goal(
        goal_id="g1",
        description="test",
        desired_state={"pattern": (1, 2, 3, 4)},
        avoid_state={},
        success_criteria=(),
        constraints={},
        budget={},
    )
    values1 = analyzer._extract_target_values(goal1)
    assert values1 == (1.0, 2.0, 3.0, 4.0)
    
    # Format 2: values
    goal2 = Goal(
        goal_id="g2",
        description="test",
        desired_state={"values": [5, 6, 7, 8]},
        avoid_state={},
        success_criteria=(),
        constraints={},
        budget={},
    )
    values2 = analyzer._extract_target_values(goal2)
    assert values2 == (5.0, 6.0, 7.0, 8.0)
    
    # Format 3: target
    goal3 = Goal(
        goal_id="g3",
        description="test",
        desired_state={"target": (9, 10)},
        avoid_state={},
        success_criteria=(),
        constraints={},
        budget={},
    )
    values3 = analyzer._extract_target_values(goal3)
    assert values3 == (9.0, 10.0)


def test_extract_target_values_error(analyzer):
    """Test error on unsupported format"""
    goal = Goal(
        goal_id="bad",
        description="test",
        desired_state={"unsupported_key": (1, 2, 3)},
        avoid_state={},
        success_criteria=(),
        constraints={},
        budget={},
    )
    
    with pytest.raises(ValueError, match="Cannot extract target values"):
        analyzer._extract_target_values(goal)


# ============================================================================
# Progress Monitor Tests
# ============================================================================

def test_record_progress(monitor, analyzer):
    """Test recording progress snapshots"""
    goal = make_goal("g1", (3, 3, 3, 3))
    current = make_observation([0, 0, 0, 0])
    decomp = analyzer.decompose_goal(goal, current)
    
    monitor.record_progress(0, current, decomp)
    
    history = monitor.get_history()
    assert len(history) == 1
    assert history[0].step == 0
    assert history[0].distance_to_goal == pytest.approx(6.0)
    assert history[0].active_subgoals == 4


def test_is_making_progress_positive(monitor, analyzer):
    """Test progress detection when making progress"""
    goal = make_goal("g2", (3, 3, 3, 3))
    
    # Step 0: [0,0,0,0]
    obs0 = make_observation([0, 0, 0, 0])
    decomp0 = analyzer.decompose_goal(goal, obs0)
    monitor.record_progress(0, obs0, decomp0)
    
    # Step 1: [1,0,0,0] - closer
    obs1 = make_observation([1, 0, 0, 0])
    decomp1 = analyzer.decompose_goal(goal, obs1)
    monitor.record_progress(1, obs1, decomp1)
    
    # Step 2: [2,0,0,0] - even closer
    obs2 = make_observation([2, 0, 0, 0])
    decomp2 = analyzer.decompose_goal(goal, obs2)
    monitor.record_progress(2, obs2, decomp2)
    
    assert monitor.is_making_progress() is True


def test_is_making_progress_negative(monitor, analyzer):
    """Test progress detection when regressing"""
    goal = make_goal("g3", (3, 3, 3, 3))
    
    # Step 0: [2,2,2,2]
    obs0 = make_observation([2, 2, 2, 2])
    decomp0 = analyzer.decompose_goal(goal, obs0)
    monitor.record_progress(0, obs0, decomp0)
    
    # Step 1: [1,2,2,2] - farther
    obs1 = make_observation([1, 2, 2, 2])
    decomp1 = analyzer.decompose_goal(goal, obs1)
    monitor.record_progress(1, obs1, decomp1)
    
    # Step 2: [0,2,2,2] - even farther
    obs2 = make_observation([0, 2, 2, 2])
    decomp2 = analyzer.decompose_goal(goal, obs2)
    monitor.record_progress(2, obs2, decomp2)
    
    assert monitor.is_making_progress() is False


def test_detect_stagnation(monitor, analyzer):
    """Test stagnation detection"""
    goal = make_goal("g4", (3, 3, 3, 3))
    
    # Stuck at same state for 3 steps
    for step in range(3):
        obs = make_observation([1, 0, 0, 0])
        decomp = analyzer.decompose_goal(goal, obs)
        monitor.record_progress(step, obs, decomp)
    
    assert monitor.detect_stagnation(threshold=0.01) is True


def test_no_stagnation_when_progressing(monitor, analyzer):
    """Test no stagnation when making progress"""
    goal = make_goal("g5", (3, 3, 3, 3))
    
    # Progress steadily
    for step in range(3):
        obs = make_observation([step, 0, 0, 0])
        decomp = analyzer.decompose_goal(goal, obs)
        monitor.record_progress(step, obs, decomp)
    
    assert monitor.detect_stagnation(threshold=0.01) is False


def test_detect_regression(monitor, analyzer):
    """Test regression detection"""
    goal = make_goal("g6", (3, 3, 3, 3))
    
    # Step 0: close to goal
    obs0 = make_observation([2.5, 3, 3, 3])
    decomp0 = analyzer.decompose_goal(goal, obs0)
    monitor.record_progress(0, obs0, decomp0)
    
    # Step 1: much farther
    obs1 = make_observation([0, 3, 3, 3])
    decomp1 = analyzer.decompose_goal(goal, obs1)
    monitor.record_progress(1, obs1, decomp1)
    
    assert monitor.detect_regression(threshold=0.5) is True


def test_progress_summary(monitor, analyzer):
    """Test progress summary generation"""
    goal = make_goal("g7", (3, 3, 3, 3))
    
    # Initial state
    obs0 = make_observation([0, 0, 0, 0])
    decomp0 = analyzer.decompose_goal(goal, obs0)
    monitor.record_progress(0, obs0, decomp0)
    
    # Make significant progress
    obs1 = make_observation([3, 3, 0, 0])
    decomp1 = analyzer.decompose_goal(goal, obs1)
    monitor.record_progress(1, obs1, decomp1)
    
    summary = monitor.get_progress_summary()
    
    assert summary["steps"] == 2
    assert summary["initial_distance"] == pytest.approx(6.0)
    assert summary["current_distance"] < summary["initial_distance"]
    assert 0.0 < summary["progress_ratio"] < 1.0
    assert summary["completion"] == pytest.approx(0.5)  # 2/4 dimensions
    assert summary["active_subgoals"] == 2


def test_progress_summary_empty(monitor):
    """Test progress summary with no data"""
    summary = monitor.get_progress_summary()
    
    assert summary["steps"] == 0
    assert summary["initial_distance"] == 0.0
    assert summary["current_distance"] == 0.0


def test_clear_history(monitor, analyzer):
    """Test clearing progress history"""
    goal = make_goal("g8", (3, 3, 3, 3))
    obs = make_observation([1, 1, 1, 1])
    decomp = analyzer.decompose_goal(goal, obs)
    
    monitor.record_progress(0, obs, decomp)
    assert len(monitor.get_history()) == 1
    
    monitor.clear()
    assert len(monitor.get_history()) == 0


# ============================================================================
# Integration Tests
# ============================================================================

def test_full_goal_pursuit_workflow(metrics, analyzer, monitor):
    """Test complete workflow from goal submission to completion"""
    goal = make_goal("full_test", (3, 3, 3, 3), "Reach all 3s")
    
    # Initial state
    state = make_observation([0, 0, 0, 0])
    decomp = analyzer.decompose_goal(goal, state)
    monitor.record_progress(0, state, decomp)
    
    assert len(decomp.subgoals) == 4
    assert not analyzer.is_goal_complete(decomp)
    
    # Simulate progress: focus on one dimension at a time
    simulated_states = [
        [1, 0, 0, 0],
        [2, 0, 0, 0],
        [3, 0, 0, 0],  # pos0 complete
        [3, 1, 0, 0],
        [3, 2, 0, 0],
        [3, 3, 0, 0],  # pos1 complete
        [3, 3, 1, 0],
        [3, 3, 2, 0],
        [3, 3, 3, 0],  # pos2 complete
        [3, 3, 3, 1],
        [3, 3, 3, 2],
        [3, 3, 3, 3],  # Goal complete!
    ]
    
    for step, values in enumerate(simulated_states, start=1):
        state = make_observation(values)
        decomp = analyzer.update_progress(decomp, state)
        monitor.record_progress(step, state, decomp)
    
    # Final checks
    assert analyzer.is_goal_complete(decomp)
    assert len(decomp.subgoals) == 0
    assert monitor.is_making_progress()
    
    summary = monitor.get_progress_summary()
    assert summary["steps"] == 13  # 0 + 12 steps
    assert summary["completion"] == pytest.approx(1.0)
    assert summary["current_distance"] < 0.1


def test_priority_driven_execution(analyzer):
    """Test that priorities guide execution order"""
    goal = make_goal("priority_test", (10, 1, 5, 2))
    current = make_observation([0, 0, 0, 0])
    
    decomp = analyzer.decompose_goal(goal, current)
    
    # Should prioritize dimension with largest gap
    next_sg = analyzer.get_next_subgoal(decomp)
    assert next_sg.dimension == 0  # Gap of 10 is largest
    assert next_sg.priority == pytest.approx(1.0)
    
    # Simulate completing highest priority
    state2 = make_observation([10, 0, 0, 0])
    decomp2 = analyzer.update_progress(decomp, state2)
    
    next_sg2 = analyzer.get_next_subgoal(decomp2)
    assert next_sg2.dimension == 2  # Gap of 5 is now largest


# ============================================================================
# Edge Cases and Error Handling
# ============================================================================

def test_zero_dimension_state(metrics):
    """Test handling of empty states"""
    current = make_observation([])
    target = make_observation([])
    
    diff = metrics.compute_difference(current, target)
    
    assert diff.euclidean_distance == 0.0
    assert diff.manhattan_distance == 0.0
    assert diff.completion_ratio == 1.0


def test_single_dimension_state(metrics, analyzer):
    """Test handling of 1D states"""
    goal = make_goal("1d", (5,))
    current = make_observation([0])
    
    decomp = analyzer.decompose_goal(goal, current)
    
    assert len(decomp.subgoals) == 1
    assert decomp.subgoals[0].dimension == 0
    assert decomp.subgoals[0].change_magnitude == pytest.approx(5.0)


def test_large_dimension_state(metrics, analyzer):
    """Test handling of high-dimensional states"""
    target_values = tuple([3] * 100)
    current_values = tuple([0] * 100)
    
    goal = make_goal("high_dim", target_values)
    current = make_observation(current_values)
    
    decomp = analyzer.decompose_goal(goal, current)
    
    assert len(decomp.subgoals) == 100
    assert decomp.estimated_steps == 300  # 3 * 100


def test_negative_values(metrics, analyzer):
    """Test handling of negative target values"""
    goal = make_goal("negative", (-3, -2, -1, 0))
    current = make_observation([0, 0, 0, 0])
    
    decomp = analyzer.decompose_goal(goal, current)
    
    # Should have subgoals for first 3 dimensions
    assert len(decomp.subgoals) == 3
    
    # All should have negative direction
    for sg in decomp.subgoals:
        if sg.dimension < 3:
            assert sg.change_direction == -1


def test_floating_point_precision(metrics):
    """Test handling of floating point precision"""
    current = make_observation([3.0000001, 2.9999999, 3.0])
    target = make_observation([3.0, 3.0, 3.0])
    
    # Should be achieved with tolerance 0.1
    assert metrics.is_goal_achieved(current, target) is True


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
