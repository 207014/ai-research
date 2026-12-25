"""Tests for uncertainty-driven exploration and learning.

This test suite verifies that the system actively explores uncertain areas
and exploits known rules, like a scientist seeking knowledge gaps.
"""

import pytest

from active_explorer import ActiveExplorer
from causal_learning import CausalLearningEngine
from cognitive_contracts import Action, EvidenceStatus, Observation
from cognitive_workspace import CognitiveWorkspace, WorkspaceItem
from number_puzzle_adapter import NumberPuzzleAdapter
from uncertainty_driven_selector import UncertaintyDrivenSelector


def test_high_uncertainty_triggers_exploration():
    """High uncertainty should trigger exploration.
    
    Scenario:
    1. Action 0 has been tried many times (low uncertainty)
    2. Action 3 has never been tried (high uncertainty)
    3. Selector should prefer action 3
    """
    learning_engine = CausalLearningEngine()
    action_space = (0, 1, 2, 3)
    explorer = ActiveExplorer(
        action_space=action_space,
        learning_engine=learning_engine,
        epsilon=0.0,  # Disable random exploration
    )
    
    # Create observation
    obs = Observation(
        observation_id="test-obs-1",
        environment_id="test-env",
        environment_version="1.0",
        values=(0.0, 0.0, 0.0, 0.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    # Artificially create rules for action 0 (well-explored)
    from causal_learning import CausalRule
    rule_0 = CausalRule(
        rule_id="rule-action-0",
        precondition={},  # Empty precondition matches everything
        action_pattern={"action_code": 0, "environment_id": "test-env"},
        effect={"values": (1.0, 0.0, 0.0, 0.0)},
        confidence=0.9,  # High confidence
        supporting_evidence=tuple(f"evidence-{i}" for i in range(10)),
        contradicting_evidence=(),
        environment_id="test-env",
        action_space_ref="default",
    )
    learning_engine._rules[rule_0.rule_id] = rule_0
    
    # Get uncertainty map
    uncertainty_map = learning_engine.get_prediction_uncertainty(obs, action_space)
    
    # Action 0 should have low uncertainty (high confidence rule exists)
    assert uncertainty_map[0] < 0.5, f"Expected low uncertainty for action 0, got {uncertainty_map[0]}"
    
    # Action 3 should have high uncertainty (no rule)
    assert uncertainty_map[3] > 0.9, f"Expected high uncertainty for action 3, got {uncertainty_map[3]}"
    
    # Use uncertainty-driven selection
    action, metadata = explorer.select_action_uncertainty_driven(obs, None)
    
    # Should prefer high-uncertainty action
    assert action is not None
    assert metadata['uncertainty_score'] > 0.5, "Should select high-uncertainty action"


def test_low_uncertainty_triggers_exploitation():
    """Low uncertainty with high confidence should trigger exploitation.
    
    Scenario:
    1. All actions have been explored extensively
    2. Action 0 has highest confidence rule
    3. Selector should exploit action 0
    """
    learning_engine = CausalLearningEngine()
    action_space = (0, 1, 2, 3)
    explorer = ActiveExplorer(
        action_space=action_space,
        learning_engine=learning_engine,
        epsilon=0.0,
    )
    selector = UncertaintyDrivenSelector(
        learning_engine=learning_engine,
        explorer=explorer,
        min_confidence_threshold=0.7,
    )
    
    # Create observation
    obs = Observation(
        observation_id="test-obs-2",
        environment_id="test-env",
        environment_version="1.0",
        values=(2.0, 2.0, 2.0, 2.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    # Create high-confidence rule for action 0
    from causal_learning import CausalRule
    rule_0 = CausalRule(
        rule_id="rule-exploit-0",
        precondition={},  # Empty precondition matches everything
        action_pattern={"action_code": 0, "environment_id": "test-env"},
        effect={"values": (3.0, 2.0, 2.0, 2.0)},
        confidence=0.85,
        supporting_evidence=tuple(f"evidence-{i}" for i in range(20)),
        contradicting_evidence=(),
        environment_id="test-env",
        action_space_ref="default",
    )
    learning_engine._rules[rule_0.rule_id] = rule_0
    
    # Create workspace with no goals
    workspace = CognitiveWorkspace(capacity=5)
    
    # Select action
    action = selector(obs, workspace, {"actions": action_space})
    
    # Should exploit high-confidence rule
    assert action is not None
    assert action.action_code == 0, "Should exploit action 0 with highest confidence"
    
    # Check statistics
    stats = selector.get_selection_statistics()
    assert stats['exploit_count'] == 1
    assert stats['explore_count'] == 0


def test_utility_guides_exploration_direction():
    """Utility should guide exploration toward goal.
    
    Scenario:
    1. Two actions both have high uncertainty
    2. Action 1 moves toward goal, action 2 moves away
    3. Should prioritize action 1
    """
    learning_engine = CausalLearningEngine()
    action_space = (0, 1, 2, 3)
    explorer = ActiveExplorer(
        action_space=action_space,
        learning_engine=learning_engine,
        epsilon=0.0,
        environment_id="test-env",
    )
    
    # Current state
    obs = Observation(
        observation_id="test-obs-3",
        environment_id="test-env",
        environment_version="1.0",
        values=(0.0, 0.0, 0.0, 0.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    # Goal: reach (3, 3, 3, 3)
    goal = {
        'pattern': (3, 3, 3, 3),
        'desired_state': {'pattern': (3, 3, 3, 3)},
    }
    
    # Create rules for both actions
    from causal_learning import CausalRule
    
    # Action 1: moves toward goal
    rule_1 = CausalRule(
        rule_id="rule-toward-goal",
        precondition={},  # Empty precondition matches everything
        action_pattern={"action_code": 1, "environment_id": "test-env"},
        effect={"values": (1.0, 1.0, 1.0, 1.0)},  # Closer to goal
        confidence=0.5,
        supporting_evidence=("ev-1", "ev-2"),
        contradicting_evidence=(),
        environment_id="test-env",
        action_space_ref="default",
    )
    learning_engine._rules[rule_1.rule_id] = rule_1
    
    # Action 2: moves away from goal
    rule_2 = CausalRule(
        rule_id="rule-away-goal",
        precondition={},  # Empty precondition matches everything
        action_pattern={"action_code": 2, "environment_id": "test-env"},
        effect={"values": (0.0, 0.0, 0.0, 9.0)},  # Further from goal
        confidence=0.5,
        supporting_evidence=("ev-3", "ev-4"),
        contradicting_evidence=(),
        environment_id="test-env",
        action_space_ref="default",
    )
    learning_engine._rules[rule_2.rule_id] = rule_2
    
    # Calculate utility
    utility_map = explorer._compute_utility(obs, goal)
    
    # Action 1 should have higher utility (moves toward goal)
    assert utility_map.get(1, 0.0) > utility_map.get(2, 0.0), \
        f"Action toward goal should have higher utility: {utility_map}"


def test_exploration_rate_decreases_with_learning():
    """Exploration rate should decrease as knowledge increases.
    
    Scenario:
    1. Initially: high exploration rate (many unknowns)
    2. After learning: lower exploration rate (more exploitation)
    """
    learning_engine = CausalLearningEngine()
    action_space = (0, 1, 2, 3)
    explorer = ActiveExplorer(
        action_space=action_space,
        learning_engine=learning_engine,
        epsilon=0.1,
    )
    selector = UncertaintyDrivenSelector(
        learning_engine=learning_engine,
        explorer=explorer,
        min_confidence_threshold=0.6,
    )
    
    workspace = CognitiveWorkspace(capacity=5)
    
    # Observation
    obs = Observation(
        observation_id="test-obs-4",
        environment_id="test-env",
        environment_version="1.0",
        values=(1.0, 1.0, 1.0, 1.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    # Initial: no rules → should explore
    for _ in range(10):
        action = selector(obs, workspace, {"actions": action_space})
        assert action is not None
    
    stats_before = selector.get_selection_statistics()
    initial_explore_rate = stats_before['exploration_rate']
    
    # Add many high-confidence rules
    from causal_learning import CausalRule
    for action_code in action_space:
        rule = CausalRule(
            rule_id=f"rule-learned-{action_code}",
            precondition={},  # Empty precondition matches everything
            action_pattern={"action_code": action_code, "environment_id": "test-env"},
            effect={"values": (2.0, 2.0, 2.0, 2.0)},
            confidence=0.85,
            supporting_evidence=tuple(f"ev-{action_code}-{i}" for i in range(15)),
            contradicting_evidence=(),
            environment_id="test-env",
            action_space_ref="default",
        )
        learning_engine._rules[rule.rule_id] = rule
    
    # Reset stats
    selector.reset_statistics()
    
    # After learning: should exploit more
    for _ in range(10):
        action = selector(obs, workspace, {"actions": action_space})
        assert action is not None
    
    stats_after = selector.get_selection_statistics()
    final_explore_rate = stats_after['exploration_rate']
    
    # Exploration rate should decrease
    assert final_explore_rate < initial_explore_rate, \
        f"Exploration rate should decrease with learning: {initial_explore_rate} → {final_explore_rate}"


def test_prediction_error_increases_local_exploration():
    """Prediction errors should increase uncertainty for that action.
    
    Scenario:
    1. Rule exists for action 0 with 70% confidence
    2. Prediction fails (large error)
    3. Confidence should decrease, uncertainty should increase
    """
    learning_engine = CausalLearningEngine()
    
    # Create observation before
    obs_before = Observation(
        observation_id="test-obs-before",
        environment_id="test-env",
        environment_version="1.0",
        values=(1.0, 1.0, 1.0, 1.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    # Create rule with moderate confidence
    from causal_learning import CausalRule
    rule = CausalRule(
        rule_id="rule-before-error",
        precondition={},  # Empty precondition matches everything
        action_pattern={"action_code": 0, "environment_id": "test-env"},
        effect={"values": (2.0, 1.0, 1.0, 1.0)},
        confidence=0.7,
        supporting_evidence=("ev-1", "ev-2", "ev-3", "ev-4", "ev-5", "ev-6", "ev-7"),
        contradicting_evidence=("ev-8", "ev-9", "ev-10"),
        environment_id="test-env",
        action_space_ref="default",
    )
    learning_engine._rules[rule.rule_id] = rule
    
    initial_confidence = rule.confidence
    
    # Create action
    action = Action(
        action_id="test-action-0",
        action_code=0,
        parameters={},
        environment_id="test-env",
        reversible=True,
        permission_level="safe",
        action_space_ref="default",
    )
    
    # Predicted observation
    predicted_obs = Observation(
        observation_id="predicted-obs",
        environment_id="test-env",
        environment_version="1.0",
        values=(2.0, 1.0, 1.0, 1.0),  # What we predicted
        metadata={},
        evidence_status=EvidenceStatus.MODEL_PROPOSED,
    )
    
    # Actual observation (very different!)
    actual_obs = Observation(
        observation_id="actual-obs",
        environment_id="test-env",
        environment_version="1.0",
        values=(5.0, 5.0, 5.0, 5.0),  # Large error!
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    # Update from prediction error
    learning_engine.update_from_prediction_error(
        obs_before, action, predicted_obs, actual_obs, "prediction-1"
    )
    
    # Rule confidence should decrease
    updated_rule = learning_engine._rules[rule.rule_id]
    assert updated_rule.confidence < initial_confidence, \
        f"Confidence should decrease after prediction error: {initial_confidence} → {updated_rule.confidence}"
    assert len(updated_rule.contradicting_evidence) > len(rule.contradicting_evidence), \
        "Contradicting evidence should increase"


def test_uncertainty_map_updates_with_experience():
    """Uncertainty map should update as actions are explored.
    
    Scenario:
    1. Initially: all actions have uncertainty 1.0
    2. Explore action 0 five times
    3. Action 0 uncertainty should drop
    4. Action 1 (untried) uncertainty should stay high
    """
    learning_engine = CausalLearningEngine()
    action_space = (0, 1, 2, 3)
    
    obs = Observation(
        observation_id="test-obs-6",
        environment_id="test-env",
        environment_version="1.0",
        values=(0.0, 0.0, 0.0, 0.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    # Initial: all actions uncertain
    initial_uncertainty = learning_engine.get_prediction_uncertainty(obs, action_space)
    assert all(u == 1.0 for u in initial_uncertainty.values()), \
        "All actions should start with maximum uncertainty"
    
    # Create rule for action 0 (simulating experience)
    from causal_learning import CausalRule
    rule_0 = CausalRule(
        rule_id="rule-explored-0",
        precondition={},  # Empty precondition matches everything
        action_pattern={"action_code": 0, "environment_id": "test-env"},
        effect={"values": (1.0, 0.0, 0.0, 0.0)},
        confidence=0.8,  # Good confidence after 5 tries
        supporting_evidence=("ev-1", "ev-2", "ev-3", "ev-4"),
        contradicting_evidence=("ev-5",),
        environment_id="test-env",
        action_space_ref="default",
    )
    learning_engine._rules[rule_0.rule_id] = rule_0
    
    # After exploration
    final_uncertainty = learning_engine.get_prediction_uncertainty(obs, action_space)
    
    # Action 0 should have low uncertainty
    assert final_uncertainty[0] < 0.5, \
        f"Action 0 should have low uncertainty after exploration: {final_uncertainty[0]}"
    
    # Action 1 should still have high uncertainty
    assert final_uncertainty[1] > 0.9, \
        f"Action 1 should remain uncertain: {final_uncertainty[1]}"


def test_selector_integrates_with_agent_core():
    """Selector should work with AgentCore interface.
    
    Scenario:
    1. Create complete selector with learning engine
    2. Run multiple selection cycles
    3. Should see exploration → exploitation transition
    """
    learning_engine = CausalLearningEngine()
    action_space = (0, 1, 2, 3)
    explorer = ActiveExplorer(
        action_space=action_space,
        learning_engine=learning_engine,
        epsilon=0.2,
    )
    selector = UncertaintyDrivenSelector(
        learning_engine=learning_engine,
        explorer=explorer,
        min_confidence_threshold=0.6,
    )
    
    workspace = CognitiveWorkspace(capacity=7)
    
    # Add goal to workspace
    import time
    now = time.monotonic_ns()
    goal_item = WorkspaceItem(
        item_id="goal-1",
        kind="goal",
        payload={
            'pattern': (2, 2, 2, 2),
            'desired_state': {'pattern': (2, 2, 2, 2)},
        },
        activation=1.0,
        confidence=1.0,
        source_ref="test",
        created_mono_ns=now,
        last_activated_mono_ns=now,
    )
    workspace.put(goal_item)
    
    obs = Observation(
        observation_id="test-obs-7",
        environment_id="test-env",
        environment_version="1.0",
        values=(0.0, 0.0, 0.0, 0.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    # Initial phase: should mostly explore (no rules)
    for i in range(10):
        action = selector(obs, workspace, {"actions": action_space})
        assert action is not None, f"Should return action at iteration {i}"
    
    initial_stats = selector.get_selection_statistics()
    assert initial_stats['exploration_rate'] > 0.5, \
        "Should explore frequently initially"
    
    # Add high-confidence rules
    from causal_learning import CausalRule
    for action_code in action_space:
        rule = CausalRule(
            rule_id=f"rule-integration-{action_code}",
            precondition={},  # Empty precondition matches everything
            action_pattern={"action_code": action_code, "environment_id": "test-env"},
            effect={"values": (1.0, 1.0, 1.0, 1.0)},
            confidence=0.75,
            supporting_evidence=tuple(f"ev-{action_code}-{i}" for i in range(10)),
            contradicting_evidence=(),
            environment_id="test-env",
            action_space_ref="default",
        )
        learning_engine._rules[rule.rule_id] = rule
    
    selector.reset_statistics()
    
    # After learning: should mostly exploit
    for i in range(10):
        action = selector(obs, workspace, {"actions": action_space})
        assert action is not None, f"Should return action at iteration {i}"
    
    final_stats = selector.get_selection_statistics()
    assert final_stats['exploit_count'] > 0, "Should exploit learned rules"
    

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
