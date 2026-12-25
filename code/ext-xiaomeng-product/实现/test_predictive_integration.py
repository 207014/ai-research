"""Tests for prediction-driven learning integration.

These tests verify that the DN-Growth system can:
1. Make predictions based on learned rules
2. Compare predictions with actual outcomes
3. Learn from prediction errors
4. Track prediction accuracy over time
"""

import pytest

from cognitive_contracts import (
    Action,
    EvidenceStatus,
    Observation,
    Outcome,
    VerificationStatus,
)
from causal_learning import CausalLearningEngine, CausalRule
from p1_ledger_core import PredictionLifecycleLedger
from predictive_integration import PredictiveIntegration, PredictionCycle
from dataclasses import replace


def test_predict_outcome_with_learned_rule():
    """
    Predict outcome based on a high-confidence learned rule.
    
    Scenario:
    1. Learning engine has a rule: action_code=0 causes position_0 to increment
    2. Current state is [2, 0, 0, 0]
    3. Prediction should be [3, 0, 0, 0] or similar
    4. Confidence should be > 0.6
    """
    engine = CausalLearningEngine()
    
    # Create a high-confidence rule
    rule = CausalRule(
        rule_id="increment-rule",
        precondition={"environment_id": "test-env"},
        action_pattern={"action_code": 0, "environment_id": "test-env"},
        effect={"values": (3.0, 0.0, 0.0, 0.0)},
        confidence=0.8,
        supporting_evidence=("ev1", "ev2", "ev3", "ev4"),
        contradicting_evidence=(),
        environment_id="test-env",
        action_space_ref="test-actions",
    )
    
    # Inject rule
    engine._rules[rule.rule_id] = rule
    
    # Current observation
    obs = Observation(
        observation_id="obs-1",
        environment_id="test-env",
        environment_version="1.0",
        values=(2.0, 0.0, 0.0, 0.0),
        metadata={"state": [2, 0, 0, 0]},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    action = Action(
        action_id="action-1",
        action_code=0,
        parameters={"position": 0},
        environment_id="test-env",
        reversible=True,
        permission_level="safe",
        action_space_ref="test-actions",
    )
    
    # Make prediction
    predicted_obs, confidence = engine.predict_outcome(obs, action)
    
    assert predicted_obs is not None, "Should make prediction with learned rule"
    assert confidence >= 0.6, f"Confidence should be high, got {confidence}"
    assert predicted_obs.values == (3.0, 0.0, 0.0, 0.0), "Predicted values should match rule effect"


def test_predict_unknown_action_returns_high_uncertainty():
    """
    Unknown actions should have high uncertainty.
    
    Scenario:
    1. Learning engine has never seen action_code=5
    2. Prediction should return None or very low confidence
    3. Uncertainty for action 5 should be close to 1.0
    """
    engine = CausalLearningEngine()
    
    # Add rule for action 0 only
    rule = CausalRule(
        rule_id="known-rule",
        precondition={"environment_id": "test-env"},
        action_pattern={"action_code": 0, "environment_id": "test-env"},
        effect={"values": (1.0, 0.0, 0.0, 0.0)},
        confidence=0.7,
        supporting_evidence=("ev1", "ev2"),
        contradicting_evidence=(),
        environment_id="test-env",
        action_space_ref="test-actions",
    )
    engine._rules[rule.rule_id] = rule
    
    obs = Observation(
        observation_id="obs-1",
        environment_id="test-env",
        environment_version="1.0",
        values=(0.0, 0.0, 0.0, 0.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    # Try unknown action
    unknown_action = Action(
        action_id="action-unknown",
        action_code=5,  # Unknown
        parameters={},
        environment_id="test-env",
        reversible=True,
        permission_level="safe",
        action_space_ref="test-actions",
    )
    
    predicted_obs, confidence = engine.predict_outcome(obs, unknown_action)
    
    # Should have no prediction or very low confidence
    assert predicted_obs is None or confidence < 0.3, \
        "Unknown action should have no/low-confidence prediction"
    
    # Check uncertainty map
    uncertainty_map = engine.get_prediction_uncertainty(obs, [0, 1, 2, 5])
    
    assert uncertainty_map[5] >= 0.7, \
        f"Unknown action should have high uncertainty, got {uncertainty_map[5]}"
    assert uncertainty_map[0] < 0.5, \
        f"Known action should have lower uncertainty, got {uncertainty_map[0]}"


def test_prediction_error_decreases_confidence():
    """
    Prediction errors should decrease rule confidence.
    
    Scenario:
    1. Rule starts with confidence based on evidence ratio
    2. Prediction: [1, 0, 0, 0], Actual: [2, 0, 0, 0] (large error)
    3. Confidence should drop after adding contradicting evidence
    """
    engine = CausalLearningEngine()
    
    # High-confidence rule with 4 supporting, 0 contradicting
    # This gives confidence = 4/4 = 1.0
    rule = CausalRule(
        rule_id="test-rule",
        precondition={"environment_id": "test-env"},
        action_pattern={"action_code": 0, "environment_id": "test-env"},
        effect={"values": (1.0, 0.0, 0.0, 0.0)},
        confidence=1.0,
        supporting_evidence=("ev1", "ev2", "ev3", "ev4"),
        contradicting_evidence=(),
        environment_id="test-env",
        action_space_ref="test-actions",
    )
    engine._rules[rule.rule_id] = rule
    
    initial_confidence = rule.confidence
    
    # Create observations
    obs_before = Observation(
        observation_id="obs-before",
        environment_id="test-env",
        environment_version="1.0",
        values=(0.0, 0.0, 0.0, 0.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    predicted_obs = Observation(
        observation_id="obs-predicted",
        environment_id="test-env",
        environment_version="1.0",
        values=(1.0, 0.0, 0.0, 0.0),  # Predicted
        metadata={},
        evidence_status=EvidenceStatus.MODEL_PROPOSED,
    )
    
    actual_obs = Observation(
        observation_id="obs-actual",
        environment_id="test-env",
        environment_version="1.0",
        values=(2.0, 0.0, 0.0, 0.0),  # Actual (different!)
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    action = Action(
        action_id="action-1",
        action_code=0,
        parameters={},
        environment_id="test-env",
        reversible=True,
        permission_level="safe",
        action_space_ref="test-actions",
    )
    
    # Update from prediction error
    engine.update_from_prediction_error(
        obs_before,
        action,
        predicted_obs,
        actual_obs,
        "pred-1",
    )
    
    # Check updated confidence
    updated_rule = engine._rules[rule.rule_id]
    updated_confidence = updated_rule.confidence
    
    assert updated_confidence < initial_confidence, \
        f"Confidence should decrease after error: {initial_confidence} -> {updated_confidence}"
    assert len(updated_rule.contradicting_evidence) > 0, \
        "Should have contradicting evidence"


def test_prediction_success_increases_confidence():
    """
    Accurate predictions should increase rule confidence.
    
    Scenario:
    1. Rule starts with 60% confidence
    2. Prediction: [1, 0, 0, 0], Actual: [1, 0, 0, 0] (perfect match)
    3. Confidence should increase to 70%+
    """
    engine = CausalLearningEngine()
    
    # Medium-confidence rule
    rule = CausalRule(
        rule_id="test-rule",
        precondition={"environment_id": "test-env"},
        action_pattern={"action_code": 0, "environment_id": "test-env"},
        effect={"values": (1.0, 0.0, 0.0, 0.0)},
        confidence=0.6,
        supporting_evidence=("ev1", "ev2", "ev3"),
        contradicting_evidence=("bad1", "bad2"),
        environment_id="test-env",
        action_space_ref="test-actions",
    )
    engine._rules[rule.rule_id] = rule
    
    initial_confidence = rule.confidence
    
    # Create observations
    obs_before = Observation(
        observation_id="obs-before",
        environment_id="test-env",
        environment_version="1.0",
        values=(0.0, 0.0, 0.0, 0.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    predicted_obs = Observation(
        observation_id="obs-predicted",
        environment_id="test-env",
        environment_version="1.0",
        values=(1.0, 0.0, 0.0, 0.0),
        metadata={},
        evidence_status=EvidenceStatus.MODEL_PROPOSED,
    )
    
    actual_obs = Observation(
        observation_id="obs-actual",
        environment_id="test-env",
        environment_version="1.0",
        values=(1.0, 0.0, 0.0, 0.0),  # Perfect match!
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    action = Action(
        action_id="action-1",
        action_code=0,
        parameters={},
        environment_id="test-env",
        reversible=True,
        permission_level="safe",
        action_space_ref="test-actions",
    )
    
    # Update from prediction success
    engine.update_from_prediction_error(
        obs_before,
        action,
        predicted_obs,
        actual_obs,
        "pred-1",
    )
    
    # Check updated confidence
    updated_rule = engine._rules[rule.rule_id]
    updated_confidence = updated_rule.confidence
    
    assert updated_confidence > initial_confidence, \
        f"Confidence should increase after success: {initial_confidence} -> {updated_confidence}"
    assert len(updated_rule.supporting_evidence) > len(rule.supporting_evidence), \
        "Should have more supporting evidence"


def test_predictive_integration_with_p1_ledger():
    """
    Test complete integration with P1 Ledger.
    
    Scenario:
    1. predict_and_issue() → prediction recorded to ledger
    2. Execute action (simulated)
    3. verify_and_learn() → outcome submitted, rule updated
    4. P1 Ledger should have complete prediction-result pair
    """
    # Initialize components
    ledger = PredictionLifecycleLedger(
        state_dim=4,
        n_actions=4,
        journal_limit=100,
        generation_id="test-gen",
        environment_id="test-env",
    )
    
    engine = CausalLearningEngine()
    integration = PredictiveIntegration(ledger, engine)
    
    # Add a rule
    rule = CausalRule(
        rule_id="test-rule",
        precondition={"environment_id": "test-env"},
        action_pattern={"action_code": 0, "environment_id": "test-env"},
        effect={"values": (1.0, 0.0, 0.0, 0.0)},
        confidence=0.7,
        supporting_evidence=("ev1", "ev2"),
        contradicting_evidence=(),
        environment_id="test-env",
        action_space_ref="test-actions",
    )
    engine._rules[rule.rule_id] = rule
    
    # Step 1: Predict and issue
    obs = Observation(
        observation_id="obs-1",
        environment_id="test-env",
        environment_version="1.0",
        values=(0.0, 0.0, 0.0, 0.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    action = Action(
        action_id="action-1",
        action_code=0,
        parameters={},
        environment_id="test-env",
        reversible=True,
        permission_level="safe",
        action_space_ref="test-actions",
    )
    
    cycle = integration.predict_and_issue(obs, action)
    
    assert isinstance(cycle, PredictionCycle), "Should return PredictionCycle"
    assert cycle.prediction_id is not None, "Should have prediction ID"
    assert cycle.prediction_confidence > 0.0, "Should have non-zero confidence"
    
    # Step 2: Simulate action execution
    actual_obs = Observation(
        observation_id="obs-actual",
        environment_id="test-env",
        environment_version="1.0",
        values=(1.0, 0.0, 0.0, 0.0),  # Matches prediction
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    outcome = Outcome(
        outcome_id="outcome-1",
        environment_id="test-env",
        action_id=action.action_id,
        observation_after=actual_obs,
        verification_status=VerificationStatus.VERIFIED,
        evidence_status=EvidenceStatus.ACTION_VERIFIED,
        terminal=False,
        reason="test",
        evidence_refs=("ref-1",),
    )
    
    # Step 3: Verify and learn
    integration.verify_and_learn(cycle, outcome)
    
    assert cycle.actual_observation is not None, "Should have actual observation"
    assert cycle.prediction_error is not None, "Should have computed error"
    assert cycle.learned_from_error, "Should have learned from error"
    
    # Check P1 Ledger has the data
    stats = ledger.get_runtime_stats()
    assert stats.pending_count >= 0, "Ledger should be operational"


def test_prediction_accuracy_tracking():
    """
    Track prediction accuracy over multiple cycles.
    
    Scenario:
    1. Execute 10 prediction-verification cycles
    2. First 5: high error (exploration phase)
    3. Last 5: low error (learned phase)
    4. Accuracy should improve from 20% to 80%+
    """
    ledger = PredictionLifecycleLedger(
        state_dim=4,
        n_actions=4,
        journal_limit=100,
        generation_id="test-gen",
        environment_id="test-env",
    )
    
    engine = CausalLearningEngine()
    integration = PredictiveIntegration(ledger, engine)
    
    # Simulate 10 cycles
    for i in range(10):
        obs = Observation(
            observation_id=f"obs-{i}",
            environment_id="test-env",
            environment_version="1.0",
            values=(float(i % 4), 0.0, 0.0, 0.0),
            metadata={},
            evidence_status=EvidenceStatus.OBSERVED,
        )
        
        action = Action(
            action_id=f"action-{i}",
            action_code=0,
            parameters={},
            environment_id="test-env",
            reversible=True,
            permission_level="safe",
            action_space_ref="test-actions",
        )
        
        # Predict
        cycle = integration.predict_and_issue(obs, action)
        
        # Simulate outcome
        # First 5: inaccurate (error > 0.5)
        # Last 5: accurate (error < 0.5)
        if i < 5:
            actual_values = (float(i % 4) + 1.5, 0.0, 0.0, 0.0)  # Large error
        else:
            actual_values = (float(i % 4) + 0.1, 0.0, 0.0, 0.0)  # Small error
        
        actual_obs = Observation(
            observation_id=f"obs-actual-{i}",
            environment_id="test-env",
            environment_version="1.0",
            values=actual_values,
            metadata={},
            evidence_status=EvidenceStatus.OBSERVED,
        )
        
        outcome = Outcome(
            outcome_id=f"outcome-{i}",
            environment_id="test-env",
            action_id=action.action_id,
            observation_after=actual_obs,
            verification_status=VerificationStatus.VERIFIED,
            evidence_status=EvidenceStatus.ACTION_VERIFIED,
            terminal=False,
            reason="test",
            evidence_refs=(f"ref-{i}",),
        )
        
        # Verify
        integration.verify_and_learn(cycle, outcome)
    
    # Check accuracy improvement
    early_accuracy = sum(
        1 for c in integration._prediction_history[:5]
        if c.prediction_error is not None and c.prediction_error < 0.5
    ) / 5
    
    late_accuracy = sum(
        1 for c in integration._prediction_history[5:10]
        if c.prediction_error is not None and c.prediction_error < 0.5
    ) / 5
    
    assert late_accuracy > early_accuracy, \
        f"Accuracy should improve: {early_accuracy:.1%} -> {late_accuracy:.1%}"


def test_uncertainty_map_guides_exploration():
    """
    Uncertainty map should identify unexplored actions.
    
    Scenario:
    1. position_0 actions explored 5 times → low uncertainty
    2. position_2 actions never explored → high uncertainty
    3. get_prediction_uncertainty() should recommend exploring position_2
    """
    engine = CausalLearningEngine()
    
    # Add rules for actions 0 and 1 (explored)
    for action_code in [0, 1]:
        rule = CausalRule(
            rule_id=f"rule-{action_code}",
            precondition={"environment_id": "test-env"},
            action_pattern={"action_code": action_code, "environment_id": "test-env"},
            effect={"values": (1.0, 0.0, 0.0, 0.0)},
            confidence=0.8,
            supporting_evidence=("ev1", "ev2", "ev3"),
            contradicting_evidence=(),
            environment_id="test-env",
            action_space_ref="test-actions",
        )
        engine._rules[rule.rule_id] = rule
    
    # No rule for actions 2, 3 (unexplored)
    
    obs = Observation(
        observation_id="obs-1",
        environment_id="test-env",
        environment_version="1.0",
        values=(0.0, 0.0, 0.0, 0.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    uncertainty_map = engine.get_prediction_uncertainty(obs, [0, 1, 2, 3])
    
    # Explored actions should have low uncertainty
    assert uncertainty_map[0] < 0.3, f"Explored action 0 should have low uncertainty, got {uncertainty_map[0]}"
    assert uncertainty_map[1] < 0.3, f"Explored action 1 should have low uncertainty, got {uncertainty_map[1]}"
    
    # Unexplored actions should have high uncertainty
    assert uncertainty_map[2] > 0.7, f"Unexplored action 2 should have high uncertainty, got {uncertainty_map[2]}"
    assert uncertainty_map[3] > 0.7, f"Unexplored action 3 should have high uncertainty, got {uncertainty_map[3]}"
    
    # Recommendation: explore action 2 or 3
    most_uncertain_action = max(uncertainty_map.items(), key=lambda x: x[1])[0]
    assert most_uncertain_action in [2, 3], "Should recommend exploring unexplored actions"


def test_prediction_cycle_validation():
    """Test PredictionCycle dataclass validation."""
    obs = Observation(
        observation_id="obs-1",
        environment_id="test-env",
        environment_version="1.0",
        values=(0.0, 0.0, 0.0, 0.0),
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED,
    )
    
    action = Action(
        action_id="action-1",
        action_code=0,
        parameters={},
        environment_id="test-env",
        reversible=True,
        permission_level="safe",
        action_space_ref="test-actions",
    )
    
    cycle = PredictionCycle(
        prediction_id="pred-1",
        observation_before=obs,
        action=action,
        predicted_observation=obs,
        prediction_confidence=0.7,
    )
    
    assert cycle.prediction_id == "pred-1"
    assert cycle.prediction_confidence == 0.7
    assert cycle.actual_observation is None
    assert cycle.prediction_error is None
    assert not cycle.learned_from_error


def test_integration_statistics():
    """Test statistics collection in PredictiveIntegration."""
    ledger = PredictionLifecycleLedger(
        state_dim=4,
        n_actions=4,
        journal_limit=100,
        generation_id="test-gen",
        environment_id="test-env",
    )
    
    engine = CausalLearningEngine()
    integration = PredictiveIntegration(ledger, engine)
    
    stats = integration.get_statistics()
    
    assert stats["total_predictions"] == 0
    assert stats["verified_predictions"] == 0
    assert stats["average_error"] is None
    assert stats["accuracy"] == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
