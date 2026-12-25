"""Predictive integration layer for DN-Growth 通用智能 system.

This module implements prediction-driven learning by integrating:
- P1 Ledger (prediction lifecycle tracking)
- CausalLearningEngine (learned rules)
- Prediction-verification-correction cycle

Core principle: The system predicts outcomes BEFORE acting, then learns from
prediction errors. This is the scientific method in a digital nervous system.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from cognitive_contracts import Action, Observation, Outcome
from p1_ledger_core import OutcomeFact, PredictionLifecycleLedger
from causal_learning import CausalLearningEngine


@dataclass
class PredictionCycle:
    """One complete prediction-verification cycle.
    
    Tracks:
    - What was predicted
    - What actually happened
    - Prediction error magnitude
    - Whether learning occurred
    """
    
    prediction_id: str
    observation_before: Observation
    action: Action
    predicted_observation: Optional[Observation]
    prediction_confidence: float
    actual_observation: Optional[Observation] = None
    prediction_error: Optional[float] = None
    learned_from_error: bool = False


class PredictiveIntegration:
    """
    Prediction-driven learning integration.
    
    Responsibilities:
    1. Predict outcomes before execution (using learned rules)
    2. Record predictions to P1 Ledger
    3. Compare predictions with actual outcomes
    4. Update learning engine based on prediction errors
    5. Track prediction accuracy statistics
    
    This creates a "predict → verify → learn" scientific loop.
    """
    
    def __init__(
        self,
        ledger: PredictionLifecycleLedger,
        learning_engine: CausalLearningEngine,
    ):
        if not isinstance(ledger, PredictionLifecycleLedger):
            raise TypeError("ledger must be PredictionLifecycleLedger")
        if not isinstance(learning_engine, CausalLearningEngine):
            raise TypeError("learning_engine must be CausalLearningEngine")
        
        self._ledger = ledger
        self._learning_engine = learning_engine
        self._prediction_history: list[PredictionCycle] = []
    
    def predict_and_issue(
        self,
        observation: Observation,
        action: Action,
    ) -> PredictionCycle:
        """
        Step 1: Make prediction and issue it to P1 Ledger.
        
        Flow:
        1. Call learning_engine.predict_outcome()
        2. If prediction available → record to P1 Ledger
        3. If no prediction → mark as exploratory (confidence 0.0)
        4. Return PredictionCycle for later verification
        
        Args:
            observation: Current state
            action: Action to be taken
            
        Returns:
            PredictionCycle ready for verification
        """
        if not isinstance(observation, Observation):
            raise TypeError("observation must be Observation")
        if not isinstance(action, Action):
            raise TypeError("action must be Action")
        
        # Get prediction from learning engine
        predicted_obs, confidence = self._learning_engine.predict_outcome(
            observation, action
        )
        
        if predicted_obs is None:
            # Cannot predict - this is exploratory
            # Use current observation as baseline
            predicted_obs = observation
            confidence = 0.0
        
        # Issue prediction to P1 Ledger
        prediction_view = self._ledger.issue_prediction(
            observation=list(observation.values),
            action=action.action_code,
            decision="PREDICT",
        )
        
        # Create prediction cycle
        cycle = PredictionCycle(
            prediction_id=prediction_view.prediction_id,
            observation_before=observation,
            action=action,
            predicted_observation=predicted_obs,
            prediction_confidence=confidence,
            actual_observation=None,
            prediction_error=None,
            learned_from_error=False,
        )
        
        self._prediction_history.append(cycle)
        return cycle
    
    def verify_and_learn(
        self,
        cycle: PredictionCycle,
        actual_outcome: Outcome,
    ) -> None:
        """
        Step 2: Verify prediction and learn from error.
        
        Flow:
        1. Extract actual observation from outcome
        2. Compute prediction error (Euclidean distance)
        3. Submit outcome to P1 Ledger
        4. Call learning_engine.update_from_prediction_error()
        5. Update cycle statistics
        
        Args:
            cycle: The PredictionCycle from predict_and_issue()
            actual_outcome: The actual result after action execution
        """
        if not isinstance(cycle, PredictionCycle):
            raise TypeError("cycle must be PredictionCycle")
        if not isinstance(actual_outcome, Outcome):
            raise TypeError("actual_outcome must be Outcome")
        
        actual_obs = actual_outcome.observation_after
        
        if actual_obs is None:
            # No observation to verify (terminal error or abstain)
            cycle.learned_from_error = False
            return
        
        # Compute prediction error
        predicted_values = cycle.predicted_observation.values if cycle.predicted_observation else ()
        actual_values = actual_obs.values
        
        if len(predicted_values) != len(actual_values):
            # Dimension mismatch - cannot compute error
            cycle.learned_from_error = False
            return
        
        # Euclidean distance
        error_squared = sum(
            (p - a) ** 2
            for p, a in zip(predicted_values, actual_values)
        )
        error = math.sqrt(error_squared)
        
        # Update cycle
        cycle.actual_observation = actual_obs
        cycle.prediction_error = error
        
        # Submit to P1 Ledger
        outcome_fact = OutcomeFact(
            raw_status="VERIFIED" if actual_outcome.verification_status.value == "VERIFIED" else "FAILED",
            values=actual_values,
            evidence={
                "prediction_error": error,
                "predicted_values": list(predicted_values),
                "actual_values": list(actual_values),
                "prediction_confidence": cycle.prediction_confidence,
            },
        )
        
        self._ledger.submit_outcome(outcome_fact, cycle.prediction_id)
        
        # Learn from prediction error
        if cycle.predicted_observation is not None:
            self._learning_engine.update_from_prediction_error(
                cycle.observation_before,
                cycle.action,
                cycle.predicted_observation,
                actual_obs,
                cycle.prediction_id,
            )
            cycle.learned_from_error = True
    
    def get_prediction_accuracy(self, recent_n: int = 10) -> float:
        """
        Calculate prediction accuracy over recent N predictions.
        
        Accuracy = proportion of predictions with error < threshold.
        
        Args:
            recent_n: Number of recent predictions to consider
            
        Returns:
            Accuracy ratio (0.0 - 1.0)
        """
        # Filter to predictions with computed errors
        recent = [
            c for c in self._prediction_history[-recent_n:]
            if c.prediction_error is not None
        ]
        
        if not recent:
            return 0.0
        
        # Error threshold for "accurate" prediction
        threshold = 0.5
        
        accurate_count = sum(
            1 for c in recent
            if c.prediction_error < threshold
        )
        
        return accurate_count / len(recent)
    
    def get_average_prediction_error(self, recent_n: int = 10) -> Optional[float]:
        """
        Calculate average prediction error over recent N predictions.
        
        Args:
            recent_n: Number of recent predictions to consider
            
        Returns:
            Average error, or None if no predictions available
        """
        recent = [
            c for c in self._prediction_history[-recent_n:]
            if c.prediction_error is not None
        ]
        
        if not recent:
            return None
        
        total_error = sum(c.prediction_error for c in recent)
        return total_error / len(recent)
    
    def get_average_confidence(self, recent_n: int = 10) -> float:
        """
        Calculate average prediction confidence over recent N predictions.
        
        Args:
            recent_n: Number of recent predictions to consider
            
        Returns:
            Average confidence (0.0 - 1.0)
        """
        recent = self._prediction_history[-recent_n:]
        
        if not recent:
            return 0.0
        
        total_confidence = sum(c.prediction_confidence for c in recent)
        return total_confidence / len(recent)
    
    def export_prediction_history(self) -> list[PredictionCycle]:
        """Export complete prediction history for analysis."""
        return self._prediction_history.copy()
    
    def get_statistics(self) -> dict[str, any]:
        """
        Get comprehensive statistics about prediction performance.
        
        Returns:
            Dictionary with:
            - total_predictions: Total number of predictions made
            - verified_predictions: Number with actual outcomes
            - average_error: Average prediction error
            - accuracy: Proportion of accurate predictions
            - average_confidence: Average prediction confidence
        """
        total = len(self._prediction_history)
        verified = sum(1 for c in self._prediction_history if c.actual_observation is not None)
        
        return {
            "total_predictions": total,
            "verified_predictions": verified,
            "average_error": self.get_average_prediction_error(),
            "accuracy": self.get_prediction_accuracy(),
            "average_confidence": self.get_average_confidence(),
        }


__all__ = ["PredictionCycle", "PredictiveIntegration"]
