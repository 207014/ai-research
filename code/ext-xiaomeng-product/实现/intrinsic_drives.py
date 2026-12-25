"""Intrinsic Drives System - Autonomous Goal Generation for DN-Growth 通用智能.

This module implements the curiosity-driven motivation system that allows the 通用智能
to autonomously generate goals based on prediction errors, novelty, and learnability.

Core principle: The system generates interest in phenomena that are:
- Surprising (high prediction error)
- Novel (not seen before or rarely encountered)
- Learnable (error is moderate, not too easy or too hard)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from collections import defaultdict

from cognitive_contracts import Observation, Goal


@dataclass
class InterestProfile:
    """Records interest history for a specific phenomenon.
    
    Tracks how often we've seen something, how interesting it was,
    and the components that drove that interest.
    """
    phenomenon_id: str
    interest_score: float
    prediction_error: float
    novelty: float
    learnability: float
    first_seen: float  # timestamp
    last_seen: float  # timestamp
    attention_count: int  # how many times we've attended to this


class CuriosityDrive:
    """Implements curiosity-driven exploration through prediction error and novelty.
    
    Interest formula:
        interest = 0.4 * error_interest + 0.3 * novelty + 0.3 * learnability
    
    Where:
        - error_interest: scaled prediction error (higher error = more interesting)
        - novelty: decreases with repeated exposure
        - learnability: highest for moderate errors (sweet spot for learning)
    """
    
    def __init__(
        self,
        learning_engine: Any = None,
        novelty_threshold: float = 0.5,
        error_threshold: float = 0.3,
        max_history: int = 1000
    ):
        """Initialize curiosity drive.
        
        Args:
            learning_engine: Optional learning engine for advanced features
            novelty_threshold: Minimum interest to trigger goal generation
            error_threshold: Minimum prediction error to consider interesting
            max_history: Maximum number of phenomena to track
        """
        self.learning_engine = learning_engine
        self.novelty_threshold = novelty_threshold
        self.error_threshold = error_threshold
        self.max_history = max_history
        
        # Track interest history for each phenomenon
        self._interest_history: Dict[str, InterestProfile] = {}
        
    def compute_interest(
        self,
        observation: Observation,
        prediction_error: float
    ) -> float:
        """Compute interest score for an observation.
        
        Args:
            observation: The observed phenomenon
            prediction_error: How wrong our prediction was (0.0 to 1.0+)
            
        Returns:
            Interest score (0.0 to 1.0)
        """
        # Component 1: Error interest (scaled prediction error)
        error_interest = min(1.0, prediction_error / 2.0)
        
        # Component 2: Novelty (decreases with exposure)
        novelty = self._compute_novelty(observation)
        
        # Component 3: Learnability (moderate errors are most learnable)
        learnability = self._estimate_learnability(observation, prediction_error)
        
        # Weighted combination
        interest = (
            0.4 * error_interest +
            0.3 * novelty +
            0.3 * learnability
        )
        
        # Record this interest
        self._record_interest(
            observation,
            interest,
            prediction_error,
            novelty,
            learnability
        )
        
        return interest
    
    def _compute_novelty(self, observation: Observation) -> float:
        """Calculate novelty based on how often we've seen this phenomenon.
        
        First time = 1.0 novelty
        Repeated exposures decrease novelty exponentially
        """
        phenomenon_id = self._get_phenomenon_id(observation)
        
        if phenomenon_id not in self._interest_history:
            return 1.0  # Brand new phenomenon
        
        profile = self._interest_history[phenomenon_id]
        # Novelty decreases with repeated attention
        novelty = 1.0 / (1 + profile.attention_count * 0.1)
        return novelty
    
    def _estimate_learnability(
        self,
        observation: Observation,
        prediction_error: float
    ) -> float:
        """Estimate how learnable this phenomenon is.
        
        Sweet spot: moderate errors (0.2 - 0.8)
        - Too easy (error < 0.2): low learnability (0.3)
        - Sweet spot (0.2 - 0.8): high learnability (1.0)
        - Too hard (error > 0.8): medium learnability (0.5)
        """
        if prediction_error < 0.2:
            return 0.3  # Too predictable, little to learn
        elif prediction_error <= 0.8:
            return 1.0  # Sweet spot for learning
        else:
            return 0.5  # Too chaotic, hard to learn patterns
    
    def _get_phenomenon_id(self, observation: Observation) -> str:
        """Generate a stable identifier for a phenomenon.
        
        Strategy: Round observation values to 1 decimal place and hash.
        This groups similar observations together.
        """
        try:
            # Round values to reduce noise
            rounded = tuple(round(v, 1) for v in observation.values)
            return str(rounded)
        except Exception:
            # Fallback: use observation_id hash
            return str(hash(observation.observation_id))
    
    def _record_interest(
        self,
        observation: Observation,
        interest: float,
        prediction_error: float,
        novelty: float,
        learnability: float
    ) -> None:
        """Record interest in history for future reference."""
        phenomenon_id = self._get_phenomenon_id(observation)
        current_time = time.time()
        
        if phenomenon_id in self._interest_history:
            # Update existing profile
            profile = self._interest_history[phenomenon_id]
            self._interest_history[phenomenon_id] = InterestProfile(
                phenomenon_id=phenomenon_id,
                interest_score=interest,
                prediction_error=prediction_error,
                novelty=novelty,
                learnability=learnability,
                first_seen=profile.first_seen,
                last_seen=current_time,
                attention_count=profile.attention_count + 1
            )
        else:
            # Create new profile
            self._interest_history[phenomenon_id] = InterestProfile(
                phenomenon_id=phenomenon_id,
                interest_score=interest,
                prediction_error=prediction_error,
                novelty=novelty,
                learnability=learnability,
                first_seen=current_time,
                last_seen=current_time,
                attention_count=1
            )
        
        # Enforce max history limit (keep most recent)
        if len(self._interest_history) > self.max_history:
            # Remove oldest by first_seen
            oldest = min(
                self._interest_history.values(),
                key=lambda p: p.first_seen
            )
            del self._interest_history[oldest.phenomenon_id]
    
    def is_triggered(self, interest: float) -> bool:
        """Check if interest score is high enough to generate a goal."""
        return interest > self.novelty_threshold
    
    def propose_goal(
        self,
        observation: Observation,
        prediction_error: float
    ) -> Goal:
        """Generate a curiosity-driven goal to explore this phenomenon.
        
        The goal encourages the system to:
        - Gather more observations of this phenomenon
        - Reduce prediction error
        - Build better models
        """
        phenomenon_id = self._get_phenomenon_id(observation)
        
        goal = Goal(
            goal_id=f"curiosity_{phenomenon_id}_{int(time.time() * 1000)}",
            description=(
                f"Explore phenomenon {phenomenon_id} with prediction error "
                f"{prediction_error:.3f}. Gather observations to improve prediction."
            ),
            desired_state={
                "prediction_error_reduced": True,
                "phenomenon_understood": True,
                "observations_collected": 5  # Target multiple observations
            },
            avoid_state={
                "unsafe_actions": True,
                "resource_exhaustion": True
            },
            success_criteria=(
                f"prediction_error < {prediction_error * 0.5}",  # Reduce by half
                "observations >= 3"
            ),
            constraints={
                "max_actions": 10,
                "safe_exploration": True,
                "time_budget_ms": 30000  # 30 seconds
            },
            budget={
                "max_actions": 10,
                "max_time_ms": 30000
            },
            user_control_ref=None,  # Autonomous goal
            parent_goal_id=None  # Top-level curiosity goal
        )
        
        return goal
    
    def get_most_interesting_phenomena(self, top_k: int = 5) -> List[InterestProfile]:
        """Return the most interesting phenomena we've encountered.
        
        Sorted by interest score descending.
        """
        sorted_profiles = sorted(
            self._interest_history.values(),
            key=lambda p: p.interest_score,
            reverse=True
        )
        return sorted_profiles[:top_k]


class IntrinsicDrives:
    """Main interface for intrinsic motivation system.
    
    Integrates multiple drives (currently just curiosity) and manages
    autonomous goal generation.
    """
    
    def __init__(
        self,
        learning_engine: Any = None,
        self_model: Any = None
    ):
        """Initialize intrinsic drives system.
        
        Args:
            learning_engine: Optional learning engine
            self_model: Optional self-model for meta-cognition
        """
        self.learning_engine = learning_engine
        self.self_model = self_model
        
        # Initialize drives
        self._curiosity = CuriosityDrive(
            learning_engine=learning_engine,
            novelty_threshold=0.5,
            error_threshold=0.3
        )
        
        # Drive weights (for future when we add more drives)
        self._weights = {
            "curiosity": 1.0,
            "mastery": 0.0,  # Not implemented yet
            "growth": 0.0    # Not implemented yet
        }
        
        # Track generation history
        self._goal_generation_history: List[Dict[str, Any]] = []
    
    def generate_goal(
        self,
        observation: Observation,
        prediction_error: float,
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[Goal]:
        """Generate an intrinsic goal based on current observation.
        
        Args:
            observation: Current observation
            prediction_error: Prediction error for this observation
            context: Optional context information
            
        Returns:
            Goal if triggered, None otherwise
        """
        # Compute curiosity interest
        interest = self._curiosity.compute_interest(observation, prediction_error)
        
        # Check if curiosity is triggered
        if self._curiosity.is_triggered(interest):
            goal = self._curiosity.propose_goal(observation, prediction_error)
            
            # Record generation
            self._goal_generation_history.append({
                "timestamp": time.time(),
                "drive": "curiosity",
                "interest": interest,
                "prediction_error": prediction_error,
                "goal_id": goal.goal_id,
                "context": context
            })
            
            return goal
        
        return None
    
    def get_generation_stats(self) -> Dict[str, Any]:
        """Get statistics about goal generation.
        
        Returns:
            Dictionary with generation statistics
        """
        total = len(self._goal_generation_history)
        curiosity_count = sum(
            1 for entry in self._goal_generation_history
            if entry["drive"] == "curiosity"
        )
        
        return {
            "total_goals_generated": total,
            "curiosity_count": curiosity_count,
            "curiosity_rate": curiosity_count / total if total > 0 else 0.0,
            "history_length": len(self._goal_generation_history)
        }
