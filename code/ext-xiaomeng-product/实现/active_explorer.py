"""Active exploration for discovering causal rules in unknown environments.

The ActiveExplorer implements curiosity-driven exploration: when the system
doesn't know how to achieve a goal, it systematically tries different actions
to discover their effects. This enables organic learning from experience rather
than relying on pre-programmed strategies.

Key principles:
- Try unseen actions first (exploration)
- Use learned rules when confidence is high (exploitation)
- Balance exploration and exploitation with epsilon-greedy
- Track success/failure statistics per action
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Mapping, Optional

from cognitive_contracts import Action, Goal, Observation, Outcome
from causal_learning import CausalLearningEngine


def _stable_action_hash(action_code: int, parameters: Mapping[str, Any]) -> str:
    """Create stable hash for an action configuration."""
    canonical = json.dumps(
        {"action_code": action_code, "parameters": dict(parameters)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class ActiveExplorer:
    """Systematically explore action space to discover causal rules.
    
    Exploration strategy:
    1. Enumerate all possible actions from action_space
    2. Prioritize actions never tried before
    3. Track success/failure statistics
    4. Use epsilon-greedy to balance exploration vs exploitation
    5. Delegate to learning engine for exploitation
    """
    
    def __init__(
        self,
        action_space: tuple[int, ...],
        learning_engine: CausalLearningEngine,
        *,
        epsilon: float = 0.2,
        environment_id: str = "unknown",
        action_space_ref: str = "default",
    ) -> None:
        """Initialize explorer.
        
        Args:
            action_space: Tuple of valid action codes
            learning_engine: Reference to causal learning engine
            epsilon: Exploration rate (0.0 = pure exploitation, 1.0 = pure exploration)
            environment_id: Environment identifier
            action_space_ref: Action space reference
        """
        if not isinstance(action_space, tuple):
            raise TypeError("action_space must be tuple")
        if not action_space:
            raise ValueError("action_space cannot be empty")
        if not isinstance(learning_engine, CausalLearningEngine):
            raise TypeError("learning_engine must be CausalLearningEngine")
        if not isinstance(epsilon, (int, float)):
            raise TypeError("epsilon must be numeric")
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError("epsilon must be in [0.0, 1.0]")
        
        self._action_space = action_space
        self._learning_engine = learning_engine
        self._epsilon = epsilon
        self._environment_id = environment_id
        self._action_space_ref = action_space_ref
        
        # Track which actions have been tried
        self._tried_actions: set[str] = set()
        
        # Track success/failure counts per action code
        self._success_count: dict[int, int] = {}
        self._failure_count: dict[int, int] = {}
        
        # Track total attempts
        self._total_attempts = 0
    
    @property
    def epsilon(self) -> float:
        """Current exploration rate."""
        return self._epsilon
    
    @property
    def tried_action_count(self) -> int:
        """Number of unique action configurations tried."""
        return len(self._tried_actions)
    
    def select_exploratory_action(
        self,
        observation: Observation,
        goal: Optional[Goal] = None,
    ) -> Optional[Action]:
        """Select an action for exploration or exploitation.
        
        Strategy:
        - With probability epsilon: explore (try unseen action)
        - With probability (1 - epsilon): exploit (use learned rules)
        - If no learned rules available: always explore
        
        Returns:
            Action to take, or None if no action available
        """
        if not isinstance(observation, Observation):
            raise TypeError("observation must be Observation")
        
        self._total_attempts += 1
        
        # Check if we should exploit (use learned rules)
        should_exploit = (
            random.random() > self._epsilon
            and self._learning_engine.get_rule_count() > 0
        )
        
        if should_exploit:
            # Try to use learned rules
            applicable_rules = self._learning_engine.find_applicable_rules(
                observation,
                goal.desired_state if goal else None,
            )
            
            if applicable_rules:
                # Use highest confidence rule
                rule, action_params = applicable_rules[0]
                
                # Only exploit if confidence is reasonably high
                if rule.confidence >= 0.5:
                    action_code = action_params.get("action_code")
                    if action_code is not None and action_code in self._action_space:
                        return self._create_action(action_code, action_params)
        
        # Explore: try a new action
        return self._select_exploration_action()
    
    def _select_exploration_action(self) -> Optional[Action]:
        """Select an action for pure exploration.
        
        Priority:
        1. Actions never tried before
        2. Actions with best success rate
        3. Random action
        """
        # Find untried actions
        untried_actions = []
        for action_code in self._action_space:
            if action_code not in self._success_count and action_code not in self._failure_count:
                untried_actions.append(action_code)
        
        if untried_actions:
            # Prefer untried actions
            action_code = random.choice(untried_actions)
            return self._create_action(action_code, {})
        
        # All actions tried at least once - pick based on success rate
        best_action = None
        best_rate = -1.0
        
        for action_code in self._action_space:
            successes = self._success_count.get(action_code, 0)
            failures = self._failure_count.get(action_code, 0)
            total = successes + failures
            
            if total > 0:
                success_rate = successes / total
                # Add small random noise to break ties
                success_rate += random.random() * 0.01
                
                if success_rate > best_rate:
                    best_rate = success_rate
                    best_action = action_code
        
        if best_action is not None:
            return self._create_action(best_action, {})
        
        # Fallback: random action
        if self._action_space:
            action_code = random.choice(self._action_space)
            return self._create_action(action_code, {})
        
        return None
    
    def _create_action(
        self,
        action_code: int,
        parameters: Mapping[str, Any],
    ) -> Action:
        """Create an Action contract from code and parameters."""
        # Generate action ID
        action_hash = _stable_action_hash(action_code, parameters)
        action_id = f"explore-{self._environment_id}-{action_code}-{action_hash}"
        
        # Mark as tried
        self._tried_actions.add(action_hash)
        
        return Action(
            action_id=action_id,
            action_code=action_code,
            parameters=dict(parameters),
            environment_id=self._environment_id,
            reversible=True,  # Assume reversible for exploration
            permission_level="safe",
            action_space_ref=self._action_space_ref,
        )
    
    def report_outcome(self, action: Action, outcome: Outcome) -> None:
        """Record the result of an exploratory action.
        
        Args:
            action: The action that was executed
            outcome: The observed outcome
        """
        if not isinstance(action, Action):
            raise TypeError("action must be Action")
        if not isinstance(outcome, Outcome):
            raise TypeError("outcome must be Outcome")
        
        action_code = action.action_code
        
        # Count as success if verification succeeded
        if outcome.verification_status.value in ("VERIFIED",):
            self._success_count[action_code] = self._success_count.get(action_code, 0) + 1
        elif outcome.verification_status.value in ("FAILED", "INCONCLUSIVE"):
            self._failure_count[action_code] = self._failure_count.get(action_code, 0) + 1
    
    def select_action_uncertainty_driven(
        self,
        observation: Observation,
        goal_description: Optional[Mapping[str, Any]] = None,
    ) -> tuple[Optional[Action], dict[str, Any]]:
        """Select action based on uncertainty and expected utility.
        
        Strategy:
        1. Calculate uncertainty for each action (how unknown it is)
        2. Calculate utility for each action (how useful toward goal)
        3. Combine: high uncertainty + high utility = prioritize exploration
        4. Return action with highest combined score
        
        Returns:
            (action, metadata) where metadata contains:
            - 'selection_reason': 'exploit' | 'explore'
            - 'uncertainty_score': float
            - 'expected_utility': float
            - 'combined_score': float
        """
        if not isinstance(observation, Observation):
            raise TypeError("observation must be Observation")
        
        self._total_attempts += 1
        
        # Get uncertainty map from learning engine
        uncertainty_map = self._learning_engine.get_prediction_uncertainty(
            observation, self._action_space
        )
        
        # Calculate utility map (how useful each action is toward goal)
        utility_map = self._compute_utility(observation, goal_description)
        
        # Combine uncertainty and utility
        candidates = []
        for action_code in self._action_space:
            uncertainty = uncertainty_map.get(action_code, 1.0)
            utility = utility_map.get(action_code, 0.0)
            
            # Combined score: prioritize high uncertainty AND high utility
            # Weight: 70% uncertainty (exploration drive), 30% utility (goal direction)
            combined_score = uncertainty * 0.7 + utility * 0.3
            
            candidates.append({
                'action_code': action_code,
                'uncertainty': uncertainty,
                'utility': utility,
                'combined_score': combined_score,
            })
        
        if not candidates:
            return None, {}
        
        # Select action with highest combined score
        best = max(candidates, key=lambda x: x['combined_score'])
        
        # Create action
        action = self._create_action(best['action_code'], {})
        
        # Determine selection reason
        selection_reason = 'explore' if best['uncertainty'] > 0.5 else 'exploit'
        
        metadata = {
            'selection_reason': selection_reason,
            'uncertainty_score': best['uncertainty'],
            'expected_utility': best['utility'],
            'combined_score': best['combined_score'],
        }
        
        return action, metadata
    
    def _compute_utility(
        self,
        observation: Observation,
        goal_description: Optional[Mapping[str, Any]],
    ) -> dict[int, float]:
        """Calculate expected utility of each action toward goal.
        
        Utility = how much this action moves us toward the goal.
        
        Logic:
        1. If no goal, all utilities are 0
        2. For each action, predict outcome
        3. Calculate distance from predicted outcome to goal
        4. Utility = distance reduction (current - predicted)
        
        Returns:
            {action_code: utility_score} where utility in [0, 1]
        """
        utility_map: dict[int, float] = {}
        
        if goal_description is None:
            return {code: 0.0 for code in self._action_space}
        
        # Extract target pattern from goal
        target_pattern = goal_description.get('pattern')
        if target_pattern is None:
            desired_state = goal_description.get('desired_state')
            if desired_state and 'pattern' in desired_state:
                target_pattern = desired_state['pattern']
        
        if target_pattern is None:
            return {code: 0.0 for code in self._action_space}
        
        # Calculate current distance to goal
        import math
        current_values = observation.values[:4]  # First 4 values are state
        target_values = target_pattern if isinstance(target_pattern, (list, tuple)) else [target_pattern]
        
        if len(current_values) != len(target_values):
            return {code: 0.0 for code in self._action_space}
        
        current_distance = math.sqrt(sum((c - t) ** 2 for c, t in zip(current_values, target_values)))
        
        # For each action, predict outcome and calculate utility
        for action_code in self._action_space:
            # Create test action
            test_action = self._create_action(action_code, {})
            
            # Predict outcome
            predicted_obs, confidence = self._learning_engine.predict_outcome(
                observation, test_action
            )
            
            if predicted_obs is None or confidence < 0.3:
                # Cannot predict or low confidence
                utility_map[action_code] = 0.0
                continue
            
            # Calculate predicted distance
            predicted_values = predicted_obs.values[:4]
            if len(predicted_values) != len(target_values):
                utility_map[action_code] = 0.0
                continue
            
            predicted_distance = math.sqrt(sum((p - t) ** 2 for p, t in zip(predicted_values, target_values)))
            
            # Utility = distance reduction (positive is good)
            distance_reduction = current_distance - predicted_distance
            
            # Normalize to [0, 1]
            # Max possible reduction is current_distance (reaching goal)
            utility = max(0.0, distance_reduction / max(current_distance, 0.01))
            utility_map[action_code] = min(1.0, utility)
        
        return utility_map
    
    def get_statistics(self) -> dict[str, Any]:
        """Get exploration statistics for analysis."""
        return {
            "total_attempts": self._total_attempts,
            "unique_actions_tried": len(self._tried_actions),
            "action_space_size": len(self._action_space),
            "exploration_coverage": len(self._tried_actions) / max(len(self._action_space), 1),
            "success_count": dict(self._success_count),
            "failure_count": dict(self._failure_count),
            "epsilon": self._epsilon,
        }
    
    def get_exploration_statistics(self) -> dict[str, Any]:
        """Get exploration mode statistics (explore vs exploit)."""
        # This would track mode over time in a full implementation
        return {
            'total_actions': self._total_attempts,
            'exploration_rate': self._epsilon,  # Approximation
        }
    
    def reset_statistics(self) -> None:
        """Reset exploration statistics (for testing)."""
        self._tried_actions.clear()
        self._success_count.clear()
        self._failure_count.clear()
        self._total_attempts = 0


__all__ = ["ActiveExplorer"]
