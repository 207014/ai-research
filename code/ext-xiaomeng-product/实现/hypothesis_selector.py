"""Hypothesis-based action selector for DN-Growth 通用智能 system.

This module provides an action selector that uses learned causal rules to
make decisions. Unlike neural network policies, this selector:
- Applies explicit causal rules when available
- Falls back to exploration when rules are insufficient
- Provides transparent reasoning for each decision

This is not a "strategy" but a reasoning engine: it infers what action
to take based on learned cause-effect relationships.
"""

from __future__ import annotations

from typing import Mapping, Optional

from cognitive_contracts import Action, Goal, Observation
from causal_learning import CausalLearningEngine
from active_explorer import ActiveExplorer


class HypothesisSelector:
    """Action selector based on learned causal hypotheses.
    
    Decision pipeline:
    1. Extract current state and goal from observation and workspace
    2. Query learning engine for high-confidence rules
    3. If confident rule exists → apply it
    4. Otherwise → delegate to explorer
    
    This implements the ActionSelector protocol from agent_core.py.
    """
    
    def __init__(
        self,
        learning_engine: CausalLearningEngine,
        explorer: ActiveExplorer,
        *,
        confidence_threshold: float = 0.6,
    ) -> None:
        """Initialize hypothesis-based selector.
        
        Args:
            learning_engine: Engine containing learned causal rules
            explorer: Active explorer for unknown situations
            confidence_threshold: Minimum confidence to apply a rule
        """
        if not isinstance(learning_engine, CausalLearningEngine):
            raise TypeError("learning_engine must be CausalLearningEngine")
        if not isinstance(explorer, ActiveExplorer):
            raise TypeError("explorer must be ActiveExplorer")
        if not isinstance(confidence_threshold, (int, float)):
            raise TypeError("confidence_threshold must be numeric")
        if not (0.0 <= confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be in [0.0, 1.0]")
        
        self._learning_engine = learning_engine
        self._explorer = explorer
        self._confidence_threshold = confidence_threshold
        
        # Statistics
        self._decisions_made = 0
        self._exploited_count = 0
        self._explored_count = 0
        self._abstained_count = 0
    
    def __call__(
        self,
        observation: Observation,
        goal: Optional[Goal],
        action_space: tuple[int, ...],
    ) -> Optional[Action]:
        """Select an action based on learned rules or exploration.
        
        This implements the ActionSelector protocol.
        
        Args:
            observation: Current state observation
            goal: Optional goal (may be None)
            action_space: Available action codes
        
        Returns:
            Action to take, or None to abstain
        """
        if not isinstance(observation, Observation):
            raise TypeError("observation must be Observation")
        if goal is not None and not isinstance(goal, Goal):
            raise TypeError("goal must be Goal or None")
        if not isinstance(action_space, tuple):
            raise TypeError("action_space must be tuple")
        
        self._decisions_made += 1
        
        # Try to use learned rules (exploitation)
        applicable_rules = self._learning_engine.find_applicable_rules(
            observation,
            goal.desired_state if goal else None,
        )
        
        # Check if we have a high-confidence rule
        for rule, action_params in applicable_rules:
            if rule.confidence >= self._confidence_threshold:
                # Apply learned rule
                action_code = action_params.get("action_code")
                if action_code is not None and action_code in action_space:
                    self._exploited_count += 1
                    
                    # Create action from rule
                    action_id = f"hypothesis-{observation.observation_id}-{action_code}"
                    
                    # Extract parameters
                    params = {}
                    for key in ["position", "pos1", "pos2"]:
                        if key in action_params:
                            params[key] = action_params[key]
                    
                    return Action(
                        action_id=action_id,
                        action_code=action_code,
                        parameters=params,
                        environment_id=observation.environment_id,
                        reversible=True,
                        permission_level="safe",
                        action_space_ref=rule.action_space_ref,
                    )
        
        # No confident rule available - explore
        exploration_action = self._explorer.select_exploratory_action(
            observation,
            goal,
        )
        
        if exploration_action is not None:
            self._explored_count += 1
            return exploration_action
        
        # Cannot select action - abstain
        self._abstained_count += 1
        return None
    
    def get_statistics(self) -> dict[str, int | float]:
        """Get decision statistics for analysis."""
        total = self._decisions_made
        return {
            "decisions_made": self._decisions_made,
            "exploited_count": self._exploited_count,
            "explored_count": self._explored_count,
            "abstained_count": self._abstained_count,
            "exploitation_rate": self._exploited_count / total if total > 0 else 0.0,
            "exploration_rate": self._explored_count / total if total > 0 else 0.0,
            "abstention_rate": self._abstained_count / total if total > 0 else 0.0,
        }
    
    def reset_statistics(self) -> None:
        """Reset decision statistics (for testing)."""
        self._decisions_made = 0
        self._exploited_count = 0
        self._explored_count = 0
        self._abstained_count = 0


__all__ = ["HypothesisSelector"]
