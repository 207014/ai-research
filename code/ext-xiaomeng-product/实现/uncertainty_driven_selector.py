"""Uncertainty-driven action selector for AgentCore.

This selector integrates predictive learning and active exploration:
- Uses learned rules when confidence is high (exploitation)
- Explores uncertain areas when confidence is low (exploration)
- Balances exploration and exploitation dynamically based on knowledge state
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from active_explorer import ActiveExplorer
from causal_learning import CausalLearningEngine
from cognitive_contracts import Action, Observation
from cognitive_workspace import CognitiveWorkspace


class UncertaintyDrivenSelector:
    """Action selector that prioritizes exploring knowledge gaps.
    
    This is a higher-level selector than HypothesisSelector:
    1. Checks if high-confidence rules exist for current situation
    2. If yes → exploit (apply the rule)
    3. If no → explore (target high-uncertainty actions)
    
    The selector tracks its decisions and provides statistics on
    exploration vs exploitation balance over time.
    """
    
    def __init__(
        self,
        learning_engine: CausalLearningEngine,
        explorer: ActiveExplorer,
        *,
        min_confidence_threshold: float = 0.6,
        curiosity_weight: float = 0.3,
    ) -> None:
        """Initialize uncertainty-driven selector.
        
        Args:
            learning_engine: CausalLearningEngine for querying rules
            explorer: ActiveExplorer for uncertainty-driven exploration
            min_confidence_threshold: Minimum confidence to exploit a rule
            curiosity_weight: Weight given to curiosity/uncertainty (0-1)
        """
        if not isinstance(learning_engine, CausalLearningEngine):
            raise TypeError("learning_engine must be CausalLearningEngine")
        if not isinstance(explorer, ActiveExplorer):
            raise TypeError("explorer must be ActiveExplorer")
        if not isinstance(min_confidence_threshold, (int, float)):
            raise TypeError("min_confidence_threshold must be numeric")
        if not (0.0 <= min_confidence_threshold <= 1.0):
            raise ValueError("min_confidence_threshold must be in [0.0, 1.0]")
        if not isinstance(curiosity_weight, (int, float)):
            raise TypeError("curiosity_weight must be numeric")
        if not (0.0 <= curiosity_weight <= 1.0):
            raise ValueError("curiosity_weight must be in [0.0, 1.0]")
        
        self._learning_engine = learning_engine
        self._explorer = explorer
        self._min_confidence = min_confidence_threshold
        self._curiosity_weight = curiosity_weight
        self._selection_history: list[dict[str, Any]] = []
    
    def __call__(
        self,
        observation: Observation,
        workspace: CognitiveWorkspace,
        action_space: Mapping[str, Any],
    ) -> Optional[Action]:
        """Select an action using uncertainty-driven strategy.
        
        This is the AgentCore action_selector interface.
        
        Decision flow:
        1. Extract current goal from workspace
        2. Query learning engine for applicable high-confidence rules
        3. If high-confidence rule exists → exploit (use it)
        4. Otherwise → explore (use uncertainty-driven selection)
        5. Record decision for statistics
        
        Args:
            observation: Current observation
            workspace: Cognitive workspace (contains goals)
            action_space: Available action space
        
        Returns:
            Action to take, or None if no action available
        """
        if not isinstance(observation, Observation):
            raise TypeError("observation must be Observation")
        if not isinstance(workspace, CognitiveWorkspace):
            raise TypeError("workspace must be CognitiveWorkspace")
        
        # Extract goal from workspace
        goal_description = self._extract_goal(workspace)
        
        # Query learning engine for applicable rules
        applicable_rules = self._learning_engine.find_applicable_rules(
            observation,
            goal_description.get('desired_state') if goal_description else None,
        )
        
        # Decision: exploit vs explore
        if applicable_rules:
            best_rule, action_params = applicable_rules[0]
            
            if best_rule.confidence >= self._min_confidence:
                # EXPLOIT: Apply high-confidence rule
                action = self._create_action_from_params(action_params, observation)
                
                if action is not None:
                    self._selection_history.append({
                        'mode': 'exploit',
                        'rule_id': best_rule.rule_id,
                        'confidence': best_rule.confidence,
                        'action_code': action.action_code,
                    })
                    return action
        
        # EXPLORE: Use uncertainty-driven exploration
        action, metadata = self._explorer.select_action_uncertainty_driven(
            observation,
            goal_description,
        )
        
        if action is not None:
            self._selection_history.append({
                'mode': 'explore',
                'uncertainty': metadata.get('uncertainty_score', 1.0),
                'utility': metadata.get('expected_utility', 0.0),
                'combined_score': metadata.get('combined_score', 0.0),
                'reason': metadata.get('selection_reason', 'unknown'),
                'action_code': action.action_code,
            })
        
        return action
    
    def _extract_goal(self, workspace: CognitiveWorkspace) -> Optional[dict[str, Any]]:
        """Extract current goal from workspace."""
        # Get all workspace items
        items = workspace.snapshot()
        
        # Find goal items
        goal_items = [item for item in items if item.kind == 'goal']
        
        if not goal_items:
            return None
        
        # Return highest-activation goal
        goal_item = max(goal_items, key=lambda item: item.activation)
        
        # Extract goal description from payload
        return dict(goal_item.payload)
    
    def _create_action_from_params(
        self,
        action_params: dict[str, Any],
        observation: Observation,
    ) -> Optional[Action]:
        """Create Action from rule parameters."""
        action_code = action_params.get('action_code')
        if action_code is None:
            return None
        
        environment_id = action_params.get('environment_id', observation.environment_id)
        action_space_ref = action_params.get('action_space_ref', 'default')
        
        # Extract specific parameters
        parameters: dict[str, Any] = {}
        for key in ['position', 'pos1', 'pos2']:
            if key in action_params:
                parameters[key] = action_params[key]
        
        # Generate action ID
        import hashlib
        import json
        canonical = json.dumps({
            'action_code': action_code,
            'parameters': parameters,
        }, sort_keys=True, separators=(',', ':'))
        action_hash = hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]
        action_id = f"exploit-{environment_id}-{action_code}-{action_hash}"
        
        return Action(
            action_id=action_id,
            action_code=action_code,
            parameters=parameters,
            environment_id=environment_id,
            reversible=True,
            permission_level='safe',
            action_space_ref=action_space_ref,
        )
    
    def get_selection_statistics(self) -> dict[str, Any]:
        """Get statistics on exploration vs exploitation.
        
        Returns:
            Dictionary containing:
            - exploit_count: Number of exploitation decisions
            - explore_count: Number of exploration decisions
            - avg_exploit_confidence: Average confidence of exploited rules
            - avg_explore_uncertainty: Average uncertainty of explored actions
            - exploration_rate: Percentage of explore decisions
        """
        if not self._selection_history:
            return {
                'exploit_count': 0,
                'explore_count': 0,
                'avg_exploit_confidence': 0.0,
                'avg_explore_uncertainty': 0.0,
                'exploration_rate': 0.0,
            }
        
        exploit_decisions = [d for d in self._selection_history if d['mode'] == 'exploit']
        explore_decisions = [d for d in self._selection_history if d['mode'] == 'explore']
        
        exploit_count = len(exploit_decisions)
        explore_count = len(explore_decisions)
        
        avg_exploit_confidence = 0.0
        if exploit_decisions:
            avg_exploit_confidence = sum(d['confidence'] for d in exploit_decisions) / exploit_count
        
        avg_explore_uncertainty = 0.0
        if explore_decisions:
            avg_explore_uncertainty = sum(d['uncertainty'] for d in explore_decisions) / explore_count
        
        total = exploit_count + explore_count
        exploration_rate = explore_count / total if total > 0 else 0.0
        
        return {
            'exploit_count': exploit_count,
            'explore_count': explore_count,
            'avg_exploit_confidence': avg_exploit_confidence,
            'avg_explore_uncertainty': avg_explore_uncertainty,
            'exploration_rate': exploration_rate,
            'total_decisions': total,
        }
    
    def reset_statistics(self) -> None:
        """Reset selection history (for testing)."""
        self._selection_history.clear()


__all__ = ["UncertaintyDrivenSelector"]
