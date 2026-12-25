"""Causal learning engine for DN-Growth 通用智能 system.

This module implements organic causal rule learning from experience. The system
discovers cause-effect relationships by observing state transitions, tracks
confidence based on evidence accumulation, and uses learned rules to reason
about new situations.

Key principles:
- Rules are learned from experience, not hand-coded
- Confidence increases with supporting evidence
- Contradicting evidence reduces confidence
- Rules are environment-scoped to prevent cross-contamination
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional, Sequence, TYPE_CHECKING

from agent_core import CycleReport
from cognitive_contracts import Action, Observation, EvidenceStatus

if TYPE_CHECKING:
    from rule_generalization import RuleGeneralizationEngine


def _stable_hash(data: Mapping[str, Any]) -> str:
    """Create stable hash from JSON-serializable data."""
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _extract_state_features(observation: Observation) -> dict[str, Any]:
    """Extract features from observation for pattern matching.
    
    Returns a dictionary of observable features:
    - values: the numeric state vector
    - environment_id: environment identifier for rule matching
    - metadata: selected metadata fields
    """
    features = {
        "values": observation.values,
        "environment_id": observation.environment_id,  # Include for rule precondition matching
    }
    
    # Extract key metadata if present
    if "state" in observation.metadata:
        features["state"] = observation.metadata["state"]
    if "goal_reached" in observation.metadata:
        features["goal_reached"] = observation.metadata["goal_reached"]
    
    return features


def _compute_state_delta(before: Observation, after: Observation) -> dict[str, Any]:
    """Compute the difference between two observations.
    
    Returns a delta dictionary describing what changed:
    - value_deltas: per-position numeric changes
    - state_changes: specific state field changes (if available)
    """
    delta: dict[str, Any] = {}
    
    # Compute numeric value deltas
    if len(before.values) == len(after.values):
        value_deltas = []
        for i, (v_before, v_after) in enumerate(zip(before.values, after.values)):
            if v_before != v_after:
                value_deltas.append({
                    "position": i,
                    "before": v_before,
                    "after": v_after,
                    "delta": v_after - v_before,
                })
        if value_deltas:
            delta["value_changes"] = value_deltas
    
    # Compute state-level changes if available
    if "state" in before.metadata and "state" in after.metadata:
        state_before = before.metadata["state"]
        state_after = after.metadata["state"]
        if isinstance(state_before, (list, tuple)) and isinstance(state_after, (list, tuple)):
            if len(state_before) == len(state_after):
                state_changes = []
                for i, (s_before, s_after) in enumerate(zip(state_before, state_after)):
                    if s_before != s_after:
                        state_changes.append({
                            "position": i,
                            "before": s_before,
                            "after": s_after,
                        })
                if state_changes:
                    delta["state_changes"] = state_changes
    
    return delta


def _match_pattern(features: dict[str, Any], pattern: Mapping[str, Any]) -> bool:
    """Check if features match the given pattern.
    
    Pattern matching rules:
    - Empty pattern matches everything
    - For each key in pattern, features must have matching value
    - Supports wildcard "_any_" value
    """
    if not pattern:
        return True
    
    for key, expected in pattern.items():
        if expected == "_any_":
            continue
        
        if key not in features:
            return False
        
        actual = features[key]
        
        # Handle exact matching for simple types
        if isinstance(expected, (str, int, float, bool, type(None))):
            if actual != expected:
                return False
        # Handle sequence matching
        elif isinstance(expected, (list, tuple)):
            if not isinstance(actual, (list, tuple)):
                return False
            if len(expected) != len(actual):
                return False
            if tuple(expected) != tuple(actual):
                return False
        else:
            # For other types, require exact match
            if actual != expected:
                return False
    
    return True


@dataclass(frozen=True)
class CausalRule:
    """A learned cause-effect relationship.
    
    Represents: "In context matching precondition, action_pattern causes effect"
    """
    
    rule_id: str
    
    # Precondition: context in which this rule applies
    precondition: Mapping[str, Any]
    
    # Action pattern: describes the action that triggers this rule
    action_pattern: Mapping[str, Any]
    
    # Effect: expected outcome when action is taken in matching context
    effect: Mapping[str, Any]
    
    # Confidence: 0.0-1.0, based on evidence
    confidence: float
    
    # Evidence tracking
    supporting_evidence: tuple[str, ...]  # cycle_ids or prediction_ids
    contradicting_evidence: tuple[str, ...]
    
    # Scope
    environment_id: str
    action_space_ref: str
    
    def __post_init__(self) -> None:
        """Validate rule fields."""
        if not isinstance(self.rule_id, str) or not self.rule_id:
            raise ValueError("rule_id must be non-empty string")
        if not isinstance(self.precondition, Mapping):
            raise TypeError("precondition must be a Mapping")
        if not isinstance(self.action_pattern, Mapping):
            raise TypeError("action_pattern must be a Mapping")
        if not isinstance(self.effect, Mapping):
            raise TypeError("effect must be a Mapping")
        if not isinstance(self.confidence, (int, float)):
            raise TypeError("confidence must be numeric")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be in [0.0, 1.0]")
        if not isinstance(self.supporting_evidence, tuple):
            raise TypeError("supporting_evidence must be tuple")
        if not isinstance(self.contradicting_evidence, tuple):
            raise TypeError("contradicting_evidence must be tuple")
        if not isinstance(self.environment_id, str):
            raise TypeError("environment_id must be string")
        if not isinstance(self.action_space_ref, str):
            raise TypeError("action_space_ref must be string")


class CausalLearningEngine:
    """Learn causal rules from observed state transitions.
    
    The engine ingests cycle reports from AgentCore and extracts patterns:
    1. Observation before action
    2. Action taken
    3. Observation after action
    4. Compute delta (what changed)
    5. Find or create matching rule
    6. Update confidence based on evidence
    
    Extended with rule generalization support:
    7. Periodically trigger generalization
    8. Group similar rules
    9. Induce parameterized rules
    10. Use generalized rules for prediction
    """
    
    def __init__(self) -> None:
        self._rules: dict[str, CausalRule] = {}
        self._observations: dict[str, Observation] = {}
        self._action_history: list[tuple[str, Action, str, str]] = []  # (cycle_id, action, obs_before_id, obs_after_id)
        
        # Lazy import to avoid circular dependency
        from rule_generalization import RuleGeneralizationEngine
        self._generalization_engine = RuleGeneralizationEngine(
            min_instances_for_generalization=3,
            similarity_threshold=0.9,
        )
        self._cycle_count = 0
        self._last_generalization_cycle = 0
    
    def ingest_cycle_report(self, cycle_report: CycleReport) -> None:
        """Learn from one complete cycle.
        
        Learns from any VERIFIED or EXECUTED outcome with observation_after,
        not just terminal ones. This allows learning causal rules from every
        successful action execution.
        
        Periodically triggers generalization to consolidate rules.
        """
        if not isinstance(cycle_report, CycleReport):
            raise TypeError("cycle_report must be CycleReport")
        
        self._cycle_count += 1
        
        outcome = cycle_report.outcome
        if outcome is None:
            return
        
        action = cycle_report.decision.action
        if action is None:
            return
        
        # Learn from VERIFIED outcomes or EXECUTED outcomes
        # (EXECUTED means the action ran, VERIFIED means it was independently confirmed)
        if outcome.verification_status.value not in ("VERIFIED", "UNVERIFIED"):
            return
        
        observation_after = outcome.observation_after
        if observation_after is None:
            return
        
        # Store observation for future reference
        self._observations[observation_after.observation_id] = observation_after
        
        # Learn from this transition
        # In a real system, we'd track observation_before from workspace
        # For now, we learn from action -> observation_after patterns
        self._learn_from_transition(
            cycle_report.cycle_id,
            action,
            observation_after,
            cycle_report.observation_id,
        )
        
        # Trigger generalization periodically
        if self._cycle_count - self._last_generalization_cycle >= 10:
            self.trigger_generalization()
            self._last_generalization_cycle = self._cycle_count
    
    def _learn_from_transition(
        self,
        cycle_id: str,
        action: Action,
        observation_after: Observation,
        observation_before_id: str,
    ) -> None:
        """Extract and update causal rule from state transition."""
        
        # Extract action pattern
        action_pattern = {
            "action_code": action.action_code,
            "environment_id": action.environment_id,
        }
        
        # Add specific parameters if present
        if action.parameters:
            # Extract key parameters for pattern matching
            for key in ["position", "pos1", "pos2"]:
                if key in action.parameters:
                    action_pattern[key] = action.parameters[key]
        
        # For precondition, we use a simplified model
        # In full implementation, this would be extracted from observation_before
        precondition: dict[str, Any] = {
            "environment_id": action.environment_id,
        }
        
        # Extract effect from observation_after
        effect = _extract_state_features(observation_after)
        
        # Find or create rule
        rule_key = _stable_hash({
            "action_pattern": action_pattern,
            "environment_id": action.environment_id,
        })
        
        rule_id = f"rule-{rule_key}"
        
        if rule_id in self._rules:
            # Update existing rule with new evidence
            existing_rule = self._rules[rule_id]
            
            # Add supporting evidence
            new_supporting = existing_rule.supporting_evidence + (cycle_id,)
            
            # Update confidence using Bayesian approach
            # confidence = successes / total_observations
            total_evidence = len(new_supporting) + len(existing_rule.contradicting_evidence)
            new_confidence = len(new_supporting) / max(total_evidence, 1)
            
            updated_rule = replace(
                existing_rule,
                supporting_evidence=new_supporting,
                confidence=new_confidence,
            )
            self._rules[rule_id] = updated_rule
        else:
            # Create new rule
            new_rule = CausalRule(
                rule_id=rule_id,
                precondition=precondition,
                action_pattern=action_pattern,
                effect=effect,
                confidence=0.5,  # Initial confidence for first observation
                supporting_evidence=(cycle_id,),
                contradicting_evidence=(),
                environment_id=action.environment_id,
                action_space_ref=action.action_space_ref,
            )
            self._rules[rule_id] = new_rule
    
    def find_applicable_rules(
        self,
        observation: Observation,
        goal_state: Optional[Mapping[str, Any]] = None,
    ) -> list[tuple[CausalRule, dict[str, Any]]]:
        """Find rules that could be useful in current context.
        
        Returns list of (rule, recommended_action_params) tuples,
        sorted by confidence (highest first).
        """
        if not isinstance(observation, Observation):
            raise TypeError("observation must be Observation")
        
        applicable = []
        current_features = _extract_state_features(observation)
        
        for rule in self._rules.values():
            # Check if rule applies to this environment
            if rule.environment_id != observation.environment_id:
                continue
            
            # Check if precondition matches current context
            if _match_pattern(current_features, rule.precondition):
                # Extract action parameters from rule
                action_params = {
                    "action_code": rule.action_pattern.get("action_code"),
                    "environment_id": rule.environment_id,
                    "action_space_ref": rule.action_space_ref,
                }
                
                # Add specific parameters
                for key in ["position", "pos1", "pos2"]:
                    if key in rule.action_pattern:
                        action_params[key] = rule.action_pattern[key]
                
                applicable.append((rule, action_params))
        
        # Sort by confidence (descending)
        applicable.sort(key=lambda x: x[0].confidence, reverse=True)
        
        return applicable
    
    def get_confidence(self, rule_id: str) -> float:
        """Get current confidence for a rule."""
        if rule_id not in self._rules:
            return 0.0
        return self._rules[rule_id].confidence
    
    def export_rules(self) -> list[CausalRule]:
        """Export all learned rules for inspection."""
        return list(self._rules.values())
    
    def get_rule_count(self) -> int:
        """Return number of learned rules."""
        return len(self._rules)
    
    def predict_outcome(
        self,
        current_obs: Observation,
        action: Action,
    ) -> tuple[Optional[Observation], float]:
        """
        Predict the outcome of an action based on learned rules.
        
        Returns:
            (predicted_observation, confidence):
                - predicted_observation: Expected next observation (or None if unpredictable)
                - confidence: 0.0-1.0 prediction confidence
        
        Logic:
        1. Find rules matching current context and action
        2. If high-confidence rule exists, apply it to predict next state
        3. If no applicable rule or low confidence, return None
        """
        if not isinstance(current_obs, Observation):
            raise TypeError("current_obs must be Observation")
        if not isinstance(action, Action):
            raise TypeError("action must be Action")
        
        # Extract current features
        current_features = _extract_state_features(current_obs)
        
        # Find matching rules
        matching_rules = []
        for rule in self._rules.values():
            # Check environment match
            if rule.environment_id != action.environment_id:
                continue
            
            # Check action pattern match
            if rule.action_pattern.get("action_code") != action.action_code:
                continue
            
            # Check precondition match (with relaxed matching)
            # Precondition should match or be empty/generic
            precond_match = True
            for key, expected in rule.precondition.items():
                if key == "environment_id":
                    # Already checked above
                    continue
                if key in current_features and current_features[key] != expected:
                    if expected != "_any_":
                        precond_match = False
                        break
            
            if precond_match:
                matching_rules.append(rule)
        
        if not matching_rules:
            # No applicable rules
            return None, 0.0
        
        # Use the highest-confidence rule
        best_rule = max(matching_rules, key=lambda r: r.confidence)
        
        if best_rule.confidence < 0.3:
            # Confidence too low to make prediction
            return None, best_rule.confidence
        
        # Build predicted observation from rule's effect
        effect = best_rule.effect
        
        if "values" in effect:
            predicted_values = effect["values"]
        else:
            # Cannot predict without value information
            return None, best_rule.confidence
        
        # Create predicted observation
        predicted_obs = Observation(
            observation_id=f"predicted-{current_obs.observation_id}",
            environment_id=current_obs.environment_id,
            environment_version=current_obs.environment_version,
            values=predicted_values,
            metadata=dict(current_obs.metadata),
            evidence_status=EvidenceStatus.MODEL_PROPOSED,
            source_ref=f"rule:{best_rule.rule_id}",
        )
        
        return predicted_obs, best_rule.confidence
    
    def update_from_prediction_error(
        self,
        obs_before: Observation,
        action: Action,
        predicted_obs: Observation,
        actual_obs: Observation,
        prediction_id: str,
    ) -> None:
        """
        Learn from prediction errors.
        
        Compares predicted vs actual outcomes:
        - Small error → increase rule confidence
        - Large error → decrease confidence or mark as contradicting evidence
        
        Args:
            obs_before: State before action
            action: Action taken
            predicted_obs: What was predicted
            actual_obs: What actually happened
            prediction_id: ID for tracking this prediction
        """
        if not isinstance(obs_before, Observation):
            raise TypeError("obs_before must be Observation")
        if not isinstance(action, Action):
            raise TypeError("action must be Action")
        if not isinstance(predicted_obs, Observation):
            raise TypeError("predicted_obs must be Observation")
        if not isinstance(actual_obs, Observation):
            raise TypeError("actual_obs must be Observation")
        
        # Calculate prediction error
        import math
        
        if len(predicted_obs.values) != len(actual_obs.values):
            # Dimension mismatch - cannot compute error
            return
        
        # Compute Euclidean distance
        error = 0.0
        for pred_val, actual_val in zip(predicted_obs.values, actual_obs.values):
            error += (pred_val - actual_val) ** 2
        error = math.sqrt(error)
        
        # Find the rule that made this prediction
        current_features = _extract_state_features(obs_before)
        
        # Find matching rule
        matching_rule = None
        for rule in self._rules.values():
            if rule.environment_id != action.environment_id:
                continue
            if rule.action_pattern.get("action_code") != action.action_code:
                continue
            
            # Check precondition match
            precond_match = True
            for key, expected in rule.precondition.items():
                if key == "environment_id":
                    continue
                if key in current_features and current_features[key] != expected:
                    if expected != "_any_":
                        precond_match = False
                        break
            
            if precond_match:
                matching_rule = rule
                break
        
        if matching_rule is None:
            # No rule to update
            return
        
        # Update rule based on error magnitude
        error_threshold = 0.5  # Configurable threshold
        
        if error < error_threshold:
            # Prediction was accurate - add supporting evidence
            new_supporting = matching_rule.supporting_evidence + (prediction_id,)
            total_evidence = len(new_supporting) + len(matching_rule.contradicting_evidence)
            new_confidence = len(new_supporting) / max(total_evidence, 1)
            
            updated_rule = replace(
                matching_rule,
                supporting_evidence=new_supporting,
                confidence=new_confidence,
            )
        else:
            # Prediction was inaccurate - add contradicting evidence
            new_contradicting = matching_rule.contradicting_evidence + (prediction_id,)
            total_evidence = len(matching_rule.supporting_evidence) + len(new_contradicting)
            new_confidence = len(matching_rule.supporting_evidence) / max(total_evidence, 1)
            
            updated_rule = replace(
                matching_rule,
                contradicting_evidence=new_contradicting,
                confidence=new_confidence,
            )
        
        # Update rule in storage
        self._rules[matching_rule.rule_id] = updated_rule
    
    def get_prediction_uncertainty(
        self,
        observation: Observation,
        action_space: Sequence[int],
    ) -> dict[int, float]:
        """
        Calculate uncertainty map for each action in the action space.
        
        Returns:
            {action_code: uncertainty_score}
            
        uncertainty_score:
            - 1.0 = completely uncertain (never tried or no rules)
            - 0.0 = completely certain (high-confidence rule exists)
        
        Use for driving exploration: high uncertainty → should explore.
        """
        if not isinstance(observation, Observation):
            raise TypeError("observation must be Observation")
        
        current_features = _extract_state_features(observation)
        uncertainty_map: dict[int, float] = {}
        
        for action_code in action_space:
            # Find rules for this action
            applicable_rules = []
            
            for rule in self._rules.values():
                if rule.environment_id != observation.environment_id:
                    continue
                if rule.action_pattern.get("action_code") != action_code:
                    continue
                
                # Check precondition match
                precond_match = True
                for key, expected in rule.precondition.items():
                    if key == "environment_id":
                        continue
                    if key in current_features and current_features[key] != expected:
                        if expected != "_any_":
                            precond_match = False
                            break
                
                if precond_match:
                    applicable_rules.append(rule)
            
            if not applicable_rules:
                # No rules → maximum uncertainty
                uncertainty_map[action_code] = 1.0
            else:
                # Use best rule's confidence to compute uncertainty
                best_confidence = max(r.confidence for r in applicable_rules)
                # uncertainty = 1 - confidence
                uncertainty_map[action_code] = 1.0 - best_confidence
        
        return uncertainty_map
    
    def clear(self) -> None:
        """Clear all learned rules (for testing)."""
        self._rules.clear()
        self._observations.clear()
        self._action_history.clear()
    
    def trigger_generalization(self) -> dict[str, Any]:
        """
        Trigger rule generalization process.
        
        This is the inductive reasoning step:
        1. Group similar rules by structure
        2. Induce parameterized rules from groups
        3. Add generalized rules to rule base
        4. Keep concrete rules for now (could optionally prune later)
        
        Returns:
            Statistics about generalization:
            - patterns_found: Number of generalizable patterns
            - rules_generalized: Number of generalized rules created
            - compression_ratio: Original count / generalized count
            - coverage_total: Total cases covered by generalized rules
        """
        current_rules = list(self._rules.values())
        
        if len(current_rules) < 3:
            # Not enough rules to generalize
            return {
                "patterns_found": 0,
                "rules_generalized": 0,
                "compression_ratio": 1.0,
                "coverage_total": 0,
            }
        
        # Find generalizable patterns
        patterns = self._generalization_engine.find_generalizable_patterns(current_rules)
        
        generalized_count = 0
        coverage_total = 0
        
        # Generalize each pattern
        for signature, rules_group in patterns:
            generalized = self._generalization_engine.generalize(rules_group)
            
            if generalized is not None:
                # Add the generalized rule to our rule base
                base_rule = generalized.base_rule
                self._rules[base_rule.rule_id] = base_rule
                
                generalized_count += 1
                coverage_total += generalized.coverage
        
        # Calculate compression ratio
        compression_ratio = self._generalization_engine.get_compression_ratio(
            len(current_rules)
        )
        
        return {
            "patterns_found": len(patterns),
            "rules_generalized": generalized_count,
            "compression_ratio": compression_ratio,
            "coverage_total": coverage_total,
        }
    
    def get_generalization_statistics(self) -> dict[str, Any]:
        """
        Get statistics about rule generalization.
        
        Returns:
            Dictionary with:
            - total_rules: Total number of rules (concrete + generalized)
            - generalized_rules: Number of generalized rules
            - compression_ratio: Compression achieved
            - generalized_rule_ids: List of generalized rule IDs
        """
        generalized_rules = self._generalization_engine.export_generalized_rules()
        
        return {
            "total_rules": len(self._rules),
            "generalized_rules": len(generalized_rules),
            "compression_ratio": self._generalization_engine.get_compression_ratio(
                len(self._rules)
            ) if generalized_rules else 1.0,
            "generalized_rule_ids": [gr.base_rule.rule_id for gr in generalized_rules],
        }


__all__ = ["CausalRule", "CausalLearningEngine"]
