"""Rule generalization engine for DN-Growth 通用智能 system.

This module implements inductive reasoning: learning general patterns from specific
cases. Instead of memorizing "increment(0)→pos0+1, increment(1)→pos1+1", the system
learns "increment(i)→posi+1" - a single parameterized rule covering infinite cases.

Core principle: Human intelligence doesn't memorize every apple falling; it induces
"all objects fall". This is the same leap: from specific to general.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional

from causal_learning import CausalRule


def _compute_signature(rule: CausalRule) -> str:
    """
    Compute structural signature of a rule, ignoring specific parameter values.
    
    Examples:
    - increment(position=0) → "action_0_position"
    - increment(position=1) → "action_0_position"
    - decrement(position=0) → "action_1_position"
    
    Rules with same signature are candidates for generalization.
    """
    action_code = rule.action_pattern.get('action_code')
    
    # Extract parameter names (ignore values)
    param_keys = sorted([
        k for k in rule.action_pattern.keys() 
        if k not in ('action_code', 'environment_id')
    ])
    
    signature_parts = [f"action_{action_code}"]
    signature_parts.extend(param_keys)
    
    return "_".join(signature_parts)


def _identify_varying_parameters(rules: list[CausalRule]) -> dict[str, dict[str, Any]]:
    """
    Identify which parameters vary across similar rules.
    
    Args:
        rules: List of structurally similar rules
        
    Returns:
        Dictionary mapping parameter names to their constraints:
        {
            "?position": {
                "type": "int",
                "values": [0, 1, 2],
                "range": [0, 2]
            }
        }
    
    Example:
        rules = [increment(0), increment(1), increment(2)]
        → {"?position": {"type": "int", "values": [0,1,2], "range": [0,2]}}
    """
    if not rules:
        return {}
    
    param_values: dict[str, set] = {}
    
    for rule in rules:
        for key, value in rule.action_pattern.items():
            if key in ('action_code', 'environment_id'):
                continue
            
            if key not in param_values:
                param_values[key] = set()
            
            param_values[key].add(value)
    
    # Build constraints for varying parameters
    constraints = {}
    
    for key, values in param_values.items():
        if len(values) > 1:  # Parameter varies across rules
            param_name = f"?{key}"
            
            # Determine type
            if all(isinstance(v, int) for v in values):
                param_type = "int"
            elif all(isinstance(v, float) for v in values):
                param_type = "float"
            else:
                param_type = "any"
            
            constraints[param_name] = {
                "type": param_type,
                "values": sorted(list(values)),
            }
            
            # Add range if numeric
            if param_type in ("int", "float"):
                constraints[param_name]["range"] = [min(values), max(values)]
    
    return constraints


def _identify_invariant_action(rules: list[CausalRule]) -> dict[str, Any]:
    """
    Extract action pattern with parameters replaced by placeholders.
    
    Args:
        rules: List of structurally similar rules
        
    Returns:
        Action pattern with varying parameters marked as ?param_name
        
    Example:
        rules = [increment(position=0), increment(position=1)]
        → {"action_code": 0, "position": "?position", "environment_id": "..."}
    """
    if not rules:
        return {}
    
    invariant = {}
    
    # Get all parameter keys from first rule
    all_keys = set(rules[0].action_pattern.keys())
    
    for key in all_keys:
        # Collect all values for this key across rules
        values = [rule.action_pattern.get(key) for rule in rules]
        unique_values = set(values)
        
        if len(unique_values) == 1:
            # Invariant parameter
            invariant[key] = values[0]
        else:
            # Varying parameter - use placeholder
            invariant[key] = f"?{key}"
    
    return invariant


def _identify_effect_pattern(
    rules: list[CausalRule],
    varying_params: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """
    Extract effect pattern, parameterizing position-dependent effects.
    
    Args:
        rules: List of structurally similar rules
        varying_params: Dictionary of varying parameters from _identify_varying_parameters
        
    Returns:
        Parameterized effect pattern
        
    Example:
        rules[0].effect = {"values": (1,0,0,0)}  # position_0 changed
        rules[1].effect = {"values": (0,1,0,0)}  # position_1 changed
        → {"values": "?position_dependent"}
        
    Note: This is simplified. Full implementation would track exact delta patterns.
    """
    if not rules:
        return {}
    
    # For now, use a simplified approach
    # Check if effects have consistent structure
    first_effect = rules[0].effect
    
    effect_pattern = {}
    
    for key in first_effect.keys():
        # Check if this key appears in all rules with same type
        all_have_key = all(key in rule.effect for rule in rules)
        
        if all_have_key:
            values = [rule.effect[key] for rule in rules]
            
            # Check if values are identical
            if len(set(str(v) for v in values)) == 1:
                # Invariant effect
                effect_pattern[key] = first_effect[key]
            else:
                # Varying effect - mark as parameterized
                # Try to detect position-dependent pattern
                if key == "values" and all(isinstance(v, tuple) for v in values):
                    # Check if effect varies by position parameter
                    effect_pattern[key] = "?parameterized"
                else:
                    effect_pattern[key] = "?varying"
    
    return effect_pattern


@dataclass(frozen=True)
class GeneralizedRule:
    """
    Extended CausalRule with generalization metadata.
    
    This wraps CausalRule and adds:
    - parameter_constraints: What values parameters can take
    - generalization_level: How abstract this rule is (0=concrete, 1+=generalized)
    - derived_from: Source rules this was generalized from
    - coverage: How many parameter combinations this rule covers
    """
    
    base_rule: CausalRule
    parameter_constraints: Mapping[str, Any]
    generalization_level: int
    derived_from: tuple[str, ...]
    coverage: int  # Number of concrete cases this covers
    
    def __post_init__(self) -> None:
        if not isinstance(self.base_rule, CausalRule):
            raise TypeError("base_rule must be CausalRule")
        if not isinstance(self.parameter_constraints, Mapping):
            raise TypeError("parameter_constraints must be Mapping")
        if not isinstance(self.generalization_level, int) or self.generalization_level < 0:
            raise ValueError("generalization_level must be non-negative int")
        if not isinstance(self.derived_from, tuple):
            raise TypeError("derived_from must be tuple")
        if not isinstance(self.coverage, int) or self.coverage < 1:
            raise ValueError("coverage must be positive int")


class RuleGeneralizationEngine:
    """
    Inductive reasoning engine: learns general patterns from specific cases.
    
    Workflow:
    1. find_generalizable_patterns() - Group structurally similar rules
    2. generalize() - Induce parameterized rule from group
    3. apply_generalized_rule() - Instantiate for new parameters
    4. validate_generalization() - Check coverage and correctness
    
    Philosophy:
    This is not template matching or hand-coded abstraction. It's genuine
    induction: observing that "every time I see increment(i), position i goes up"
    and forming a universal rule from finite observations.
    """
    
    def __init__(
        self,
        min_instances_for_generalization: int = 3,
        similarity_threshold: float = 0.9,
    ):
        """
        Initialize generalization engine.
        
        Args:
            min_instances_for_generalization: Minimum evidence before generalizing
            similarity_threshold: How similar rules must be (0.0-1.0)
        """
        if not isinstance(min_instances_for_generalization, int) or min_instances_for_generalization < 2:
            raise ValueError("min_instances must be >= 2")
        if not isinstance(similarity_threshold, (int, float)):
            raise TypeError("similarity_threshold must be numeric")
        if not (0.0 <= similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be in [0.0, 1.0]")
        
        self._min_instances = min_instances_for_generalization
        self._similarity_threshold = similarity_threshold
        self._generalized_rules: dict[str, GeneralizedRule] = {}
    
    def find_generalizable_patterns(
        self,
        rules: list[CausalRule],
    ) -> list[tuple[str, list[CausalRule]]]:
        """
        Group rules by structural similarity.
        
        Args:
            rules: All learned rules
            
        Returns:
            List of (signature, matching_rules) tuples, filtered to groups
            with enough instances for generalization
            
        Example:
            Input: [increment(0), increment(1), increment(2), decrement(0)]
            Output: [
                ("action_0_position", [increment(0), increment(1), increment(2)]),
                # decrement group omitted (only 1 instance)
            ]
        """
        if not isinstance(rules, list):
            raise TypeError("rules must be list")
        
        groups: dict[str, list[CausalRule]] = {}
        
        for rule in rules:
            if not isinstance(rule, CausalRule):
                raise TypeError("All rules must be CausalRule instances")
            
            signature = _compute_signature(rule)
            
            if signature not in groups:
                groups[signature] = []
            
            groups[signature].append(rule)
        
        # Filter to groups with sufficient instances
        generalizable = [
            (sig, rules_list)
            for sig, rules_list in groups.items()
            if len(rules_list) >= self._min_instances
        ]
        
        return generalizable
    
    def generalize(
        self,
        rules: list[CausalRule],
    ) -> Optional[GeneralizedRule]:
        """
        Induce a parameterized rule from specific cases.
        
        Args:
            rules: Group of structurally similar rules
            
        Returns:
            GeneralizedRule covering all input cases, or None if generalization fails
            
        Process:
        1. Identify varying parameters (e.g., position: 0,1,2)
        2. Extract invariant structure (e.g., action_code: 0)
        3. Parameterize effects (e.g., "position ?i changes")
        4. Build generalized rule with conservative confidence
        """
        if not rules:
            return None
        
        if len(rules) < self._min_instances:
            return None
        
        # Check all rules are from same environment
        env_ids = set(r.environment_id for r in rules)
        if len(env_ids) > 1:
            # Cannot generalize across environments
            return None
        
        # Identify varying parameters
        varying_params = _identify_varying_parameters(rules)
        
        if not varying_params:
            # No variation - these are duplicate rules, not generalizable
            return None
        
        # Extract invariant action structure
        invariant_action = _identify_invariant_action(rules)
        
        # Extract effect pattern
        effect_pattern = _identify_effect_pattern(rules, varying_params)
        
        # Build generalized rule
        # Use conservative confidence (minimum across source rules)
        min_confidence = min(r.confidence for r in rules)
        
        # Collect all evidence
        all_supporting = tuple(
            eid for r in rules for eid in r.supporting_evidence
        )
        all_contradicting = tuple(
            eid for r in rules for eid in r.contradicting_evidence
        )
        
        # Create base CausalRule
        base_rule = CausalRule(
            rule_id=f"generalized_{_compute_signature(rules[0])}_{hash(tuple(r.rule_id for r in rules)) % 10000}",
            precondition=rules[0].precondition,  # Simplified: use first rule's precondition
            action_pattern=invariant_action,
            effect=effect_pattern,
            confidence=min_confidence,
            supporting_evidence=all_supporting,
            contradicting_evidence=all_contradicting,
            environment_id=rules[0].environment_id,
            action_space_ref=rules[0].action_space_ref,
        )
        
        # Wrap in GeneralizedRule
        generalized = GeneralizedRule(
            base_rule=base_rule,
            parameter_constraints=varying_params,
            generalization_level=1,
            derived_from=tuple(r.rule_id for r in rules),
            coverage=len(rules),
        )
        
        # Store for later use
        self._generalized_rules[base_rule.rule_id] = generalized
        
        return generalized
    
    def apply_generalized_rule(
        self,
        generalized_rule: GeneralizedRule,
        concrete_params: dict[str, Any],
    ) -> CausalRule:
        """
        Instantiate a generalized rule with specific parameter values.
        
        Args:
            generalized_rule: The parameterized rule
            concrete_params: Specific values, e.g. {"?position": 3}
            
        Returns:
            Concrete CausalRule for these specific parameters
            
        Example:
            generalized: increment(?position) → position_?position +1
            concrete_params: {"?position": 3}
            → increment(3) → position_3 +1
        """
        if not isinstance(generalized_rule, GeneralizedRule):
            raise TypeError("generalized_rule must be GeneralizedRule")
        if not isinstance(concrete_params, dict):
            raise TypeError("concrete_params must be dict")
        
        base = generalized_rule.base_rule
        
        # Replace placeholders in action_pattern
        concrete_action = {}
        for key, value in base.action_pattern.items():
            if isinstance(value, str) and value.startswith('?'):
                # This is a placeholder
                if value not in concrete_params:
                    raise ValueError(f"Missing parameter: {value}")
                concrete_action[key] = concrete_params[value]
            else:
                concrete_action[key] = value
        
        # Replace placeholders in effect
        concrete_effect = {}
        for key, value in base.effect.items():
            if isinstance(value, str) and value.startswith('?'):
                # Parameterized effect
                # For now, mark as requiring runtime resolution
                concrete_effect[key] = value
            else:
                concrete_effect[key] = value
        
        # Create concrete rule
        concrete_rule = CausalRule(
            rule_id=f"{base.rule_id}_applied_{hash(tuple(sorted(concrete_params.items()))) % 10000}",
            precondition=base.precondition,
            action_pattern=concrete_action,
            effect=concrete_effect,
            confidence=base.confidence,
            supporting_evidence=base.supporting_evidence,
            contradicting_evidence=base.contradicting_evidence,
            environment_id=base.environment_id,
            action_space_ref=base.action_space_ref,
        )
        
        return concrete_rule
    
    def get_coverage(self, rule_id: str) -> int:
        """Get number of concrete cases covered by a generalized rule."""
        if rule_id not in self._generalized_rules:
            return 0
        return self._generalized_rules[rule_id].coverage
    
    def export_generalized_rules(self) -> list[GeneralizedRule]:
        """Export all generalized rules for inspection."""
        return list(self._generalized_rules.values())
    
    def get_compression_ratio(self, original_count: int) -> float:
        """
        Calculate rule compression ratio.
        
        Args:
            original_count: Number of concrete rules before generalization
            
        Returns:
            Compression ratio: original_count / generalized_count
            Higher is better (more compression)
            
        Example:
            20 concrete rules → 5 generalized rules → ratio = 4.0
        """
        generalized_count = len(self._generalized_rules)
        if generalized_count == 0:
            return 1.0
        return original_count / generalized_count


__all__ = ["GeneralizedRule", "RuleGeneralizationEngine"]
