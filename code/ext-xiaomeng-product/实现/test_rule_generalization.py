"""Tests for rule generalization engine.

Validates that the system can:
1. Group similar rules by structure
2. Identify varying vs invariant parameters
3. Generalize from specific to parameterized rules
4. Apply generalized rules to new parameters
5. Achieve significant rule compression
"""

import pytest
from types import MappingProxyType

from causal_learning import CausalRule
from rule_generalization import (
    RuleGeneralizationEngine,
    GeneralizedRule,
    _compute_signature,
    _identify_varying_parameters,
    _identify_invariant_action,
    _identify_effect_pattern,
)


# ============================================================================
# Signature Computation Tests
# ============================================================================

def test_compute_signature_simple():
    """Test signature computation for simple rules."""
    rule1 = CausalRule(
        rule_id="rule1",
        precondition=MappingProxyType({}),
        action_pattern=MappingProxyType({"action_code": 0, "position": 0}),
        effect=MappingProxyType({"values": (1, 0, 0, 0)}),
        confidence=0.8,
        supporting_evidence=("e1",),
        contradicting_evidence=(),
        environment_id="env1",
        action_space_ref="space1",
    )
    
    rule2 = CausalRule(
        rule_id="rule2",
        precondition=MappingProxyType({}),
        action_pattern=MappingProxyType({"action_code": 0, "position": 1}),
        effect=MappingProxyType({"values": (0, 1, 0, 0)}),
        confidence=0.8,
        supporting_evidence=("e2",),
        contradicting_evidence=(),
        environment_id="env1",
        action_space_ref="space1",
    )
    
    sig1 = _compute_signature(rule1)
    sig2 = _compute_signature(rule2)
    
    # Same structure → same signature
    assert sig1 == sig2
    assert "position" in sig1
    assert "action_0" in sig1


def test_compute_signature_different_actions():
    """Different action codes should have different signatures."""
    rule_increment = CausalRule(
        rule_id="rule_inc",
        precondition=MappingProxyType({}),
        action_pattern=MappingProxyType({"action_code": 0, "position": 0}),
        effect=MappingProxyType({"values": (1, 0, 0, 0)}),
        confidence=0.8,
        supporting_evidence=("e1",),
        contradicting_evidence=(),
        environment_id="env1",
        action_space_ref="space1",
    )
    
    rule_decrement = CausalRule(
        rule_id="rule_dec",
        precondition=MappingProxyType({}),
        action_pattern=MappingProxyType({"action_code": 1, "position": 0}),
        effect=MappingProxyType({"values": (-1, 0, 0, 0)}),
        confidence=0.8,
        supporting_evidence=("e2",),
        contradicting_evidence=(),
        environment_id="env1",
        action_space_ref="space1",
    )
    
    sig_inc = _compute_signature(rule_increment)
    sig_dec = _compute_signature(rule_decrement)
    
    # Different actions → different signatures
    assert sig_inc != sig_dec


# ============================================================================
# Parameter Identification Tests
# ============================================================================

def test_identify_varying_parameters_single_param():
    """Test identifying a varying position parameter."""
    rules = [
        CausalRule(
            rule_id=f"rule{i}",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": i}),
            effect=MappingProxyType({"values": tuple(1 if j == i else 0 for j in range(4))}),
            confidence=0.8,
            supporting_evidence=(f"e{i}",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        )
        for i in range(3)
    ]
    
    varying = _identify_varying_parameters(rules)
    
    assert "?position" in varying
    assert varying["?position"]["type"] == "int"
    assert set(varying["?position"]["values"]) == {0, 1, 2}
    assert varying["?position"]["range"] == [0, 2]


def test_identify_varying_parameters_no_variation():
    """If all rules have same parameters, should return empty."""
    rules = [
        CausalRule(
            rule_id=f"rule{i}",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": 5}),
            effect=MappingProxyType({"values": (0, 0, 0, 0, 1)}),
            confidence=0.8,
            supporting_evidence=(f"e{i}",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        )
        for i in range(3)
    ]
    
    varying = _identify_varying_parameters(rules)
    
    # No variation → empty dict
    assert len(varying) == 0


def test_identify_invariant_action():
    """Test extracting invariant action structure."""
    rules = [
        CausalRule(
            rule_id=f"rule{i}",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": i, "environment_id": "env1"}),
            effect=MappingProxyType({}),
            confidence=0.8,
            supporting_evidence=(f"e{i}",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        )
        for i in range(3)
    ]
    
    invariant = _identify_invariant_action(rules)
    
    # action_code and environment_id are invariant
    assert invariant["action_code"] == 0
    assert invariant["environment_id"] == "env1"
    
    # position varies → should be placeholder
    assert invariant["position"] == "?position"


# ============================================================================
# Generalization Engine Tests
# ============================================================================

def test_engine_initialization():
    """Test engine initializes with valid parameters."""
    engine = RuleGeneralizationEngine(
        min_instances_for_generalization=3,
        similarity_threshold=0.9,
    )
    
    assert engine._min_instances == 3
    assert engine._similarity_threshold == 0.9


def test_engine_initialization_invalid():
    """Test engine rejects invalid parameters."""
    with pytest.raises(ValueError):
        RuleGeneralizationEngine(min_instances_for_generalization=1)
    
    with pytest.raises(ValueError):
        RuleGeneralizationEngine(similarity_threshold=1.5)


def test_find_generalizable_patterns_basic():
    """Test grouping rules by structural similarity."""
    rules = [
        CausalRule(
            rule_id=f"inc{i}",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": i}),
            effect=MappingProxyType({}),
            confidence=0.8,
            supporting_evidence=(f"e{i}",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        )
        for i in range(4)
    ]
    
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    patterns = engine.find_generalizable_patterns(rules)
    
    # Should find one group with 4 rules
    assert len(patterns) == 1
    signature, grouped_rules = patterns[0]
    assert len(grouped_rules) == 4


def test_find_generalizable_patterns_insufficient():
    """Test that groups with too few instances are filtered out."""
    rules = [
        CausalRule(
            rule_id="rule1",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": 0}),
            effect=MappingProxyType({}),
            confidence=0.8,
            supporting_evidence=("e1",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        ),
        CausalRule(
            rule_id="rule2",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": 1}),
            effect=MappingProxyType({}),
            confidence=0.8,
            supporting_evidence=("e2",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        ),
    ]
    
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    patterns = engine.find_generalizable_patterns(rules)
    
    # Only 2 rules, need 3 → no patterns
    assert len(patterns) == 0


def test_find_generalizable_patterns_multiple_groups():
    """Test identifying multiple distinct groups."""
    rules = []
    
    # Group 1: increment (action_code=0)
    for i in range(3):
        rules.append(CausalRule(
            rule_id=f"inc{i}",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": i}),
            effect=MappingProxyType({}),
            confidence=0.8,
            supporting_evidence=(f"e_inc{i}",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        ))
    
    # Group 2: decrement (action_code=1)
    for i in range(3):
        rules.append(CausalRule(
            rule_id=f"dec{i}",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 1, "position": i}),
            effect=MappingProxyType({}),
            confidence=0.8,
            supporting_evidence=(f"e_dec{i}",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        ))
    
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    patterns = engine.find_generalizable_patterns(rules)
    
    # Should find 2 groups
    assert len(patterns) == 2


def test_generalize_creates_generalized_rule():
    """Test that generalize() produces a GeneralizedRule."""
    rules = [
        CausalRule(
            rule_id=f"rule{i}",
            precondition=MappingProxyType({"environment_id": "env1"}),
            action_pattern=MappingProxyType({"action_code": 0, "position": i}),
            effect=MappingProxyType({"values": tuple(1 if j == i else 0 for j in range(4))}),
            confidence=0.8,
            supporting_evidence=(f"e{i}",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        )
        for i in range(3)
    ]
    
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    generalized = engine.generalize(rules)
    
    assert generalized is not None
    assert isinstance(generalized, GeneralizedRule)
    assert generalized.generalization_level == 1
    assert generalized.coverage == 3
    assert len(generalized.derived_from) == 3


def test_generalize_insufficient_evidence():
    """Test that generalize() returns None with insufficient evidence."""
    rules = [
        CausalRule(
            rule_id="rule1",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": 0}),
            effect=MappingProxyType({}),
            confidence=0.8,
            supporting_evidence=("e1",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        ),
    ]
    
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    generalized = engine.generalize(rules)
    
    assert generalized is None


def test_generalize_no_variation():
    """Test that identical rules (no variation) return None."""
    rules = [
        CausalRule(
            rule_id=f"rule{i}",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": 0}),
            effect=MappingProxyType({"values": (1, 0, 0, 0)}),
            confidence=0.8,
            supporting_evidence=(f"e{i}",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        )
        for i in range(3)
    ]
    
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    generalized = engine.generalize(rules)
    
    # No variation → not generalizable
    assert generalized is None


def test_generalize_confidence_conservative():
    """Test that generalized rule uses minimum confidence."""
    rules = [
        CausalRule(
            rule_id="rule0",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": 0}),
            effect=MappingProxyType({}),
            confidence=0.9,
            supporting_evidence=("e0",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        ),
        CausalRule(
            rule_id="rule1",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": 1}),
            effect=MappingProxyType({}),
            confidence=0.7,  # Lower
            supporting_evidence=("e1",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        ),
        CausalRule(
            rule_id="rule2",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": 2}),
            effect=MappingProxyType({}),
            confidence=0.85,
            supporting_evidence=("e2",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        ),
    ]
    
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    generalized = engine.generalize(rules)
    
    assert generalized is not None
    # Should use minimum confidence (0.7)
    assert generalized.base_rule.confidence == 0.7


def test_generalize_collects_all_evidence():
    """Test that generalized rule includes all evidence from source rules."""
    rules = [
        CausalRule(
            rule_id=f"rule{i}",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": i}),
            effect=MappingProxyType({}),
            confidence=0.8,
            supporting_evidence=(f"support{i}",),
            contradicting_evidence=(f"contra{i}",) if i == 1 else (),
            environment_id="env1",
            action_space_ref="space1",
        )
        for i in range(3)
    ]
    
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    generalized = engine.generalize(rules)
    
    assert generalized is not None
    
    # Should have 3 supporting evidence items
    assert len(generalized.base_rule.supporting_evidence) == 3
    assert "support0" in generalized.base_rule.supporting_evidence
    assert "support1" in generalized.base_rule.supporting_evidence
    assert "support2" in generalized.base_rule.supporting_evidence
    
    # Should have 1 contradicting evidence
    assert len(generalized.base_rule.contradicting_evidence) == 1
    assert "contra1" in generalized.base_rule.contradicting_evidence


def test_apply_generalized_rule():
    """Test applying a generalized rule to specific parameters."""
    # Create a generalized rule manually
    base_rule = CausalRule(
        rule_id="gen_rule",
        precondition=MappingProxyType({}),
        action_pattern=MappingProxyType({"action_code": 0, "position": "?position"}),
        effect=MappingProxyType({"values": "?parameterized"}),
        confidence=0.8,
        supporting_evidence=("e1", "e2"),
        contradicting_evidence=(),
        environment_id="env1",
        action_space_ref="space1",
    )
    
    generalized = GeneralizedRule(
        base_rule=base_rule,
        parameter_constraints={"?position": {"type": "int", "values": [0, 1, 2], "range": [0, 2]}},
        generalization_level=1,
        derived_from=("rule0", "rule1", "rule2"),
        coverage=3,
    )
    
    engine = RuleGeneralizationEngine()
    
    # Apply to position=3 (new value)
    concrete = engine.apply_generalized_rule(
        generalized,
        {"?position": 3}
    )
    
    assert isinstance(concrete, CausalRule)
    assert concrete.action_pattern["position"] == 3
    assert concrete.action_pattern["action_code"] == 0
    assert concrete.confidence == 0.8


def test_apply_generalized_rule_missing_param():
    """Test that apply fails if required parameter is missing."""
    base_rule = CausalRule(
        rule_id="gen_rule",
        precondition=MappingProxyType({}),
        action_pattern=MappingProxyType({"action_code": 0, "position": "?position"}),
        effect=MappingProxyType({}),
        confidence=0.8,
        supporting_evidence=(),
        contradicting_evidence=(),
        environment_id="env1",
        action_space_ref="space1",
    )
    
    generalized = GeneralizedRule(
        base_rule=base_rule,
        parameter_constraints={"?position": {"type": "int"}},
        generalization_level=1,
        derived_from=(),
        coverage=1,
    )
    
    engine = RuleGeneralizationEngine()
    
    with pytest.raises(ValueError, match="Missing parameter"):
        engine.apply_generalized_rule(generalized, {})


def test_get_coverage():
    """Test coverage tracking."""
    rules = [
        CausalRule(
            rule_id=f"rule{i}",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": i}),
            effect=MappingProxyType({}),
            confidence=0.8,
            supporting_evidence=(f"e{i}",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        )
        for i in range(4)
    ]
    
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    generalized = engine.generalize(rules)
    
    assert generalized is not None
    coverage = engine.get_coverage(generalized.base_rule.rule_id)
    assert coverage == 4


def test_export_generalized_rules():
    """Test exporting all generalized rules."""
    rules = [
        CausalRule(
            rule_id=f"rule{i}",
            precondition=MappingProxyType({}),
            action_pattern=MappingProxyType({"action_code": 0, "position": i}),
            effect=MappingProxyType({}),
            confidence=0.8,
            supporting_evidence=(f"e{i}",),
            contradicting_evidence=(),
            environment_id="env1",
            action_space_ref="space1",
        )
        for i in range(3)
    ]
    
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    engine.generalize(rules)
    
    exported = engine.export_generalized_rules()
    
    assert len(exported) == 1
    assert isinstance(exported[0], GeneralizedRule)


def test_compression_ratio():
    """Test calculating compression ratio."""
    engine = RuleGeneralizationEngine()
    
    # Create 20 concrete rules → 5 generalized rules
    for group_id in range(5):
        rules = [
            CausalRule(
                rule_id=f"rule_g{group_id}_i{i}",
                precondition=MappingProxyType({}),
                action_pattern=MappingProxyType({"action_code": group_id, "position": i}),
                effect=MappingProxyType({}),
                confidence=0.8,
                supporting_evidence=(f"e_{group_id}_{i}",),
                contradicting_evidence=(),
                environment_id="env1",
                action_space_ref="space1",
            )
            for i in range(4)
        ]
        engine.generalize(rules)
    
    ratio = engine.get_compression_ratio(original_count=20)
    
    # 20 / 5 = 4.0
    assert ratio == 4.0


# ============================================================================
# Integration Tests
# ============================================================================

def test_full_generalization_workflow():
    """
    Test complete workflow: group → generalize → apply.
    
    Scenario:
    - Learn increment(0), increment(1), increment(2)
    - Generalize to increment(?i)
    - Apply to increment(3) (never seen before)
    """
    # Step 1: Create concrete rules
    concrete_rules = [
        CausalRule(
            rule_id=f"inc_{i}",
            precondition=MappingProxyType({"environment_id": "game1"}),
            action_pattern=MappingProxyType({"action_code": 0, "position": i}),
            effect=MappingProxyType({"values": tuple(1 if j == i else 0 for j in range(4))}),
            confidence=0.85,
            supporting_evidence=(f"cycle_{i}_a", f"cycle_{i}_b"),
            contradicting_evidence=(),
            environment_id="game1",
            action_space_ref="actions_v1",
        )
        for i in range(3)
    ]
    
    # Step 2: Find generalizable patterns
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    patterns = engine.find_generalizable_patterns(concrete_rules)
    
    assert len(patterns) == 1
    
    # Step 3: Generalize
    signature, rules_group = patterns[0]
    generalized = engine.generalize(rules_group)
    
    assert generalized is not None
    assert generalized.coverage == 3
    assert "?position" in generalized.parameter_constraints
    
    # Step 4: Apply to new parameter (unseen)
    concrete_new = engine.apply_generalized_rule(
        generalized,
        {"?position": 3}
    )
    
    assert concrete_new.action_pattern["position"] == 3
    assert concrete_new.confidence == 0.85


def test_generalization_reduces_rule_count():
    """
    Verify that generalization significantly reduces rule count.
    
    Scenario: 20 concrete rules → 5 generalized rules
    """
    all_rules = []
    
    # Create 5 groups, 4 rules each (20 total)
    for action_code in range(5):
        for position in range(4):
            all_rules.append(CausalRule(
                rule_id=f"rule_a{action_code}_p{position}",
                precondition=MappingProxyType({}),
                action_pattern=MappingProxyType({"action_code": action_code, "position": position}),
                effect=MappingProxyType({}),
                confidence=0.8,
                supporting_evidence=(f"e_a{action_code}_p{position}",),
                contradicting_evidence=(),
                environment_id="env1",
                action_space_ref="space1",
            ))
    
    engine = RuleGeneralizationEngine(min_instances_for_generalization=3)
    
    # Find and generalize all patterns
    patterns = engine.find_generalizable_patterns(all_rules)
    
    for signature, rules_group in patterns:
        engine.generalize(rules_group)
    
    generalized_rules = engine.export_generalized_rules()
    
    # Should have 5 generalized rules (one per action_code)
    assert len(generalized_rules) == 5
    
    # Compression ratio should be 4.0 (20 / 5)
    ratio = engine.get_compression_ratio(20)
    assert ratio == 4.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
