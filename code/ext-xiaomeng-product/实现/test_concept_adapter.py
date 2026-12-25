"""
测试概念适配器（Concept Adapter）

Phase E8测试：验证概念适配能力

测试覆盖：
1. 4种基础转换（discrete↔continuous, numeric↔symbolic）
2. 需要适配判断
3. 适配元信息完整性
4. 原概念不被修改（immutability）
5. 边界值处理
6. 抽象层次调整
7. 多概念批量适配
8. 关系保留
9. 可逆性
10. Phase E7案例回测
"""

import pytest
import time
from concept_adapter import ConceptAdapter


class TestBasicAdaptation:
    """测试基础适配功能"""
    
    def test_discrete_to_continuous_conversion(self):
        """测试离散→连续转换"""
        adapter = ConceptAdapter()
        
        # Memory的离散概念
        memory_concept = {
            "concept_id": "mem_001",
            "name": "increase_value",
            "type": "action",
            "attributes": {
                "discrete_change": 1,
                "direction": "increase"
            }
        }
        
        target_env = {
            "state_space_type": "continuous",
            "requires_precise_control": True
        }
        
        adapted = adapter.adapt_concept(memory_concept, target_env)
        
        # 验证转换正确
        assert "continuous_change" in adapted["attributes"]
        assert adapted["attributes"]["continuous_change"] == 0.1  # 1 * 0.1
        assert adapted["attributes"]["original_discrete_value"] == 1
        assert adapted["attributes"]["direction"] == "increase"
        assert adapted["attributes"]["adaptation_source"] == "discrete_to_continuous"
        
        # 验证元信息
        assert adapted["adaptation_metadata"]["is_adapted"] is True
        assert "discrete_to_continuous" in adapted["adaptation_metadata"]["adaptation_types"]
        assert adapted["adaptation_metadata"]["can_reverse"] is True
    
    def test_continuous_to_discrete_conversion(self):
        """测试连续→离散转换"""
        adapter = ConceptAdapter()
        
        # CartPole的连续概念
        cartpole_concept = {
            "concept_id": "cart_001",
            "name": "balance_adjustment",
            "type": "strategy",
            "attributes": {
                "adjustment_magnitude": 0.15,
                "response_sensitivity": 0.8
            }
        }
        
        target_env = {
            "state_space_type": "discrete",
            "action_space_type": "discrete"
        }
        
        adapted = adapter.adapt_concept(cartpole_concept, target_env)
        
        # 验证转换正确
        assert "discrete_level" in adapted["attributes"]
        assert adapted["attributes"]["discrete_level"] in range(0, 6)
        assert adapted["attributes"]["original_adjustment_magnitude"] == 0.15
        
        assert "sensitivity_category" in adapted["attributes"]
        assert adapted["attributes"]["sensitivity_category"] == "high"  # 0.8 → high
        assert adapted["attributes"]["original_response_sensitivity"] == 0.8
        
        assert adapted["attributes"]["adaptation_source"] == "continuous_to_discrete"
    
    def test_numeric_to_symbolic_conversion(self):
        """测试数值→符号转换"""
        adapter = ConceptAdapter()
        
        # 数值概念
        numeric_concept = {
            "concept_id": "num_001",
            "name": "exploration_strategy",
            "type": "strategy",
            "attributes": {
                "exploration_rate": 0.7,
                "success_threshold": 0.5
            }
        }
        
        target_env = {
            "reasoning_mode": "symbolic"
        }
        
        adapted = adapter.adapt_concept(numeric_concept, target_env)
        
        # 验证转换正确
        assert "exploration_rate_symbolic" in adapted["attributes"]
        assert adapted["attributes"]["exploration_rate_symbolic"] == "high"  # 0.7 → high
        assert adapted["attributes"]["original_exploration_rate_numeric"] == 0.7
        
        assert "success_threshold_symbolic" in adapted["attributes"]
        assert adapted["attributes"]["success_threshold_symbolic"] == "moderate"  # 0.5 → moderate
        
        # 验证符号映射规则存在
        assert "symbolic_mapping" in adapted["attributes"]
        assert "high" in adapted["attributes"]["symbolic_mapping"]
    
    def test_symbolic_to_numeric_conversion(self):
        """测试符号→数值转换"""
        adapter = ConceptAdapter()
        
        # 符号概念
        symbolic_concept = {
            "concept_id": "sym_001",
            "name": "matching_rule",
            "type": "rule",
            "attributes": {
                "confidence": "high",
                "priority": "critical"
            }
        }
        
        target_env = {
            "requires_numeric_values": True
        }
        
        adapted = adapter.adapt_concept(symbolic_concept, target_env)
        
        # 验证转换正确
        assert "confidence_score" in adapted["attributes"]
        assert adapted["attributes"]["confidence_score"] == 0.8  # high → 0.8
        
        assert "priority_score" in adapted["attributes"]
        assert adapted["attributes"]["priority_score"] == 1.0  # critical → 1.0
        
        # 验证原始符号被保存
        assert "original_symbols" in adapted["attributes"]
        assert adapted["attributes"]["original_symbols"]["confidence"] == "high"
        assert adapted["attributes"]["original_symbols"]["priority"] == "critical"


class TestAdaptationDetection:
    """测试适配需求检测"""
    
    def test_needs_adaptation_discrete_to_continuous(self):
        """测试检测离散→连续需求"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {
                "discrete_change": 1
            }
        }
        
        source_env = {"state_space_type": "discrete"}
        target_env = {"state_space_type": "continuous"}
        
        needs, reason = adapter.needs_adaptation(concept, source_env, target_env)
        
        assert needs is True
        assert "discrete_to_continuous" in reason
    
    def test_needs_adaptation_continuous_to_discrete(self):
        """测试检测连续→离散需求"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {
                "continuous_change": 0.1
            }
        }
        
        source_env = {
            "state_space_type": "continuous",
            "requires_precise_control": True
        }
        target_env = {"action_space_type": "discrete"}
        
        needs, reason = adapter.needs_adaptation(concept, source_env, target_env)
        
        assert needs is True
        assert "continuous_action_in_discrete_space" in reason
    
    def test_needs_adaptation_symbolic_to_numeric(self):
        """测试检测符号→数值需求"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {
                "confidence": "high"
            }
        }
        
        source_env = {"reasoning_mode": "symbolic"}
        target_env = {"requires_numeric_values": True}
        
        needs, reason = adapter.needs_adaptation(concept, source_env, target_env)
        
        assert needs is True
        assert "symbolic" in reason and "numeric" in reason
    
    def test_no_adaptation_needed(self):
        """测试不需要适配的情况"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {
                "strategy": "explore"
            }
        }
        
        source_env = {"state_space_type": "discrete"}
        target_env = {"state_space_type": "discrete"}
        
        needs, reason = adapter.needs_adaptation(concept, source_env, target_env)
        
        assert needs is False
        assert reason == "no_adaptation_needed"


class TestImmutability:
    """测试原概念不被修改"""
    
    def test_original_concept_unchanged(self):
        """测试适配不修改原概念"""
        adapter = ConceptAdapter()
        
        original = {
            "concept_id": "test_001",
            "name": "test_concept",
            "attributes": {
                "discrete_change": 1
            }
        }
        
        # 保存原始值
        original_name = original["name"]
        original_discrete = original["attributes"]["discrete_change"]
        
        target_env = {"state_space_type": "continuous"}
        
        adapted = adapter.adapt_concept(original, target_env)
        
        # 验证原概念未被修改
        assert original["name"] == original_name
        assert original["attributes"]["discrete_change"] == original_discrete
        assert "continuous_change" not in original["attributes"]
        
        # 验证适配后的概念是新对象
        assert adapted is not original
        assert adapted["attributes"] is not original["attributes"]
    
    def test_deep_copy_attributes(self):
        """测试深拷贝嵌套属性"""
        adapter = ConceptAdapter()
        
        original = {
            "attributes": {
                "nested": {
                    "value": 1
                },
                "discrete_change": 2
            }
        }
        
        target_env = {"state_space_type": "continuous"}
        adapted = adapter.adapt_concept(original, target_env)
        
        # 修改适配后的嵌套属性
        adapted["attributes"]["nested"]["value"] = 999
        
        # 验证原概念未被影响
        assert original["attributes"]["nested"]["value"] == 1


class TestBoundaryValues:
    """测试边界值处理"""
    
    def test_zero_discrete_value(self):
        """测试离散值为0"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {
                "discrete_change": 0
            }
        }
        
        target_env = {"state_space_type": "continuous"}
        adapted = adapter.adapt_concept(concept, target_env)
        
        assert adapted["attributes"]["continuous_change"] == 0.0
    
    def test_negative_discrete_value(self):
        """测试负离散值"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {
                "discrete_change": -5
            }
        }
        
        target_env = {"state_space_type": "continuous"}
        adapted = adapter.adapt_concept(concept, target_env)
        
        assert adapted["attributes"]["continuous_change"] == -0.5  # -5 * 0.1
        assert adapted["attributes"]["direction"] == "decrease"
    
    def test_large_discrete_value(self):
        """测试大离散值"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {
                "discrete_change": 100
            }
        }
        
        target_env = {"state_space_type": "continuous"}
        adapted = adapter.adapt_concept(concept, target_env)
        
        assert adapted["attributes"]["continuous_change"] == 10.0  # 100 * 0.1
    
    def test_boundary_continuous_values(self):
        """测试连续值边界(0.0, 1.0)"""
        adapter = ConceptAdapter()
        
        # 测试0.0
        concept_zero = {
            "attributes": {
                "adjustment_magnitude": 0.0
            }
        }
        
        target_env = {"state_space_type": "discrete"}
        adapted_zero = adapter.adapt_concept(concept_zero, target_env)
        
        assert adapted_zero["attributes"]["discrete_level"] == 0
        
        # 测试1.0
        concept_one = {
            "attributes": {
                "adjustment_magnitude": 1.0
            }
        }
        
        adapted_one = adapter.adapt_concept(concept_one, target_env)
        
        assert adapted_one["attributes"]["discrete_level"] == 5
    
    def test_numeric_boundary_to_symbolic(self):
        """测试数值边界到符号的转换"""
        adapter = ConceptAdapter()
        
        target_env = {"reasoning_mode": "symbolic"}
        
        # 测试极低值
        concept_low = {
            "attributes": {
                "score": 0.05
            }
        }
        adapted_low = adapter.adapt_concept(concept_low, target_env)
        assert adapted_low["attributes"]["score_symbolic"] == "very_low"
        
        # 测试极高值
        concept_high = {
            "attributes": {
                "score": 0.95
            }
        }
        adapted_high = adapter.adapt_concept(concept_high, target_env)
        assert adapted_high["attributes"]["score_symbolic"] == "very_high"


class TestAbstractionLevelAdjustment:
    """测试抽象层次调整"""
    
    def test_increase_abstraction_level(self):
        """测试提升抽象层次"""
        adapter = ConceptAdapter()
        
        # L1具体概念
        concept_l1 = {
            "name": "increase_at_position_5",
            "abstraction_level": "feature",
            "attributes": {
                "position": 5,
                "specific_action": "increase"
            }
        }
        
        # 提升到L2
        adapted_l2 = adapter.adjust_abstraction_level(concept_l1, 2)
        
        assert adapted_l2["abstraction_level"] == "pattern"
        assert "condition" in adapted_l2["attributes"]
        assert "position" not in adapted_l2["attributes"]
        
        # 提升到L3
        adapted_l3 = adapter.adjust_abstraction_level(concept_l1, 3)
        
        assert adapted_l3["abstraction_level"] == "strategy"
        assert "strategy" in adapted_l3["attributes"]
    
    def test_decrease_abstraction_level(self):
        """测试降低抽象层次"""
        adapter = ConceptAdapter()
        
        # L3策略概念
        concept_l3 = {
            "name": "exploration_strategy",
            "abstraction_level": "strategy",
            "attributes": {
                "strategy": "adaptive_exploration"
            }
        }
        
        # 降低到L2（降低1级）
        adapted_l2 = adapter.adjust_abstraction_level(concept_l3, 2)
        
        assert adapted_l2["abstraction_level"] == "pattern"
        assert "condition" in adapted_l2["attributes"]
        # 降低1级时，strategy会被转换为condition，但不会被完全移除
        # 因为只降低了1级，所以可能仍保留strategy字段
        
        # 降低到L1（降低2级）
        adapted_l1 = adapter.adjust_abstraction_level(concept_l3, 1)
        
        assert adapted_l1["abstraction_level"] == "feature"
        assert "position" in adapted_l1["attributes"] or "condition" in adapted_l1["attributes"]
    
    def test_same_abstraction_level(self):
        """测试相同抽象层次"""
        adapter = ConceptAdapter()
        
        concept = {
            "name": "test",
            "abstraction_level": "pattern",
            "attributes": {
                "value": 1
            }
        }
        
        adapted = adapter.adjust_abstraction_level(concept, 2)
        
        # 应该保持不变
        assert adapted["abstraction_level"] == "pattern"
        assert adapted["attributes"]["value"] == 1


class TestBatchAdaptation:
    """测试批量适配"""
    
    def test_adapt_multiple_concepts(self):
        """测试适配多个概念"""
        adapter = ConceptAdapter()
        
        concepts = [
            {
                "concept_id": "c1",
                "name": "concept1",
                "attributes": {"discrete_change": 1}
            },
            {
                "concept_id": "c2",
                "name": "concept2",
                "attributes": {"discrete_change": 2}
            },
            {
                "concept_id": "c3",
                "name": "concept3",
                "attributes": {"discrete_change": -1}
            }
        ]
        
        target_env = {"state_space_type": "continuous"}
        
        adapted_list = adapter.adapt_with_relations(concepts, target_env)
        
        assert len(adapted_list) == 3
        assert all("continuous_change" in c["attributes"] for c in adapted_list)
        assert adapted_list[0]["attributes"]["continuous_change"] == 0.1
        assert adapted_list[1]["attributes"]["continuous_change"] == 0.2
        assert adapted_list[2]["attributes"]["continuous_change"] == -0.1


class TestRelationPreservation:
    """测试关系保留"""
    
    def test_preserve_causal_relation(self):
        """测试保留因果关系"""
        adapter = ConceptAdapter()
        
        concept_a = {
            "concept_id": "a",
            "name": "action_a",
            "attributes": {
                "discrete_change": 1,
                "causes": "result_b"
            }
        }
        
        concept_b = {
            "concept_id": "b",
            "name": "result_b",
            "attributes": {
                "value": 10
            }
        }
        
        concepts = [concept_a, concept_b]
        target_env = {"state_space_type": "continuous"}
        
        adapted = adapter.adapt_with_relations(concepts, target_env)
        
        # 验证关系被保留
        adapted_a = next(c for c in adapted if c.get("concept_id") == "a")
        assert "causes" in adapted_a["attributes"]
        # 因为concept_b适配后名称会变化
        assert "result_b" in adapted_a["attributes"]["causes"]
    
    def test_preserve_multiple_relations(self):
        """测试保留多种关系"""
        adapter = ConceptAdapter()
        
        concepts = [
            {
                "concept_id": "c1",
                "name": "concept1",
                "attributes": {
                    "discrete_change": 1,
                    "causes": "concept2",
                    "requires": "concept3"
                }
            },
            {
                "concept_id": "c2",
                "name": "concept2",
                "attributes": {"value": 1}
            },
            {
                "concept_id": "c3",
                "name": "concept3",
                "attributes": {"value": 2}
            }
        ]
        
        target_env = {"state_space_type": "continuous"}
        adapted = adapter.adapt_with_relations(concepts, target_env)
        
        adapted_c1 = next(c for c in adapted if c.get("concept_id") == "c1")
        assert "causes" in adapted_c1["attributes"]
        assert "requires" in adapted_c1["attributes"]


class TestReversibility:
    """测试可逆性"""
    
    def test_reverse_discrete_to_continuous(self):
        """测试反向适配：连续→离散"""
        adapter = ConceptAdapter()
        
        original = {
            "concept_id": "orig_001",
            "name": "original_concept",
            "attributes": {
                "discrete_change": 5
            }
        }
        
        target_env = {"state_space_type": "continuous"}
        
        # 适配
        adapted = adapter.adapt_concept(original, target_env)
        
        # 反向适配
        reversed_concept = adapter.reverse_adaptation(adapted)
        
        assert reversed_concept is not None
        assert reversed_concept["name"] == "original_concept"
        assert reversed_concept["attributes"]["discrete_change"] == 5
    
    def test_adaptation_history_tracking(self):
        """测试适配历史追踪"""
        adapter = ConceptAdapter()
        
        concept1 = {
            "concept_id": "c1",
            "attributes": {"discrete_change": 1}
        }
        
        concept2 = {
            "concept_id": "c2",
            "attributes": {"discrete_change": 2}
        }
        
        target_env = {"state_space_type": "continuous"}
        
        adapter.adapt_concept(concept1, target_env)
        adapter.adapt_concept(concept2, target_env)
        
        history = adapter.get_adaptation_history()
        
        assert history["total_adaptations"] == 2
        assert "c1" in history["adaptations"]
        assert "c2" in history["adaptations"]
    
    def test_clear_adaptation_history(self):
        """测试清空适配历史"""
        adapter = ConceptAdapter()
        
        concept = {
            "concept_id": "c1",
            "attributes": {"discrete_change": 1}
        }
        
        target_env = {"state_space_type": "continuous"}
        adapter.adapt_concept(concept, target_env)
        
        assert adapter.get_adaptation_history()["total_adaptations"] == 1
        
        adapter.clear_adaptation_history()
        
        assert adapter.get_adaptation_history()["total_adaptations"] == 0


class TestAdaptationMetadata:
    """测试适配元信息"""
    
    def test_metadata_completeness(self):
        """测试元信息完整性"""
        adapter = ConceptAdapter()
        
        concept = {
            "concept_id": "test_001",
            "attributes": {"discrete_change": 1}
        }
        
        target_env = {
            "state_space_type": "continuous",
            "environment_type": "cartpole",
            "source_type": "memory"
        }
        
        adapted = adapter.adapt_concept(concept, target_env)
        
        metadata = adapted["adaptation_metadata"]
        
        # 验证所有必需字段存在
        assert "is_adapted" in metadata
        assert "adaptation_types" in metadata
        assert "adaptation_timestamp" in metadata
        assert "source_env_type" in metadata
        assert "target_env_type" in metadata
        assert "can_reverse" in metadata
        assert "confidence" in metadata
        assert "original_concept_id" in metadata
        
        # 验证值正确
        assert metadata["is_adapted"] is True
        assert len(metadata["adaptation_types"]) > 0
        assert metadata["can_reverse"] is True
        assert 0 <= metadata["confidence"] <= 1
    
    def test_no_adaptation_metadata(self):
        """测试无需适配时的元信息"""
        adapter = ConceptAdapter()
        
        concept = {
            "concept_id": "test_001",
            "attributes": {"strategy": "explore"}
        }
        
        target_env = {"environment_type": "generic"}
        
        adapted = adapter.adapt_concept(concept, target_env)
        
        metadata = adapted["adaptation_metadata"]
        
        assert metadata["is_adapted"] is False
        assert len(metadata["adaptation_types"]) == 0
        assert metadata["confidence"] == 1.0
    
    def test_adaptation_timestamp(self):
        """测试适配时间戳"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {"discrete_change": 1}
        }
        
        target_env = {"state_space_type": "continuous"}
        
        before = time.time()
        adapted = adapter.adapt_concept(concept, target_env)
        after = time.time()
        
        timestamp = adapted["adaptation_metadata"]["adaptation_timestamp"]
        
        assert before <= timestamp <= after


class TestConfidenceComputation:
    """测试适配置信度计算"""
    
    def test_single_adaptation_confidence(self):
        """测试单一适配的置信度"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {"discrete_change": 1}
        }
        
        target_env = {"state_space_type": "continuous"}
        adapted = adapter.adapt_concept(concept, target_env)
        
        confidence = adapted["adaptation_metadata"]["confidence"]
        
        assert 0.8 <= confidence <= 0.9  # discrete_to_continuous的置信度范围
    
    def test_multiple_adaptations_confidence(self):
        """测试多重适配的置信度"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {
                "discrete_change": 1,
                "confidence": "high"
            }
        }
        
        target_env = {
            "state_space_type": "continuous",
            "requires_numeric_values": True
        }
        
        adapted = adapter.adapt_concept(concept, target_env)
        
        confidence = adapted["adaptation_metadata"]["confidence"]
        
        # 应该是两种适配的平均
        assert 0.7 <= confidence <= 0.95


class TestPhaseE7CaseStudy:
    """Phase E7案例回测"""
    
    def test_memory_to_cartpole_adaptation(self):
        """测试Memory→CartPole的概念适配（Phase E7案例）"""
        adapter = ConceptAdapter()
        
        # Memory的离散概念（导致-18%性能下降的原因）
        memory_concept = {
            "concept_id": "mem_increase",
            "name": "increase_value",
            "type": "action",
            "abstraction_level": "feature",
            "attributes": {
                "discrete_change": 1,
                "direction": "increase",
                "environment": "memory"
            }
        }
        
        # CartPole环境特征
        cartpole_features = {
            "environment_type": "cartpole",
            "state_space_type": "continuous",
            "action_space_type": "discrete",
            "requires_precise_control": True,
            "source_type": "memory"
        }
        
        # 检测是否需要适配
        source_features = {
            "state_space_type": "discrete",
            "environment_type": "memory"
        }
        
        needs, reason = adapter.needs_adaptation(
            memory_concept,
            source_features,
            cartpole_features
        )
        
        assert needs is True
        assert "discrete" in reason
        
        # 执行适配
        adapted = adapter.adapt_concept(memory_concept, cartpole_features)
        
        # 验证适配结果
        assert "continuous_change" in adapted["attributes"]
        assert adapted["attributes"]["continuous_change"] == 0.1
        assert adapted["attributes"]["original_discrete_value"] == 1
        assert adapted["attributes"]["direction"] == "increase"
        
        # 验证适配元信息
        assert adapted["adaptation_metadata"]["is_adapted"] is True
        assert "discrete_to_continuous" in adapted["adaptation_metadata"]["adaptation_types"]
        assert adapted["adaptation_metadata"]["source_env_type"] == "memory"
        assert adapted["adaptation_metadata"]["target_env_type"] == "cartpole"
        
        # 验证概念名称更新
        assert "continuous" in adapted["name"]
    
    def test_cartpole_to_memory_adaptation(self):
        """测试CartPole→Memory的反向适配"""
        adapter = ConceptAdapter()
        
        # CartPole的连续概念
        cartpole_concept = {
            "concept_id": "cart_balance",
            "name": "balance_strategy",
            "type": "strategy",
            "attributes": {
                "adjustment_magnitude": 0.15,
                "response_sensitivity": 0.8,
                "environment": "cartpole"
            }
        }
        
        # Memory环境特征
        memory_features = {
            "environment_type": "memory",
            "state_space_type": "discrete",
            "action_space_type": "discrete"
        }
        
        # 执行适配
        adapted = adapter.adapt_concept(cartpole_concept, memory_features)
        
        # 验证适配结果
        assert "discrete_level" in adapted["attributes"]
        assert adapted["attributes"]["discrete_level"] in range(0, 6)
        assert "sensitivity_category" in adapted["attributes"]
        assert adapted["attributes"]["sensitivity_category"] == "high"
        
        assert adapted["adaptation_metadata"]["is_adapted"] is True
        assert "continuous_to_discrete" in adapted["adaptation_metadata"]["adaptation_types"]
    
    def test_phase_e7_improvement_scenario(self):
        """测试Phase E7性能改进场景"""
        adapter = ConceptAdapter()
        
        # 场景：Memory学到的多个离散概念需要迁移到CartPole
        memory_concepts = [
            {
                "concept_id": "m1",
                "name": "quick_increase",
                "attributes": {
                    "discrete_change": 2,
                    "direction": "increase"
                }
            },
            {
                "concept_id": "m2",
                "name": "slow_decrease",
                "attributes": {
                    "discrete_change": -1,
                    "direction": "decrease"
                }
            },
            {
                "concept_id": "m3",
                "name": "exploration_level",
                "attributes": {
                    "discrete_level": 4
                }
            }
        ]
        
        cartpole_features = {
            "state_space_type": "continuous",
            "requires_precise_control": True
        }
        
        # 批量适配
        adapted_concepts = adapter.adapt_with_relations(
            memory_concepts,
            cartpole_features
        )
        
        # 验证所有概念都被正确适配
        assert len(adapted_concepts) == 3
        
        # 验证第一个概念
        assert adapted_concepts[0]["attributes"]["continuous_change"] == 0.2
        assert adapted_concepts[0]["attributes"]["direction"] == "increase"
        
        # 验证第二个概念
        assert adapted_concepts[1]["attributes"]["continuous_change"] == -0.1
        assert adapted_concepts[1]["attributes"]["direction"] == "decrease"
        
        # 验证第三个概念
        assert "continuous_level" in adapted_concepts[2]["attributes"]
        assert adapted_concepts[2]["attributes"]["continuous_level"] == pytest.approx(4/6, rel=0.01)


class TestEdgeCases:
    """测试边缘情况"""
    
    def test_empty_attributes(self):
        """测试空属性"""
        adapter = ConceptAdapter()
        
        concept = {
            "concept_id": "empty",
            "name": "empty_concept"
        }
        
        target_env = {"state_space_type": "continuous"}
        
        adapted = adapter.adapt_concept(concept, target_env)
        
        # 应该正常处理，不抛出异常
        assert "attributes" in adapted
        assert adapted["adaptation_metadata"]["is_adapted"] is False
    
    def test_mixed_adaptation_types(self):
        """测试混合适配类型"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {
                "discrete_change": 1,
                "confidence": "high"
            }
        }
        
        target_env = {
            "state_space_type": "continuous",
            "requires_numeric_values": True
        }
        
        adapted = adapter.adapt_concept(concept, target_env)
        
        # 应该同时执行两种适配
        assert "continuous_change" in adapted["attributes"]
        assert "confidence_score" in adapted["attributes"]
        
        adaptation_types = adapted["adaptation_metadata"]["adaptation_types"]
        assert "discrete_to_continuous" in adaptation_types
        assert "symbolic_to_numeric" in adaptation_types
    
    def test_unknown_symbolic_value(self):
        """测试未知符号值"""
        adapter = ConceptAdapter()
        
        concept = {
            "attributes": {
                "custom_symbol": "unknown_value"
            }
        }
        
        target_env = {"requires_numeric_values": True}
        
        # 应该正常处理，不转换未知符号
        adapted = adapter.adapt_concept(concept, target_env)
        
        # 未知符号不应该被转换
        assert "custom_symbol_score" not in adapted["attributes"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
