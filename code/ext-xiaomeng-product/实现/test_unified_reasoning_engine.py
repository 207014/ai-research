"""
测试统一推理引擎

全面测试：
1. 4种推理策略的基本功能
2. 自动选择推理策略
3. 组合多种推理策略
4. 元学习（策略性能追踪）
5. 推理结果整合
"""

import pytest
from unified_reasoning_engine import UnifiedReasoningEngine
from unified_concept_space import UnifiedConceptSpace
from concept_graph import ConceptType, RelationType


class TestDeductiveReasoning:
    """测试演绎推理"""
    
    def test_deductive_basic(self):
        """测试基本演绎推理"""
        # 准备概念空间
        space = UnifiedConceptSpace()
        
        # 先添加父概念，再添加子概念
        animal_id = space.add_concept(
            name="动物",
            source="language",
            concept_type=ConceptType.ENTITY,
            properties={"can_move": True, "has_life": True}
        )
        
        # 添加概念：狗是动物
        dog_id = space.add_concept(
            name="狗",
            source="language",
            concept_type=ConceptType.ENTITY,
            properties={"category": "动物"}
        )
        
        # 创建推理引擎
        engine = UnifiedReasoningEngine(space)
        
        # 演绎推理：狗是什么？
        result = engine.reason({
            "type": "rule_application",
            "subject": "狗"
        })
        
        assert result is not None
        assert result.strategy_used == "deductive"
        assert result.confidence > 0.5
        assert "动物" in result.conclusion
        assert len(result.reasoning_path) > 0
    
    def test_deductive_with_properties(self):
        """测试演绎推理属性继承"""
        space = UnifiedConceptSpace()
        
        # 先添加哺乳动物，后添加猫
        mammal_id = space.add_concept(
            name="哺乳动物",
            source="language",
            concept_type=ConceptType.ENTITY,
            properties={"has_fur": True, "feeds_milk": True}
        )
        
        # 猫是哺乳动物
        cat_id = space.add_concept(
            name="猫",
            source="language",
            concept_type=ConceptType.ENTITY,
            properties={"category": "哺乳动物"}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        result = engine.reason({
            "subject": "猫",
            "question": "如果是哺乳动物会怎样？"
        })
        
        assert result.confidence > 0.5
        assert "哺乳动物" in result.conclusion
    
    def test_deductive_no_relation(self):
        """测试演绎推理无关系情况"""
        space = UnifiedConceptSpace()
        
        space.add_concept(
            name="石头",
            source="language",
            concept_type=ConceptType.ENTITY,
            properties={"material": "rock"}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        result = engine.reason({
            "subject": "石头",
            "type": "rule_application"
        })
        
        # 无IS_A关系，应该返回"未知"结论
        assert result.confidence <= 0.5
        assert "未知" in result.conclusion or "无" in result.conclusion


class TestAbductiveReasoning:
    """测试溯因推理"""
    
    def test_abductive_basic(self):
        """测试基本溯因推理"""
        space = UnifiedConceptSpace()
        
        # 先建立结果概念，再建立原因
        wet_id = space.add_concept(
            name="地湿",
            source="experience",
            concept_type=ConceptType.STATE
        )
        
        # 建立因果关系：下雨导致地湿
        rain_id = space.add_concept(
            name="下雨",
            source="experience",
            concept_type=ConceptType.STATE,
            properties={"causes": ["地湿"]}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        # 溯因推理：地湿了，为什么？
        result = engine.reason({
            "type": "explanation",
            "observation": "地湿"
        })
        
        assert result is not None
        assert result.strategy_used == "abductive"
        assert "下雨" in result.conclusion
        assert result.confidence > 0.5
    
    def test_abductive_multiple_causes(self):
        """测试溯因推理多个原因"""
        space = UnifiedConceptSpace()
        
        # 先创建结果概念
        wet_id = space.add_concept(
            name="地湿",
            source="experience",
            concept_type=ConceptType.STATE
        )
        
        # 多个原因都能导致地湿
        space.add_concept(
            name="下雨",
            source="experience",
            concept_type=ConceptType.STATE,
            properties={"causes": ["地湿"]}
        )
        
        space.add_concept(
            name="洒水",
            source="experience",
            concept_type=ConceptType.ACTION,
            properties={"causes": ["地湿"]}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        result = engine.reason({
            "observation": "地湿",
            "question": "为什么地湿了？"
        })
        
        assert result.confidence > 0.5
        # 应该包含至少一个原因
        assert "下雨" in result.conclusion or "洒水" in result.conclusion
    
    def test_abductive_no_cause(self):
        """测试溯因推理无原因情况"""
        space = UnifiedConceptSpace()
        
        space.add_concept(
            name="现象X",
            source="experience",
            concept_type=ConceptType.STATE
        )
        
        engine = UnifiedReasoningEngine(space)
        
        result = engine.reason({
            "type": "explanation",
            "observation": "现象X"
        })
        
        assert result.confidence <= 0.5
        assert "未知" in result.conclusion or "原因" in result.conclusion


class TestAnalogicalReasoning:
    """测试类比推理"""
    
    def test_analogical_basic(self):
        """测试基本类比推理"""
        space = UnifiedConceptSpace()
        
        # 汽车和飞机相似
        car_id = space.add_concept(
            name="汽车",
            source="language",
            concept_type=ConceptType.ENTITY,
            properties={"has_engine": True, "can_transport": True}
        )
        
        plane_id = space.add_concept(
            name="飞机",
            source="language",
            concept_type=ConceptType.ENTITY,
            properties={"has_wings": True}
        )
        
        # 手动添加相似关系
        from concept_graph import ConceptRelation
        space._graph.add_relation(ConceptRelation(
            source_concept=car_id,
            target_concept=plane_id,
            relation_type=RelationType.SIMILAR_TO,
            strength=0.7
        ))
        
        engine = UnifiedReasoningEngine(space)
        
        result = engine.reason({
            "type": "analogy",
            "source": "汽车",
            "target": "飞机"
        })
        
        assert result is not None
        assert result.strategy_used == "analogical"
        assert result.confidence > 0.5
        assert "相似" in result.conclusion
    
    def test_analogical_property_transfer(self):
        """测试类比推理属性迁移"""
        space = UnifiedConceptSpace()
        
        source_id = space.add_concept(
            name="源概念",
            source="language",
            concept_type=ConceptType.ENTITY,
            properties={"prop1": "value1", "prop2": "value2"}
        )
        
        target_id = space.add_concept(
            name="目标概念",
            source="language",
            concept_type=ConceptType.ENTITY,
            properties={}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        result = engine.reason({
            "source": "源概念",
            "target": "目标概念",
            "question": "它们类似吗？"
        })
        
        # 由于名称不同，相似度较低
        assert result.confidence > 0.0
    
    def test_analogical_not_similar(self):
        """测试类比推理不相似情况"""
        space = UnifiedConceptSpace()
        
        space.add_concept(
            name="石头",
            source="language",
            concept_type=ConceptType.ENTITY,
            properties={"hard": True}
        )
        
        space.add_concept(
            name="云",
            source="language",
            concept_type=ConceptType.ENTITY,
            properties={"soft": True}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        result = engine.reason({
            "type": "analogy",
            "source": "石头",
            "target": "云"
        })
        
        # 不相似，置信度应该较低
        assert "相似" in result.conclusion


class TestCausalReasoning:
    """测试因果推理"""
    
    def test_causal_forward(self):
        """测试因果推理正向推断"""
        space = UnifiedConceptSpace()
        
        # 先创建结果概念
        space.add_concept(
            name="成绩提高",
            source="experience",
            concept_type=ConceptType.STATE
        )
        
        space.add_concept(
            name="努力学习",
            source="experience",
            concept_type=ConceptType.ACTION,
            properties={"causes": ["成绩提高"]}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        result = engine.reason({
            "type": "causal",
            "cause": "努力学习"
        })
        
        assert result.strategy_used == "causal"
        assert result.confidence > 0.5
        assert "成绩提高" in result.conclusion
    
    def test_causal_backward(self):
        """测试因果推理反向推断"""
        space = UnifiedConceptSpace()
        
        # 先创建结果概念
        space.add_concept(
            name="疲劳",
            source="experience",
            concept_type=ConceptType.STATE
        )
        
        space.add_concept(
            name="睡眠不足",
            source="experience",
            concept_type=ConceptType.STATE,
            properties={"causes": ["疲劳"]}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        result = engine.reason({
            "effect": "疲劳",
            "question": "什么导致疲劳？"
        })
        
        assert result.confidence > 0.5
        assert "睡眠不足" in result.conclusion
    
    def test_causal_verify_direct(self):
        """测试因果推理验证直接关系"""
        space = UnifiedConceptSpace()
        
        # 先创建结果概念
        space.add_concept(
            name="肺癌",
            source="language",
            concept_type=ConceptType.STATE
        )
        
        space.add_concept(
            name="抽烟",
            source="language",
            concept_type=ConceptType.ACTION,
            properties={"causes": ["肺癌"]}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        result = engine.reason({
            "type": "causal",
            "cause": "抽烟",
            "effect": "肺癌"
        })
        
        assert result.confidence > 0.8
        assert "直接导致" in result.conclusion
    
    def test_causal_verify_indirect(self):
        """测试因果推理验证间接关系"""
        space = UnifiedConceptSpace()
        
        # 先创建所有概念，再建立因果链
        space.add_concept(
            name="C",
            source="reasoning",
            concept_type=ConceptType.STATE
        )
        
        space.add_concept(
            name="B",
            source="reasoning",
            concept_type=ConceptType.STATE,
            properties={"causes": ["C"]}
        )
        
        # A -> B -> C
        space.add_concept(
            name="A",
            source="reasoning",
            concept_type=ConceptType.STATE,
            properties={"causes": ["B"]}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        result = engine.reason({
            "cause": "A",
            "effect": "C"
        })
        
        assert result.confidence > 0.5
        assert "间接" in result.conclusion or "通过" in result.conclusion


class TestStrategySelection:
    """测试策略自动选择"""
    
    def test_auto_select_deductive(self):
        """测试自动选择演绎推理"""
        space = UnifiedConceptSpace()
        engine = UnifiedReasoningEngine(space)
        
        space.add_concept("测试", "language", ConceptType.ENTITY)
        
        # "如果"触发演绎推理
        result = engine.reason({
            "question": "如果X会怎样？",
            "subject": "测试"
        })
        
        assert "deductive" in result.strategy_used
    
    def test_auto_select_abductive(self):
        """测试自动选择溯因推理"""
        space = UnifiedConceptSpace()
        engine = UnifiedReasoningEngine(space)
        
        space.add_concept("现象", "experience", ConceptType.STATE)
        
        # "为什么"触发溯因推理
        result = engine.reason({
            "question": "为什么会这样？",
            "observation": "现象"
        })
        
        assert "abductive" in result.strategy_used
    
    def test_auto_select_analogical(self):
        """测试自动选择类比推理"""
        space = UnifiedConceptSpace()
        engine = UnifiedReasoningEngine(space)
        
        space.add_concept("A", "language", ConceptType.ENTITY)
        space.add_concept("B", "language", ConceptType.ENTITY)
        
        # "类似"触发类比推理
        result = engine.reason({
            "question": "A和B类似吗？",
            "source": "A",
            "target": "B"
        })
        
        assert "analogical" in result.strategy_used
    
    def test_auto_select_causal(self):
        """测试自动选择因果推理"""
        space = UnifiedConceptSpace()
        engine = UnifiedReasoningEngine(space)
        
        space.add_concept("原因", "experience", ConceptType.ACTION)
        
        # "导致"触发因果推理
        result = engine.reason({
            "question": "会导致什么结果？",
            "cause": "原因"
        })
        
        assert "causal" in result.strategy_used


class TestCombinedStrategies:
    """测试组合推理策略"""
    
    def test_combined_execution(self):
        """测试组合策略执行"""
        space = UnifiedConceptSpace()
        
        # 建立复杂的概念网络
        space.add_concept(
            name="学习",
            source="experience",
            concept_type=ConceptType.ACTION,
            properties={"causes": ["知识增长"], "category": "认知活动"}
        )
        
        space.add_concept(
            name="知识增长",
            source="experience",
            concept_type=ConceptType.STATE
        )
        
        space.add_concept(
            name="认知活动",
            source="language",
            concept_type=ConceptType.ENTITY
        )
        
        engine = UnifiedReasoningEngine(space)
        
        # 这个问题可能触发多个策略
        result = engine.reason({
            "question": "如果学习会导致什么？",
            "subject": "学习"
        })
        
        assert result is not None
        assert result.confidence > 0.0
    
    def test_result_integration(self):
        """测试结果整合"""
        space = UnifiedConceptSpace()
        engine = UnifiedReasoningEngine(space)
        
        # 准备数据
        space.add_concept("概念A", "language", ConceptType.ENTITY)
        space.add_concept("概念B", "language", ConceptType.ENTITY)
        
        result = engine.reason({
            "question": "概念A如果类似概念B会怎样？",
            "source": "概念A",
            "target": "概念B",
            "subject": "概念A"
        })
        
        # 应该有推理路径
        assert len(result.reasoning_path) > 0


class TestMetaLearning:
    """测试元学习"""
    
    def test_performance_tracking(self):
        """测试性能追踪"""
        space = UnifiedConceptSpace()
        engine = UnifiedReasoningEngine(space)
        
        # 初始统计
        stats = engine.get_strategy_stats()
        assert all(s["total_uses"] == 0 for s in stats.values())
        
        # 执行一些推理
        space.add_concept("测试", "language", ConceptType.ENTITY, 
                         properties={"category": "类别"})
        space.add_concept("类别", "language", ConceptType.ENTITY)
        
        engine.reason({"subject": "测试", "type": "rule_application"})
        
        # 检查统计更新
        stats = engine.get_strategy_stats()
        assert stats["deductive"]["total_uses"] > 0
    
    def test_success_rate_calculation(self):
        """测试成功率计算"""
        space = UnifiedConceptSpace()
        engine = UnifiedReasoningEngine(space)
        
        # 准备数据
        space.add_concept("A", "language", ConceptType.ENTITY,
                         properties={"category": "B"})
        space.add_concept("B", "language", ConceptType.ENTITY)
        
        # 执行多次推理
        for _ in range(3):
            engine.reason({"subject": "A", "type": "rule_application"})
        
        stats = engine.get_strategy_stats()
        deductive_stats = stats["deductive"]
        
        assert deductive_stats["total_uses"] == 3
        assert 0.0 <= deductive_stats["success_rate"] <= 1.0
        assert 0.0 <= deductive_stats["avg_confidence"] <= 1.0
    
    def test_strategy_selection_with_history(self):
        """测试基于历史的策略选择"""
        space = UnifiedConceptSpace()
        engine = UnifiedReasoningEngine(space)
        
        # 先执行几次推理建立历史
        space.add_concept("X", "language", ConceptType.ENTITY,
                         properties={"category": "Y"})
        space.add_concept("Y", "language", ConceptType.ENTITY)
        
        for _ in range(2):
            engine.reason({"subject": "X", "question": "如果..."})
        
        stats_before = engine.get_strategy_stats()
        
        # 再次推理，策略选择应该考虑历史性能
        result = engine.reason({"subject": "X", "question": "如果..."})
        
        stats_after = engine.get_strategy_stats()
        
        # 验证统计被更新
        assert stats_after["deductive"]["total_uses"] > stats_before["deductive"]["total_uses"]


class TestEngineUtilities:
    """测试引擎工具函数"""
    
    def test_explain_reasoning(self):
        """测试推理解释"""
        space = UnifiedConceptSpace()
        space.add_concept("测试", "language", ConceptType.ENTITY)
        
        engine = UnifiedReasoningEngine(space)
        result = engine.reason({"subject": "测试"})
        
        explanation = engine.explain_reasoning(result)
        
        assert isinstance(explanation, str)
        assert len(explanation) > 0
        assert "推理策略" in explanation
        assert "置信度" in explanation
    
    def test_reason_with_explanation(self):
        """测试带解释的推理"""
        space = UnifiedConceptSpace()
        space.add_concept("A", "language", ConceptType.ENTITY)
        
        engine = UnifiedReasoningEngine(space)
        result, explanation = engine.reason_with_explanation({"subject": "A"})
        
        assert result is not None
        assert isinstance(explanation, str)
        assert len(explanation) > 0
    
    def test_get_available_strategies(self):
        """测试获取可用策略"""
        space = UnifiedConceptSpace()
        engine = UnifiedReasoningEngine(space)
        
        strategies = engine.get_available_strategies()
        
        assert "deductive" in strategies
        assert "abductive" in strategies
        assert "analogical" in strategies
        assert "causal" in strategies
        assert len(strategies) == 4
    
    def test_reset_performance_stats(self):
        """测试重置性能统计"""
        space = UnifiedConceptSpace()
        engine = UnifiedReasoningEngine(space)
        
        # 执行一些推理
        space.add_concept("X", "language", ConceptType.ENTITY)
        engine.reason({"subject": "X"})
        
        # 重置统计
        engine.reset_performance_stats()
        
        stats = engine.get_strategy_stats()
        assert all(s["total_uses"] == 0 for s in stats.values())


class TestAnalogyMatching:
    """测试类比匹配"""
    
    def test_find_analogies_basic(self):
        """测试基本类比查找"""
        space = UnifiedConceptSpace()
        
        # 创建源概念：Memory环境中的"增加数值"策略
        source_id = space.add_concept(
            name="memory_increase_strategy",
            source="memory_env",
            concept_type=ConceptType.RULE,
            properties={
                "action": "increase",
                "result": "value_up",
                "reward": "positive",
                "environment": "memory"
            }
        )
        
        # 创建目标概念1：2048环境中的"合并瓦片"策略
        target1_id = space.add_concept(
            name="2048_merge_strategy",
            source="2048_env",
            concept_type=ConceptType.RULE,
            properties={
                "action": "merge",
                "result": "score_up",
                "reward": "positive",
                "environment": "2048"
            }
        )
        
        # 创建目标概念2：无关的概念
        target2_id = space.add_concept(
            name="random_concept",
            source="other",
            concept_type=ConceptType.ENTITY,
            properties={
                "color": "blue",
                "environment": "2048"
            }
        )
        
        engine = UnifiedReasoningEngine(space)
        
        # 查找类比
        analogies = engine.find_analogies(
            "memory_increase_strategy",
            ["2048_merge_strategy", "random_concept"],
            min_similarity=0.3
        )
        
        assert len(analogies) > 0
        # 第一个类比应该是2048_merge_strategy
        assert analogies[0].mappings[0].target_concept == "2048_merge_strategy"
        assert analogies[0].similarity_score > 0.5
    
    def test_find_analogies_no_match(self):
        """测试找不到类比的情况"""
        space = UnifiedConceptSpace()
        
        source_id = space.add_concept(
            name="concept_A",
            source="domain_A",
            concept_type=ConceptType.ACTION,
            properties={"prop1": "value1"}
        )
        
        target_id = space.add_concept(
            name="concept_B",
            source="domain_B",
            concept_type=ConceptType.STATE,
            properties={"completely": "different"}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        # 相似度很低，应该找不到
        analogies = engine.find_analogies(
            "concept_A",
            ["concept_B"],
            min_similarity=0.8
        )
        
        assert len(analogies) == 0
    
    def test_find_analogies_multiple(self):
        """测试找到多个类比"""
        space = UnifiedConceptSpace()
        
        # 源概念
        source_id = space.add_concept(
            name="learning_pattern",
            source="education",
            concept_type=ConceptType.RULE,
            properties={
                "input": "practice",
                "output": "improvement",
                "feedback": "positive"
            }
        )
        
        # 相似目标1
        target1_id = space.add_concept(
            name="training_pattern",
            source="sports",
            concept_type=ConceptType.RULE,
            properties={
                "input": "exercise",
                "output": "strength",
                "feedback": "positive"
            }
        )
        
        # 相似目标2
        target2_id = space.add_concept(
            name="coding_pattern",
            source="programming",
            concept_type=ConceptType.RULE,
            properties={
                "input": "coding",
                "output": "skill",
                "feedback": "positive"
            }
        )
        
        engine = UnifiedReasoningEngine(space)
        
        analogies = engine.find_analogies(
            "learning_pattern",
            ["training_pattern", "coding_pattern"],
            min_similarity=0.3
        )
        
        # 应该找到2个类比
        assert len(analogies) == 2
        # 应该按相似度排序
        assert analogies[0].similarity_score >= analogies[1].similarity_score


class TestStructuralSimilarity:
    """测试结构相似度计算"""
    
    def test_structural_similarity_identical(self):
        """测试完全相同的概念"""
        space = UnifiedConceptSpace()
        
        concept_id = space.add_concept(
            name="test_concept",
            source="test",
            concept_type=ConceptType.ENTITY,
            properties={"prop1": "value1", "prop2": "value2"}
        )
        
        engine = UnifiedReasoningEngine(space)
        concept = space.retrieve_concept("test_concept", mode="exact")
        
        # 与自己比较
        similarity = engine._compute_structural_similarity(concept, concept)
        
        # 应该是1.0
        assert similarity == 1.0
    
    def test_structural_similarity_different_types(self):
        """测试不同类型的概念"""
        space = UnifiedConceptSpace()
        
        concept_a_id = space.add_concept(
            name="action_concept",
            source="test",
            concept_type=ConceptType.ACTION,
            properties={"effect": "positive"}
        )
        
        concept_b_id = space.add_concept(
            name="state_concept",
            source="test",
            concept_type=ConceptType.STATE,
            properties={"effect": "positive"}
        )
        
        engine = UnifiedReasoningEngine(space)
        concept_a = space.retrieve_concept("action_concept", mode="exact")
        concept_b = space.retrieve_concept("state_concept", mode="exact")
        
        similarity = engine._compute_structural_similarity(concept_a, concept_b)
        
        # 类型不同，相似度应该降低
        assert 0.0 <= similarity < 1.0
    
    def test_structural_similarity_partial(self):
        """测试部分相似的概念"""
        space = UnifiedConceptSpace()
        
        concept_a_id = space.add_concept(
            name="concept_A",
            source="test",
            concept_type=ConceptType.RULE,
            properties={"action": "do", "result": "done", "extra": "info"}
        )
        
        concept_b_id = space.add_concept(
            name="concept_B",
            source="test",
            concept_type=ConceptType.RULE,
            properties={"action": "perform", "result": "completed"}
        )
        
        engine = UnifiedReasoningEngine(space)
        concept_a = space.retrieve_concept("concept_A", mode="exact")
        concept_b = space.retrieve_concept("concept_B", mode="exact")
        
        similarity = engine._compute_structural_similarity(concept_a, concept_b)
        
        # 部分相似
        assert 0.3 < similarity < 0.9


class TestMappingCreation:
    """测试映射创建"""
    
    def test_create_structural_mappings(self):
        """测试创建结构映射"""
        space = UnifiedConceptSpace()
        
        source_id = space.add_concept(
            name="source",
            source="domain_A",
            concept_type=ConceptType.ACTION,
            properties={"param1": "val1", "param2": "val2"}
        )
        
        target_id = space.add_concept(
            name="target",
            source="domain_B",
            concept_type=ConceptType.ACTION,
            properties={"param1": "val_x", "param3": "val3"}
        )
        
        engine = UnifiedReasoningEngine(space)
        source = space.retrieve_concept("source", mode="exact")
        target = space.retrieve_concept("target", mode="exact")
        
        mappings = engine._create_structural_mappings(source, target)
        
        assert len(mappings) > 0
        assert mappings[0].source_concept == "source"
        assert mappings[0].target_concept == "target"
        assert 0.0 <= mappings[0].confidence <= 1.0
    
    def test_element_mappings(self):
        """测试元素映射"""
        space = UnifiedConceptSpace()
        
        source_id = space.add_concept(
            name="A",
            source="test",
            concept_type=ConceptType.ENTITY,
            properties={"common_prop": "val1"}
        )
        
        target_id = space.add_concept(
            name="B",
            source="test",
            concept_type=ConceptType.ENTITY,
            properties={"common_prop": "val2"}
        )
        
        engine = UnifiedReasoningEngine(space)
        source = space.retrieve_concept("A", mode="exact")
        target = space.retrieve_concept("B", mode="exact")
        
        mappings = engine._create_structural_mappings(source, target)
        
        # 应该有共同属性的映射
        assert len(mappings[0].element_mappings) > 0
    
    def test_relation_mappings(self):
        """测试关系映射"""
        space = UnifiedConceptSpace()
        
        # 创建有关系的概念
        concept1_id = space.add_concept(
            name="concept1",
            source="test",
            concept_type=ConceptType.ENTITY,
            properties={"causes": ["effect1"]}
        )
        
        concept2_id = space.add_concept(
            name="concept2",
            source="test",
            concept_type=ConceptType.ENTITY,
            properties={"causes": ["effect2"]}
        )
        
        space.add_concept("effect1", "test", ConceptType.STATE)
        space.add_concept("effect2", "test", ConceptType.STATE)
        
        engine = UnifiedReasoningEngine(space)
        c1 = space.retrieve_concept("concept1", mode="exact")
        c2 = space.retrieve_concept("concept2", mode="exact")
        
        mappings = engine._create_structural_mappings(c1, c2)
        
        # 验证映射创建成功
        assert mappings[0].mapping_type in ["exact", "partial", "abstract"]


class TestInferenceGeneration:
    """测试推断生成"""
    
    def test_generate_inferences(self):
        """测试生成推断"""
        space = UnifiedConceptSpace()
        
        source_id = space.add_concept(
            name="source",
            source="domain_A",
            concept_type=ConceptType.RULE,
            properties={"strategy": "increase", "effect": "positive"}
        )
        
        target_id = space.add_concept(
            name="target",
            source="domain_B",
            concept_type=ConceptType.RULE,
            properties={"effect": "positive"}
        )
        
        engine = UnifiedReasoningEngine(space)
        source = space.retrieve_concept("source", mode="exact")
        target = space.retrieve_concept("target", mode="exact")
        
        mappings = engine._create_structural_mappings(source, target)
        inferences = engine._generate_analogical_inferences(source, target, mappings)
        
        assert len(inferences) > 0
    
    def test_property_transfer_inference(self):
        """测试属性迁移推断"""
        space = UnifiedConceptSpace()
        
        source_id = space.add_concept(
            name="concept_with_props",
            source="test",
            concept_type=ConceptType.ENTITY,
            properties={"unique_prop": "special_value"}
        )
        
        target_id = space.add_concept(
            name="concept_without_props",
            source="test",
            concept_type=ConceptType.ENTITY,
            properties={}
        )
        
        engine = UnifiedReasoningEngine(space)
        source = space.retrieve_concept("concept_with_props", mode="exact")
        target = space.retrieve_concept("concept_without_props", mode="exact")
        
        mappings = engine._create_structural_mappings(source, target)
        inferences = engine._generate_analogical_inferences(source, target, mappings)
        
        # 应该生成属性迁移推断
        property_inferences = [i for i in inferences if i["type"] == "property_transfer"]
        assert len(property_inferences) > 0
        assert property_inferences[0]["property"] == "unique_prop"
    
    def test_strategy_transfer_inference(self):
        """测试策略迁移推断"""
        space = UnifiedConceptSpace()
        
        source_id = space.add_concept(
            name="strategy_A",
            source="test",
            concept_type=ConceptType.RULE,
            properties={"method": "approach1"}
        )
        
        target_id = space.add_concept(
            name="strategy_B",
            source="test",
            concept_type=ConceptType.RULE,
            properties={"method": "approach2"}
        )
        
        engine = UnifiedReasoningEngine(space)
        source = space.retrieve_concept("strategy_A", mode="exact")
        target = space.retrieve_concept("strategy_B", mode="exact")
        
        mappings = engine._create_structural_mappings(source, target)
        inferences = engine._generate_analogical_inferences(source, target, mappings)
        
        # 应该生成策略迁移推断
        strategy_inferences = [i for i in inferences if i["type"] == "strategy_transfer"]
        assert len(strategy_inferences) > 0


class TestTransferability:
    """测试可迁移性计算"""
    
    def test_compute_transferability_basic(self):
        """测试基本可迁移性计算"""
        space = UnifiedConceptSpace()
        
        source_id = space.add_concept(
            name="source",
            source="test",
            concept_type=ConceptType.RULE,
            properties={}
        )
        
        target_id = space.add_concept(
            name="target",
            source="test",
            concept_type=ConceptType.RULE,
            properties={}
        )
        
        engine = UnifiedReasoningEngine(space)
        source = space.retrieve_concept("source", mode="exact")
        target = space.retrieve_concept("target", mode="exact")
        
        transferability = engine._compute_transferability(source, target)
        
        assert 0.0 <= transferability <= 1.0
    
    def test_transferability_same_type(self):
        """测试相同类型提高可迁移性"""
        space = UnifiedConceptSpace()
        
        source_id = space.add_concept(
            name="action1",
            source="test",
            concept_type=ConceptType.ACTION,
            properties={}
        )
        
        target_same_id = space.add_concept(
            name="action2",
            source="test",
            concept_type=ConceptType.ACTION,
            properties={}
        )
        
        target_diff_id = space.add_concept(
            name="state1",
            source="test",
            concept_type=ConceptType.STATE,
            properties={}
        )
        
        engine = UnifiedReasoningEngine(space)
        source = space.retrieve_concept("action1", mode="exact")
        target_same = space.retrieve_concept("action2", mode="exact")
        target_diff = space.retrieve_concept("state1", mode="exact")
        
        trans_same = engine._compute_transferability(source, target_same)
        trans_diff = engine._compute_transferability(source, target_diff)
        
        # 相同类型的可迁移性应该更高
        assert trans_same > trans_diff
    
    def test_apply_analogy(self):
        """测试应用类比"""
        space = UnifiedConceptSpace()
        
        source_id = space.add_concept(
            name="proven_strategy",
            source="domain_A",
            concept_type=ConceptType.RULE,
            properties={"effectiveness": "high"}
        )
        
        target_id = space.add_concept(
            name="new_strategy",
            source="domain_B",
            concept_type=ConceptType.RULE,
            properties={}
        )
        
        engine = UnifiedReasoningEngine(space)
        
        # 先找到类比
        analogies = engine.find_analogies(
            "proven_strategy",
            ["new_strategy"],
            min_similarity=0.0
        )
        
        assert len(analogies) > 0
        
        # 应用类比
        result = engine.apply_analogy(analogies[0])
        
        assert "action" in result
        assert "transferred_knowledge" in result
        assert isinstance(result["transferred_knowledge"], list)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
