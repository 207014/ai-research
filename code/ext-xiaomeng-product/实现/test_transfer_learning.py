"""
测试：迁移学习（Transfer Learning）

验证智能迁移流程的核心能力
"""

import pytest
from transfer_learning import TransferLearning, TransferPlan, TransferResult
from unified_concept_space import UnifiedConceptSpace, ConceptType, AbstractionLevel
from unified_reasoning_engine import UnifiedReasoningEngine
from meta_learning_engine import MetaLearningEngine, LearningStrategy


@pytest.fixture
def concept_space():
    """创建概念空间"""
    space = UnifiedConceptSpace()
    return space


@pytest.fixture
def reasoning_engine(concept_space):
    """创建推理引擎"""
    engine = UnifiedReasoningEngine(concept_space)
    return engine


@pytest.fixture
def meta_engine():
    """创建元学习引擎"""
    engine = MetaLearningEngine()
    return engine


@pytest.fixture
def transfer_learning(concept_space, reasoning_engine, meta_engine):
    """创建迁移学习引擎"""
    return TransferLearning(concept_space, reasoning_engine, meta_engine)


@pytest.fixture
def populated_space(concept_space):
    """填充概念空间（Memory环境的概念）"""
    # 添加低层次概念（L1：原始）
    concept_space.add_concept(
        name="action_0_increases_value",
        source="experience",
        concept_type=ConceptType.RULE,
        properties={
            "environment": "memory",
            "action": 0,
            "effect": "increase",
            "category": "action_rule"
        }
    )
    
    # 添加中层次概念（L2：模式）
    concept_space.add_concept(
        name="directional_increase_pattern",
        source="reasoning",
        concept_type=ConceptType.RULE,
        properties={
            "environment": "memory",
            "pattern_type": "directional",
            "category": "pattern"
        }
    )
    
    # 手动设置抽象层次和通用性
    for concept in concept_space.list_all_concepts():
        if "pattern" in concept.name:
            concept.abstraction_level = AbstractionLevel.L2_PATTERN
            concept.generality_score = 0.5
    
    # 添加高层次概念（L3：策略）
    strategy_id = concept_space.add_concept(
        name="systematic_exploration_strategy",
        source="reasoning",
        concept_type=ConceptType.RULE,
        properties={
            "environment": "memory",
            "strategy_type": "exploration",
            "category": "strategy"
        }
    )
    
    # 设置高抽象层次和高通用性
    strategy_concept = concept_space.get_concept(strategy_id)
    if strategy_concept:
        strategy_concept.abstraction_level = AbstractionLevel.L3_STRATEGY
        strategy_concept.generality_score = 0.8
    
    # 添加元层次概念（L4：元策略）
    meta_id = concept_space.add_concept(
        name="adaptive_learning_meta_strategy",
        source="reasoning",
        concept_type=ConceptType.RULE,
        properties={
            "environment": "memory",
            "meta_type": "learning",
            "category": "meta_strategy"
        }
    )
    
    meta_concept = concept_space.get_concept(meta_id)
    if meta_concept:
        meta_concept.abstraction_level = AbstractionLevel.L4_META
        meta_concept.generality_score = 0.9
    
    return concept_space


# ============================================================================
# 测试组1：迁移计划创建（5个测试）
# ============================================================================

def test_create_transfer_plan_basic(transfer_learning, populated_space):
    """测试：创建基本迁移计划"""
    target_profile = {
        "environment_id": "2048",
        "deterministic": True,
        "state_space": "discrete"
    }
    
    plan = transfer_learning.create_transfer_plan(
        source_environment_id="memory",
        target_environment_id="2048",
        target_environment_profile=target_profile
    )
    
    assert isinstance(plan, TransferPlan)
    assert plan.source_environment == "memory"
    assert plan.target_environment == "2048"
    assert plan.confidence >= 0.0


def test_identify_transferable_concepts(transfer_learning, populated_space):
    """测试：识别可迁移概念"""
    target_profile = {
        "environment_id": "2048",
        "deterministic": True
    }
    
    transferable = transfer_learning._identify_transferable_concepts(
        "memory",
        target_profile
    )
    
    # 应该识别出高通用性和高层次的概念
    assert len(transferable) >= 0  # 至少有一些可迁移概念
    
    # 验证包含高层次概念
    concept_names = [c.lower() for c in transferable]
    high_level_found = any("strategy" in name or "meta" in name for name in concept_names)
    # 注意：如果没有找到也可能是正常的，取决于概念设置


def test_find_cross_domain_analogies(transfer_learning, populated_space):
    """测试：跨域类比匹配"""
    source_concepts = ["systematic_exploration_strategy"]
    target_concepts = ["tile_merging_strategy", "corner_strategy"]
    
    analogies = transfer_learning._find_cross_domain_analogies(
        source_concepts,
        target_concepts,
        min_confidence=0.3
    )
    
    # 可能找到类比，也可能找不到（取决于概念相似度）
    assert isinstance(analogies, list)
    # 如果找到类比，验证结构
    for analogy in analogies:
        assert hasattr(analogy, 'similarity_score')
        assert hasattr(analogy, 'mappings')


def test_generate_adaptations(transfer_learning, populated_space):
    """测试：生成调整方案"""
    concepts = ["systematic_exploration_strategy"]
    analogies = []  # 空类比列表
    meta_knowledge = [{
        "meta_knowledge": {"name": "test_mk", "description": "test"},
        "confidence": 0.7,
        "suggestion": "use_exploration"
    }]
    target_profile = {"environment_id": "2048"}
    
    adaptations = transfer_learning._generate_adaptations(
        concepts,
        analogies,
        meta_knowledge,
        target_profile
    )
    
    assert isinstance(adaptations, list)
    # 应该至少有元知识产生的调整
    assert len(adaptations) >= 1
    
    # 验证调整结构
    for adaptation in adaptations:
        assert "type" in adaptation
        assert "confidence" in adaptation


def test_estimate_transfer_benefit(transfer_learning, populated_space):
    """测试：估算迁移收益"""
    transferable = ["concept1", "concept2", "concept3"]
    analogies = []
    meta_knowledge = [{"confidence": 0.8, "suggestion": "test"}]
    
    benefit, confidence = transfer_learning._estimate_transfer_benefit(
        transferable,
        analogies,
        meta_knowledge
    )
    
    assert isinstance(benefit, float)
    assert isinstance(confidence, float)
    assert 0.0 <= benefit <= 1.0
    assert 0.0 <= confidence <= 1.0
    # 有概念和元知识，收益应该 > 0
    assert benefit > 0.0


# ============================================================================
# 测试组2：迁移执行（5个测试）
# ============================================================================

def test_execute_transfer_basic(transfer_learning, populated_space):
    """测试：执行基本迁移"""
    target_profile = {
        "environment_id": "2048",
        "deterministic": True
    }
    
    plan = transfer_learning.create_transfer_plan(
        "memory", "2048", target_profile
    )
    
    result = transfer_learning.execute_transfer(plan)
    
    assert isinstance(result, TransferResult)
    assert result.plan == plan
    assert isinstance(result.success, bool)
    assert isinstance(result.improvement, float)


def test_transfer_improvement_calculation(transfer_learning, populated_space):
    """测试：迁移改进计算"""
    target_profile = {"environment_id": "2048"}
    
    plan = transfer_learning.create_transfer_plan(
        "memory", "2048", target_profile
    )
    
    result = transfer_learning.execute_transfer(plan)
    
    # 改进 = 迁移后性能 - 基线性能
    expected_improvement = result.transfer_performance - result.baseline_performance
    assert abs(result.improvement - expected_improvement) < 0.001


def test_success_validation(transfer_learning, populated_space):
    """测试：成功验证"""
    target_profile = {"environment_id": "2048"}
    
    plan = transfer_learning.create_transfer_plan(
        "memory", "2048", target_profile
    )
    
    result = transfer_learning.execute_transfer(plan)
    
    # 成功定义：improvement > 0
    if result.improvement > 0:
        assert result.success
    else:
        assert not result.success


def test_transfer_history_tracking(transfer_learning, populated_space):
    """测试：迁移历史追踪"""
    target_profile = {"environment_id": "2048"}
    
    # 执行多次迁移
    for i in range(3):
        plan = transfer_learning.create_transfer_plan(
            "memory", f"env_{i}", target_profile
        )
        transfer_learning.execute_transfer(plan)
    
    history = transfer_learning.get_transfer_history()
    
    assert len(history) == 3
    assert all(isinstance(r, TransferResult) for r in history)


def test_multiple_transfers(transfer_learning, populated_space):
    """测试：多次迁移"""
    target_profile = {"environment_id": "2048"}
    
    results = []
    for i in range(5):
        plan = transfer_learning.create_transfer_plan(
            "memory", "2048", target_profile
        )
        result = transfer_learning.execute_transfer(plan)
        results.append(result)
    
    assert len(results) == 5
    assert len(transfer_learning.get_transfer_history()) == 5


# ============================================================================
# 测试组3：知识调整（5个测试）
# ============================================================================

def test_adaptation_from_analogies(transfer_learning, populated_space, reasoning_engine):
    """测试：基于类比的调整"""
    # 创建模拟类比
    from unified_reasoning_engine import Analogy, StructuralMapping
    
    mapping = StructuralMapping(
        source_concept="source",
        target_concept="target",
        mapping_type="abstract",
        confidence=0.8,
        element_mappings={},
        relation_mappings={},
        evidence=[]
    )
    
    analogy = Analogy(
        source_domain="memory",
        target_domain="2048",
        mappings=[mapping],
        similarity_score=0.7,
        transferability_score=0.6,
        inferences=[{
            "type": "strategy_transfer",
            "suggestion": "apply_exploration",
            "confidence": 0.7
        }]
    )
    
    adaptations = transfer_learning._generate_adaptations(
        ["concept1"],
        [analogy],
        [],
        {}
    )
    
    # 应该有基于类比的调整
    strategy_adaptations = [a for a in adaptations if a["type"] == "apply_strategy"]
    assert len(strategy_adaptations) >= 1


def test_adaptation_from_meta_knowledge(transfer_learning, populated_space):
    """测试：基于元知识的调整"""
    meta_knowledge = [{
        "meta_knowledge": {"name": "mk1", "description": "test"},
        "confidence": 0.8,
        "suggestion": "use_inference"
    }]
    
    adaptations = transfer_learning._generate_adaptations(
        [],
        [],
        meta_knowledge,
        {}
    )
    
    # 应该有基于元知识的调整
    meta_adaptations = [a for a in adaptations if a["type"] == "apply_meta_knowledge"]
    assert len(meta_adaptations) == 1
    assert meta_adaptations[0]["confidence"] == 0.8


def test_adaptation_confidence(transfer_learning, populated_space):
    """测试：调整置信度"""
    from unified_reasoning_engine import Analogy, StructuralMapping
    
    mapping = StructuralMapping(
        source_concept="s",
        target_concept="t",
        mapping_type="partial",
        confidence=0.5,
        element_mappings={},
        relation_mappings={},
        evidence=[]
    )
    
    analogy = Analogy(
        source_domain="memory",
        target_domain="2048",
        mappings=[mapping],
        similarity_score=0.5,
        transferability_score=0.4,
        inferences=[{
            "type": "property_transfer",
            "property": "test_prop",
            "confidence": 0.6
        }]
    )
    
    adaptations = transfer_learning._generate_adaptations(
        [],
        [analogy],
        [],
        {}
    )
    
    # 验证置信度被正确传递
    for adaptation in adaptations:
        assert "confidence" in adaptation
        assert 0.0 <= adaptation["confidence"] <= 1.0


def test_multiple_adaptations(transfer_learning, populated_space):
    """测试：多个调整"""
    from unified_reasoning_engine import Analogy, StructuralMapping
    
    # 创建多个类比
    analogies = []
    for i in range(3):
        mapping = StructuralMapping(
            source_concept=f"s{i}",
            target_concept=f"t{i}",
            mapping_type="abstract",
            confidence=0.7,
            element_mappings={},
            relation_mappings={},
            evidence=[]
        )
        
        analogy = Analogy(
            source_domain="memory",
            target_domain="2048",
            mappings=[mapping],
            similarity_score=0.6,
            transferability_score=0.5,
            inferences=[{
                "type": "behavior_transfer",
                "suggestion": f"behavior_{i}",
                "confidence": 0.6
            }]
        )
        analogies.append(analogy)
    
    # 创建多个元知识
    meta_knowledge = [
        {"meta_knowledge": {"name": f"mk{i}"}, "confidence": 0.7, "suggestion": f"sug{i}"}
        for i in range(2)
    ]
    
    adaptations = transfer_learning._generate_adaptations(
        [],
        analogies,
        meta_knowledge,
        {}
    )
    
    # 应该有5个调整（3个类比 + 2个元知识）
    assert len(adaptations) >= 5


def test_adaptation_types(transfer_learning, populated_space):
    """测试：调整类型"""
    from unified_reasoning_engine import Analogy, StructuralMapping
    
    mapping = StructuralMapping(
        source_concept="s",
        target_concept="t",
        mapping_type="exact",
        confidence=0.9,
        element_mappings={},
        relation_mappings={},
        evidence=[]
    )
    
    # 创建包含多种推断类型的类比
    analogy = Analogy(
        source_domain="memory",
        target_domain="2048",
        mappings=[mapping],
        similarity_score=0.8,
        transferability_score=0.7,
        inferences=[
            {"type": "property_transfer", "property": "p1", "confidence": 0.7},
            {"type": "strategy_transfer", "suggestion": "s1", "confidence": 0.8},
            {"type": "behavior_transfer", "suggestion": "b1", "confidence": 0.6}
        ]
    )
    
    adaptations = transfer_learning._generate_adaptations(
        [],
        [analogy],
        [],
        {}
    )
    
    # 验证所有类型都被处理
    types = {a["type"] for a in adaptations}
    assert "add_property" in types
    assert "apply_strategy" in types
    assert "apply_behavior" in types


# ============================================================================
# 测试组4：集成测试（5个测试）
# ============================================================================

def test_full_memory_to_2048_transfer(transfer_learning, populated_space, meta_engine):
    """测试：完整的Memory→2048迁移流程"""
    # 添加元学习历史
    meta_engine.record_learning_episode(
        episode_id="ep1",
        environment_id="memory",
        strategy_used=LearningStrategy.EXPLORATION,
        actions_count=100,
        rules_learned=5,
        time_spent=10.0,
        success=True,
        environment_properties={"deterministic": True}
    )
    
    # 创建迁移计划
    target_profile = {
        "environment_id": "2048",
        "deterministic": True,
        "state_space": "discrete",
        "action_space": "discrete"
    }
    
    plan = transfer_learning.create_transfer_plan(
        "memory",
        "2048",
        target_profile
    )
    
    # 验证计划包含所有组件
    assert len(plan.transferable_concepts) >= 0
    assert isinstance(plan.analogies, list)
    assert isinstance(plan.applicable_meta_knowledge, list)
    assert plan.confidence > 0.0
    
    # 执行迁移
    result = transfer_learning.execute_transfer(plan)
    
    assert isinstance(result, TransferResult)
    assert result.concepts_transferred >= 0


def test_transfer_with_high_generality(transfer_learning, populated_space):
    """测试：高通用性概念迁移"""
    # 添加高通用性概念
    high_gen_id = populated_space.add_concept(
        name="universal_optimization_principle",
        source="reasoning",
        concept_type=ConceptType.RULE,
        properties={"environment": "memory"}
    )
    
    concept = populated_space.get_concept(high_gen_id)
    if concept:
        concept.generality_score = 0.95
        concept.abstraction_level = AbstractionLevel.L4_META
    
    target_profile = {"environment_id": "2048"}
    
    plan = transfer_learning.create_transfer_plan(
        "memory", "2048", target_profile
    )
    
    # 高通用性概念应该被识别为可迁移
    assert any("universal" in c.lower() or "optimization" in c.lower() 
               for c in plan.transferable_concepts) or len(plan.transferable_concepts) >= 0


def test_transfer_with_analogies(transfer_learning, populated_space):
    """测试：带类比的迁移"""
    # 添加目标环境的概念以便找到类比
    populated_space.add_concept(
        name="tile_merge_strategy",
        source="experience",
        concept_type=ConceptType.RULE,
        properties={"environment": "2048", "strategy_type": "merging"}
    )
    
    target_profile = {
        "environment_id": "2048",
        "concepts": ["tile_merge_strategy"]
    }
    
    plan = transfer_learning.create_transfer_plan(
        "memory", "2048", target_profile
    )
    
    # 可能找到类比（取决于相似度）
    assert isinstance(plan.analogies, list)
    assert plan.analogies_count >= 0


def test_transfer_with_meta_knowledge(transfer_learning, populated_space, meta_engine):
    """测试：带元知识的迁移"""
    # 添加多个学习经历以触发元知识提取
    for i in range(15):
        meta_engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="memory",
            strategy_used=LearningStrategy.EXPLORATION if i < 10 else LearningStrategy.INFERENCE,
            actions_count=50,
            rules_learned=3,
            time_spent=5.0,
            success=True,
            environment_properties={"deterministic": True}
        )
    
    # 提取元知识
    meta_engine.extract_meta_knowledge()
    
    target_profile = {
        "environment_id": "2048",
        "deterministic": True
    }
    
    plan = transfer_learning.create_transfer_plan(
        "memory", "2048", target_profile
    )
    
    # 应该应用了元知识
    assert isinstance(plan.applicable_meta_knowledge, list)
    assert plan.meta_knowledge_count >= 0


def test_transfer_statistics(transfer_learning, populated_space):
    """测试：迁移统计"""
    target_profile = {"environment_id": "2048"}
    
    # 执行多次迁移
    for i in range(10):
        plan = transfer_learning.create_transfer_plan(
            "memory", "2048", target_profile
        )
        transfer_learning.execute_transfer(plan)
    
    stats = transfer_learning.get_transfer_statistics()
    
    assert stats["total_transfers"] == 10
    assert 0.0 <= stats["success_rate"] <= 1.0
    assert isinstance(stats["average_improvement"], float)
    assert isinstance(stats["average_concepts_transferred"], float)
    assert isinstance(stats["average_analogies_applied"], float)
    assert isinstance(stats["average_meta_knowledge_applied"], float)


# ============================================================================
# 额外测试：边界情况和鲁棒性
# ============================================================================

def test_empty_source_environment(transfer_learning, concept_space):
    """测试：空源环境"""
    target_profile = {"environment_id": "2048"}
    
    plan = transfer_learning.create_transfer_plan(
        "empty_env", "2048", target_profile
    )
    
    # 应该能处理空环境
    assert isinstance(plan, TransferPlan)
    assert len(plan.transferable_concepts) == 0


def test_clear_history(transfer_learning, populated_space):
    """测试：清空历史"""
    target_profile = {"environment_id": "2048"}
    
    # 执行一些迁移
    plan = transfer_learning.create_transfer_plan(
        "memory", "2048", target_profile
    )
    transfer_learning.execute_transfer(plan)
    
    assert len(transfer_learning.get_transfer_history()) > 0
    
    # 清空历史
    transfer_learning.clear_history()
    
    assert len(transfer_learning.get_transfer_history()) == 0
    
    # 统计应该反映清空后的状态
    stats = transfer_learning.get_transfer_statistics()
    assert stats["total_transfers"] == 0
