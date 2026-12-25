"""
测试 CognitiveRestructurer (认知重构器)

验证认知重构能力
"""

import pytest
from cognitive_restructurer import (
    CognitiveRestructurer,
    RestructureAction,
    RestructureResult,
)
from cognitive_diagnostician import (
    CognitiveBottleneck,
    BottleneckType,
)
from self_model import SelfModel
from top_level_decider import TopLevelDecider
import time


@pytest.fixture
def self_model():
    """创建自我模型"""
    return SelfModel(identity="test_agent")


@pytest.fixture
def decider():
    """创建决策器"""
    return TopLevelDecider()


@pytest.fixture
def restructurer(self_model, decider):
    """创建重构器"""
    return CognitiveRestructurer(self_model, decider)


def test_restructure_capability_bottleneck(restructurer):
    """测试能力瓶颈重构"""
    bottleneck = CognitiveBottleneck(
        type=BottleneckType.CAPABILITY,
        severity=0.8,
        root_cause="能力不足：'number_puzzles' 能力仅 0.2",
        affected_domains=["number_puzzles"],
        evidence=["number_puzzles: level=0.20"],
        suggested_actions=["分解并学习子能力"],
        confidence=0.8,
        timestamp=time.time()
    )
    
    action = restructurer.restructure(bottleneck)
    
    assert action.action_type == "decompose_capability"
    assert action.target == "number_puzzles"
    assert "decomposed" in action.changes
    assert len(action.changes["decomposed"]) > 0
    assert action.experiment_plan is not None


def test_capability_decomposition_known_domain(restructurer):
    """测试已知领域的能力分解"""
    bottleneck = CognitiveBottleneck(
        type=BottleneckType.CAPABILITY,
        severity=0.7,
        root_cause="能力不足",
        affected_domains=["file_operations"],
        evidence=[],
        suggested_actions=[],
        confidence=0.7,
        timestamp=time.time()
    )
    
    action = restructurer.restructure(bottleneck)
    
    # file_operations 在知识库中，应该有预定义的分解
    assert "read" in action.changes["decomposed"]
    assert "write" in action.changes["decomposed"]


def test_capability_decomposition_unknown_domain(restructurer):
    """测试未知领域的能力分解"""
    bottleneck = CognitiveBottleneck(
        type=BottleneckType.CAPABILITY,
        severity=0.6,
        root_cause="能力不足",
        affected_domains=["unknown_skill"],
        evidence=[],
        suggested_actions=[],
        confidence=0.6,
        timestamp=time.time()
    )
    
    action = restructurer.restructure(bottleneck)
    
    # 未知领域应该使用通用分解
    assert "unknown_skill_basic" in action.changes["decomposed"]
    assert len(action.changes["decomposed"]) == 3


def test_restructure_knowledge_bottleneck(restructurer):
    """测试知识盲区重构"""
    bottleneck = CognitiveBottleneck(
        type=BottleneckType.KNOWLEDGE,
        severity=0.6,
        root_cause="存在知识盲区",
        affected_domains=["visual_perception", "audio_processing"],
        evidence=[],
        suggested_actions=["系统探索"],
        confidence=0.6,
        timestamp=time.time()
    )
    
    action = restructurer.restructure(bottleneck)
    
    assert action.action_type == "explore_knowledge_gap"
    assert action.target in ["visual_perception", "audio_processing"]
    assert "exploration_plan" in action.changes


def test_restructure_strategy_overexploration(restructurer):
    """测试策略重构：过度探索"""
    bottleneck = CognitiveBottleneck(
        type=BottleneckType.STRATEGY,
        severity=0.7,
        root_cause="过度探索导致低成功率",
        affected_domains=["decision_making"],
        evidence=["探索率: 0.95", "成功率: 0.15"],
        suggested_actions=["增加利用"],
        confidence=0.7,
        timestamp=time.time()
    )
    
    action = restructurer.restructure(bottleneck)
    
    assert action.action_type == "evolve_strategy"
    assert "strategy_parameters" in action.changes
    # 应该降低探索权重
    assert action.changes["strategy_parameters"]["exploration_weight"] < 0.5


def test_restructure_strategy_lack_exploration(restructurer):
    """测试策略重构：缺乏探索"""
    bottleneck = CognitiveBottleneck(
        type=BottleneckType.STRATEGY,
        severity=0.7,
        root_cause="缺乏探索导致陷入局部最优",
        affected_domains=["decision_making"],
        evidence=["探索率: 0.05", "成功率: 0.20"],
        suggested_actions=["增加探索"],
        confidence=0.7,
        timestamp=time.time()
    )
    
    action = restructurer.restructure(bottleneck)
    
    assert action.action_type == "evolve_strategy"
    # 应该增加探索权重
    assert action.changes["strategy_parameters"]["exploration_weight"] > 0.5


def test_restructure_motivation_bottleneck(restructurer):
    """测试动机重构"""
    bottleneck = CognitiveBottleneck(
        type=BottleneckType.MOTIVATION,
        severity=0.6,
        root_cause="目标生成率过低",
        affected_domains=["intrinsic_motivation"],
        evidence=["目标生成率: 0.2"],
        suggested_actions=["增强好奇心"],
        confidence=0.6,
        timestamp=time.time()
    )
    
    action = restructurer.restructure(bottleneck)
    
    assert action.action_type == "reframe_motivation"
    assert "curiosity_threshold" in action.changes or "adjustment" in action.changes


def test_apply_restructure(restructurer):
    """测试应用重构"""
    action = RestructureAction(
        action_type="decompose_capability",
        target="test_domain",
        changes={"decomposed": ["sub1", "sub2"]},
        rationale="测试重构",
        expected_outcome="提升能力",
        experiment_plan=None
    )
    
    success = restructurer.apply_restructure(action)
    
    assert success is True


def test_verify_restructure(restructurer):
    """测试验证重构效果"""
    action = RestructureAction(
        action_type="decompose_capability",
        target="test_domain",
        changes={"decomposed": ["sub1", "sub2"]},
        rationale="测试重构",
        expected_outcome="提升能力",
        experiment_plan={"duration_cycles": 10}
    )
    
    result = restructurer.verify_restructure(action, {})
    
    assert result.success is True
    assert len(result.improvements) > 0
    assert result.actual_outcome is not None


def test_restructure_history(restructurer):
    """测试重构历史记录"""
    action = RestructureAction(
        action_type="evolve_strategy",
        target="decision_logic",
        changes={},
        rationale="测试",
        expected_outcome="改进",
        experiment_plan=None
    )
    
    # 进行多次重构验证
    for _ in range(3):
        restructurer.verify_restructure(action, {})
    
    stats = restructurer.get_restructure_stats()
    
    assert stats["total_restructures"] == 3
    assert stats["success_rate"] > 0


def test_experiment_plan_generation(restructurer):
    """测试实验计划生成"""
    bottleneck = CognitiveBottleneck(
        type=BottleneckType.CAPABILITY,
        severity=0.8,
        root_cause="能力不足",
        affected_domains=["test_skill"],
        evidence=[],
        suggested_actions=[],
        confidence=0.8,
        timestamp=time.time()
    )
    
    action = restructurer.restructure(bottleneck)
    
    assert action.experiment_plan is not None
    assert "type" in action.experiment_plan
    assert "success_criteria" in action.experiment_plan


def test_restructure_stats(restructurer):
    """测试重构统计"""
    # 执行多种类型的重构
    actions = [
        RestructureAction(
            action_type="decompose_capability",
            target="skill1",
            changes={},
            rationale="",
            expected_outcome="",
            experiment_plan=None
        ),
        RestructureAction(
            action_type="evolve_strategy",
            target="strategy1",
            changes={},
            rationale="",
            expected_outcome="",
            experiment_plan=None
        ),
        RestructureAction(
            action_type="decompose_capability",
            target="skill2",
            changes={},
            rationale="",
            expected_outcome="",
            experiment_plan=None
        ),
    ]
    
    for action in actions:
        restructurer.verify_restructure(action, {})
    
    stats = restructurer.get_restructure_stats()
    
    assert stats["total_restructures"] == 3
    assert "action_type_distribution" in stats
    assert stats["action_type_distribution"]["decompose_capability"] == 2
    assert stats["action_type_distribution"]["evolve_strategy"] == 1


def test_restructure_rationale(restructurer):
    """测试重构理由生成"""
    bottleneck = CognitiveBottleneck(
        type=BottleneckType.STRATEGY,
        severity=0.8,
        root_cause="连续失败5次",
        affected_domains=["decision_making"],
        evidence=[],
        suggested_actions=[],
        confidence=0.8,
        timestamp=time.time()
    )
    
    action = restructurer.restructure(bottleneck)
    
    assert action.rationale == bottleneck.root_cause
    assert len(action.expected_outcome) > 0
