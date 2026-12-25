"""
测试跨环境验证框架

覆盖：
1. 环境无关性验证
2. 知识迁移验证
3. 长期稳定性验证
4. 趋势分析
5. 迁移率计算
6. 报告生成
"""

import pytest
import numpy as np
from cross_environment_validator import (
    CrossEnvironmentValidator,
    KnowledgeTransferResult,
    LongTermStabilityResult
)
from unified_environment_adapter import UnifiedEnvironmentAdapter
from unified_concept_space import UnifiedConceptSpace
from unified_reasoning_engine import UnifiedReasoningEngine
from memory_environment_adapter import MemoryEnvironmentAdapter
from game_2048 import Game2048Env


# === 测试辅助类 ===

class SimpleEnv1:
    """简单测试环境1：计数器"""
    
    def __init__(self):
        self.state = 0
        self.action_space_size = 3
    
    def reset(self):
        self.state = 0
        return np.array([self.state])
    
    def step(self, action):
        self.state += action + 1
        reward = 1 if action == 0 else 0
        done = self.state >= 10
        return np.array([self.state]), reward, done, {}
    
    @property
    def action_space(self):
        class ActionSpace:
            def __init__(self):
                self.n = 3
        return ActionSpace()
    
    @property
    def observation_space(self):
        class ObsSpace:
            def __init__(self):
                self.shape = (1,)
        return ObsSpace()


class SimpleEnv2:
    """简单测试环境2：累加器"""
    
    def __init__(self):
        self.value = 0.0
        self.action_space_size = 4
    
    def reset(self):
        self.value = 0.0
        return np.array([self.value, 0.0])
    
    def step(self, action):
        self.value += action * 0.5
        reward = 1 if self.value > 0 else 0
        done = self.value >= 5
        return np.array([self.value, action]), reward, done, {}
    
    @property
    def action_space(self):
        class ActionSpace:
            def __init__(self):
                self.n = 4
        return ActionSpace()
    
    @property
    def observation_space(self):
        class ObsSpace:
            def __init__(self):
                self.shape = (2,)
        return ObsSpace()


# === 测试固件 ===

@pytest.fixture
def concept_space():
    """创建概念空间"""
    return UnifiedConceptSpace()


@pytest.fixture
def reasoning_engine(concept_space):
    """创建推理引擎"""
    return UnifiedReasoningEngine(concept_space)


@pytest.fixture
def adapter(concept_space, reasoning_engine):
    """创建环境适配器"""
    return UnifiedEnvironmentAdapter(concept_space, reasoning_engine)


@pytest.fixture
def validator(concept_space, reasoning_engine, adapter):
    """创建跨环境验证器"""
    return CrossEnvironmentValidator(concept_space, reasoning_engine, adapter)


# === 核心功能测试 ===

def test_validator_initialization(validator):
    """测试验证器初始化"""
    assert validator is not None
    assert validator._concept_space is not None
    assert validator._reasoning_engine is not None
    assert validator._adapter is not None
    assert len(validator._validation_history) == 0


def test_environment_agnostic_validation_basic(validator):
    """测试基本的环境无关性验证"""
    env1 = SimpleEnv1()
    env2 = SimpleEnv2()
    
    result = validator.validate_environment_agnostic(env1, env2, cycles_per_env=5)
    
    # 验证结果结构
    assert "environment_1" in result
    assert "environment_2" in result
    assert "passed" in result
    assert "message" in result
    
    # 验证两个环境都运行了
    assert result["environment_1"]["result"]["successful_cycles"] >= 0
    assert result["environment_2"]["result"]["successful_cycles"] >= 0


def test_environment_agnostic_with_memory_adapter(validator):
    """测试使用MemoryEnvironmentAdapter的环境无关性"""
    env1 = MemoryEnvironmentAdapter(
        environment_id="mem1",
        environment_version="v1",
        action_space=(0, 1, 2),
        initial_state=(0.0, 0.0)
    )
    
    env2 = MemoryEnvironmentAdapter(
        environment_id="mem2",
        environment_version="v1",
        action_space=(0, 1, 2, 3),
        initial_state=(0.0,)
    )
    
    result = validator.validate_environment_agnostic(env1, env2, cycles_per_env=3)
    
    assert result["passed"] is True
    assert "成功运行" in result["message"]


def test_run_cycles(validator):
    """测试运行周期"""
    env = SimpleEnv1()
    
    result = validator._run_cycles(env, num_cycles=10)
    
    assert "successful_cycles" in result
    assert "failed_cycles" in result
    assert "avg_reward" in result
    
    total = result["successful_cycles"] + result["failed_cycles"]
    assert total == 10


def test_knowledge_transfer_validation_structure(validator):
    """测试知识迁移验证的数据结构"""
    source_env = SimpleEnv1()
    target_env = SimpleEnv2()
    
    result = validator.validate_knowledge_transfer(
        source_env, target_env,
        source_cycles=10,
        target_cycles=5
    )
    
    # 验证返回类型
    assert isinstance(result, KnowledgeTransferResult)
    
    # 验证字段存在
    assert result.source_environment == "source"
    assert result.target_environment == "target"
    assert result.concepts_learned_in_source >= 0
    assert result.concepts_recognized_in_target >= 0
    assert 0 <= result.concept_transfer_rate <= 1
    assert result.rules_learned_in_source >= 0
    assert result.rules_applied_in_target >= 0
    assert 0 <= result.rule_transfer_rate <= 1


def test_knowledge_transfer_concept_learning(validator, concept_space):
    """测试知识迁移中的概念学习"""
    source_env = SimpleEnv1()
    target_env = SimpleEnv2()
    
    # 记录初始概念数
    initial_concepts = len(concept_space._graph._concepts)
    
    # 运行知识迁移验证
    result = validator.validate_knowledge_transfer(
        source_env, target_env,
        source_cycles=20,
        target_cycles=10
    )
    
    # 验证学习了新概念
    assert result.concepts_learned_in_source >= 0


def test_knowledge_transfer_performance_benefit(validator):
    """测试知识迁移的性能收益"""
    source_env = SimpleEnv1()
    target_env = SimpleEnv1()  # 使用相同类型环境，应该有迁移收益
    
    result = validator.validate_knowledge_transfer(
        source_env, target_env,
        source_cycles=15,
        target_cycles=10
    )
    
    # 验证性能指标
    assert isinstance(result.target_performance_with_transfer, (int, float))
    assert isinstance(result.target_performance_without_transfer, (int, float))
    assert isinstance(result.transfer_benefit, (int, float))


def test_long_term_stability_validation(validator):
    """测试长期稳定性验证"""
    env = SimpleEnv1()
    
    result = validator.validate_long_term_stability(
        env,
        total_cycles=50,
        checkpoint_interval=10
    )
    
    # 验证返回类型
    assert isinstance(result, LongTermStabilityResult)
    
    # 验证基本字段
    assert result.total_cycles == 50
    assert result.successful_cycles + result.failed_cycles == 50
    assert len(result.learning_curve) == 5  # 50/10 = 5个检查点
    assert len(result.concepts_over_time) == 5
    assert len(result.rules_over_time) == 5
    assert result.performance_trend in ["improving", "stable", "degrading", "insufficient_data"]
    assert 0 <= result.stability_score <= 1


def test_analyze_trend_improving(validator):
    """测试趋势分析：提升"""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    trend = validator._analyze_trend(values)
    assert trend == "improving"


def test_analyze_trend_stable(validator):
    """测试趋势分析：稳定"""
    values = [5.0, 5.01, 4.99, 5.0, 5.02]
    trend = validator._analyze_trend(values)
    assert trend == "stable"


def test_analyze_trend_degrading(validator):
    """测试趋势分析：下降"""
    values = [5.0, 4.0, 3.0, 2.0, 1.0]
    trend = validator._analyze_trend(values)
    assert trend == "degrading"


def test_analyze_trend_insufficient_data(validator):
    """测试趋势分析：数据不足"""
    values = [1.0]
    trend = validator._analyze_trend(values)
    assert trend == "insufficient_data"


def test_count_concepts_used(validator, concept_space):
    """测试概念使用统计"""
    # 添加一些概念
    from concept_graph import ConceptType
    
    for i in range(10):
        concept_space.add_concept(
            name=f"test_concept_{i}",
            source="experience",
            concept_type=ConceptType.ENTITY,
            auto_merge=False
        )
    
    count = validator._count_concepts_used()
    assert count >= 0
    assert count <= len(concept_space._graph._concepts)


def test_count_rules_used(validator, concept_space):
    """测试规律使用统计"""
    # 添加一些规律
    from concept_graph import ConceptType
    
    for i in range(5):
        concept_space.add_concept(
            name=f"test_rule_{i}",
            source="experience",
            concept_type=ConceptType.RULE,
            auto_merge=False
        )
    
    count = validator._count_rules_used()
    assert count >= 0


def test_generate_report_full(validator):
    """测试生成完整报告"""
    # 创建模拟结果
    agnostic_result = {
        "passed": True,
        "message": "✅ 通过",
        "environment_1": {
            "result": {"successful_cycles": 8, "failed_cycles": 2, "avg_reward": 0.5}
        },
        "environment_2": {
            "result": {"successful_cycles": 7, "failed_cycles": 3, "avg_reward": 0.4}
        }
    }
    
    transfer_result = KnowledgeTransferResult(
        source_environment="source",
        target_environment="target",
        concepts_learned_in_source=20,
        concepts_recognized_in_target=8,
        concept_transfer_rate=0.4,
        rules_learned_in_source=5,
        rules_applied_in_target=2,
        rule_transfer_rate=0.4,
        target_performance_with_transfer=0.6,
        target_performance_without_transfer=0.3,
        transfer_benefit=0.3,
        transferred_concepts=[],
        transferred_rules=[]
    )
    
    stability_result = LongTermStabilityResult(
        total_cycles=100,
        successful_cycles=85,
        failed_cycles=15,
        learning_curve=[0.1, 0.3, 0.5, 0.6, 0.7],
        concepts_over_time=[10, 15, 20, 22, 25],
        rules_over_time=[2, 3, 5, 6, 7],
        performance_trend="improving",
        forgotten_concepts=0,
        forgotten_rules=0,
        stability_score=0.85
    )
    
    report = validator.generate_report(
        agnostic_result=agnostic_result,
        transfer_result=transfer_result,
        stability_result=stability_result
    )
    
    # 验证报告内容
    assert "DN-Growth 通用智能 跨环境验证报告" in report
    assert "环境无关性验证" in report
    assert "知识迁移验证" in report
    assert "长期稳定性验证" in report
    assert "总结" in report
    assert "总体通过率" in report


def test_generate_report_partial(validator):
    """测试生成部分报告"""
    agnostic_result = {
        "passed": True,
        "message": "✅ 通过",
        "environment_1": {
            "result": {"successful_cycles": 5, "failed_cycles": 0, "avg_reward": 0.5}
        },
        "environment_2": {
            "result": {"successful_cycles": 5, "failed_cycles": 0, "avg_reward": 0.5}
        }
    }
    
    report = validator.generate_report(agnostic_result=agnostic_result)
    
    # 验证报告包含相关部分
    assert "环境无关性验证" in report
    assert "DN-Growth 通用智能" in report


def test_validation_history(validator):
    """测试验证历史"""
    history = validator.get_validation_history()
    assert isinstance(history, list)
    assert len(history) == 0  # 初始为空


def test_integration_with_2048_env(validator):
    """测试与2048环境的集成"""
    env = Game2048Env()
    
    # 运行几个周期
    result = validator._run_cycles(env, num_cycles=3)
    
    assert result["successful_cycles"] + result["failed_cycles"] == 3
    assert "avg_reward" in result


def test_integration_with_memory_env(validator):
    """测试与Memory环境的集成"""
    env = MemoryEnvironmentAdapter(
        environment_id="test_mem",
        environment_version="v1",
        action_space=(0, 1, 2),
        initial_state=(0.0,)
    )
    
    result = validator._run_cycles(env, num_cycles=5)
    
    assert result["successful_cycles"] + result["failed_cycles"] == 5


def test_cross_environment_with_different_types(validator):
    """测试不同类型环境的跨环境验证"""
    # 简单环境 vs Memory环境
    env1 = SimpleEnv1()
    env2 = MemoryEnvironmentAdapter(
        environment_id="mem",
        environment_version="v1",
        action_space=(0, 1, 2),
        initial_state=(0.0,)
    )
    
    result = validator.validate_environment_agnostic(env1, env2, cycles_per_env=3)
    
    # 应该能在两个环境都运行
    assert "environment_1" in result
    assert "environment_2" in result


if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v", "--tb=short"])
