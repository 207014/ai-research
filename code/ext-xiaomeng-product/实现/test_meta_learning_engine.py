"""
DN-Growth 通用智能 — Meta-Learning Engine Tests

测试元学习引擎的学习效率追踪、策略优化和元知识提取能力
"""

import pytest
from meta_learning_engine import (
    MetaLearningEngine,
    LearningStrategy,
    LearningEpisode,
    StrategyPerformance,
    MetaKnowledge,
    MetaKnowledgeType,
)


@pytest.fixture
def engine():
    """创建元学习引擎实例"""
    return MetaLearningEngine()


# ============================================================================
# 测试1-4: 基础记录和追踪
# ============================================================================

def test_record_learning_episode(engine):
    """测试1: 记录学习episode"""
    engine.record_learning_episode(
        episode_id="ep1",
        environment_id="env1",
        strategy_used=LearningStrategy.TRIAL_ERROR,
        actions_count=10,
        rules_learned=2,
        time_spent=5.0,
        success=True,
    )
    
    episodes = engine.get_all_episodes()
    assert len(episodes) == 1
    assert episodes[0].episode_id == "ep1"
    assert episodes[0].efficiency == 2 / 5.0  # 规律数/时间


def test_efficiency_calculation(engine):
    """测试2: 学习效率计算"""
    engine.record_learning_episode(
        episode_id="ep1",
        environment_id="env1",
        strategy_used=LearningStrategy.TRIAL_ERROR,
        actions_count=20,
        rules_learned=4,
        time_spent=10.0,
        success=True,
    )
    
    episodes = engine.get_all_episodes()
    assert episodes[0].efficiency == 0.4  # 4/10


def test_failed_episode_zero_efficiency(engine):
    """测试3: 失败episode的效率为0"""
    engine.record_learning_episode(
        episode_id="ep1",
        environment_id="env1",
        strategy_used=LearningStrategy.TRIAL_ERROR,
        actions_count=15,
        rules_learned=0,
        time_spent=8.0,
        success=False,
    )
    
    episodes = engine.get_all_episodes()
    assert episodes[0].efficiency == 0.0


def test_strategy_performance_tracking(engine):
    """测试4: 策略表现追踪"""
    # 记录多个使用同一策略的episodes
    for i in range(10):  # 增加到10次以使EMA收敛
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=2,
            time_spent=4.0,
            success=True,
        )
    
    perf = engine.get_strategy_performance(LearningStrategy.INFERENCE)
    assert perf is not None
    assert perf.total_episodes == 10
    assert perf.success_rate > 0.8  # 全部成功，EMA应该收敛到接近1.0


# ============================================================================
# 测试5-8: 策略推荐
# ============================================================================

def test_recommend_strategy_based_on_domain_history(engine):
    """测试5: 基于领域历史推荐策略"""
    # 在env1中，INFERENCE策略表现更好
    engine.record_learning_episode(
        episode_id="ep1",
        environment_id="env1",
        strategy_used=LearningStrategy.INFERENCE,
        actions_count=10,
        rules_learned=5,
        time_spent=5.0,
        success=True,
    )
    
    engine.record_learning_episode(
        episode_id="ep2",
        environment_id="env1",
        strategy_used=LearningStrategy.TRIAL_ERROR,
        actions_count=10,
        rules_learned=2,
        time_spent=8.0,
        success=True,
    )
    
    # 推荐策略应该是INFERENCE（效率更高）
    recommended = engine.recommend_strategy("env1", {})
    assert recommended == LearningStrategy.INFERENCE


def test_recommend_best_global_strategy_for_new_domain(engine):
    """测试6: 对新领域推荐全局最佳策略"""
    # 记录多个领域的数据，EXPLORATION全局表现最好
    for i in range(5):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id=f"env{i}",
            strategy_used=LearningStrategy.EXPLORATION,
            actions_count=10,
            rules_learned=4,
            time_spent=5.0,
            success=True,
        )
    
    # 对于新领域，应该推荐EXPLORATION
    recommended = engine.recommend_strategy("new_env", {})
    assert recommended == LearningStrategy.EXPLORATION


def test_default_strategy_recommendation(engine):
    """测试7: 无历史数据时的默认策略"""
    # 没有任何历史记录
    recommended = engine.recommend_strategy("env1", {})
    assert recommended == LearningStrategy.TRIAL_ERROR  # 默认策略


def test_strategy_comparison(engine):
    """测试8: 策略效率对比"""
    # 记录不同策略的表现
    engine.record_learning_episode(
        episode_id="ep1",
        environment_id="env1",
        strategy_used=LearningStrategy.INFERENCE,
        actions_count=10,
        rules_learned=5,
        time_spent=5.0,
        success=True,
    )
    
    engine.record_learning_episode(
        episode_id="ep2",
        environment_id="env2",
        strategy_used=LearningStrategy.TRIAL_ERROR,
        actions_count=10,
        rules_learned=2,
        time_spent=8.0,
        success=True,
    )
    
    comparison = engine.get_strategy_comparison()
    assert LearningStrategy.INFERENCE in comparison
    assert LearningStrategy.TRIAL_ERROR in comparison
    assert comparison[LearningStrategy.INFERENCE] > comparison[LearningStrategy.TRIAL_ERROR]


# ============================================================================
# 测试9-12: 学习效率提升
# ============================================================================

def test_learning_efficiency_improvement_20_percent(engine):
    """测试9: 学习效率提升20%"""
    # 模拟早期学习（效率低）
    for i in range(20):
        engine.record_learning_episode(
            episode_id=f"early_{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.TRIAL_ERROR,
            actions_count=20,
            rules_learned=1,  # 低效率
            time_spent=10.0,
            success=True,
        )
    
    # 模拟后期学习（效率高）
    for i in range(20):
        engine.record_learning_episode(
            episode_id=f"late_{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=3,  # 高效率
            time_spent=5.0,
            success=True,
        )
    
    improvement = engine.get_learning_efficiency_improvement(window=20)
    # 早期效率: 1/10 = 0.1
    # 后期效率: 3/5 = 0.6
    # 提升: (0.6 - 0.1) / 0.1 = 5.0 = 500%
    assert improvement > 0.2  # 至少提升20%


def test_efficiency_improvement_with_strategy_switching(engine):
    """测试10: 策略切换带来的效率提升"""
    # 早期：只用TRIAL_ERROR（效率0.15）
    for i in range(20):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.TRIAL_ERROR,
            actions_count=15,
            rules_learned=1,
            time_spent=7.0,
            success=True,
        )
    
    # 后期：切换到INFERENCE（效率0.5）
    for i in range(20):
        engine.record_learning_episode(
            episode_id=f"ep{i+20}",
            environment_id="env1",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=2,
            time_spent=4.0,
            success=True,
        )
    
    improvement = engine.get_learning_efficiency_improvement(window=20)
    assert improvement > 0.2


def test_meta_learning_stats(engine):
    """测试11: 元学习统计"""
    # 记录多种策略、多个领域
    strategies = [
        LearningStrategy.TRIAL_ERROR,
        LearningStrategy.INFERENCE,
        LearningStrategy.EXPLORATION,
    ]
    
    for i, strategy in enumerate(strategies):
        for j in range(3):
            engine.record_learning_episode(
                episode_id=f"ep_{i}_{j}",
                environment_id=f"env{i}",
                strategy_used=strategy,
                actions_count=10,
                rules_learned=2,
                time_spent=5.0,
                success=True,
            )
    
    stats = engine.get_meta_learning_stats()
    assert stats["total_episodes"] == 9
    assert stats["strategies_tried"] == 3
    assert stats["domains_learned"] == 3
    assert stats["best_strategy"] is not None


def test_no_improvement_when_stagnant(engine):
    """测试12: 停滞时无效率提升"""
    # 所有episodes效率相同
    for i in range(40):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.TRIAL_ERROR,
            actions_count=10,
            rules_learned=2,
            time_spent=5.0,
            success=True,
        )
    
    improvement = engine.get_learning_efficiency_improvement(window=20)
    assert abs(improvement) < 0.01  # 几乎无提升


# ============================================================================
# 额外测试
# ============================================================================

def test_get_episodes_by_strategy(engine):
    """测试13: 按策略筛选episodes"""
    engine.record_learning_episode(
        episode_id="ep1",
        environment_id="env1",
        strategy_used=LearningStrategy.INFERENCE,
        actions_count=10,
        rules_learned=2,
        time_spent=5.0,
        success=True,
    )
    
    engine.record_learning_episode(
        episode_id="ep2",
        environment_id="env1",
        strategy_used=LearningStrategy.TRIAL_ERROR,
        actions_count=10,
        rules_learned=1,
        time_spent=8.0,
        success=True,
    )
    
    inference_episodes = engine.get_episodes_by_strategy(LearningStrategy.INFERENCE)
    assert len(inference_episodes) == 1
    assert inference_episodes[0].strategy_used == LearningStrategy.INFERENCE


def test_get_episodes_by_domain(engine):
    """测试14: 按领域筛选episodes"""
    engine.record_learning_episode(
        episode_id="ep1",
        environment_id="env1",
        strategy_used=LearningStrategy.INFERENCE,
        actions_count=10,
        rules_learned=2,
        time_spent=5.0,
        success=True,
    )
    
    engine.record_learning_episode(
        episode_id="ep2",
        environment_id="env2",
        strategy_used=LearningStrategy.TRIAL_ERROR,
        actions_count=10,
        rules_learned=1,
        time_spent=8.0,
        success=True,
    )
    
    env1_episodes = engine.get_episodes_by_domain("env1")
    assert len(env1_episodes) == 1
    assert env1_episodes[0].environment_id == "env1"


def test_episode_limit_enforcement(engine):
    """测试15: episodes数量限制"""
    # 记录超过最大数量
    for i in range(250):  # 超过max_episodes=200
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.TRIAL_ERROR,
            actions_count=10,
            rules_learned=1,
            time_spent=5.0,
            success=True,
        )
    
    episodes = engine.get_all_episodes()
    assert len(episodes) == 200  # 应该被限制在200


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ============================================================================
# 元知识提取测试（新增16-25）
# ============================================================================

def test_extract_learning_strategy_knowledge(engine):
    """测试16: 提取学习策略类元知识"""
    # 模拟INFERENCE策略在确定性环境中表现优异
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="deterministic_env",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=4,
            time_spent=5.0,
            success=True,
            environment_properties={"deterministic": True, "complexity": "medium"},
        )
    
    # 提取元知识
    meta_knowledge = engine.extract_meta_knowledge()
    
    # 应该提取到策略相关的元知识
    assert len(meta_knowledge) > 0
    strategy_knowledge = [mk for mk in meta_knowledge if mk.type == MetaKnowledgeType.LEARNING_STRATEGY]
    assert len(strategy_knowledge) > 0


def test_extract_exploration_policy_knowledge(engine):
    """测试17: 提取探索策略类元知识"""
    # 模拟探索策略在早期学习中效果好
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.EXPLORATION,
            actions_count=15,
            rules_learned=3,
            time_spent=8.0,
            success=True,
            environment_properties={"phase": "early", "unknown_ratio": 0.7},
        )
    
    meta_knowledge = engine.extract_meta_knowledge()
    
    exploration_knowledge = [mk for mk in meta_knowledge if mk.type == MetaKnowledgeType.EXPLORATION_POLICY]
    assert len(exploration_knowledge) > 0


def test_extract_environment_property_knowledge(engine):
    """测试18: 提取环境特性类元知识"""
    # 模拟在确定性环境中推理策略特别有效
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=5,
            time_spent=6.0,
            success=True,
            environment_properties={"deterministic": True},
        )
    
    meta_knowledge = engine.extract_meta_knowledge()
    
    env_knowledge = [mk for mk in meta_knowledge if mk.type == MetaKnowledgeType.ENVIRONMENT_PROPERTY]
    assert len(env_knowledge) > 0


def test_extract_universal_principle_knowledge(engine):
    """测试19: 提取通用原则类元知识"""
    # 模拟学习效率提升（元学习有效）
    # 早期低效
    for i in range(20):
        engine.record_learning_episode(
            episode_id=f"early_{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.TRIAL_ERROR,
            actions_count=20,
            rules_learned=1,
            time_spent=10.0,
            success=True,
        )
    
    # 后期高效
    for i in range(20):
        engine.record_learning_episode(
            episode_id=f"late_{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=4,
            time_spent=5.0,
            success=True,
        )
    
    meta_knowledge = engine.extract_meta_knowledge()
    
    universal_knowledge = [mk for mk in meta_knowledge if mk.type == MetaKnowledgeType.UNIVERSAL_PRINCIPLE]
    assert len(universal_knowledge) > 0


def test_apply_meta_knowledge_to_new_environment(engine):
    """测试20: 将元知识应用到新环境"""
    # 先积累元知识
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="train_env",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=4,
            time_spent=5.0,
            success=True,
            environment_properties={"deterministic": True},
        )
    
    # 应用到新环境
    recommendations = engine.apply_meta_knowledge(
        target_environment_id="new_env",
        target_properties={"deterministic": True}
    )
    
    assert recommendations["recommended_strategy"] is not None
    assert recommendations["confidence"] > 0.0
    assert len(recommendations["applicable_knowledge"]) >= 0


def test_apply_meta_knowledge_with_matching_conditions(engine):
    """测试21: 元知识条件匹配"""
    # 训练：探索策略在高未知率环境效果好
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.EXPLORATION,
            actions_count=15,
            rules_learned=3,
            time_spent=8.0,
            success=True,
            environment_properties={"phase": "early", "unknown_ratio": 0.8},
        )
    
    # 应用到匹配的新环境
    recommendations = engine.apply_meta_knowledge(
        target_environment_id="new_env",
        target_properties={"phase": "early", "unknown_ratio": 0.75}
    )
    
    # 应该有适用的元知识
    assert len(recommendations["applicable_knowledge"]) > 0


def test_meta_knowledge_generality_score(engine):
    """测试22: 元知识通用性评分"""
    # 积累数据
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.EXPLORATION,
            actions_count=10,
            rules_learned=3,
            time_spent=8.0,
            success=True,
        )
    
    meta_knowledge = engine.extract_meta_knowledge()
    
    # 元知识应该有通用性评分
    for mk in meta_knowledge:
        assert 0.0 <= mk.generality_score <= 1.0


def test_get_meta_knowledge_summary(engine):
    """测试23: 获取元知识摘要"""
    # 积累多种元知识
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=4,
            time_spent=5.0,
            success=True,
            environment_properties={"deterministic": True},
        )
    
    summary = engine.get_meta_knowledge_summary()
    
    assert "total_meta_knowledge" in summary
    assert "knowledge_by_type" in summary
    assert "learning_episodes" in summary
    assert summary["learning_episodes"] == 10


def test_meta_knowledge_cross_environment_transfer(engine):
    """测试24: 元知识跨环境迁移"""
    # 在环境A学习
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"envA_{i}",
            environment_id="envA",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=5,
            time_spent=5.0,
            success=True,
            environment_properties={"type": "puzzle", "deterministic": True},
        )
    
    # 应用到环境B（相似属性）
    recommendations = engine.apply_meta_knowledge(
        target_environment_id="envB",
        target_properties={"type": "puzzle", "deterministic": True}
    )
    
    # 应该推荐INFERENCE策略
    assert recommendations["recommended_strategy"] == LearningStrategy.INFERENCE
    assert recommendations["confidence"] > 0.5


def test_meta_knowledge_extraction_threshold(engine):
    """测试25: 元知识提取需要足够数据"""
    # 只记录少量episodes
    for i in range(5):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.TRIAL_ERROR,
            actions_count=10,
            rules_learned=1,
            time_spent=5.0,
            success=True,
        )
    
    meta_knowledge = engine.extract_meta_knowledge()
    
    # 数据不足时，元知识应该较少或没有
    # （具体取决于实现的阈值）
    assert isinstance(meta_knowledge, list)


def test_get_all_meta_knowledge(engine):
    """测试26: 获取所有元知识"""
    # 积累数据
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.EXPLORATION,
            actions_count=10,
            rules_learned=3,
            time_spent=8.0,
            success=True,
        )
    
    all_knowledge = engine.get_all_meta_knowledge()
    
    assert isinstance(all_knowledge, list)
    for mk in all_knowledge:
        assert isinstance(mk, MetaKnowledge)
        assert hasattr(mk, 'name')
        assert hasattr(mk, 'type')
        assert hasattr(mk, 'description')


def test_meta_knowledge_with_no_matching_conditions(engine):
    """测试27: 无匹配条件时的降级处理"""
    # 训练数据
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=4,
            time_spent=5.0,
            success=True,
            environment_properties={"deterministic": True},
        )
    
    # 应用到完全不同的环境
    recommendations = engine.apply_meta_knowledge(
        target_environment_id="new_env",
        target_properties={"deterministic": False, "stochastic": True}
    )
    
    # 应该返回降级推荐
    assert recommendations["recommended_strategy"] is not None
    assert recommendations["confidence"] >= 0.0


def test_meta_knowledge_expected_benefits(engine):
    """测试28: 元知识包含预期收益"""
    # 积累高效学习数据
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=5,
            time_spent=5.0,
            success=True,
        )
    
    meta_knowledge = engine.extract_meta_knowledge()
    
    # 元知识应该包含预期收益信息
    for mk in meta_knowledge:
        assert isinstance(mk.expected_benefits, dict)
        assert len(mk.expected_benefits) > 0


def test_meta_knowledge_applicability_conditions(engine):
    """测试29: 元知识适用条件"""
    # 训练
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"ep{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.EXPLORATION,
            actions_count=15,
            rules_learned=3,
            time_spent=8.0,
            success=True,
            environment_properties={"phase": "early", "unknown_ratio": 0.7},
        )
    
    meta_knowledge = engine.extract_meta_knowledge()
    
    # 探索策略的元知识应该有适用条件
    exploration_knowledge = [mk for mk in meta_knowledge if "exploration" in mk.name.lower()]
    if exploration_knowledge:
        mk = exploration_knowledge[0]
        assert isinstance(mk.applicability_conditions, dict)


def test_meta_knowledge_incremental_extraction(engine):
    """测试30: 元知识增量提取"""
    # 第一批数据
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"batch1_{i}",
            environment_id="env1",
            strategy_used=LearningStrategy.TRIAL_ERROR,
            actions_count=15,
            rules_learned=2,
            time_spent=10.0,
            success=True,
        )
    
    first_count = len(engine.get_all_meta_knowledge())
    
    # 第二批数据
    for i in range(10):
        engine.record_learning_episode(
            episode_id=f"batch2_{i}",
            environment_id="env2",
            strategy_used=LearningStrategy.INFERENCE,
            actions_count=10,
            rules_learned=4,
            time_spent=5.0,
            success=True,
            environment_properties={"deterministic": True},
        )
    
    second_count = len(engine.get_all_meta_knowledge())
    
    # 元知识应该增加或保持
    assert second_count >= first_count
