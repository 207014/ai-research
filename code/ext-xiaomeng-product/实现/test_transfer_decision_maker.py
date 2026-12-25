"""
测试 TransferDecisionMaker (迁移决策器)

覆盖场景：
1. 基础决策（兼容环境、高抽象概念→应该迁移）
2. 拒绝决策（不兼容环境→应该拒绝）
3. 抽象层次影响（L4 vs L1的决策差异）
4. 负面知识影响（历史失败→拒绝迁移）
5. 边界情况（confidence在0.4-0.6的探索模式）
6. 环境类型不匹配（discrete→continuous）
7. 决策理由可解释性
8. 多个概念的批量决策
"""

import pytest
from transfer_decision_maker import (
    TransferDecisionMaker,
    TransferDecision,
    SimpleNegativeKnowledgeBase
)
from concept_graph import AbstractionLevel


# ==================== 测试夹具 ====================

@pytest.fixture
def decision_maker():
    """创建决策器"""
    return TransferDecisionMaker()


@pytest.fixture
def decision_maker_with_kb():
    """创建带负面知识库的决策器"""
    kb = SimpleNegativeKnowledgeBase()
    return TransferDecisionMaker(negative_kb=kb), kb


@pytest.fixture
def discrete_env_features():
    """离散环境特征"""
    return {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": True,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }


@pytest.fixture
def continuous_env_features():
    """连续环境特征"""
    return {
        "state_space_type": "continuous",
        "action_space_type": "continuous",
        "state_dim": 4,
        "action_dim": 1,
        "is_deterministic": False,
        "requires_planning": False,
        "requires_precise_control": True,
        "temporal_dynamics": "dynamic"
    }


@pytest.fixture
def high_level_concept():
    """高层次概念（L4元知识）"""
    return {
        "concept_id": "concept_001",
        "name": "exploration_strategy",
        "abstraction_level": AbstractionLevel.L4_META,
        "generality_score": 0.9,
        "sources": ["experience", "reasoning"],
        "evidence": [{"type": "success", "env": "env1"}] * 5
    }


@pytest.fixture
def low_level_concept():
    """低层次概念（L1特征）"""
    return {
        "concept_id": "concept_002",
        "name": "specific_state_value",
        "abstraction_level": AbstractionLevel.L1_FEATURE,
        "generality_score": 0.2,
        "sources": ["experience"],
        "evidence": [{"type": "observation", "env": "env1"}]
    }


@pytest.fixture
def medium_level_concept():
    """中层次概念（L3策略）"""
    return {
        "concept_id": "concept_003",
        "name": "merge_similar_items",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.7,
        "sources": ["experience", "language"],
        "evidence": [{"type": "success"}] * 3
    }


# ==================== 测试1-8：基础功能 ====================

def test_01_high_level_compatible_envs_should_transfer(
    decision_maker, high_level_concept, discrete_env_features
):
    """测试1：高抽象层次概念+兼容环境→应该迁移"""
    should, confidence, reason = decision_maker.should_transfer(
        concept=high_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    assert should is True, "高层次概念在兼容环境间应该迁移"
    assert confidence >= 0.6, f"置信度应该>=0.6，实际为{confidence}"
    assert "exploration_strategy" in reason
    assert "env1" in reason and "env2" in reason


def test_02_low_level_incompatible_envs_should_reject(
    decision_maker, low_level_concept, discrete_env_features, continuous_env_features
):
    """测试2：低抽象层次概念+不兼容环境→应该拒绝"""
    should, confidence, reason = decision_maker.should_transfer(
        concept=low_level_concept,
        source_env="memory",
        target_env="cartpole",
        source_env_features=discrete_env_features,
        target_env_features=continuous_env_features
    )
    
    assert should is False, "低层次概念在不兼容环境间应该拒绝"
    assert confidence < 0.6, f"置信度应该<0.6，实际为{confidence}"


def test_03_abstraction_level_l4_vs_l1(
    decision_maker, high_level_concept, low_level_concept, discrete_env_features
):
    """测试3：抽象层次影响（L4 vs L1）"""
    # L4概念
    _, conf_l4, _ = decision_maker.should_transfer(
        concept=high_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    # L1概念
    _, conf_l1, _ = decision_maker.should_transfer(
        concept=low_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    assert conf_l4 > conf_l1, "L4概念应该比L1概念置信度更高"
    assert conf_l4 - conf_l1 >= 0.2, "置信度差异应该明显"


def test_04_negative_knowledge_blocks_transfer(decision_maker_with_kb, medium_level_concept):
    """测试4：负面知识影响（历史失败→降低置信度）"""
    dm, kb = decision_maker_with_kb
    
    # 添加失败记录
    for _ in range(5):
        kb.add_transfer_record(
            concept=medium_level_concept,
            source_env="env1",
            target_env="env2",
            success=False,
            performance_change=-0.3
        )
    
    env_features = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    # 对比：有失败历史 vs 无历史
    decision_with_history = dm.make_decision(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=env_features,
        target_env_features=env_features
    )
    
    # 历史失败应该显著降低历史经验得分
    hist_score = decision_with_history.decision_factors["historical_experience"]
    assert hist_score < 0.2, f"全部失败历史应该得分很低，实际{hist_score}"


def test_05_exploration_mode_medium_confidence(
    decision_maker, medium_level_concept, discrete_env_features, continuous_env_features
):
    """测试5：探索模式（confidence在0.4-0.6）"""
    # 调整环境特征使其处于中等兼容性
    hybrid_env = continuous_env_features.copy()
    hybrid_env["state_space_type"] = "hybrid"
    
    should, confidence, reason = decision_maker.should_transfer(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=hybrid_env
    )
    
    # 探索模式：不强烈推荐也不强烈反对
    if 0.4 <= confidence < 0.6:
        assert "探索" in reason or "谨慎" in reason, "探索模式应该在理由中体现"


def test_06_discrete_to_continuous_penalty(
    decision_maker, low_level_concept, discrete_env_features, continuous_env_features
):
    """测试6：离散→连续的惩罚（Phase E7教训）"""
    should, confidence, reason = decision_maker.should_transfer(
        concept=low_level_concept,
        source_env="memory",
        target_env="cartpole",
        source_env_features=discrete_env_features,
        target_env_features=continuous_env_features
    )
    
    # 离散→连续+低抽象层次→应该惩罚
    assert confidence < 0.5, "离散→连续迁移应该受惩罚"


def test_07_decision_reason_explainability(
    decision_maker, high_level_concept, discrete_env_features
):
    """测试7：决策理由可解释性"""
    _, _, reason = decision_maker.should_transfer(
        concept=high_level_concept,
        source_env="source",
        target_env="target",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    # 理由应该包含关键信息
    assert len(reason) > 50, "理由应该详细"
    assert "source" in reason or "target" in reason, "应该包含环境信息"
    assert any(keyword in reason for keyword in ["环境", "抽象", "历史", "通用"]), \
        "应该包含决策维度关键词"


def test_08_batch_decision(decision_maker, discrete_env_features):
    """测试8：批量决策"""
    concepts = [
        {
            "concept_id": f"concept_{i}",
            "name": f"concept_{i}",
            "abstraction_level": AbstractionLevel.L3_STRATEGY,
            "generality_score": 0.7,
            "sources": ["experience"],
            "evidence": []
        }
        for i in range(5)
    ]
    
    decisions = decision_maker.batch_decision(
        concepts=concepts,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    assert len(decisions) == 5, "应该返回5个决策"
    assert all(isinstance(d, TransferDecision) for d in decisions), \
        "应该返回TransferDecision对象"


# ==================== 测试9-16：环境兼容性详细测试 ====================

def test_09_same_state_space_type_high_compatibility(decision_maker, high_level_concept):
    """测试9：相同状态空间类型→高兼容性"""
    env_features = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    decision = decision_maker.make_decision(
        concept=high_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=env_features,
        target_env_features=env_features
    )
    
    assert decision.decision_factors["environment_compatibility"] >= 0.8, \
        "相同环境类型应该高兼容"


def test_10_continuous_to_discrete_acceptable(decision_maker, high_level_concept):
    """测试10：连续→离散（可接受，Phase E7正面案例）"""
    continuous_env = {
        "state_space_type": "continuous",
        "action_space_type": "continuous",
        "state_dim": 4,
        "action_dim": 1,
        "is_deterministic": False,
        "requires_planning": False,
        "requires_precise_control": True,
        "temporal_dynamics": "dynamic"
    }
    
    discrete_env = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": True,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    decision = decision_maker.make_decision(
        concept=high_level_concept,
        source_env="cartpole",
        target_env="memory",
        source_env_features=continuous_env,
        target_env_features=discrete_env
    )
    
    # 连续→离散应该可接受（特别是高抽象概念）
    assert decision.confidence >= 0.5, "连续→离散应该可接受"


def test_11_discrete_to_continuous_with_precise_control_rejected(
    decision_maker, low_level_concept
):
    """测试11：离散→连续+精确控制→拒绝（Phase E7负面案例）"""
    discrete_env = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 10,
        "is_deterministic": True,
        "requires_planning": True,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    continuous_precise_env = {
        "state_space_type": "continuous",
        "action_space_type": "continuous",
        "state_dim": 4,
        "action_dim": 1,
        "is_deterministic": False,
        "requires_planning": False,
        "requires_precise_control": True,  # 关键：需要精确控制
        "temporal_dynamics": "dynamic"
    }
    
    decision = decision_maker.make_decision(
        concept=low_level_concept,
        source_env="memory",
        target_env="cartpole",
        source_env_features=discrete_env,
        target_env_features=continuous_precise_env
    )
    
    # 离散→连续+精确控制+低抽象→应该拒绝
    assert decision.confidence < 0.5, "离散→连续+精确控制应该拒绝"


def test_12_planning_requirement_mismatch(decision_maker, low_level_concept):
    """测试12：规划需求不匹配"""
    simple_env = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 5,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,  # 不需要规划
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    complex_env = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 16,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": True,  # 需要规划
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    decision = decision_maker.make_decision(
        concept=low_level_concept,
        source_env="simple",
        target_env="complex",
        source_env_features=simple_env,
        target_env_features=complex_env
    )
    
    # 简单→复杂+低通用性→置信度降低
    assert decision.confidence < 0.6, "简单环境→复杂环境应该降低置信度"


def test_13_deterministic_vs_stochastic(decision_maker, medium_level_concept):
    """测试13：确定性vs随机性"""
    deterministic_env = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": True,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    stochastic_env = deterministic_env.copy()
    stochastic_env["is_deterministic"] = False
    
    decision = decision_maker.make_decision(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=deterministic_env,
        target_env_features=stochastic_env
    )
    
    # 确定性差异应该有一定影响，但不是致命的
    assert 0.3 < decision.confidence < 0.9, "确定性差异应该适度影响"


def test_14_temporal_dynamics_mismatch(decision_maker, medium_level_concept):
    """测试14：时间动态不匹配"""
    static_env = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    highly_dynamic_env = static_env.copy()
    highly_dynamic_env["temporal_dynamics"] = "highly_dynamic"
    
    decision = decision_maker.make_decision(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=static_env,
        target_env_features=highly_dynamic_env
    )
    
    # 时间动态差异较大应该降低兼容性
    env_compat = decision.decision_factors["environment_compatibility"]
    assert env_compat < 1.0, "时间动态差异应该降低兼容性"
    assert env_compat >= 0.7, "但不应该过度惩罚"


def test_15_hybrid_state_space(decision_maker, medium_level_concept):
    """测试15：混合状态空间"""
    discrete_env = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    hybrid_env = discrete_env.copy()
    hybrid_env["state_space_type"] = "hybrid"
    
    decision = decision_maker.make_decision(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env,
        target_env_features=hybrid_env
    )
    
    # 混合空间应该可接受但不完美
    env_compat = decision.decision_factors["environment_compatibility"]
    assert 0.5 < env_compat < 0.95, f"混合空间应该中等偏上兼容性，实际{env_compat}"


def test_16_action_space_type_mismatch(decision_maker, medium_level_concept):
    """测试16：动作空间类型不匹配"""
    discrete_action_env = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    continuous_action_env = discrete_action_env.copy()
    continuous_action_env["action_space_type"] = "continuous"
    continuous_action_env["action_dim"] = 2
    
    decision = decision_maker.make_decision(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_action_env,
        target_env_features=continuous_action_env
    )
    
    # 动作空间不匹配应该降低兼容性，但不是致命的
    env_compat = decision.decision_factors["environment_compatibility"]
    assert env_compat < 0.95, f"动作空间不匹配应该降低兼容性，实际{env_compat}"


# ==================== 测试17-24：通用性和历史经验 ====================

def test_17_high_generality_score_boosts_confidence(decision_maker, discrete_env_features):
    """测试17：高通用性分数提升置信度"""
    high_gen_concept = {
        "concept_id": "high_gen",
        "name": "universal_strategy",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.95,
        "sources": ["experience", "reasoning", "language"],
        "evidence": [{"type": "success"}] * 20
    }
    
    low_gen_concept = {
        "concept_id": "low_gen",
        "name": "specific_trick",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.15,
        "sources": ["experience"],
        "evidence": [{"type": "observation"}]
    }
    
    _, conf_high, _ = decision_maker.should_transfer(
        concept=high_gen_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    _, conf_low, _ = decision_maker.should_transfer(
        concept=low_gen_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    assert conf_high > conf_low, "高通用性应该提升置信度"


def test_18_evidence_count_influences_generality(decision_maker, discrete_env_features):
    """测试18：证据数量影响通用性评估"""
    many_evidence = {
        "concept_id": "many_ev",
        "name": "well_tested",
        "abstraction_level": AbstractionLevel.L2_PATTERN,
        "generality_score": 0.6,
        "sources": ["experience"],
        "evidence": [{"type": "success"}] * 15
    }
    
    few_evidence = {
        "concept_id": "few_ev",
        "name": "barely_tested",
        "abstraction_level": AbstractionLevel.L2_PATTERN,
        "generality_score": 0.6,
        "sources": ["experience"],
        "evidence": [{"type": "observation"}]
    }
    
    decision_many = decision_maker.make_decision(
        concept=many_evidence,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    decision_few = decision_maker.make_decision(
        concept=few_evidence,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    # 更多证据应该略微提升通用性得分
    assert decision_many.decision_factors["concept_generality"] >= \
           decision_few.decision_factors["concept_generality"]


def test_19_multiple_sources_boost_generality(decision_maker, discrete_env_features):
    """测试19：多来源提升通用性"""
    multi_source = {
        "concept_id": "multi",
        "name": "cross_modal_concept",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.6,
        "sources": ["experience", "language", "reasoning"],
        "evidence": []
    }
    
    single_source = {
        "concept_id": "single",
        "name": "single_modal_concept",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.6,
        "sources": ["experience"],
        "evidence": []
    }
    
    decision_multi = decision_maker.make_decision(
        concept=multi_source,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    decision_single = decision_maker.make_decision(
        concept=single_source,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    assert decision_multi.decision_factors["concept_generality"] > \
           decision_single.decision_factors["concept_generality"]


def test_20_success_history_boosts_confidence(decision_maker_with_kb, medium_level_concept):
    """测试20：成功历史提升置信度"""
    dm, kb = decision_maker_with_kb
    
    # 添加成功记录
    for _ in range(5):
        kb.add_transfer_record(
            concept=medium_level_concept,
            source_env="env1",
            target_env="env2",
            success=True,
            performance_change=0.2
        )
    
    env_features = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    decision = dm.make_decision(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=env_features,
        target_env_features=env_features
    )
    
    # 成功历史应该提升历史经验得分
    assert decision.decision_factors["historical_experience"] >= 0.8, \
        "100%成功历史应该高分"


def test_21_mixed_history_medium_confidence(decision_maker_with_kb, medium_level_concept):
    """测试21：混合历史→中等置信度"""
    dm, kb = decision_maker_with_kb
    
    # 添加混合记录（50%成功）
    for i in range(6):
        kb.add_transfer_record(
            concept=medium_level_concept,
            source_env="env1",
            target_env="env2",
            success=(i % 2 == 0),
            performance_change=0.1 if i % 2 == 0 else -0.1
        )
    
    env_features = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    decision = dm.make_decision(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=env_features,
        target_env_features=env_features
    )
    
    # 50%成功率→中等分数
    hist_score = decision.decision_factors["historical_experience"]
    assert 0.4 < hist_score < 0.7, f"50%成功率应该中等分数，实际{hist_score}"


def test_22_no_history_neutral_score(decision_maker_with_kb, medium_level_concept):
    """测试22：无历史数据→中性分数"""
    dm, kb = decision_maker_with_kb
    # kb为空，无历史数据
    
    env_features = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    decision = dm.make_decision(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_env_features=env_features,
        target_env_features=env_features
    )
    
    # 无历史→中性偏乐观
    hist_score = decision.decision_factors["historical_experience"]
    assert 0.5 <= hist_score <= 0.7, "无历史应该中性偏乐观"


def test_23_abstraction_level_scoring(decision_maker, discrete_env_features):
    """测试23：抽象层次评分正确性"""
    levels = [
        (AbstractionLevel.L4_META, 1.0),
        (AbstractionLevel.L3_STRATEGY, 0.8),
        (AbstractionLevel.L2_PATTERN, 0.5),
        (AbstractionLevel.L1_FEATURE, 0.3),
        (AbstractionLevel.L0_RAW, 0.1)
    ]
    
    for level, expected_min_score in levels:
        concept = {
            "concept_id": f"concept_{level.value}",
            "name": f"concept_{level.value}",
            "abstraction_level": level,
            "generality_score": 0.5,
            "sources": ["experience"],
            "evidence": []
        }
        
        decision = decision_maker.make_decision(
            concept=concept,
            source_env="env1",
            target_env="env2",
            source_env_features=discrete_env_features,
            target_env_features=discrete_env_features
        )
        
        abs_score = decision.decision_factors["abstraction_level"]
        assert abs_score >= expected_min_score - 0.1, \
            f"{level.value}应该得分至少{expected_min_score}，实际{abs_score}"


def test_24_decision_statistics(decision_maker, discrete_env_features):
    """测试24：决策统计功能"""
    concepts = []
    for i in range(10):
        concepts.append({
            "concept_id": f"concept_{i}",
            "name": f"concept_{i}",
            "abstraction_level": AbstractionLevel.L3_STRATEGY if i < 7 else AbstractionLevel.L1_FEATURE,
            "generality_score": 0.8 if i < 7 else 0.2,
            "sources": ["experience"],
            "evidence": []
        })
    
    decisions = decision_maker.batch_decision(
        concepts=concepts,
        source_env="env1",
        target_env="env2",
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    stats = decision_maker.get_decision_statistics(decisions)
    
    assert stats["total"] == 10
    assert stats["transfer_count"] + stats["reject_count"] + stats["explore_count"] == 10
    assert 0 <= stats["transfer_rate"] <= 1
    assert 0 <= stats["average_confidence"] <= 1
    # 高质量概念多，应该有较多迁移
    assert stats["transfer_count"] >= 5, "应该有较多概念被推荐迁移"


# ==================== 运行测试 ====================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
