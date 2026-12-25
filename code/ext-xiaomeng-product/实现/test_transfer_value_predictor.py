"""
测试 TransferValuePredictor (迁移价值预测器)

覆盖场景：
1. 基础预测（相似环境、高抽象概念→正预测）
2. 负面预测（不兼容环境→负预测）
3. 环境相似度影响
4. 概念抽象层次影响
5. 历史数据学习（update_from_actual）
6. 预测置信度（有历史vs无历史）
7. 负面指标警告
8. 预测解释可读性
9. 边界值处理（极端相似/不相似）
10. 预测准确性（与实际结果对比）
"""

import pytest
import math
from transfer_value_predictor import (
    TransferValuePredictor,
    TransferValuePrediction
)
from concept_graph import AbstractionLevel


# ==================== 测试夹具 ====================

@pytest.fixture
def predictor():
    """创建预测器"""
    return TransferValuePredictor()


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
        "child_concepts": ["c1", "c2", "c3", "c4", "c5"]
    }


@pytest.fixture
def low_level_concept():
    """低层次概念（L1特征）"""
    return {
        "concept_id": "concept_002",
        "name": "specific_state_value",
        "abstraction_level": AbstractionLevel.L1_FEATURE,
        "generality_score": 0.2,
        "child_concepts": []
    }


@pytest.fixture
def medium_level_concept():
    """中层次概念（L3策略）"""
    return {
        "concept_id": "concept_003",
        "name": "merge_similar_items",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.7,
        "child_concepts": ["c1", "c2"]
    }


# ==================== 测试1-8：基础功能 ====================

def test_01_high_level_similar_envs_positive_prediction(
    predictor, high_level_concept, discrete_env_features
):
    """测试1：高抽象概念+相似环境→正预测"""
    improvement, confidence, explanation = predictor.predict_transfer_value(
        concept=high_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.8,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features,
        historical_transfers=None
    )
    
    assert improvement > 0, f"应该预测正迁移，实际{improvement}"
    assert confidence > 0.5, f"置信度应该合理，实际{confidence}"
    assert "exploration_strategy" in explanation


def test_02_low_level_incompatible_envs_negative_prediction(
    predictor, low_level_concept, discrete_env_features, continuous_env_features
):
    """测试2：低抽象概念+不兼容环境→负预测"""
    # 离散→连续+精确控制（Phase E7失败案例）
    improvement, confidence, explanation = predictor.predict_transfer_value(
        concept=low_level_concept,
        source_env="memory",
        target_env="cartpole",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=continuous_env_features,
        historical_transfers=None
    )
    
    assert improvement < 0, f"应该预测负迁移，实际{improvement}"
    assert "⚠" in explanation or "警告" in explanation, "应该包含警告"


def test_03_environment_similarity_impact(predictor, medium_level_concept):
    """测试3：环境相似度影响预测"""
    same_env = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    different_env = {
        "state_space_type": "continuous",
        "action_space_type": "continuous",
        "state_dim": 4,
        "action_dim": 1,
        "is_deterministic": False,
        "requires_planning": False,
        "requires_precise_control": True,
        "temporal_dynamics": "highly_dynamic"
    }
    
    # 相同环境
    imp_same, conf_same, _ = predictor.predict_transfer_value(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=same_env,
        target_env_features=same_env
    )
    
    # 不同环境
    imp_diff, conf_diff, _ = predictor.predict_transfer_value(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=same_env,
        target_env_features=different_env
    )
    
    assert imp_same > imp_diff, "相似环境应该预测更好"


def test_04_abstraction_level_impact(predictor, discrete_env_features):
    """测试4：概念抽象层次影响预测"""
    l4_concept = {
        "concept_id": "l4",
        "name": "meta_concept",
        "abstraction_level": AbstractionLevel.L4_META,
        "generality_score": 0.8,
        "child_concepts": []
    }
    
    l1_concept = {
        "concept_id": "l1",
        "name": "low_concept",
        "abstraction_level": AbstractionLevel.L1_FEATURE,
        "generality_score": 0.3,
        "child_concepts": []
    }
    
    imp_l4, _, _ = predictor.predict_transfer_value(
        concept=l4_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    imp_l1, _, _ = predictor.predict_transfer_value(
        concept=l1_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    assert imp_l4 > imp_l1, "L4概念应该预测更好"


def test_05_learning_from_actual_results(predictor, medium_level_concept):
    """测试5：从实际结果学习"""
    # 初始预测历史为空
    assert len(predictor.prediction_history) == 0
    
    # 添加学习样本
    predictor.update_from_actual(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        predicted_value=0.3,
        actual_value=0.5
    )
    
    # 应该记录历史
    assert len(predictor.prediction_history) == 1
    assert predictor.prediction_history[0]["predicted"] == 0.3
    assert predictor.prediction_history[0]["actual"] == 0.5
    assert predictor.prediction_history[0]["error"] == 0.2


def test_06_confidence_with_history_vs_without(predictor, medium_level_concept, discrete_env_features):
    """测试6：有历史数据vs无历史数据的置信度"""
    # 无历史数据
    _, conf_no_hist, _ = predictor.predict_transfer_value(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features,
        historical_transfers=None
    )
    
    # 有充足历史数据
    history = [
        {
            "source_env": "env1",
            "target_env": "env2",
            "performance_change": 0.2,
            "abstraction_level": AbstractionLevel.L3_STRATEGY,
            "success": True
        }
        for _ in range(5)
    ]
    
    _, conf_with_hist, _ = predictor.predict_transfer_value(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features,
        historical_transfers=history
    )
    
    assert conf_with_hist > conf_no_hist, "有历史数据应该置信度更高"


def test_07_negative_indicators_warning(
    predictor, low_level_concept, discrete_env_features, continuous_env_features
):
    """测试7：负面指标警告"""
    # 离散→连续+精确控制+低抽象（负面模式）
    _, _, explanation = predictor.predict_transfer_value(
        concept=low_level_concept,
        source_env="memory",
        target_env="cartpole",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=continuous_env_features
    )
    
    # 应该有警告
    assert "⚠" in explanation or "警告" in explanation
    assert "负" in explanation or "下降" in explanation or "风险" in explanation


def test_08_explanation_readability(predictor, high_level_concept, discrete_env_features):
    """测试8：预测解释可读性"""
    _, _, explanation = predictor.predict_transfer_value(
        concept=high_level_concept,
        source_env="source",
        target_env="target",
        source_performance=0.8,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    # 解释应该详细
    assert len(explanation) > 100, "解释应该详细"
    assert "exploration_strategy" in explanation
    assert any(keyword in explanation for keyword in ["环境", "概念", "历史", "负面"]), \
        "应该包含关键因素"
    # 应该有可视化条形图
    assert "█" in explanation, "应该有可视化元素"


# ==================== 测试9-16：环境相似度详细测试 ====================

def test_09_same_state_space_high_similarity(predictor, high_level_concept):
    """测试9：相同状态空间→高相似度"""
    env = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    prediction = predictor.predict_full(
        concept=high_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=env,
        target_env_features=env
    )
    
    env_sim = prediction.prediction_factors["environment_similarity"]
    assert env_sim >= 0.9, f"相同环境应该高相似度，实际{env_sim}"


def test_10_continuous_to_discrete_acceptable(predictor, high_level_concept):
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
    
    improvement, _, _ = predictor.predict_transfer_value(
        concept=high_level_concept,
        source_env="cartpole",
        target_env="memory",
        source_performance=0.8,
        target_baseline=0.5,
        source_env_features=continuous_env,
        target_env_features=discrete_env
    )
    
    # 连续→离散应该正预测（高抽象概念）
    assert improvement > 0, f"连续→离散应该正预测，实际{improvement}"


def test_11_discrete_to_continuous_with_precise_control_negative(predictor, low_level_concept):
    """测试11：离散→连续+精确控制→负预测（Phase E7负面案例）"""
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
        "requires_precise_control": True,
        "temporal_dynamics": "dynamic"
    }
    
    prediction = predictor.predict_full(
        concept=low_level_concept,
        source_env="memory",
        target_env="cartpole",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env,
        target_env_features=continuous_precise_env
    )
    
    # 应该负预测
    assert prediction.expected_improvement < 0, "离散→连续+精确控制+低抽象应该负预测"
    # 负面指标得分应该低
    assert prediction.prediction_factors["negative_indicators"] < 0.7, \
        "应该检测到负面模式"


def test_12_state_dimension_similarity(predictor, medium_level_concept):
    """测试12：状态维度相似度"""
    env_10d = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    env_12d = env_10d.copy()
    env_12d["state_dim"] = 12
    
    env_100d = env_10d.copy()
    env_100d["state_dim"] = 100
    
    pred_similar = predictor.predict_full(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=env_10d,
        target_env_features=env_12d
    )
    
    pred_different = predictor.predict_full(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env3",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=env_10d,
        target_env_features=env_100d
    )
    
    sim_similar = pred_similar.prediction_factors["environment_similarity"]
    sim_different = pred_different.prediction_factors["environment_similarity"]
    
    assert sim_similar > sim_different, "相近维度应该更相似"


def test_13_temporal_dynamics_similarity(predictor, medium_level_concept):
    """测试13：时间动态相似度"""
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
    
    dynamic_env = static_env.copy()
    dynamic_env["temporal_dynamics"] = "dynamic"
    
    highly_dynamic_env = static_env.copy()
    highly_dynamic_env["temporal_dynamics"] = "highly_dynamic"
    
    pred_static = predictor.predict_full(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=static_env,
        target_env_features=dynamic_env
    )
    
    pred_highly = predictor.predict_full(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env3",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=static_env,
        target_env_features=highly_dynamic_env
    )
    
    # static→dynamic 比 static→highly_dynamic 更相似
    assert pred_static.expected_improvement > pred_highly.expected_improvement


def test_14_deterministic_vs_stochastic_similarity(predictor, medium_level_concept):
    """测试14：确定性vs随机性相似度"""
    deterministic_env = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    stochastic_env = deterministic_env.copy()
    stochastic_env["is_deterministic"] = False
    
    pred = predictor.predict_full(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=deterministic_env,
        target_env_features=stochastic_env
    )
    
    # 确定性差异应该降低相似度，但不是致命的
    env_sim = pred.prediction_factors["environment_similarity"]
    assert 0.5 < env_sim < 0.95, f"确定性差异应该适度影响，实际{env_sim}"


def test_15_action_space_type_mismatch(predictor, medium_level_concept):
    """测试15：动作空间类型不匹配"""
    discrete_action = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 10,
        "action_dim": 4,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    continuous_action = discrete_action.copy()
    continuous_action["action_space_type"] = "continuous"
    
    pred = predictor.predict_full(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_action,
        target_env_features=continuous_action
    )
    
    env_sim = pred.prediction_factors["environment_similarity"]
    assert env_sim < 0.95, "动作空间不匹配应该降低相似度"


def test_16_extreme_environment_difference(predictor, low_level_concept):
    """测试16：极端环境差异"""
    simple_discrete = {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "state_dim": 4,
        "action_dim": 2,
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }
    
    complex_continuous = {
        "state_space_type": "continuous",
        "action_space_type": "continuous",
        "state_dim": 100,
        "action_dim": 20,
        "is_deterministic": False,
        "requires_planning": True,
        "requires_precise_control": True,
        "temporal_dynamics": "highly_dynamic"
    }
    
    pred = predictor.predict_full(
        concept=low_level_concept,
        source_env="simple",
        target_env="complex",
        source_performance=0.6,
        target_baseline=0.4,
        source_env_features=simple_discrete,
        target_env_features=complex_continuous
    )
    
    # 极端差异+低抽象→强负预测
    assert pred.expected_improvement < -0.3, "极端差异应该强负预测"
    assert pred.prediction_factors["environment_similarity"] < 0.5


# ==================== 测试17-24：历史数据和预测准确性 ====================

def test_17_historical_data_influence(predictor, medium_level_concept, discrete_env_features):
    """测试17：历史数据影响预测"""
    # 正面历史
    positive_history = [
        {
            "source_env": "env1",
            "target_env": "env2",
            "performance_change": 0.3,
            "abstraction_level": AbstractionLevel.L3_STRATEGY,
            "success": True
        }
        for _ in range(5)
    ]
    
    # 负面历史
    negative_history = [
        {
            "source_env": "env1",
            "target_env": "env2",
            "performance_change": -0.3,
            "abstraction_level": AbstractionLevel.L3_STRATEGY,
            "success": False
        }
        for _ in range(5)
    ]
    
    imp_pos, _, _ = predictor.predict_transfer_value(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features,
        historical_transfers=positive_history
    )
    
    imp_neg, _, _ = predictor.predict_transfer_value(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features,
        historical_transfers=negative_history
    )
    
    assert imp_pos > imp_neg, "正面历史应该预测更好"


def test_18_recent_history_weighted_more(predictor, medium_level_concept, discrete_env_features):
    """测试18：近期历史权重更高"""
    # 历史：早期失败，近期成功
    history = []
    for i in range(10):
        history.append({
            "source_env": "env1",
            "target_env": "env2",
            "performance_change": 0.3 if i >= 5 else -0.2,
            "abstraction_level": AbstractionLevel.L3_STRATEGY,
            "success": i >= 5
        })
    
    pred = predictor.predict_full(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features,
        historical_transfers=history
    )
    
    # 近期成功多，应该偏正预测
    assert pred.expected_improvement > -0.1, "近期成功应该有更大影响"


def test_19_minimum_history_for_high_confidence(predictor, medium_level_concept, discrete_env_features):
    """测试19：最少历史数量才能高置信度"""
    # 只有1个历史样本
    few_history = [{
        "source_env": "env1",
        "target_env": "env2",
        "performance_change": 0.5,
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "success": True
    }]
    
    # 有5个历史样本
    many_history = few_history * 5
    
    _, conf_few, _ = predictor.predict_transfer_value(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features,
        historical_transfers=few_history
    )
    
    _, conf_many, _ = predictor.predict_transfer_value(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features,
        historical_transfers=many_history
    )
    
    assert conf_many > conf_few, "更多历史应该更高置信度"


def test_20_prediction_accuracy_tracking(predictor, medium_level_concept):
    """测试20：预测准确性追踪"""
    # 初始无历史
    assert predictor.get_prediction_accuracy()["count"] == 0
    
    # 添加几个预测记录
    predictor.update_from_actual(medium_level_concept, "env1", "env2", 0.3, 0.35)
    predictor.update_from_actual(medium_level_concept, "env1", "env2", 0.2, 0.15)
    predictor.update_from_actual(medium_level_concept, "env1", "env2", 0.4, 0.45)
    
    accuracy = predictor.get_prediction_accuracy()
    
    assert accuracy["count"] == 3
    assert accuracy["mae"] > 0, "应该有平均绝对误差"
    assert accuracy["rmse"] > 0, "应该有均方根误差"
    # MAE应该约为 (0.05 + 0.05 + 0.05) / 3 = 0.05
    assert 0.03 < accuracy["mae"] < 0.07


def test_21_generality_score_impact(predictor, discrete_env_features):
    """测试21：通用性分数影响"""
    high_gen = {
        "concept_id": "high_gen",
        "name": "universal",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.95,
        "child_concepts": ["c1", "c2", "c3", "c4", "c5"]
    }
    
    low_gen = {
        "concept_id": "low_gen",
        "name": "specific",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.15,
        "child_concepts": []
    }
    
    pred_high = predictor.predict_full(
        concept=high_gen,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    pred_low = predictor.predict_full(
        concept=low_gen,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    assert pred_high.prediction_factors["concept_generality"] > \
           pred_low.prediction_factors["concept_generality"]
    assert pred_high.expected_improvement > pred_low.expected_improvement


def test_22_child_concepts_cross_env_applicability(predictor, discrete_env_features):
    """测试22：子概念数量反映跨环境适用性"""
    many_children = {
        "concept_id": "many",
        "name": "widely_applicable",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.6,
        "child_concepts": ["c1", "c2", "c3", "c4", "c5", "c6"]
    }
    
    few_children = {
        "concept_id": "few",
        "name": "narrowly_applicable",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.6,
        "child_concepts": ["c1"]
    }
    
    pred_many = predictor.predict_full(
        concept=many_children,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    pred_few = predictor.predict_full(
        concept=few_children,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    # 更多子概念应该略微提升通用性
    assert pred_many.prediction_factors["concept_generality"] >= \
           pred_few.prediction_factors["concept_generality"]


def test_23_prediction_boundary_values(predictor, discrete_env_features):
    """测试23：预测值边界测试"""
    # 极好情况：高抽象+高通用性+相同环境
    best_concept = {
        "concept_id": "best",
        "name": "perfect_concept",
        "abstraction_level": AbstractionLevel.L4_META,
        "generality_score": 1.0,
        "child_concepts": ["c1", "c2", "c3", "c4", "c5"]
    }
    
    # 极差情况：低抽象+低通用性
    worst_concept = {
        "concept_id": "worst",
        "name": "terrible_concept",
        "abstraction_level": AbstractionLevel.L0_RAW,
        "generality_score": 0.0,
        "child_concepts": []
    }
    
    imp_best, _, _ = predictor.predict_transfer_value(
        concept=best_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.9,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    imp_worst, _, _ = predictor.predict_transfer_value(
        concept=worst_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.9,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    # 预测值应该在[-1, 1]范围内
    assert -1 <= imp_best <= 1, f"预测值应该在范围内，实际{imp_best}"
    assert -1 <= imp_worst <= 1, f"预测值应该在范围内，实际{imp_worst}"
    assert imp_best > imp_worst, "好概念应该预测更好"


def test_24_full_prediction_object_structure(predictor, medium_level_concept, discrete_env_features):
    """测试24：完整预测对象结构"""
    prediction = predictor.predict_full(
        concept=medium_level_concept,
        source_env="env1",
        target_env="env2",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=discrete_env_features,
        target_env_features=discrete_env_features
    )
    
    # 检查所有字段
    assert isinstance(prediction, TransferValuePrediction)
    assert isinstance(prediction.expected_improvement, float)
    assert isinstance(prediction.confidence, float)
    assert isinstance(prediction.explanation, str)
    assert isinstance(prediction.prediction_factors, dict)
    
    # 检查因素
    factors = prediction.prediction_factors
    assert "environment_similarity" in factors
    assert "concept_generality" in factors
    assert "historical_data" in factors
    assert "negative_indicators" in factors
    
    # 所有因素应该在[0, 1]范围
    for key, value in factors.items():
        assert 0 <= value <= 1, f"{key}应该在[0,1]范围，实际{value}"


# ==================== 运行测试 ====================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
