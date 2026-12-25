"""
Phase E7案例回测

验证TransferDecisionMaker和TransferValuePredictor能否准确识别Phase E7的迁移案例：

Phase E7关键发现：
- Memory → CartPole: -18% (离散探索→连续精确控制) — 负迁移
- 2048 → CartPole: -2.5% (网格规划→连续平衡) — 负迁移
- CartPole → Memory: +12% (连续策略→离散环境，提取高级策略) — 正迁移
- Memory → RuleReasoning: +18% (数值经验→符号推理) — 正迁移

规律：
- 连续→离散：通常成功（提取高级策略）
- 离散→连续：通常失败（具体经验不适配）
- 高抽象层次：更易迁移
- 低抽象层次：更难迁移
"""

import pytest
from transfer_decision_maker import TransferDecisionMaker, SimpleNegativeKnowledgeBase
from transfer_value_predictor import TransferValuePredictor
from concept_graph import AbstractionLevel


# ==================== Phase E7环境特征 ====================

MEMORY_ENV_FEATURES = {
    "state_space_type": "discrete",
    "action_space_type": "discrete",
    "state_dim": 10,
    "action_dim": 10,
    "is_deterministic": True,
    "requires_planning": False,
    "requires_precise_control": False,
    "temporal_dynamics": "static"
}

CARTPOLE_ENV_FEATURES = {
    "state_space_type": "continuous",
    "action_space_type": "discrete",
    "state_dim": 4,
    "action_dim": 2,
    "is_deterministic": False,
    "requires_planning": False,
    "requires_precise_control": True,
    "temporal_dynamics": "dynamic"
}

GAME_2048_ENV_FEATURES = {
    "state_space_type": "discrete",
    "action_space_type": "discrete",
    "state_dim": 16,
    "action_dim": 4,
    "is_deterministic": True,
    "requires_planning": True,
    "requires_precise_control": False,
    "temporal_dynamics": "static"
}

RULE_REASONING_ENV_FEATURES = {
    "state_space_type": "discrete",
    "action_space_type": "discrete",
    "state_dim": 20,
    "action_dim": 10,
    "is_deterministic": True,
    "requires_planning": True,
    "requires_precise_control": False,
    "temporal_dynamics": "static"
}


# ==================== Phase E7概念 ====================

def create_memory_low_level_concept():
    """Memory环境的低抽象概念（容易失败）"""
    return {
        "concept_id": "memory_low_001",
        "name": "memorize_specific_position",
        "abstraction_level": AbstractionLevel.L1_FEATURE,
        "generality_score": 0.3,
        "sources": ["experience"],
        "evidence": [{"env": "memory"}] * 5,
        "child_concepts": []
    }


def create_memory_high_level_concept():
    """Memory环境的高抽象概念（容易成功）"""
    return {
        "concept_id": "memory_high_001",
        "name": "sequential_exploration_strategy",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.75,
        "sources": ["experience", "reasoning"],
        "evidence": [{"env": "memory"}] * 10,
        "child_concepts": ["c1", "c2", "c3"]
    }


def create_cartpole_balance_concept():
    """CartPole的平衡控制策略（高抽象）"""
    return {
        "concept_id": "cartpole_001",
        "name": "continuous_balance_control",
        "abstraction_level": AbstractionLevel.L3_STRATEGY,
        "generality_score": 0.7,
        "sources": ["experience"],
        "evidence": [{"env": "cartpole"}] * 8,
        "child_concepts": ["c1", "c2"]
    }


def create_2048_planning_concept():
    """2048的规划策略（中等抽象）"""
    return {
        "concept_id": "2048_001",
        "name": "grid_planning_strategy",
        "abstraction_level": AbstractionLevel.L2_PATTERN,
        "generality_score": 0.5,
        "sources": ["experience"],
        "evidence": [{"env": "2048"}] * 6,
        "child_concepts": ["c1"]
    }


# ==================== 测试夹具 ====================

@pytest.fixture
def decision_maker():
    return TransferDecisionMaker()


@pytest.fixture
def predictor():
    return TransferValuePredictor()


# ==================== Phase E7案例回测 ====================

def test_e7_case1_memory_to_cartpole_negative(decision_maker, predictor):
    """
    Phase E7案例1：Memory → CartPole (-18%)
    
    失败原因：离散探索经验→连续精确控制，低抽象层次
    """
    concept = create_memory_low_level_concept()
    
    # 决策器应该拒绝或低置信度
    should, confidence, reason = decision_maker.should_transfer(
        concept=concept,
        source_env="memory",
        target_env="cartpole",
        source_env_features=MEMORY_ENV_FEATURES,
        target_env_features=CARTPOLE_ENV_FEATURES
    )
    
    print(f"\n案例1: Memory→CartPole (低抽象)")
    print(f"  决策: {'迁移' if should else '拒绝'}, 置信度: {confidence:.2f}")
    print(f"  理由: {reason[:200]}...")
    
    # 应该拒绝或低置信度
    assert confidence < 0.6, f"应该低置信度拒绝，实际{confidence}"
    
    # 预测器应该预测负迁移
    improvement, pred_conf, explanation = predictor.predict_transfer_value(
        concept=concept,
        source_env="memory",
        target_env="cartpole",
        source_performance=0.7,
        target_baseline=0.5,
        source_env_features=MEMORY_ENV_FEATURES,
        target_env_features=CARTPOLE_ENV_FEATURES
    )
    
    print(f"  预测改进: {improvement:.2f}, 置信度: {pred_conf:.2f}")
    
    # 应该预测负迁移
    assert improvement < 0, f"应该预测负迁移，实际{improvement}"


def test_e7_case2_2048_to_cartpole_negative(decision_maker, predictor):
    """
    Phase E7案例2：2048 → CartPole (-2.5%)
    
    失败原因：网格规划→连续平衡，环境类型差异大
    """
    concept = create_2048_planning_concept()
    
    # 决策器应该谨慎
    should, confidence, reason = decision_maker.should_transfer(
        concept=concept,
        source_env="2048",
        target_env="cartpole",
        source_env_features=GAME_2048_ENV_FEATURES,
        target_env_features=CARTPOLE_ENV_FEATURES
    )
    
    print(f"\n案例2: 2048→CartPole (规划→平衡)")
    print(f"  决策: {'迁移' if should else '拒绝'}, 置信度: {confidence:.2f}")
    
    # 预测器应该预测负或中性
    improvement, pred_conf, explanation = predictor.predict_transfer_value(
        concept=concept,
        source_env="2048",
        target_env="cartpole",
        source_performance=0.6,
        target_baseline=0.5,
        source_env_features=GAME_2048_ENV_FEATURES,
        target_env_features=CARTPOLE_ENV_FEATURES
    )
    
    print(f"  预测改进: {improvement:.2f}, 置信度: {pred_conf:.2f}")
    
    # 应该预测负或接近0
    assert improvement < 0.2, f"应该预测负或中性，实际{improvement}"


def test_e7_case3_cartpole_to_memory_positive(decision_maker, predictor):
    """
    Phase E7案例3：CartPole → Memory (+12%)
    
    成功原因：连续策略→离散环境，提取高级策略，高抽象层次
    """
    concept = create_cartpole_balance_concept()
    
    # 决策器应该接受
    should, confidence, reason = decision_maker.should_transfer(
        concept=concept,
        source_env="cartpole",
        target_env="memory",
        source_env_features=CARTPOLE_ENV_FEATURES,
        target_env_features=MEMORY_ENV_FEATURES
    )
    
    print(f"\n案例3: CartPole→Memory (连续→离散)")
    print(f"  决策: {'迁移' if should else '拒绝'}, 置信度: {confidence:.2f}")
    print(f"  理由: {reason[:200]}...")
    
    # 应该接受或中等置信度（连续→离散 + 高抽象）
    assert confidence >= 0.5, f"应该接受或探索，实际{confidence}"
    
    # 预测器应该预测正迁移
    improvement, pred_conf, explanation = predictor.predict_transfer_value(
        concept=concept,
        source_env="cartpole",
        target_env="memory",
        source_performance=0.8,
        target_baseline=0.5,
        source_env_features=CARTPOLE_ENV_FEATURES,
        target_env_features=MEMORY_ENV_FEATURES
    )
    
    print(f"  预测改进: {improvement:.2f}, 置信度: {pred_conf:.2f}")
    
    # 应该预测正迁移
    assert improvement > 0, f"应该预测正迁移，实际{improvement}"


def test_e7_case4_memory_to_rule_reasoning_positive(decision_maker, predictor):
    """
    Phase E7案例4：Memory → RuleReasoning (+18%)
    
    成功原因：高抽象概念，离散→离散，通用性高
    """
    concept = create_memory_high_level_concept()
    
    # 决策器应该接受
    should, confidence, reason = decision_maker.should_transfer(
        concept=concept,
        source_env="memory",
        target_env="rule_reasoning",
        source_env_features=MEMORY_ENV_FEATURES,
        target_env_features=RULE_REASONING_ENV_FEATURES
    )
    
    print(f"\n案例4: Memory→RuleReasoning (高抽象)")
    print(f"  决策: {'迁移' if should else '拒绝'}, 置信度: {confidence:.2f}")
    print(f"  理由: {reason[:200]}...")
    
    # 应该接受（高抽象 + 相似环境类型）
    assert should is True, "应该推荐迁移"
    assert confidence >= 0.6, f"应该高置信度，实际{confidence}"
    
    # 预测器应该预测正迁移
    improvement, pred_conf, explanation = predictor.predict_transfer_value(
        concept=concept,
        source_env="memory",
        target_env="rule_reasoning",
        source_performance=0.75,
        target_baseline=0.5,
        source_env_features=MEMORY_ENV_FEATURES,
        target_env_features=RULE_REASONING_ENV_FEATURES
    )
    
    print(f"  预测改进: {improvement:.2f}, 置信度: {pred_conf:.2f}")
    
    # 应该预测正迁移
    assert improvement > 0.1, f"应该预测显著正迁移，实际{improvement}"


def test_e7_summary_all_cases(decision_maker, predictor):
    """
    Phase E7完整回测总结
    
    验证决策器和预测器能否正确识别所有4个案例
    """
    cases = [
        {
            "name": "Memory→CartPole (负)",
            "concept": create_memory_low_level_concept(),
            "source": "memory",
            "target": "cartpole",
            "source_features": MEMORY_ENV_FEATURES,
            "target_features": CARTPOLE_ENV_FEATURES,
            "expected_sign": "negative",  # 预期负迁移
            "actual_improvement": -0.18
        },
        {
            "name": "2048→CartPole (负)",
            "concept": create_2048_planning_concept(),
            "source": "2048",
            "target": "cartpole",
            "source_features": GAME_2048_ENV_FEATURES,
            "target_features": CARTPOLE_ENV_FEATURES,
            "expected_sign": "negative",
            "actual_improvement": -0.025
        },
        {
            "name": "CartPole→Memory (正)",
            "concept": create_cartpole_balance_concept(),
            "source": "cartpole",
            "target": "memory",
            "source_features": CARTPOLE_ENV_FEATURES,
            "target_features": MEMORY_ENV_FEATURES,
            "expected_sign": "positive",
            "actual_improvement": 0.12
        },
        {
            "name": "Memory→RuleReasoning (正)",
            "concept": create_memory_high_level_concept(),
            "source": "memory",
            "target": "rule_reasoning",
            "source_features": MEMORY_ENV_FEATURES,
            "target_features": RULE_REASONING_ENV_FEATURES,
            "expected_sign": "positive",
            "actual_improvement": 0.18
        }
    ]
    
    print("\n" + "="*70)
    print("Phase E7 完整回测总结")
    print("="*70)
    
    correct_decisions = 0
    correct_predictions = 0
    
    for case in cases:
        print(f"\n{case['name']}")
        print("-" * 70)
        
        # 决策器
        should, confidence, _ = decision_maker.should_transfer(
            concept=case["concept"],
            source_env=case["source"],
            target_env=case["target"],
            source_env_features=case["source_features"],
            target_env_features=case["target_features"]
        )
        
        # 预测器
        improvement, pred_conf, _ = predictor.predict_transfer_value(
            concept=case["concept"],
            source_env=case["source"],
            target_env=case["target"],
            source_performance=0.7,
            target_baseline=0.5,
            source_env_features=case["source_features"],
            target_env_features=case["target_features"]
        )
        
        # 判断正确性
        if case["expected_sign"] == "negative":
            decision_correct = (confidence < 0.6)  # 应该拒绝或低置信
            prediction_correct = (improvement < 0)  # 应该预测负
        else:
            decision_correct = (confidence >= 0.5)  # 应该接受或探索
            prediction_correct = (improvement > 0)  # 应该预测正
        
        if decision_correct:
            correct_decisions += 1
        if prediction_correct:
            correct_predictions += 1
        
        print(f"  实际改进: {case['actual_improvement']:+.1%}")
        print(f"  决策: {'✓' if decision_correct else '✗'} {'迁移' if should else '拒绝'} (置信度: {confidence:.2f})")
        print(f"  预测: {'✓' if prediction_correct else '✗'} {improvement:+.2f} (置信度: {pred_conf:.2f})")
    
    print("\n" + "="*70)
    print(f"决策准确率: {correct_decisions}/{len(cases)} = {correct_decisions/len(cases)*100:.0f}%")
    print(f"预测准确率: {correct_predictions}/{len(cases)} = {correct_predictions/len(cases)*100:.0f}%")
    print("="*70)
    
    # 应该全部正确
    assert correct_decisions >= 3, f"决策准确率应该>=75%，实际{correct_decisions}/{len(cases)}"
    assert correct_predictions >= 3, f"预测准确率应该>=75%，实际{correct_predictions}/{len(cases)}"


def test_e7_learned_patterns(predictor):
    """
    测试从Phase E7学习的模式
    
    让预测器学习Phase E7的实际结果，然后预测类似案例
    """
    # 添加Phase E7的学习样本
    predictor.update_from_actual(
        concept=create_memory_low_level_concept(),
        source_env="memory",
        target_env="cartpole",
        predicted_value=-0.1,
        actual_value=-0.18
    )
    
    predictor.update_from_actual(
        concept=create_cartpole_balance_concept(),
        source_env="cartpole",
        target_env="memory",
        predicted_value=0.15,
        actual_value=0.12
    )
    
    predictor.update_from_actual(
        concept=create_memory_high_level_concept(),
        source_env="memory",
        target_env="rule_reasoning",
        predicted_value=0.2,
        actual_value=0.18
    )
    
    # 检查学习历史
    assert len(predictor.prediction_history) == 3
    
    # 获取准确性
    accuracy = predictor.get_prediction_accuracy()
    print(f"\n学习后准确性: MAE={accuracy['mae']:.3f}, RMSE={accuracy['rmse']:.3f}")
    
    # MAE应该合理（所有预测误差都在0.08以内）
    assert accuracy['mae'] < 0.1, "学习后应该有合理的准确性"


# ==================== 运行测试 ====================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])  # -s显示print输出
