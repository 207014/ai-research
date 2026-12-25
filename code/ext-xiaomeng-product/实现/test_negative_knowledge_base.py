"""
测试负面知识库（Negative Knowledge Base）

要求：至少20个测试，全面覆盖所有功能

测试分类：
1. 基础功能（记录、查询）
2. 反模式提取
3. 相似度计算
4. 风险预测
5. 失败推广
6. Phase E7验证
7. 持久化
8. 边界情况
"""

import pytest
import os
import json
import tempfile
from negative_knowledge_base import NegativeKnowledgeBase


# ==================== 测试数据准备 ====================

def create_low_level_concept():
    """创建低抽象层次概念（L1）"""
    return {
        "concept_id": "low_001",
        "name": "specific_action",
        "type": "action",
        "abstraction_level": 1,
        "generality_score": 0.3
    }


def create_high_level_concept():
    """创建高抽象层次概念（L3）"""
    return {
        "concept_id": "high_001",
        "name": "general_strategy",
        "type": "strategy",
        "abstraction_level": 3,
        "generality_score": 0.8
    }


def create_discrete_env_features():
    """创建离散环境特征"""
    return {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "is_deterministic": True,
        "requires_planning": False,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }


def create_continuous_precise_env_features():
    """创建连续+精确控制环境特征"""
    return {
        "state_space_type": "continuous",
        "action_space_type": "discrete",
        "is_deterministic": False,
        "requires_planning": False,
        "requires_precise_control": True,
        "temporal_dynamics": "dynamic"
    }


def create_planning_env_features():
    """创建规划环境特征"""
    return {
        "state_space_type": "discrete",
        "action_space_type": "discrete",
        "is_deterministic": True,
        "requires_planning": True,
        "requires_precise_control": False,
        "temporal_dynamics": "static"
    }


def create_reactive_env_features():
    """创建反应式环境特征"""
    return {
        "state_space_type": "continuous",
        "action_space_type": "discrete",
        "is_deterministic": False,
        "requires_planning": False,
        "requires_precise_control": True,
        "temporal_dynamics": "highly_dynamic"
    }


# ==================== 测试1-4: 基础功能 ====================

def test_1_initialization():
    """测试1：初始化"""
    kb = NegativeKnowledgeBase()
    
    assert kb.get_failure_count() == 0
    assert kb.get_anti_pattern_count() == 0


def test_2_record_single_failure():
    """测试2：记录单个失败案例"""
    kb = NegativeKnowledgeBase()
    
    concept = create_low_level_concept()
    source_features = create_discrete_env_features()
    target_features = create_continuous_precise_env_features()
    
    failure_id = kb.record_failure(
        concept=concept,
        source_env="env_a",
        target_env="env_b",
        source_env_features=source_features,
        target_env_features=target_features,
        performance_drop=0.15,
        reason="测试失败"
    )
    
    assert failure_id is not None
    assert len(failure_id) > 0
    assert kb.get_failure_count() == 1


def test_3_record_multiple_failures():
    """测试3：记录多个失败案例"""
    kb = NegativeKnowledgeBase()
    
    for i in range(5):
        kb.record_failure(
            concept=create_low_level_concept(),
            source_env="env_a",
            target_env="env_b",
            source_env_features=create_discrete_env_features(),
            target_env_features=create_continuous_precise_env_features(),
            performance_drop=0.1 + i * 0.02,
            reason=f"失败 {i}"
        )
    
    assert kb.get_failure_count() == 5


def test_4_query_empty_knowledge_base():
    """测试4：查询空知识库"""
    kb = NegativeKnowledgeBase()
    
    similar = kb.query_similar_failures(
        concept=create_low_level_concept(),
        source_env="env_a",
        target_env="env_b",
        source_env_features=create_discrete_env_features(),
        target_env_features=create_continuous_precise_env_features()
    )
    
    assert len(similar) == 0


# ==================== 测试5-8: 相似度计算 ====================

def test_5_concept_similarity_identical():
    """测试5：相同概念的相似度应该很高"""
    kb = NegativeKnowledgeBase()
    
    concept1 = create_low_level_concept()
    concept2 = create_low_level_concept()
    
    similarity = kb._compute_concept_similarity(concept1, concept2)
    
    assert similarity >= 0.8, f"相同概念相似度应该>=0.8，实际{similarity}"


def test_6_concept_similarity_different_levels():
    """测试6：不同抽象层次的概念相似度应该较低"""
    kb = NegativeKnowledgeBase()
    
    concept1 = create_low_level_concept()  # L1
    concept2 = create_high_level_concept()  # L3
    
    similarity = kb._compute_concept_similarity(concept1, concept2)
    
    assert similarity < 0.7, f"不同抽象层次相似度应该<0.7，实际{similarity}"


def test_7_env_similarity_identical():
    """测试7：相同环境的相似度应该为1.0"""
    kb = NegativeKnowledgeBase()
    
    env1 = create_discrete_env_features()
    env2 = create_discrete_env_features()
    
    similarity = kb._compute_env_similarity(env1, env2)
    
    assert similarity == 1.0, f"相同环境相似度应该=1.0，实际{similarity}"


def test_8_env_similarity_different():
    """测试8：不同环境的相似度应该较低"""
    kb = NegativeKnowledgeBase()
    
    env1 = create_discrete_env_features()
    env2 = create_continuous_precise_env_features()
    
    similarity = kb._compute_env_similarity(env1, env2)
    
    assert similarity < 0.5, f"不同环境相似度应该<0.5，实际{similarity}"


# ==================== 测试9-11: 查询相似失败 ====================

def test_9_query_similar_failures_exact_match():
    """测试9：查询完全匹配的失败案例"""
    kb = NegativeKnowledgeBase()
    
    # 记录失败
    concept = create_low_level_concept()
    source_features = create_discrete_env_features()
    target_features = create_continuous_precise_env_features()
    
    kb.record_failure(
        concept=concept,
        source_env="env_a",
        target_env="env_b",
        source_env_features=source_features,
        target_env_features=target_features,
        performance_drop=0.15,
        reason="测试"
    )
    
    # 查询相似失败
    similar = kb.query_similar_failures(
        concept=concept,
        source_env="env_a",
        target_env="env_b",
        source_env_features=source_features,
        target_env_features=target_features,
        similarity_threshold=0.7
    )
    
    assert len(similar) == 1
    assert similar[0]["similarity"] >= 0.9


def test_10_query_similar_failures_partial_match():
    """测试10：查询部分匹配的失败案例"""
    kb = NegativeKnowledgeBase()
    
    # 记录多个失败
    for i in range(3):
        kb.record_failure(
            concept=create_low_level_concept(),
            source_env="env_a",
            target_env="env_b",
            source_env_features=create_discrete_env_features(),
            target_env_features=create_continuous_precise_env_features(),
            performance_drop=0.1 + i * 0.02,
            reason=f"失败{i}"
        )
    
    # 添加一个不匹配的
    kb.record_failure(
        concept=create_high_level_concept(),
        source_env="env_x",
        target_env="env_y",
        source_env_features=create_planning_env_features(),
        target_env_features=create_reactive_env_features(),
        performance_drop=0.05,
        reason="不相关"
    )
    
    # 查询
    similar = kb.query_similar_failures(
        concept=create_low_level_concept(),
        source_env="env_a",
        target_env="env_b",
        source_env_features=create_discrete_env_features(),
        target_env_features=create_continuous_precise_env_features(),
        similarity_threshold=0.7
    )
    
    # 应该只匹配前3个
    assert len(similar) >= 3


def test_11_query_similar_failures_no_match():
    """测试11：查询无匹配的情况"""
    kb = NegativeKnowledgeBase()
    
    # 记录完全不同的失败
    kb.record_failure(
        concept=create_high_level_concept(),
        source_env="env_x",
        target_env="env_y",
        source_env_features=create_planning_env_features(),
        target_env_features=create_reactive_env_features(),
        performance_drop=0.05,
        reason="不相关"
    )
    
    # 查询完全不同的场景
    similar = kb.query_similar_failures(
        concept=create_low_level_concept(),
        source_env="env_a",
        target_env="env_b",
        source_env_features=create_discrete_env_features(),
        target_env_features=create_continuous_precise_env_features(),
        similarity_threshold=0.9  # 高阈值
    )
    
    assert len(similar) == 0


# ==================== 测试12-15: 反模式提取 ====================

def test_12_extract_anti_patterns_insufficient_data():
    """测试12：数据不足时不应提取反模式"""
    kb = NegativeKnowledgeBase()
    
    # 只记录1个失败（不满足min_occurrences=2）
    kb.record_failure(
        concept=create_low_level_concept(),
        source_env="env_a",
        target_env="env_b",
        source_env_features=create_discrete_env_features(),
        target_env_features=create_continuous_precise_env_features(),
        performance_drop=0.15,
        reason="测试"
    )
    
    patterns = kb.extract_anti_patterns(min_occurrences=2, min_avg_drop=0.10)
    
    assert len(patterns) == 0


def test_13_extract_discrete_to_continuous_pattern():
    """测试13：提取离散→连续反模式"""
    kb = NegativeKnowledgeBase()
    
    # 记录2个符合条件的失败
    for i in range(2):
        kb.record_failure(
            concept={
                "concept_id": f"c{i}",
                "name": f"action{i}",
                "type": "action",
                "abstraction_level": 1,  # L1
                "generality_score": 0.3
            },
            source_env="discrete_env",
            target_env="continuous_env",
            source_env_features=create_discrete_env_features(),
            target_env_features=create_continuous_precise_env_features(),
            performance_drop=0.15,
            reason="离散→连续失败"
        )
    
    patterns = kb.extract_anti_patterns(min_occurrences=2, min_avg_drop=0.10)
    
    # 应该至少有1个模式
    assert len(patterns) >= 1
    
    # 检查是否有离散→连续模式
    pattern_names = [p["name"] for p in patterns]
    assert "discrete_to_continuous_precise_control" in pattern_names


def test_14_extract_planning_to_reactive_pattern():
    """测试14：提取规划→反应式反模式"""
    kb = NegativeKnowledgeBase()
    
    # 记录2个符合条件的失败
    for i in range(2):
        kb.record_failure(
            concept={
                "concept_id": f"c{i}",
                "name": f"strategy{i}",
                "type": "strategy",
                "abstraction_level": 2,
                "generality_score": 0.4
            },
            source_env="planning_env",
            target_env="reactive_env",
            source_env_features=create_planning_env_features(),
            target_env_features=create_reactive_env_features(),
            performance_drop=0.08,
            reason="规划→反应式失败"
        )
    
    patterns = kb.extract_anti_patterns(min_occurrences=2, min_avg_drop=0.05)
    
    # 应该至少有1个模式
    assert len(patterns) >= 1
    
    # 检查是否有规划→反应式模式
    pattern_names = [p["name"] for p in patterns]
    assert "planning_to_reactive" in pattern_names


def test_15_extract_low_abstraction_mismatch_pattern():
    """测试15：提取低抽象+环境不匹配反模式"""
    kb = NegativeKnowledgeBase()
    
    # 记录2个低抽象+环境不匹配的失败
    for i in range(2):
        kb.record_failure(
            concept={
                "concept_id": f"c{i}",
                "name": f"low_concept{i}",
                "type": "action",
                "abstraction_level": 1,  # L1 - 低抽象
                "generality_score": 0.2
            },
            source_env="env_a",
            target_env="env_b",
            source_env_features=create_discrete_env_features(),
            target_env_features=create_continuous_precise_env_features(),  # 非常不同
            performance_drop=0.12,
            reason="低抽象+环境不匹配"
        )
    
    patterns = kb.extract_anti_patterns(min_occurrences=2, min_avg_drop=0.10)
    
    # 应该有低抽象不匹配模式
    pattern_names = [p["name"] for p in patterns]
    assert "low_abstraction_env_mismatch" in pattern_names


# ==================== 测试16-18: 风险预测 ====================

def test_16_predict_failure_risk_no_patterns():
    """测试16：无反模式时风险应该为0"""
    kb = NegativeKnowledgeBase()
    
    risk, matched = kb.predict_failure_risk(
        concept=create_low_level_concept(),
        source_env="env_a",
        target_env="env_b",
        source_env_features=create_discrete_env_features(),
        target_env_features=create_continuous_precise_env_features()
    )
    
    assert risk == 0.0
    assert len(matched) == 0


def test_17_predict_failure_risk_with_patterns():
    """测试17：有匹配反模式时应该返回风险"""
    kb = NegativeKnowledgeBase()
    
    # 记录失败并提取反模式
    for i in range(2):
        kb.record_failure(
            concept=create_low_level_concept(),
            source_env="discrete_env",
            target_env="continuous_env",
            source_env_features=create_discrete_env_features(),
            target_env_features=create_continuous_precise_env_features(),
            performance_drop=0.15,
            reason="测试"
        )
    
    kb.extract_anti_patterns(min_occurrences=2, min_avg_drop=0.10)
    
    # 预测相似场景的风险
    risk, matched = kb.predict_failure_risk(
        concept=create_low_level_concept(),
        source_env="discrete_env",
        target_env="continuous_env",
        source_env_features=create_discrete_env_features(),
        target_env_features=create_continuous_precise_env_features()
    )
    
    assert risk > 0.5, f"应该有较高风险，实际{risk}"
    assert len(matched) > 0


def test_18_predict_failure_risk_multiple_patterns():
    """测试18：匹配多个反模式时风险应该累加"""
    kb = NegativeKnowledgeBase()
    
    # 创建一个同时满足多个反模式的场景
    # 1. 离散→连续+精确控制
    # 2. 低抽象+环境不匹配
    
    for i in range(3):
        kb.record_failure(
            concept=create_low_level_concept(),
            source_env="env_a",
            target_env="env_b",
            source_env_features=create_discrete_env_features(),
            target_env_features=create_continuous_precise_env_features(),
            performance_drop=0.2,
            reason="多重问题"
        )
    
    kb.extract_anti_patterns(min_occurrences=2, min_avg_drop=0.10)
    
    risk, matched = kb.predict_failure_risk(
        concept=create_low_level_concept(),
        source_env="env_a",
        target_env="env_b",
        source_env_features=create_discrete_env_features(),
        target_env_features=create_continuous_precise_env_features()
    )
    
    # 应该匹配至少2个模式
    assert len(matched) >= 2
    # 风险应该较高
    assert risk > 0.7


# ==================== 测试19: 失败推广 ====================

def test_19_generalize_failure():
    """测试19：推广失败经验"""
    kb = NegativeKnowledgeBase()
    
    failure_id = kb.record_failure(
        concept=create_low_level_concept(),
        source_env="memory",
        target_env="cartpole",
        source_env_features=create_discrete_env_features(),
        target_env_features=create_continuous_precise_env_features(),
        performance_drop=0.18,
        reason="离散→连续失败"
    )
    
    # 获取失败案例
    failure_case = kb._failure_cases[0]
    
    # 推广
    generalized = kb.generalize_failure(failure_case)
    
    assert "source_pattern" in generalized
    assert "target_pattern" in generalized
    assert "concept_pattern" in generalized
    assert "confidence" in generalized
    
    # 检查模式内容
    assert generalized["source_pattern"]["state_space_type"] == "discrete"
    assert generalized["target_pattern"]["state_space_type"] == "continuous"
    assert generalized["concept_pattern"]["abstraction_level"] == 1


# ==================== 测试20-22: Phase E7验证 ====================

def test_20_phase_e7_initialization():
    """测试20：Phase E7数据初始化"""
    kb = NegativeKnowledgeBase()
    kb.initialize_with_phase_e7_data()
    
    # 应该有2个失败案例
    assert kb.get_failure_count() == 2
    
    # 应该有反模式
    assert kb.get_anti_pattern_count() >= 1


def test_21_phase_e7_memory_to_cartpole_prevention():
    """测试21：防止Memory→CartPole类似失败重演"""
    kb = NegativeKnowledgeBase()
    kb.initialize_with_phase_e7_data()
    
    # 测试类似Memory→CartPole的迁移
    risk, patterns = kb.predict_failure_risk(
        concept={
            "concept_id": "new_mem_concept",
            "name": "another_discrete_action",
            "type": "action",
            "abstraction_level": 1,
            "generality_score": 0.3
        },
        source_env="memory_like",
        target_env="cartpole_like",
        source_env_features={
            "state_space_type": "discrete",
            "action_space_type": "discrete",
            "requires_precise_control": False,
            "is_deterministic": True,
            "requires_planning": False,
            "temporal_dynamics": "static"
        },
        target_env_features={
            "state_space_type": "continuous",
            "action_space_type": "discrete",
            "requires_precise_control": True,
            "is_deterministic": False,
            "requires_planning": False,
            "temporal_dynamics": "dynamic"
        }
    )
    
    # 应该识别为高风险
    assert risk > 0.6, f"应该识别为高风险，实际风险={risk}"
    assert len(patterns) > 0
    assert "discrete_to_continuous_precise_control" in patterns


def test_22_phase_e7_query_similar_to_memory_cartpole():
    """测试22：查询类似Memory→CartPole的失败"""
    kb = NegativeKnowledgeBase()
    kb.initialize_with_phase_e7_data()
    
    # 查询类似失败
    similar = kb.query_similar_failures(
        concept={
            "concept_id": "test",
            "name": "test_action",
            "type": "action",
            "abstraction_level": 1,
            "generality_score": 0.3
        },
        source_env="memory",
        target_env="cartpole",
        source_env_features={
            "state_space_type": "discrete",
            "action_space_type": "discrete",
            "requires_precise_control": False,
            "is_deterministic": True,
            "requires_planning": False,
            "temporal_dynamics": "static"
        },
        target_env_features={
            "state_space_type": "continuous",
            "action_space_type": "discrete",
            "requires_precise_control": True,
            "is_deterministic": False,
            "requires_planning": False,
            "temporal_dynamics": "dynamic"
        },
        similarity_threshold=0.7
    )
    
    # 应该找到Memory→CartPole的失败案例
    assert len(similar) >= 1
    assert similar[0]["performance_drop"] == 0.18


# ==================== 测试23-25: 持久化 ====================

def test_23_save_and_load():
    """测试23：保存和加载"""
    kb = NegativeKnowledgeBase()
    kb.initialize_with_phase_e7_data()
    
    # 保存
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        temp_path = f.name
    
    try:
        kb.save(temp_path)
        
        # 验证文件存在
        assert os.path.exists(temp_path)
        
        # 加载到新实例
        kb2 = NegativeKnowledgeBase()
        kb2.load(temp_path)
        
        # 验证数据一致
        assert kb2.get_failure_count() == kb.get_failure_count()
        assert kb2.get_anti_pattern_count() == kb.get_anti_pattern_count()
    
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def test_24_save_with_storage_path():
    """测试24：使用初始化时指定的路径保存"""
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        temp_path = f.name
    
    try:
        kb = NegativeKnowledgeBase(storage_path=temp_path)
        kb.initialize_with_phase_e7_data()
        
        # 使用默认路径保存
        kb.save()
        
        # 验证文件存在
        assert os.path.exists(temp_path)
        
        # 加载验证
        kb2 = NegativeKnowledgeBase(storage_path=temp_path)
        kb2.load()
        
        assert kb2.get_failure_count() == 2
    
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def test_25_load_preserves_data_structure():
    """测试25：加载后保持数据结构完整"""
    kb = NegativeKnowledgeBase()
    
    # 记录复杂数据
    kb.record_failure(
        concept={
            "concept_id": "complex_001",
            "name": "complex_concept",
            "type": "strategy",
            "abstraction_level": 2,
            "generality_score": 0.6
        },
        source_env="env_a",
        target_env="env_b",
        source_env_features=create_discrete_env_features(),
        target_env_features=create_continuous_precise_env_features(),
        performance_drop=0.13,
        reason="复杂失败",
        metadata={"test_key": "test_value", "number": 42}
    )
    
    kb.extract_anti_patterns(min_occurrences=1, min_avg_drop=0.10)
    
    # 保存和加载
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        temp_path = f.name
    
    try:
        kb.save(temp_path)
        
        kb2 = NegativeKnowledgeBase()
        kb2.load(temp_path)
        
        # 验证失败案例
        assert len(kb2._failure_cases) == 1
        failure = kb2._failure_cases[0]
        assert failure["concept"]["name"] == "complex_concept"
        assert failure["performance_drop"] == 0.13
        assert failure["metadata"]["test_key"] == "test_value"
        
        # 验证反模式
        assert len(kb2._anti_patterns) >= 1
    
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ==================== 测试26-28: 统计功能 ====================

def test_26_get_failure_statistics_empty():
    """测试26：空知识库的统计"""
    kb = NegativeKnowledgeBase()
    
    stats = kb.get_failure_statistics()
    
    assert stats["total_failures"] == 0
    assert stats["avg_performance_drop"] == 0.0


def test_27_get_failure_statistics():
    """测试27：失败统计"""
    kb = NegativeKnowledgeBase()
    
    # 记录不同类型的失败
    kb.record_failure(
        concept=create_low_level_concept(),
        source_env="env_a",
        target_env="env_b",
        source_env_features=create_discrete_env_features(),
        target_env_features=create_continuous_precise_env_features(),
        performance_drop=0.15,
        reason="失败1"
    )
    
    kb.record_failure(
        concept=create_low_level_concept(),
        source_env="env_a",
        target_env="env_b",
        source_env_features=create_discrete_env_features(),
        target_env_features=create_continuous_precise_env_features(),
        performance_drop=0.20,
        reason="失败2"
    )
    
    stats = kb.get_failure_statistics()
    
    assert stats["total_failures"] == 2
    assert stats["avg_performance_drop"] == 0.175  # (0.15 + 0.20) / 2
    assert "by_failure_type" in stats
    assert "by_abstraction_level" in stats


def test_28_statistics_by_abstraction_level():
    """测试28：按抽象层次统计"""
    kb = NegativeKnowledgeBase()
    
    # L1失败
    for i in range(3):
        kb.record_failure(
            concept=create_low_level_concept(),  # L1
            source_env="env_a",
            target_env="env_b",
            source_env_features=create_discrete_env_features(),
            target_env_features=create_continuous_precise_env_features(),
            performance_drop=0.15,
            reason="L1失败"
        )
    
    # L3失败
    for i in range(2):
        kb.record_failure(
            concept=create_high_level_concept(),  # L3
            source_env="env_a",
            target_env="env_b",
            source_env_features=create_discrete_env_features(),
            target_env_features=create_continuous_precise_env_features(),
            performance_drop=0.05,
            reason="L3失败"
        )
    
    stats = kb.get_failure_statistics()
    
    assert 1 in stats["by_abstraction_level"]
    assert 3 in stats["by_abstraction_level"]
    assert stats["by_abstraction_level"][1]["count"] == 3
    assert stats["by_abstraction_level"][3]["count"] == 2


# ==================== 测试29-30: 边界情况 ====================

def test_29_handle_missing_optional_fields():
    """测试29：处理缺失可选字段"""
    kb = NegativeKnowledgeBase()
    
    # 概念缺少部分字段
    concept = {
        "concept_id": "minimal",
        "name": "minimal_concept"
        # 缺少 type, abstraction_level, generality_score
    }
    
    # 环境特征缺少部分字段
    source_features = {
        "state_space_type": "discrete"
        # 缺少其他字段
    }
    
    target_features = {
        "state_space_type": "continuous"
    }
    
    # 应该能正常记录（使用默认值）
    failure_id = kb.record_failure(
        concept=concept,
        source_env="env_a",
        target_env="env_b",
        source_env_features=source_features,
        target_env_features=target_features,
        performance_drop=0.10,
        reason="最小测试"
    )
    
    assert failure_id is not None
    assert kb.get_failure_count() == 1


def test_30_anti_pattern_confidence_scaling():
    """测试30：反模式置信度随样本数增加"""
    kb = NegativeKnowledgeBase()
    
    # 记录3个相同类型的失败
    for i in range(3):
        kb.record_failure(
            concept=create_low_level_concept(),
            source_env="env_a",
            target_env="env_b",
            source_env_features=create_discrete_env_features(),
            target_env_features=create_continuous_precise_env_features(),
            performance_drop=0.15,
            reason="重复失败"
        )
    
    patterns = kb.extract_anti_patterns(min_occurrences=2, min_avg_drop=0.10)
    
    # 找到离散→连续模式
    target_pattern = None
    for p in patterns:
        if p["name"] == "discrete_to_continuous_precise_control":
            target_pattern = p
            break
    
    assert target_pattern is not None
    # 3个样本应该有较高置信度
    assert target_pattern["confidence"] >= 0.8
    assert target_pattern["occurrences"] == 3


# ==================== 运行所有测试 ====================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
