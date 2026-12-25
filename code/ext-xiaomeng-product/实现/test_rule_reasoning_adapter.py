"""
规则推理环境适配器测试

Phase E7: 全面测试符号推理环境

测试覆盖：
- 基础功能（5个）
- 符号状态测试（5个）
- 规则测试（5个）
- 集成测试（5+个）

总计：20+个测试
"""

import pytest
import numpy as np
from rule_reasoning_environment_adapter import (
    RuleReasoningEnvironmentAdapter,
    RuleReasoningObservation,
    create_rule_reasoning_adapter
)


# ============================================================================
# 基础功能测试（5个）
# ============================================================================

def test_initialization():
    """测试初始化"""
    # 测试各种难度
    adapter_easy = RuleReasoningEnvironmentAdapter(difficulty='easy')
    assert adapter_easy.environment_id == "rule_reasoning"
    assert adapter_easy.difficulty == 'easy'
    assert adapter_easy.current_rule is not None
    
    adapter_medium = RuleReasoningEnvironmentAdapter(difficulty='medium')
    assert adapter_medium.difficulty == 'medium'
    
    adapter_hard = RuleReasoningEnvironmentAdapter(difficulty='hard')
    assert adapter_hard.difficulty == 'hard'
    
    # 测试无效难度
    with pytest.raises(ValueError):
        RuleReasoningEnvironmentAdapter(difficulty='invalid')


def test_reset_generates_rule():
    """测试reset生成规则"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    
    # Reset应该生成新规则
    obs1 = adapter.reset()
    rule1 = adapter.rule_description
    
    # 第二次reset可能生成不同规则
    obs2 = adapter.reset()
    rule2 = adapter.rule_description
    
    # 验证观测有效
    assert isinstance(obs1, RuleReasoningObservation)
    assert isinstance(obs2, RuleReasoningObservation)
    assert obs1.observation_id != obs2.observation_id
    
    # 验证规则描述存在
    assert len(rule1) > 0
    assert len(rule2) > 0


def test_step_returns_valid_observation():
    """测试step返回有效观测"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    adapter.reset()
    
    # 执行动作
    obs, reward, done, info = adapter.step(0)
    
    # 验证返回值
    assert isinstance(obs, RuleReasoningObservation)
    assert isinstance(reward, float)
    assert isinstance(done, bool)
    assert isinstance(info, dict)
    
    # 验证观测内容
    assert obs.environment_id == "rule_reasoning"
    assert len(obs.state_vector) > 0
    assert len(obs.raw_state) == 3  # color, shape, size


def test_action_execution():
    """测试动作执行"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    adapter.reset()
    
    # 测试所有动作
    for action in range(4):
        obs, reward, done, info = adapter.step(action)
        assert obs is not None
        assert reward in [1.0, -0.1]  # 正确或错误
        assert done is False  # 永不结束
        assert 'correct' in info
        assert 'action_name' in info


def test_episode_termination():
    """测试回合终止（本环境不会自然终止）"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    adapter.reset()
    
    # 执行多步
    for _ in range(100):
        obs, reward, done, info = adapter.step(0)
        assert done is False  # 永不自然终止
    
    # 统计应该更新
    assert adapter.objects_seen == 100
    assert adapter.total_inferences == 100


# ============================================================================
# 符号状态测试（5个）
# ============================================================================

def test_observation_is_symbolic():
    """测试观测是符号性的"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    obs = adapter.reset()
    
    # 验证原始状态是符号
    assert isinstance(obs.raw_state, dict)
    assert 'color' in obs.raw_state
    assert 'shape' in obs.raw_state
    assert 'size' in obs.raw_state
    
    # 验证值是字符串
    assert isinstance(obs.raw_state['color'], str)
    assert isinstance(obs.raw_state['shape'], str)
    assert isinstance(obs.raw_state['size'], str)


def test_object_has_all_attributes():
    """测试对象包含所有属性"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='medium')
    
    # 生成多个对象
    for _ in range(50):
        adapter.reset()
        obs, _, _, _ = adapter.step(0)
        
        # 验证属性完整
        assert len(obs.raw_state) == 3
        assert 'color' in obs.raw_state
        assert 'shape' in obs.raw_state
        assert 'size' in obs.raw_state


def test_attribute_values_valid():
    """测试属性值合法"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    
    # 收集所有可能的值
    colors_seen = set()
    shapes_seen = set()
    sizes_seen = set()
    
    for _ in range(100):
        adapter.reset()
        obs, _, _, _ = adapter.step(0)
        
        colors_seen.add(obs.raw_state['color'])
        shapes_seen.add(obs.raw_state['shape'])
        sizes_seen.add(obs.raw_state['size'])
    
    # 验证值在预定义集合中
    assert colors_seen.issubset(set(adapter.COLORS))
    assert shapes_seen.issubset(set(adapter.SHAPES))
    assert sizes_seen.issubset(set(adapter.SIZES))
    
    # 验证覆盖率（应该看到多种值）
    assert len(colors_seen) >= 2
    assert len(shapes_seen) >= 2
    assert len(sizes_seen) >= 1


def test_state_diversity():
    """测试状态多样性"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='medium')
    
    # 收集状态
    states = []
    for _ in range(50):
        adapter.reset()
        obs, _, _, _ = adapter.step(0)
        state_tuple = (obs.raw_state['color'], obs.raw_state['shape'], obs.raw_state['size'])
        states.append(state_tuple)
    
    # 验证多样性
    unique_states = set(states)
    assert len(unique_states) >= 10  # 至少10种不同状态


def test_symbolic_encoding():
    """测试符号编码为向量"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    obs = adapter.reset()
    
    # 验证编码向量
    vector = obs.state_vector
    assert len(vector) == len(adapter.COLORS) + len(adapter.SHAPES) + len(adapter.SIZES)
    
    # 验证one-hot编码（每个部分只有一个1）
    color_part = vector[:len(adapter.COLORS)]
    shape_part = vector[len(adapter.COLORS):len(adapter.COLORS) + len(adapter.SHAPES)]
    size_part = vector[-len(adapter.SIZES):]
    
    assert sum(color_part) == 1.0
    assert sum(shape_part) == 1.0
    assert sum(size_part) == 1.0
    
    # 验证解码正确
    color_idx = color_part.index(1.0)
    shape_idx = shape_part.index(1.0)
    size_idx = size_part.index(1.0)
    
    assert adapter.COLORS[color_idx] == obs.raw_state['color']
    assert adapter.SHAPES[shape_idx] == obs.raw_state['shape']
    assert adapter.SIZES[size_idx] == obs.raw_state['size']


# ============================================================================
# 规则测试（5个）
# ============================================================================

def test_easy_rule_consistency():
    """测试简单规则的一致性"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    adapter.reset()
    
    # 获取规则
    rule_desc = adapter.rule_description
    assert 'classify_A' in rule_desc
    
    # 测试规则一致性：相同输入→相同输出
    test_obj = adapter.current_object.copy()
    
    # 手动测试规则
    result1 = adapter.current_rule(test_obj)
    result2 = adapter.current_rule(test_obj)
    
    assert result1 == result2  # 确定性


def test_medium_rule_consistency():
    """测试中等规则的一致性"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='medium')
    adapter.reset()
    
    # 获取规则
    rule_desc = adapter.rule_description
    assert 'AND' in rule_desc
    
    # 测试多个对象
    for _ in range(20):
        obs, _, _, _ = adapter.step(0)
        test_obj = obs.raw_state
        
        # 规则应该是确定性的
        result1 = adapter.current_rule(test_obj)
        result2 = adapter.current_rule(test_obj)
        assert result1 == result2


def test_hard_rule_consistency():
    """测试困难规则的一致性"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='hard')
    adapter.reset()
    
    # 获取规则
    rule_desc = adapter.rule_description
    assert 'OR' in rule_desc or '!=' in rule_desc
    
    # 测试规则
    for _ in range(30):
        obs, _, _, _ = adapter.step(0)
        test_obj = obs.raw_state
        
        # 规则应该是确定性的
        result = adapter.current_rule(test_obj)
        assert result in [0, 1]


def test_reward_for_correct_inference():
    """测试正确推理的奖励"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    adapter.reset()
    
    # 暴力尝试所有动作，找到正确动作
    correct_count = 0
    
    for _ in range(50):
        obj = adapter.current_object
        expected_action = adapter.current_rule(obj)
        
        # 执行正确动作
        obs, reward, done, info = adapter.step(expected_action)
        
        assert reward == 1.0
        assert info['correct'] is True
        correct_count += 1
    
    # 验证准确率
    assert adapter.correct_inferences == correct_count
    assert adapter.get_stats()['accuracy'] == 1.0


def test_penalty_for_wrong_inference():
    """测试错误推理的惩罚"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    adapter.reset()
    
    # 暴力选择错误动作
    wrong_count = 0
    
    for _ in range(50):
        obj = adapter.current_object
        expected_action = adapter.current_rule(obj)
        
        # 选择错误动作
        wrong_actions = [a for a in range(4) if a != expected_action]
        if wrong_actions:
            wrong_action = wrong_actions[0]
            obs, reward, done, info = adapter.step(wrong_action)
            
            assert reward == -0.1
            assert info['correct'] is False
            wrong_count += 1


# ============================================================================
# 集成测试（5+个）
# ============================================================================

def test_full_episode():
    """测试完整回合"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='medium')
    
    # 重置
    obs = adapter.reset()
    assert obs is not None
    
    # 执行一个回合
    total_reward = 0.0
    for _ in range(100):
        action = 0  # 简单策略
        obs, reward, done, info = adapter.step(action)
        total_reward += reward
        
        # 验证观测
        assert obs.environment_id == "rule_reasoning"
        assert len(obs.state_vector) > 0
    
    # 验证统计
    assert adapter.objects_seen == 100
    assert adapter.total_inferences == 100


def test_rule_learning_possible():
    """测试规则是否可学习"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    adapter.reset()
    
    # 收集数据
    data = []
    for _ in range(100):
        obj = adapter.current_object.copy()
        expected = adapter.current_rule(obj)
        data.append((obj, expected))
        
        adapter.step(0)  # 推进环境
    
    # 验证数据一致性
    for obj, expected in data:
        result = adapter.current_rule(obj)
        assert result == expected  # 规则未改变
    
    # 验证可学习性：相同输入→相同输出
    obj_to_result = {}
    for obj, expected in data:
        key = (obj['color'], obj['shape'], obj['size'])
        if key in obj_to_result:
            assert obj_to_result[key] == expected
        else:
            obj_to_result[key] = expected


def test_environment_profile():
    """测试环境配置文件"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='hard')
    adapter.reset()
    
    profile = adapter.get_environment_profile()
    
    # 验证必需字段
    assert profile['environment_id'] == "rule_reasoning"
    assert profile['type'] == 'symbolic_reasoning'
    assert profile['difficulty'] == 'hard'
    assert profile['state_space'] == 'symbolic'
    assert profile['action_space'] == 'discrete'
    
    # 验证任务特性
    assert profile['requires_abstraction'] is True
    assert profile['symbolic_reasoning'] is True
    assert profile['rule_learning'] is True
    
    # 验证奖励
    assert profile['reward_correct'] == 1.0
    assert profile['reward_incorrect'] == -0.1


def test_compatible_with_unified_adapter():
    """测试与统一适配器的兼容性"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='medium')
    
    # 验证必需接口
    assert hasattr(adapter, 'environment_id')
    assert hasattr(adapter, 'environment_version')
    assert hasattr(adapter, 'observation_space')
    assert hasattr(adapter, 'action_space')
    assert hasattr(adapter, 'reset')
    assert hasattr(adapter, 'step')
    assert hasattr(adapter, 'get_environment_profile')
    
    # 验证返回类型
    assert isinstance(adapter.environment_id, str)
    assert isinstance(adapter.observation_space, dict)
    assert isinstance(adapter.action_space, dict)
    
    # 验证step接口
    obs = adapter.reset()
    result = adapter.step(0)
    assert len(result) == 4  # (obs, reward, done, info)


def test_multiple_difficulties():
    """测试多种难度"""
    difficulties = ['easy', 'medium', 'hard']
    
    for diff in difficulties:
        adapter = RuleReasoningEnvironmentAdapter(difficulty=diff)
        adapter.reset()
        
        # 测试基本功能
        for _ in range(20):
            obs, reward, done, info = adapter.step(0)
            assert obs is not None
            assert isinstance(reward, float)
        
        # 验证规则描述
        rule_desc = adapter.rule_description
        assert len(rule_desc) > 0
        
        # 验证难度标记
        profile = adapter.get_environment_profile()
        assert profile['difficulty'] == diff


def test_statistics_tracking():
    """测试统计跟踪"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    
    # 初始统计
    assert adapter.objects_seen == 0
    assert adapter.correct_inferences == 0
    assert adapter.total_inferences == 0
    
    # 执行一些步骤
    adapter.reset()
    for _ in range(50):
        obj = adapter.current_object
        expected = adapter.current_rule(obj)
        adapter.step(expected)  # 总是正确
    
    # 验证统计
    assert adapter.objects_seen == 50
    assert adapter.total_inferences == 50
    assert adapter.correct_inferences == 50
    
    stats = adapter.get_stats()
    assert stats['accuracy'] == 1.0
    assert stats['objects_seen'] == 50


def test_observation_features():
    """测试观测特征"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='medium')
    obs = adapter.reset()
    
    # 验证特征
    features = obs.features
    
    # 基本特征
    assert 'color' in features
    assert 'shape' in features
    assert 'size' in features
    
    # 索引特征
    assert 'color_index' in features
    assert 'shape_index' in features
    assert 'size_index' in features
    
    # 布尔特征
    assert 'is_red' in features
    assert 'is_circle' in features
    assert 'is_large' in features
    
    # 验证布尔特征正确
    if obs.raw_state['color'] == 'red':
        assert features['is_red'] is True
    else:
        assert features['is_red'] is False


def test_action_names():
    """测试动作名称"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='easy')
    adapter.reset()
    
    # 测试所有动作
    for action in range(4):
        obs, reward, done, info = adapter.step(action)
        
        # 验证动作名称
        assert 'action_name' in info
        assert info['action_name'] == adapter.ACTIONS[action]


def test_state_summary():
    """测试状态摘要"""
    adapter = RuleReasoningEnvironmentAdapter(difficulty='hard')
    obs = adapter.reset()
    
    # 验证摘要
    summary = obs.state_summary
    assert len(summary) > 0
    
    # 摘要应该包含属性
    assert obs.raw_state['color'] in summary
    assert obs.raw_state['shape'] in summary
    assert obs.raw_state['size'] in summary


def test_convenience_function():
    """测试便捷创建函数"""
    adapter = create_rule_reasoning_adapter('medium')
    
    assert isinstance(adapter, RuleReasoningEnvironmentAdapter)
    assert adapter.difficulty == 'medium'
    
    # 验证基本功能
    obs = adapter.reset()
    assert obs is not None


# ============================================================================
# 运行测试
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
