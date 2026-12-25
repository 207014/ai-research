"""
CartPole环境适配器测试套件

Phase E7: 验证CartPole适配器正确性

测试覆盖：
1. 基础功能测试（5个）
2. 状态测试（5个）
3. 动作测试（3个）
4. 奖励测试（3个）
5. 集成测试（4个）

总计：20+个测试
"""

import pytest
import numpy as np
from cartpole_environment_adapter import (
    CartPoleEnvironmentAdapter,
    CartPoleObservation,
    create_cartpole_adapter,
    GYM_AVAILABLE
)


# ============================================================================
# 基础功能测试（5个）
# ============================================================================

def test_adapter_initialization():
    """测试适配器初始化"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    
    assert adapter.environment_id == "cartpole"
    assert adapter.environment_version == "v1"
    assert adapter.env is not None
    
    adapter.close()


def test_reset_returns_valid_observation():
    """测试reset返回有效观测"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    obs = adapter.reset()
    
    # 检查返回类型
    assert isinstance(obs, CartPoleObservation)
    
    # 检查字段
    assert obs.observation_id is not None
    assert obs.environment_id == "cartpole"
    assert obs.timestamp >= 0
    assert obs.raw_state is not None
    assert obs.state_vector is not None
    assert obs.state_summary is not None
    assert obs.features is not None
    
    adapter.close()


def test_step_returns_valid_observation():
    """测试step返回有效观测"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    adapter.reset()
    
    # 执行动作
    obs, reward, done, info = adapter.step(0)
    
    # 检查返回类型
    assert isinstance(obs, CartPoleObservation)
    assert isinstance(reward, float)
    assert isinstance(done, bool)
    assert isinstance(info, dict)
    
    adapter.close()


def test_action_space_description():
    """测试动作空间描述"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    action_space = adapter.action_space
    
    # 验证动作空间
    assert action_space['type'] == 'discrete'
    assert action_space['n'] == 2
    assert action_space['names'] == ['push_left', 'push_right']
    
    adapter.close()


def test_observation_space_description():
    """测试观测空间描述"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    obs_space = adapter.observation_space
    
    # 验证观测空间
    assert obs_space['type'] == 'continuous'
    assert obs_space['shape'] == (4,)
    assert len(obs_space['names']) == 4
    assert obs_space['names'] == ['position', 'velocity', 'angle', 'angular_velocity']
    
    adapter.close()


# ============================================================================
# 状态测试（5个）
# ============================================================================

def test_observation_is_continuous():
    """测试观测是连续的"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    obs = adapter.reset()
    
    # 检查状态向量是连续的（浮点数）
    assert len(obs.state_vector) == 4
    for value in obs.state_vector:
        assert isinstance(value, float)
    
    adapter.close()


def test_observation_has_4_dimensions():
    """测试观测有4个维度"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    obs = adapter.reset()
    
    # 检查维度
    assert len(obs.state_vector) == 4
    assert len(obs.raw_state) == 4
    
    # 检查状态名称
    assert 'position' in obs.raw_state
    assert 'velocity' in obs.raw_state
    assert 'angle' in obs.raw_state
    assert 'angular_velocity' in obs.raw_state
    
    adapter.close()


def test_observation_values_in_range():
    """测试观测值在合理范围内"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    obs = adapter.reset()
    
    # 初始状态应该接近0
    position = obs.raw_state['position']
    angle = obs.raw_state['angle']
    
    assert -0.1 <= position <= 0.1, f"Initial position {position} out of range"
    assert -0.1 <= angle <= 0.1, f"Initial angle {angle} out of range"
    
    adapter.close()


def test_state_changes_after_action():
    """测试动作后状态改变"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    obs1 = adapter.reset()
    
    # 执行动作
    obs2, _, _, _ = adapter.step(1)
    
    # 状态应该改变
    assert obs1.state_vector != obs2.state_vector
    
    # 至少一个维度应该有显著变化
    diff = [abs(a - b) for a, b in zip(obs1.state_vector, obs2.state_vector)]
    assert any(d > 0.001 for d in diff)
    
    adapter.close()


def test_terminal_state_detection():
    """测试终止状态检测"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    adapter.reset()
    
    # 执行多步，最终应该会终止
    done = False
    max_steps = 1000
    for _ in range(max_steps):
        _, _, done, _ = adapter.step(np.random.randint(0, 2))
        if done:
            break
    
    # 应该在某个时刻终止（要么失败要么成功）
    assert done or _ == max_steps - 1
    
    adapter.close()


# ============================================================================
# 动作测试（3个）
# ============================================================================

def test_left_action_execution():
    """测试左推动作"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    adapter.reset()
    
    # 执行左推
    obs, reward, done, info = adapter.step(0)
    
    # 验证
    assert reward > 0  # 应该有奖励
    assert info['action_name'] == 'push_left'
    
    adapter.close()


def test_right_action_execution():
    """测试右推动作"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    adapter.reset()
    
    # 执行右推
    obs, reward, done, info = adapter.step(1)
    
    # 验证
    assert reward > 0
    assert info['action_name'] == 'push_right'
    
    adapter.close()


def test_invalid_action_handling():
    """测试无效动作处理"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    adapter.reset()
    
    # 无效动作应该抛出异常
    with pytest.raises(ValueError):
        adapter.step(2)  # 无效动作
    
    with pytest.raises(ValueError):
        adapter.step(-1)  # 无效动作
    
    adapter.close()


# ============================================================================
# 奖励测试（3个）
# ============================================================================

def test_reward_is_positive_per_step():
    """测试每步奖励为正"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    adapter.reset()
    
    # 执行多步
    for _ in range(10):
        _, reward, done, _ = adapter.step(np.random.randint(0, 2))
        if not done:
            assert reward == 1.0, f"Expected reward 1.0, got {reward}"
        if done:
            break
    
    adapter.close()


def test_episode_ends_on_failure():
    """测试失败时episode结束"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    adapter.reset()
    
    # 持续推同一方向，最终会失败
    done = False
    step_count = 0
    for _ in range(500):
        _, reward, done, info = adapter.step(0)  # 一直左推
        step_count += 1
        if done:
            break
    
    # 应该在某个时刻结束
    assert done
    assert step_count < 500  # 不应该到达最大步数
    
    adapter.close()


def test_max_episode_length():
    """测试最大episode长度"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    
    # episode应该在500步内结束（或更早失败）
    # 这个测试只验证机制存在
    profile = adapter.get_environment_profile()
    
    assert profile['max_episode_steps'] == 500
    
    adapter.close()


# ============================================================================
# 集成测试（4个）
# ============================================================================

def test_full_episode_run():
    """测试完整episode运行"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    adapter.reset()
    
    # 运行完整episode
    total_reward = 0
    done = False
    steps = 0
    
    while not done and steps < 500:
        action = np.random.randint(0, 2)
        obs, reward, done, info = adapter.step(action)
        total_reward += reward
        steps += 1
    
    # 验证
    assert steps > 0
    assert total_reward > 0
    assert total_reward == steps  # 每步+1奖励
    
    adapter.close()


def test_multiple_episodes():
    """测试多个episodes"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    
    episode_rewards = []
    
    for episode in range(3):
        adapter.reset()
        total_reward = 0
        done = False
        steps = 0
        
        while not done and steps < 500:
            action = np.random.randint(0, 2)
            _, reward, done, _ = adapter.step(action)
            total_reward += reward
            steps += 1
        
        episode_rewards.append(total_reward)
    
    # 验证
    assert len(episode_rewards) == 3
    assert all(r > 0 for r in episode_rewards)
    
    adapter.close()


def test_environment_profile_correct():
    """测试环境配置文件正确"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    profile = adapter.get_environment_profile()
    
    # 验证关键字段
    assert profile['environment_id'] == 'cartpole'
    assert profile['type'] == 'continuous_control'
    assert profile['state_space'] == 'continuous'
    assert profile['action_space'] == 'discrete'
    assert profile['deterministic'] is True
    assert profile['requires_balance'] is True  # 关键特征
    assert profile['continuous_state'] is True  # 关键特征
    assert profile['temporal'] is True
    assert profile['reward_dense'] is True
    
    adapter.close()


def test_compatible_with_unified_adapter():
    """测试与统一适配器兼容"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    
    # 验证有必要的接口
    assert hasattr(adapter, 'environment_id')
    assert hasattr(adapter, 'observation_space')
    assert hasattr(adapter, 'action_space')
    assert hasattr(adapter, 'reset')
    assert hasattr(adapter, 'step')
    assert hasattr(adapter, 'get_environment_profile')
    
    # 验证可以获取profile
    profile = adapter.get_environment_profile()
    assert isinstance(profile, dict)
    assert 'environment_id' in profile
    assert 'state_space' in profile
    assert 'action_space' in profile
    
    adapter.close()


# ============================================================================
# 特征提取测试（额外的）
# ============================================================================

def test_feature_extraction():
    """测试特征提取"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    obs = adapter.reset()
    
    # 验证特征
    features = obs.features
    
    # 基本值
    assert 'position' in features
    assert 'velocity' in features
    assert 'angle' in features
    assert 'angular_velocity' in features
    
    # 派生特征
    assert 'abs_position' in features
    assert 'abs_angle' in features
    assert 'position_danger' in features
    assert 'angle_danger' in features
    
    # 布尔特征
    assert 'stable' in features
    assert 'unstable' in features
    
    adapter.close()


def test_observation_summary():
    """测试观测摘要"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    obs = adapter.reset()
    
    # 验证摘要字符串
    assert isinstance(obs.state_summary, str)
    assert 'pos=' in obs.state_summary
    assert 'vel=' in obs.state_summary
    assert 'ang=' in obs.state_summary
    assert 'ang_vel=' in obs.state_summary
    
    adapter.close()


def test_stats_tracking():
    """测试统计跟踪"""
    if not GYM_AVAILABLE:
        pytest.skip("gym not installed")
    
    adapter = CartPoleEnvironmentAdapter()
    
    # 初始统计
    stats = adapter.get_stats()
    assert stats['episodes'] == 0
    assert stats['total_steps'] == 0
    
    # 运行一个episode
    adapter.reset()
    for _ in range(10):
        _, _, done, _ = adapter.step(0)
        if done:
            break
    
    # 检查统计更新
    stats = adapter.get_stats()
    assert stats['episodes'] == 1
    assert stats['total_steps'] > 0
    assert stats['total_reward'] > 0
    
    adapter.close()


# ============================================================================
# 运行所有测试
# ============================================================================

if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, "-v", "--tb=short"])
