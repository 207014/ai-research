"""
统一环境适配器测试

全面测试UnifiedEnvironmentAdapter的所有功能
"""

import pytest
import numpy as np
from unified_environment_adapter import (
    UnifiedEnvironmentAdapter,
    EnvironmentProfile,
)
from unified_concept_space import UnifiedConceptSpace
from unified_reasoning_engine import UnifiedReasoningEngine
from game_2048 import Game2048Env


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
    """创建适配器"""
    return UnifiedEnvironmentAdapter(concept_space, reasoning_engine)


@pytest.fixture
def game_2048_env():
    """创建2048环境"""
    return Game2048Env()


# ========== 1. EnvironmentProfile测试 ==========

def test_environment_profile_creation():
    """测试环境配置文件创建"""
    profile = EnvironmentProfile(
        environment_id="test_env",
        environment_type="discrete_grid",
        observation_shape=(4, 4),
        observation_type="grid",
        action_space_size=4,
        action_type="discrete",
        action_names=["UP", "DOWN", "LEFT", "RIGHT"],
        reward_range=(-1.0, 100.0),
        reward_sparse=False,
        episode_length=1000,
        deterministic=True,
        detected_concepts=["grid", "cell", "action"]
    )
    
    assert profile.environment_id == "test_env"
    assert profile.environment_type == "discrete_grid"
    assert profile.observation_shape == (4, 4)
    assert profile.action_space_size == 4
    assert len(profile.detected_concepts) == 3


def test_environment_profile_attributes():
    """测试环境配置文件属性访问"""
    profile = EnvironmentProfile(
        environment_id="env_123",
        environment_type="continuous",
        observation_shape=(10,),
        observation_type="numeric",
        action_space_size=2,
        action_type="discrete",
        action_names=None,
        reward_range=(-10.0, 10.0),
        reward_sparse=True,
        episode_length=None,
        deterministic=False,
        detected_concepts=["state", "action"]
    )
    
    assert profile.reward_sparse is True
    assert profile.deterministic is False
    assert profile.episode_length is None
    assert profile.action_names is None


# ========== 2. 适配器初始化测试 ==========

def test_adapter_initialization(adapter):
    """测试适配器初始化"""
    assert adapter is not None
    assert adapter._concept_space is not None
    assert adapter._reasoning_engine is not None
    assert adapter._current_env is None
    assert adapter._current_profile is None
    assert len(adapter._interaction_history) == 0


def test_adapter_with_dependencies(concept_space, reasoning_engine):
    """测试适配器依赖注入"""
    adapter = UnifiedEnvironmentAdapter(concept_space, reasoning_engine)
    
    assert adapter._concept_space is concept_space
    assert adapter._reasoning_engine is reasoning_engine


# ========== 3. 环境连接测试 ==========

def test_connect_2048_environment(adapter, game_2048_env):
    """测试连接2048环境"""
    profile = adapter.connect_environment(game_2048_env)
    
    assert profile is not None
    assert profile.environment_id.startswith("env_")
    assert profile.observation_shape == (4, 4)
    assert profile.observation_type == "grid"
    assert profile.action_space_size == 4
    assert profile.action_type == "discrete"
    assert profile.action_names == ["UP", "RIGHT", "DOWN", "LEFT"]


def test_connect_environment_sets_current(adapter, game_2048_env):
    """测试连接环境设置当前环境"""
    profile = adapter.connect_environment(game_2048_env)
    
    assert adapter._current_env is game_2048_env
    assert adapter._current_profile is profile
    assert adapter._current_profile.environment_id == profile.environment_id


# ========== 4. 环境特征识别测试 ==========

def test_auto_detect_environment_features(adapter, game_2048_env):
    """测试自动识别环境特征"""
    profile = adapter.connect_environment(game_2048_env)
    
    # 检查检测到的特征
    assert profile.environment_type == "discrete_grid"
    assert len(profile.detected_concepts) > 0
    assert "grid" in profile.detected_concepts
    assert "state" in profile.detected_concepts


def test_detect_action_names(adapter, game_2048_env):
    """测试检测动作名称"""
    profile = adapter.connect_environment(game_2048_env)
    
    assert profile.action_names is not None
    assert len(profile.action_names) == 4
    assert all(isinstance(name, str) for name in profile.action_names)


# ========== 5. 统一观察接口测试 ==========

def test_observe_with_env(adapter, game_2048_env):
    """测试观察接口"""
    adapter.connect_environment(game_2048_env)
    obs = game_2048_env.reset()
    
    unified_obs = adapter.observe(game_2048_env, obs)
    
    assert "raw" in unified_obs
    assert "features" in unified_obs
    assert "concepts" in unified_obs
    assert isinstance(unified_obs["raw"], np.ndarray)


def test_observe_extracts_features(adapter, game_2048_env):
    """测试观察提取特征"""
    adapter.connect_environment(game_2048_env)
    obs = game_2048_env.reset()
    
    unified_obs = adapter.observe(game_2048_env, obs)
    features = unified_obs["features"]
    
    assert "shape" in features
    assert "min" in features
    assert "max" in features
    assert "mean" in features
    assert features["shape"] == (4, 4)


def test_observe_identifies_concepts(adapter, game_2048_env):
    """测试观察识别概念"""
    adapter.connect_environment(game_2048_env)
    obs = game_2048_env.reset()
    
    unified_obs = adapter.observe(game_2048_env, obs)
    concepts = unified_obs["concepts"]
    
    assert isinstance(concepts, list)
    # 2048游戏初始状态有非零单元格
    if np.any(obs > 0):
        assert "active_cells" in concepts


# ========== 6. 统一动作选择测试 ==========

def test_select_action(adapter, game_2048_env):
    """测试动作选择"""
    adapter.connect_environment(game_2048_env)
    obs = game_2048_env.reset()
    unified_obs = adapter.observe(game_2048_env, obs)
    
    action = adapter.select_action(unified_obs)
    
    assert isinstance(action, (int, np.integer))
    assert 0 <= action < 4


def test_select_action_in_valid_range(adapter, game_2048_env):
    """测试选择的动作在有效范围内"""
    adapter.connect_environment(game_2048_env)
    
    # 多次测试
    for _ in range(10):
        obs = game_2048_env.reset()
        unified_obs = adapter.observe(game_2048_env, obs)
        action = adapter.select_action(unified_obs)
        
        assert 0 <= action < adapter._current_profile.action_space_size


# ========== 7. 学习接口测试 ==========

def test_learn_from_interaction(adapter, game_2048_env):
    """测试从交互中学习"""
    adapter.connect_environment(game_2048_env)
    obs = game_2048_env.reset()
    
    unified_obs1 = adapter.observe(game_2048_env, obs)
    action = 0
    next_obs, reward, done, info = game_2048_env.step(action)
    unified_obs2 = adapter.observe(game_2048_env, next_obs)
    
    # 学习
    adapter.learn_from_interaction(
        unified_obs1, action, unified_obs2, reward, done
    )
    
    assert len(adapter._interaction_history) == 1
    assert adapter._interaction_history[0]["action"] == action
    assert adapter._interaction_history[0]["reward"] == reward


def test_learn_accumulates_history(adapter, game_2048_env):
    """测试学习累积历史"""
    adapter.connect_environment(game_2048_env)
    
    # 执行多次交互
    for i in range(5):
        obs = game_2048_env.reset()
        unified_obs1 = adapter.observe(game_2048_env, obs)
        action = i % 4
        next_obs, reward, done, info = game_2048_env.step(action)
        unified_obs2 = adapter.observe(game_2048_env, next_obs)
        
        adapter.learn_from_interaction(
            unified_obs1, action, unified_obs2, reward, done
        )
    
    assert len(adapter._interaction_history) == 5


def test_learn_creates_concepts(adapter, game_2048_env):
    """测试学习创建概念"""
    adapter.connect_environment(game_2048_env)
    
    initial_concept_count = len(adapter._concept_space.list_all_concepts())
    
    obs = game_2048_env.reset()
    unified_obs1 = adapter.observe(game_2048_env, obs)
    action = 0
    next_obs, reward, done, info = game_2048_env.step(action)
    unified_obs2 = adapter.observe(game_2048_env, next_obs)
    
    # 学习（只有非零奖励才会创建因果概念）
    if reward != 0:
        adapter.learn_from_interaction(
            unified_obs1, action, unified_obs2, reward, done
        )
        
        final_concept_count = len(adapter._concept_space.list_all_concepts())
        # 学习应该创建新概念
        assert final_concept_count > initial_concept_count


# ========== 8. 环境统计测试 ==========

def test_get_environment_profile(adapter, game_2048_env):
    """测试获取环境配置"""
    assert adapter.get_environment_profile() is None
    
    profile = adapter.connect_environment(game_2048_env)
    
    retrieved_profile = adapter.get_environment_profile()
    assert retrieved_profile is profile
    assert retrieved_profile.environment_id == profile.environment_id


def test_get_interaction_stats_empty(adapter):
    """测试空交互统计"""
    stats = adapter.get_interaction_stats()
    
    assert stats["total_interactions"] == 0


def test_get_interaction_stats_with_data(adapter, game_2048_env):
    """测试有数据的交互统计"""
    adapter.connect_environment(game_2048_env)
    
    # 执行一些交互
    total_reward = 0
    for _ in range(3):
        obs = game_2048_env.reset()
        unified_obs1 = adapter.observe(game_2048_env, obs)
        action = 0
        next_obs, reward, done, info = game_2048_env.step(action)
        unified_obs2 = adapter.observe(game_2048_env, next_obs)
        
        adapter.learn_from_interaction(
            unified_obs1, action, unified_obs2, reward, done
        )
        total_reward += reward
    
    stats = adapter.get_interaction_stats()
    
    assert stats["total_interactions"] == 3
    assert stats["total_reward"] == total_reward
    assert "avg_reward" in stats


# ========== 9. 完整交互周期测试 ==========

def test_full_interaction_cycle(adapter, game_2048_env):
    """测试完整的交互周期"""
    # 连接环境
    profile = adapter.connect_environment(game_2048_env)
    assert profile is not None
    
    # 重置环境
    obs = game_2048_env.reset()
    
    # 观察
    unified_obs = adapter.observe(game_2048_env, obs)
    assert "raw" in unified_obs
    
    # 选择动作
    action = adapter.select_action(unified_obs)
    assert 0 <= action < 4
    
    # 执行动作
    next_obs, reward, done, info = game_2048_env.step(action)
    
    # 观察新状态
    unified_next_obs = adapter.observe(game_2048_env, next_obs)
    
    # 学习
    adapter.learn_from_interaction(
        unified_obs, action, unified_next_obs, reward, done
    )
    
    # 验证学习效果
    assert len(adapter._interaction_history) == 1
    stats = adapter.get_interaction_stats()
    assert stats["total_interactions"] == 1


# ========== 10. 多轮交互测试 ==========

def test_multiple_episodes(adapter, game_2048_env):
    """测试多轮交互"""
    adapter.connect_environment(game_2048_env)
    
    total_interactions = 0
    
    for episode in range(3):
        obs = game_2048_env.reset()
        
        for step in range(5):
            unified_obs = adapter.observe(game_2048_env, obs)
            action = adapter.select_action(unified_obs)
            next_obs, reward, done, info = game_2048_env.step(action)
            unified_next_obs = adapter.observe(game_2048_env, next_obs)
            
            adapter.learn_from_interaction(
                unified_obs, action, unified_next_obs, reward, done
            )
            total_interactions += 1
            
            if done:
                break
            
            obs = next_obs
    
    stats = adapter.get_interaction_stats()
    assert stats["total_interactions"] == total_interactions


# ========== 11. 边界和错误测试 ==========

def test_select_action_without_environment(adapter):
    """测试在没有连接环境时选择动作"""
    unified_obs = {
        "raw": np.zeros((4, 4)),
        "features": {},
        "concepts": []
    }
    
    action = adapter.select_action(unified_obs)
    # 应该返回默认动作（0）
    assert action == 0


def test_observe_with_none_observation(adapter, game_2048_env):
    """测试空观察"""
    adapter.connect_environment(game_2048_env)
    
    # 传入None应该尝试自动获取
    unified_obs = adapter.observe(game_2048_env, None)
    
    assert unified_obs is not None
    assert "raw" in unified_obs


def test_observe_different_data_types(adapter):
    """测试不同数据类型的观察"""
    # 测试numpy数组
    obs_array = np.array([[1, 2], [3, 4]])
    unified_obs = adapter.observe(None, obs_array)
    assert unified_obs["features"]["shape"] == (2, 2)
    
    # 测试列表
    obs_list = [1, 2, 3, 4]
    unified_obs = adapter.observe(None, obs_list)
    assert unified_obs["features"]["length"] == 4
    
    # 测试字典
    obs_dict = {"x": 1, "y": 2}
    unified_obs = adapter.observe(None, obs_dict)
    assert "keys" in unified_obs["features"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
