"""
CartPole环境适配器 (CartPole Environment Adapter)

Phase E7: 验证通用迁移能力

核心特点：
- 连续状态空间（4维浮点数）
- 离散动作空间（2个动作）
- 物理平衡控制任务
- 密集奖励信号

这是验证迁移能力通用性的关键：
- 不同于Memory（离散数值）
- 不同于2048（网格+随机性）
- 连续控制环境也能参与知识迁移！
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from dataclasses import dataclass

try:
    import gym
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False
    print("Warning: gym not installed. Install with: pip install gym")


@dataclass
class CartPoleObservation:
    """CartPole观测（统一格式）"""
    observation_id: str
    environment_id: str
    timestamp: float
    
    # 原始状态
    raw_state: Dict[str, float]
    
    # 状态向量（连续）
    state_vector: List[float]
    
    # 语义描述
    state_summary: str
    
    # 特征
    features: Dict[str, Any]


@dataclass
class CartPoleAction:
    """CartPole动作（统一格式）"""
    action_id: str
    action_code: int
    action_name: str
    parameters: Dict


class CartPoleEnvironmentAdapter:
    """
    CartPole环境适配器
    
    特点：
    - 连续状态空间（4维）
    - 离散动作空间（2个）
    - 需要平衡控制策略
    - 验证跨域迁移能力
    """
    
    def __init__(self):
        """初始化CartPole环境"""
        if not GYM_AVAILABLE:
            raise ImportError(
                "gym is required for CartPole environment. "
                "Install with: pip install gym"
            )
        
        # 创建gym环境
        self.env = gym.make('CartPole-v1')
        
        # 环境标识
        self._environment_id = "cartpole"
        self._environment_version = "v1"
        
        # 动作名称
        self._action_names = ['push_left', 'push_right']
        
        # 状态维度名称
        self._state_names = ['position', 'velocity', 'angle', 'angular_velocity']
        
        # 交互统计
        self._step_count = 0
        self._episode_count = 0
        self._total_reward = 0.0
        
        # 当前状态
        self._current_state = None
    
    @property
    def environment_id(self) -> str:
        """环境ID"""
        return self._environment_id
    
    @property
    def environment_version(self) -> str:
        """环境版本"""
        return self._environment_version
    
    @property
    def observation_space(self) -> Dict:
        """
        观测空间描述
        
        返回：
        {
            'type': 'continuous',
            'shape': (4,),
            'low': [-4.8, -inf, -0.418, -inf],
            'high': [4.8, inf, 0.418, inf],
            'names': ['position', 'velocity', 'angle', 'angular_velocity']
        }
        """
        return {
            'type': 'continuous',
            'shape': (4,),
            'low': [
                -4.8,
                -float('inf'),
                -0.418,  # ~24 degrees
                -float('inf')
            ],
            'high': [
                4.8,
                float('inf'),
                0.418,
                float('inf')
            ],
            'names': self._state_names,
            'description': 'Continuous 4D state vector'
        }
    
    @property
    def action_space(self) -> Dict:
        """
        动作空间描述
        
        返回：
        {
            'type': 'discrete',
            'n': 2,
            'names': ['push_left', 'push_right']
        }
        """
        return {
            'type': 'discrete',
            'n': 2,
            'names': self._action_names,
            'description': 'Discrete 2-action space'
        }
    
    def reset(self) -> CartPoleObservation:
        """
        重置环境
        
        返回CartPoleObservation对象
        """
        # 重置gym环境
        state = self.env.reset()
        
        # 处理可能的返回格式（gym>=0.26返回(obs, info)）
        if isinstance(state, tuple):
            state = state[0]
        
        # 确保是numpy数组
        if not isinstance(state, np.ndarray):
            state = np.array(state)
        
        self._current_state = state
        self._step_count = 0
        self._episode_count += 1
        
        # 创建观测对象
        return self._create_observation(state)
    
    def step(self, action: int) -> Tuple[CartPoleObservation, float, bool, Dict]:
        """
        执行动作
        
        参数：
        - action: 动作代码（0或1）
        
        返回：
        - observation: 新观测
        - reward: 奖励（+1每步）
        - done: 是否结束
        - info: 额外信息
        """
        # 验证动作
        if not isinstance(action, (int, np.integer)):
            raise TypeError(f"Action must be int, got {type(action)}")
        if action not in [0, 1]:
            raise ValueError(f"Action must be 0 or 1, got {action}")
        
        # 执行动作
        result = self.env.step(action)
        
        # 处理返回值（gym版本差异）
        if len(result) == 4:
            next_state, reward, done, info = result
        else:  # gym >= 0.26
            next_state, reward, done, truncated, info = result
            done = done or truncated
        
        # 确保是numpy数组
        if not isinstance(next_state, np.ndarray):
            next_state = np.array(next_state)
        
        self._current_state = next_state
        self._step_count += 1
        self._total_reward += reward
        
        # 添加额外信息
        info['step_count'] = self._step_count
        info['action_name'] = self._action_names[action]
        
        # 创建观测对象
        observation = self._create_observation(next_state)
        
        return observation, float(reward), bool(done), info
    
    def _create_observation(self, state: np.ndarray) -> CartPoleObservation:
        """创建观测对象"""
        # 提取状态值
        position, velocity, angle, angular_velocity = state
        
        # 原始状态字典
        raw_state = {
            'position': float(position),
            'velocity': float(velocity),
            'angle': float(angle),
            'angular_velocity': float(angular_velocity)
        }
        
        # 状态向量（保持连续性）
        state_vector = state.tolist()
        
        # 语义描述
        state_summary = (
            f"pos={position:.2f}, vel={velocity:.2f}, "
            f"ang={angle:.3f}, ang_vel={angular_velocity:.2f}"
        )
        
        # 提取特征
        features = self._extract_features(state)
        
        # 创建观测ID
        obs_id = f"cartpole_obs_{self._episode_count}_{self._step_count}"
        
        return CartPoleObservation(
            observation_id=obs_id,
            environment_id=self._environment_id,
            timestamp=float(self._step_count),
            raw_state=raw_state,
            state_vector=state_vector,
            state_summary=state_summary,
            features=features
        )
    
    def _extract_features(self, state: np.ndarray) -> Dict[str, Any]:
        """提取状态特征"""
        position, velocity, angle, angular_velocity = state
        
        features = {
            # 基本值
            'position': float(position),
            'velocity': float(velocity),
            'angle': float(angle),
            'angular_velocity': float(angular_velocity),
            
            # 派生特征
            'abs_position': float(abs(position)),
            'abs_angle': float(abs(angle)),
            'distance_from_center': float(abs(position)),
            'tilt_magnitude': float(abs(angle)),
            
            # 危险程度
            'position_danger': float(abs(position) / 2.4),  # 0-1范围
            'angle_danger': float(abs(angle) / 0.418),  # 0-1范围
            
            # 运动方向
            'moving_left': velocity < 0,
            'moving_right': velocity > 0,
            'tilting_left': angle < 0,
            'tilting_right': angle > 0,
            
            # 稳定性
            'stable': abs(angle) < 0.1 and abs(angular_velocity) < 0.5,
            'unstable': abs(angle) > 0.3 or abs(angular_velocity) > 1.0,
        }
        
        return features
    
    def render(self) -> Optional[np.ndarray]:
        """渲染环境（可选）"""
        try:
            return self.env.render()
        except:
            return None
    
    def close(self):
        """关闭环境"""
        if hasattr(self, 'env') and self.env is not None:
            self.env.close()
    
    def get_environment_profile(self) -> Dict:
        """
        环境特征描述
        
        返回完整的环境配置文件
        """
        return {
            # 基本信息
            'environment_id': self._environment_id,
            'environment_version': self._environment_version,
            'type': 'continuous_control',
            
            # 空间描述
            'state_space': 'continuous',
            'state_dimensions': 4,
            'state_names': self._state_names,
            'action_space': 'discrete',
            'action_count': 2,
            'action_names': self._action_names,
            
            # 环境特性
            'deterministic': True,
            'reward_sparse': False,
            'reward_dense': True,
            'spatial': False,  # 不是网格空间
            'temporal': True,  # 时序很重要
            'stochastic': False,
            
            # 任务特性（关键标记）
            'requires_balance': True,  # CartPole特有！
            'continuous_state': True,  # 连续状态
            'real_time_control': True,  # 需要实时控制
            'physics_based': True,  # 基于物理
            
            # 奖励特性
            'reward_per_step': 1.0,
            'max_episode_steps': 500,
            'success_threshold': 475,
            
            # 终止条件
            'termination_conditions': [
                'pole_angle > ±12°',
                'cart_position > ±2.4',
                'max_steps_reached (500)'
            ],
            
            # 统计
            'total_episodes': self._episode_count,
            'total_steps': self._step_count,
            'total_reward': self._total_reward,
        }
    
    def get_stats(self) -> Dict:
        """获取交互统计"""
        return {
            'episodes': self._episode_count,
            'total_steps': self._step_count,
            'total_reward': self._total_reward,
            'avg_reward_per_episode': (
                self._total_reward / self._episode_count 
                if self._episode_count > 0 else 0.0
            ),
        }
    
    def __del__(self):
        """析构函数"""
        self.close()


# 便捷函数
def create_cartpole_adapter() -> CartPoleEnvironmentAdapter:
    """创建CartPole适配器"""
    return CartPoleEnvironmentAdapter()


__all__ = [
    'CartPoleEnvironmentAdapter',
    'CartPoleObservation',
    'CartPoleAction',
    'create_cartpole_adapter',
]
