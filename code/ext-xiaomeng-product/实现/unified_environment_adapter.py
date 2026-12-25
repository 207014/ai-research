"""
统一环境适配器（Unified Environment Adapter）

DN-Growth 通用智能的核心创新：通过统一适配器实现环境无关性

核心职责：
1. 提供统一的环境接口（屏蔽底层环境差异）
2. 自动识别环境特征
3. 自动生成环境配置文件（Environment Profile）
4. 提供统一的感知-行动接口
5. 支持任意新环境的即插即用

这是实现通用智能的关键：
- 同一套认知架构
- 不需要为每个环境单独编程
- 环境差异由适配器自动处理
"""

from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from unified_concept_space import UnifiedConceptSpace, ConceptType
from unified_reasoning_engine import UnifiedReasoningEngine


@dataclass
class EnvironmentProfile:
    """
    环境配置文件
    
    自动生成的环境特征描述
    """
    environment_id: str
    environment_type: str  # "discrete_grid" | "continuous" | "text" | "mixed"
    
    # 观察空间
    observation_shape: Tuple
    observation_type: str  # "numeric" | "image" | "text" | "mixed"
    
    # 动作空间
    action_space_size: int
    action_type: str  # "discrete" | "continuous"
    action_names: Optional[List[str]]
    
    # 奖励特性
    reward_range: Tuple[float, float]
    reward_sparse: bool  # 奖励是否稀疏
    
    # 其他特性
    episode_length: Optional[int]
    deterministic: bool
    
    # 自动识别的概念
    detected_concepts: List[str]


class UnifiedEnvironmentAdapter:
    """
    统一环境适配器
    
    核心创新：
    1. 不需要为每个环境编写特定代码
    2. 自动识别环境特征并生成配置
    3. 提供统一的感知-行动接口
    4. 自动将环境交互转换为概念学习
    """
    
    def __init__(
        self,
        concept_space: UnifiedConceptSpace,
        reasoning_engine: UnifiedReasoningEngine
    ):
        self._concept_space = concept_space
        self._reasoning_engine = reasoning_engine
        
        # 当前连接的环境
        self._current_env = None
        self._current_profile: Optional[EnvironmentProfile] = None
        
        # 交互历史
        self._interaction_history = []
        
        # 学习到的模式
        self._learned_patterns = {}
    
    def connect_environment(self, env: Any) -> EnvironmentProfile:
        """
        连接新环境
        
        自动识别环境特征并生成配置文件
        
        参数：
        - env: 环境实例（任意类型）
        
        返回：
        - EnvironmentProfile（环境配置）
        """
        self._current_env = env
        
        # 自动识别环境特征
        profile = self._auto_detect_environment(env)
        
        self._current_profile = profile
        
        # 初始化环境概念
        self._initialize_environment_concepts(profile)
        
        return profile
    
    def _auto_detect_environment(self, env: Any) -> EnvironmentProfile:
        """
        自动检测环境特征
        
        策略：
        1. 检查标准接口（gym-like, 自定义接口）
        2. 通过交互探测特征
        3. 生成配置文件
        """
        # 生成环境ID
        env_id = f"env_{id(env)}"
        
        # 检测观察空间
        obs_shape, obs_type = self._detect_observation_space(env)
        
        # 检测动作空间
        action_size, action_type, action_names = self._detect_action_space(env)
        
        # 检测奖励范围（需要交互）
        reward_range = (-float('inf'), float('inf'))  # 默认
        reward_sparse = False  # 默认
        
        # 检测环境类型
        env_type = self._classify_environment_type(obs_shape, obs_type)
        
        # 检测确定性
        deterministic = self._check_deterministic(env)
        
        # 自动检测概念
        detected_concepts = self._detect_concepts(env, obs_shape, action_names)
        
        profile = EnvironmentProfile(
            environment_id=env_id,
            environment_type=env_type,
            observation_shape=obs_shape,
            observation_type=obs_type,
            action_space_size=action_size,
            action_type=action_type,
            action_names=action_names,
            reward_range=reward_range,
            reward_sparse=reward_sparse,
            episode_length=None,
            deterministic=deterministic,
            detected_concepts=detected_concepts
        )
        
        return profile
    
    def _detect_observation_space(self, env: Any) -> Tuple[Tuple, str]:
        """检测观察空间"""
        # 尝试标准接口
        if hasattr(env, 'observation_space'):
            obs_space = env.observation_space
            if hasattr(obs_space, 'shape'):
                shape = obs_space.shape
                if len(shape) == 1:
                    return shape, "numeric"
                elif len(shape) == 2:
                    return shape, "grid"
                elif len(shape) == 3:
                    return shape, "image"
        
        # 尝试获取样本观察
        if hasattr(env, 'reset'):
            try:
                obs = env.reset()
                if isinstance(obs, np.ndarray):
                    return obs.shape, "numeric" if len(obs.shape) == 1 else "grid"
                elif isinstance(obs, (list, tuple)):
                    return (len(obs),), "numeric"
                elif isinstance(obs, dict):
                    return (len(obs),), "structured"
            except:
                pass
        
        # 默认
        return (1,), "unknown"
    
    def _detect_action_space(self, env: Any) -> Tuple[int, str, Optional[List[str]]]:
        """检测动作空间"""
        # 尝试标准接口
        if hasattr(env, 'action_space'):
            action_space = env.action_space
            if hasattr(action_space, 'n'):
                # 离散动作空间
                n = action_space.n
                names = None
                if hasattr(env, 'action_names'):
                    names = env.action_names()
                return n, "discrete", names
        
        # 尝试获取可用动作
        if hasattr(env, 'get_available_actions'):
            try:
                actions = env.get_available_actions()
                return len(actions), "discrete", None
            except:
                pass
        
        # 默认
        return 4, "discrete", None
    
    def _classify_environment_type(self, obs_shape: Tuple, obs_type: str) -> str:
        """分类环境类型"""
        if obs_type == "grid" or (len(obs_shape) == 2 and obs_shape[0] == obs_shape[1]):
            return "discrete_grid"
        elif obs_type == "numeric":
            return "continuous"
        elif obs_type == "structured":
            return "mixed"
        else:
            return "unknown"
    
    def _check_deterministic(self, env: Any) -> bool:
        """检查是否确定性"""
        # 简化：假设大多数环境是确定性的
        return True
    
    def _detect_concepts(
        self,
        env: Any,
        obs_shape: Tuple,
        action_names: Optional[List[str]]
    ) -> List[str]:
        """自动检测环境中的概念"""
        concepts = []
        
        # 根据环境类型检测概念
        if len(obs_shape) == 2:
            concepts.extend(["grid", "cell", "position", "neighbor"])
        
        # 从动作名称提取概念
        if action_names:
            for name in action_names:
                concepts.append(name.lower())
        
        # 通用概念
        concepts.extend(["state", "action", "reward", "transition"])
        
        return concepts
    
    def _initialize_environment_concepts(self, profile: EnvironmentProfile):
        """初始化环境概念"""
        # 为检测到的每个概念创建概念节点
        for concept_name in profile.detected_concepts:
            self._concept_space.add_concept(
                name=concept_name,
                source="experience",
                concept_type=ConceptType.ENTITY,
                properties={"environment": profile.environment_id},
                auto_merge=True
            )
    
    def observe(self, env: Any, observation: Any = None) -> Dict:
        """
        统一的观察接口
        
        将任意格式的观察转换为统一格式
        
        参数：
        - env: 环境实例
        - observation: 观察（可选，如果为None则自动获取）
        
        返回：
        - 统一格式的观察字典
        """
        if observation is None:
            if hasattr(env, 'observe'):
                observation = env.observe()
            elif hasattr(env, 'state'):
                observation = env.state
            else:
                observation = None
        
        # 转换为统一格式
        unified_obs = {
            "raw": observation,
            "features": self._extract_features(observation),
            "concepts": self._identify_concepts(observation),
        }
        
        return unified_obs
    
    def _extract_features(self, observation: Any) -> Dict:
        """提取特征"""
        features = {}
        
        if isinstance(observation, np.ndarray):
            features["shape"] = observation.shape
            features["dtype"] = str(observation.dtype)
            features["min"] = float(np.min(observation))
            features["max"] = float(np.max(observation))
            features["mean"] = float(np.mean(observation))
            features["std"] = float(np.std(observation))
            features["nonzero_count"] = int(np.count_nonzero(observation))
        elif isinstance(observation, (tuple, list)):
            features["length"] = len(observation)
            if observation and isinstance(observation[0], (int, float)):
                features["sum"] = sum(observation)
        elif isinstance(observation, dict):
            features["keys"] = list(observation.keys())
        
        return features
    
    def _identify_concepts(self, observation: Any) -> List[str]:
        """从观察中识别概念"""
        concepts = []
        
        # 基于观察特征识别概念
        if isinstance(observation, np.ndarray):
            if len(observation.shape) == 2:
                concepts.append("grid_state")
            if np.any(observation > 0):
                concepts.append("active_cells")
        
        return concepts
    
    def select_action(self, unified_obs: Dict) -> int:
        """
        统一的动作选择接口
        
        基于概念和推理选择动作
        
        参数：
        - unified_obs: 统一格式的观察
        
        返回：
        - 动作代码
        """
        # 简化版：使用推理引擎选择动作
        query = {
            "type": "rule_application",
            "question": "选择最佳动作",
            "observation": unified_obs,
        }
        
        context = {
            "environment": self._current_profile.environment_id if self._current_profile else "unknown",
            "history": self._interaction_history[-10:] if self._interaction_history else [],
        }
        
        # 推理
        result = self._reasoning_engine.reason(query, context)
        
        # 如果推理有结论，尝试解析动作
        if result.conclusion and result.confidence > 0.5:
            # 尝试从结论中提取动作
            action = self._extract_action_from_conclusion(result.conclusion)
            if action is not None:
                return action
        
        # 否则随机选择（探索）
        if self._current_profile:
            return np.random.randint(0, self._current_profile.action_space_size)
        return 0
    
    def _extract_action_from_conclusion(self, conclusion: str) -> Optional[int]:
        """从推理结论中提取动作"""
        # 简化：查找数字
        import re
        numbers = re.findall(r'\d+', str(conclusion))
        if numbers:
            action = int(numbers[0])
            if self._current_profile and 0 <= action < self._current_profile.action_space_size:
                return action
        return None
    
    def learn_from_interaction(
        self,
        observation: Dict,
        action: int,
        next_observation: Dict,
        reward: float,
        done: bool
    ):
        """
        从交互中学习
        
        将环境交互转换为概念学习
        
        参数：
        - observation: 当前观察
        - action: 执行的动作
        - next_observation: 下一个观察
        - reward: 奖励
        - done: 是否结束
        """
        # 记录交互历史
        self._interaction_history.append({
            "observation": observation,
            "action": action,
            "next_observation": next_observation,
            "reward": reward,
            "done": done,
        })
        
        # 学习因果关系
        if reward != 0:
            self._learn_causal_relation(action, reward)
        
        # 学习状态转移规律
        self._learn_transition_pattern(observation, action, next_observation)
    
    def _learn_causal_relation(self, action: int, reward: float):
        """学习因果关系"""
        # 创建因果概念
        action_name = f"action_{action}"
        
        if reward > 0:
            result_name = "positive_outcome"
        else:
            result_name = "negative_outcome"
        
        # 添加动作概念
        self._concept_space.add_concept(
            name=action_name,
            source="experience",
            concept_type=ConceptType.ACTION,
            properties={"causes": [result_name]},
            auto_merge=True
        )
        
        # 添加结果概念
        self._concept_space.add_concept(
            name=result_name,
            source="experience",
            concept_type=ConceptType.STATE,
            properties={"value": reward},
            auto_merge=True
        )
    
    def _learn_transition_pattern(
        self,
        observation: Dict,
        action: int,
        next_observation: Dict
    ):
        """学习状态转移规律"""
        # 简化：检测简单模式
        obs_features = observation.get("features", {})
        next_features = next_observation.get("features", {})
        
        # 如果有明显变化，记录为规律
        if "mean" in obs_features and "mean" in next_features:
            delta = next_features["mean"] - obs_features["mean"]
            if abs(delta) > 0.1:
                pattern_name = f"action_{action}_changes_mean"
                self._concept_space.add_concept(
                    name=pattern_name,
                    source="experience",
                    concept_type=ConceptType.RULE,
                    properties={"delta": delta, "action": action},
                    auto_merge=True
                )
    
    def get_environment_profile(self) -> Optional[EnvironmentProfile]:
        """获取当前环境配置"""
        return self._current_profile
    
    def get_interaction_stats(self) -> Dict:
        """获取交互统计"""
        if not self._interaction_history:
            return {"total_interactions": 0}
        
        total = len(self._interaction_history)
        total_reward = sum(h["reward"] for h in self._interaction_history)
        
        return {
            "total_interactions": total,
            "total_reward": total_reward,
            "avg_reward": total_reward / total if total > 0 else 0,
        }
