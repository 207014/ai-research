"""
规则推理环境适配器 (Rule Reasoning Environment Adapter)

Phase E7: 验证传递性迁移和多源融合

核心特点：
- 符号状态空间（离散属性组合）
- 推理动作空间（分类/匹配/推断）
- 规则学习任务
- 测试抽象推理能力

这是验证迁移能力通用性的极限测试：
- 不同于Memory（数值计算）
- 不同于2048（网格合并）
- 不同于CartPole（连续控制）
- 纯符号推理，跨模态迁移的终极挑战！
"""

from typing import Dict, List, Optional, Tuple, Any, Callable
import random
from dataclasses import dataclass


@dataclass
class RuleReasoningObservation:
    """规则推理观测（统一格式）"""
    observation_id: str
    environment_id: str
    timestamp: float
    
    # 原始状态（符号）
    raw_state: Dict[str, str]
    
    # 状态向量（编码为数值）
    state_vector: List[float]
    
    # 语义描述
    state_summary: str
    
    # 特征
    features: Dict[str, Any]


@dataclass
class RuleReasoningAction:
    """规则推理动作（统一格式）"""
    action_id: str
    action_code: int
    action_name: str
    parameters: Dict


class RuleReasoningEnvironmentAdapter:
    """
    规则推理环境适配器
    
    特点：
    - 符号状态（离散属性）
    - 推理动作（分类/匹配/推断）
    - 需要规则学习
    - 验证抽象推理和跨模态迁移
    """
    
    # 属性定义
    COLORS = ['red', 'blue', 'green', 'yellow']
    SHAPES = ['circle', 'square', 'triangle']
    SIZES = ['small', 'large']
    
    # 动作定义
    ACTIONS = ['classify_A', 'classify_B', 'match_template', 'infer_rule']
    
    def __init__(self, difficulty: str = 'easy'):
        """
        初始化环境
        
        difficulty:
          'easy': 单一规则（如"红色→A"）
          'medium': 组合规则（如"红色圆形→A"）
          'hard': 复杂规则（如"红色或大→A"）
        """
        if difficulty not in ['easy', 'medium', 'hard']:
            raise ValueError(f"Invalid difficulty: {difficulty}. Must be 'easy', 'medium', or 'hard'")
        
        self.difficulty = difficulty
        
        # 环境标识
        self._environment_id = "rule_reasoning"
        self._environment_version = "v1"
        
        # 当前规则
        self.current_rule: Optional[Callable] = None
        self.rule_description: str = ""
        
        # 当前对象
        self.current_object: Optional[Dict[str, str]] = None
        
        # 交互统计
        self.objects_seen = 0
        self.correct_inferences = 0
        self.total_inferences = 0
        self.episode_count = 0
        
        # 生成规则
        self._generate_rule()
    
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
        
        返回符号空间定义
        """
        return {
            'type': 'symbolic',
            'attributes': {
                'color': self.COLORS,
                'shape': self.SHAPES,
                'size': self.SIZES
            },
            'encoding': 'one-hot',
            'vector_size': len(self.COLORS) + len(self.SHAPES) + len(self.SIZES)
        }
    
    @property
    def action_space(self) -> Dict:
        """
        动作空间描述
        
        返回推理动作定义
        """
        return {
            'type': 'discrete',
            'n': 4,
            'actions': self.ACTIONS,
            'description': 'Reasoning actions for classification and inference'
        }
    
    def reset(self) -> RuleReasoningObservation:
        """
        重置环境并生成新规则
        
        返回：第一个对象的Observation
        """
        # 生成新规则
        self._generate_rule()
        
        # 重置统计
        self.objects_seen = 0
        self.correct_inferences = 0
        self.total_inferences = 0
        self.episode_count += 1
        
        # 生成第一个对象
        self.current_object = self._generate_object()
        
        return self._create_observation(self.current_object)
    
    def step(self, action: int) -> Tuple[RuleReasoningObservation, float, bool, Dict]:
        """
        执行推理动作
        
        逻辑：
        1. 根据当前对象和规则判断正确答案
        2. 比较action与正确答案
        3. 给予奖励
        4. 生成下一个对象
        
        参数：
        - action: 动作代码（0-3）
        
        返回：
        - observation: 新观测
        - reward: 奖励
        - done: 是否结束（本环境不会结束）
        - info: 额外信息
        """
        # 验证动作
        if not isinstance(action, (int)):
            raise TypeError(f"Action must be int, got {type(action)}")
        if action not in range(4):
            raise ValueError(f"Action must be 0-3, got {action}")
        
        # 检查动作是否正确
        is_correct = self._check_action(action, self.current_object)
        
        # 计算奖励
        if is_correct:
            reward = 1.0
            self.correct_inferences += 1
        else:
            reward = -0.1
        
        self.total_inferences += 1
        
        # 生成下一个对象
        self.objects_seen += 1
        self.current_object = self._generate_object()
        
        # 创建观测
        observation = self._create_observation(self.current_object)
        
        # 额外信息
        info = {
            'correct': is_correct,
            'accuracy': self.correct_inferences / self.total_inferences if self.total_inferences > 0 else 0.0,
            'objects_seen': self.objects_seen,
            'rule_description': self.rule_description,
            'action_name': self.ACTIONS[action]
        }
        
        # 本环境不会自然结束
        done = False
        
        return observation, float(reward), done, info
    
    def _generate_rule(self):
        """
        根据difficulty生成规则
        
        easy: 单属性规则
          "color == 'red' → classify_A"
        
        medium: 组合规则
          "color == 'red' AND shape == 'circle' → classify_A"
        
        hard: 复杂规则
          "(color == 'red' OR size == 'large') AND shape != 'square' → classify_A"
        """
        if self.difficulty == 'easy':
            # 单属性规则
            attribute = random.choice(['color', 'shape', 'size'])
            
            if attribute == 'color':
                value = random.choice(self.COLORS)
                self.current_rule = lambda obj: 0 if obj['color'] == value else 1  # classify_A or classify_B
                self.rule_description = f"color == '{value}' → classify_A"
            
            elif attribute == 'shape':
                value = random.choice(self.SHAPES)
                self.current_rule = lambda obj: 0 if obj['shape'] == value else 1
                self.rule_description = f"shape == '{value}' → classify_A"
            
            else:  # size
                value = random.choice(self.SIZES)
                self.current_rule = lambda obj: 0 if obj['size'] == value else 1
                self.rule_description = f"size == '{value}' → classify_A"
        
        elif self.difficulty == 'medium':
            # 组合规则（AND）
            color = random.choice(self.COLORS)
            shape = random.choice(self.SHAPES)
            
            self.current_rule = lambda obj: 0 if (obj['color'] == color and obj['shape'] == shape) else 1
            self.rule_description = f"color == '{color}' AND shape == '{shape}' → classify_A"
        
        else:  # hard
            # 复杂规则（OR + AND + NOT）
            color = random.choice(self.COLORS)
            size = random.choice(self.SIZES)
            shape = random.choice(self.SHAPES)
            
            def complex_rule(obj):
                condition1 = obj['color'] == color or obj['size'] == size
                condition2 = obj['shape'] != shape
                return 0 if (condition1 and condition2) else 1
            
            self.current_rule = complex_rule
            self.rule_description = f"(color == '{color}' OR size == '{size}') AND shape != '{shape}' → classify_A"
    
    def _generate_object(self) -> Dict[str, str]:
        """
        随机生成一个对象
        
        返回符号状态字典
        """
        return {
            'color': random.choice(self.COLORS),
            'shape': random.choice(self.SHAPES),
            'size': random.choice(self.SIZES)
        }
    
    def _check_action(self, action: int, obj: Dict[str, str]) -> bool:
        """检查动作是否符合当前规则"""
        # 获取规则期望的动作
        expected_action = self.current_rule(obj)
        
        # 比较
        return action == expected_action
    
    def _create_observation(self, obj: Dict[str, str]) -> RuleReasoningObservation:
        """创建观测对象"""
        # 符号状态编码为向量（one-hot）
        state_vector = self._encode_symbolic_state(obj)
        
        # 语义描述
        state_summary = f"{obj['color']} {obj['size']} {obj['shape']}"
        
        # 提取特征
        features = self._extract_features(obj)
        
        # 创建观测ID
        obs_id = f"rule_reasoning_obs_{self.episode_count}_{self.objects_seen}"
        
        return RuleReasoningObservation(
            observation_id=obs_id,
            environment_id=self._environment_id,
            timestamp=float(self.objects_seen),
            raw_state=obj.copy(),
            state_vector=state_vector,
            state_summary=state_summary,
            features=features
        )
    
    def _encode_symbolic_state(self, obj: Dict[str, str]) -> List[float]:
        """
        将符号状态编码为数值向量（one-hot）
        
        编码顺序：[color_one_hot] + [shape_one_hot] + [size_one_hot]
        """
        vector = []
        
        # 编码颜色
        for color in self.COLORS:
            vector.append(1.0 if obj['color'] == color else 0.0)
        
        # 编码形状
        for shape in self.SHAPES:
            vector.append(1.0 if obj['shape'] == shape else 0.0)
        
        # 编码大小
        for size in self.SIZES:
            vector.append(1.0 if obj['size'] == size else 0.0)
        
        return vector
    
    def _extract_features(self, obj: Dict[str, str]) -> Dict[str, Any]:
        """提取符号特征"""
        features = {
            # 原始属性
            'color': obj['color'],
            'shape': obj['shape'],
            'size': obj['size'],
            
            # 属性索引
            'color_index': self.COLORS.index(obj['color']),
            'shape_index': self.SHAPES.index(obj['shape']),
            'size_index': self.SIZES.index(obj['size']),
            
            # 布尔特征
            'is_red': obj['color'] == 'red',
            'is_blue': obj['color'] == 'blue',
            'is_circle': obj['shape'] == 'circle',
            'is_square': obj['shape'] == 'square',
            'is_large': obj['size'] == 'large',
            'is_small': obj['size'] == 'small',
            
            # 组合特征
            'is_red_circle': obj['color'] == 'red' and obj['shape'] == 'circle',
            'is_large_square': obj['size'] == 'large' and obj['shape'] == 'square',
        }
        
        return features
    
    def get_environment_profile(self) -> Dict:
        """
        环境特征描述
        
        返回完整的环境配置文件
        """
        return {
            # 基本信息
            'environment_id': self._environment_id,
            'environment_version': self._environment_version,
            'type': 'symbolic_reasoning',
            'difficulty': self.difficulty,
            
            # 空间描述
            'state_space': 'symbolic',
            'state_type': 'discrete_attributes',
            'action_space': 'discrete',
            'action_count': 4,
            'action_names': self.ACTIONS,
            
            # 环境特性
            'deterministic': True,
            'reward_sparse': False,
            'spatial': False,
            'temporal': False,
            'stochastic': False,
            
            # 任务特性（关键标记）
            'requires_abstraction': True,  # 需要抽象推理
            'symbolic_reasoning': True,  # 符号推理
            'rule_learning': True,  # 规则学习
            'concept_formation': True,  # 概念形成
            
            # 奖励特性
            'reward_correct': 1.0,
            'reward_incorrect': -0.1,
            'reward_rule_discovery': 2.0,
            
            # 难度相关
            'rule_complexity': {
                'easy': 'single_attribute',
                'medium': 'conjunctive',
                'hard': 'disjunctive_with_negation'
            }[self.difficulty],
            
            # 统计
            'total_episodes': self.episode_count,
            'total_objects': self.objects_seen,
            'correct_inferences': self.correct_inferences,
            'accuracy': self.correct_inferences / self.total_inferences if self.total_inferences > 0 else 0.0,
        }
    
    def get_stats(self) -> Dict:
        """获取交互统计"""
        return {
            'episodes': self.episode_count,
            'objects_seen': self.objects_seen,
            'correct_inferences': self.correct_inferences,
            'total_inferences': self.total_inferences,
            'accuracy': self.correct_inferences / self.total_inferences if self.total_inferences > 0 else 0.0,
        }
    
    def get_rule_hint(self) -> str:
        """获取规则提示（用于调试）"""
        return self.rule_description


# 便捷函数
def create_rule_reasoning_adapter(difficulty: str = 'easy') -> RuleReasoningEnvironmentAdapter:
    """创建规则推理适配器"""
    return RuleReasoningEnvironmentAdapter(difficulty=difficulty)


__all__ = [
    'RuleReasoningEnvironmentAdapter',
    'RuleReasoningObservation',
    'RuleReasoningAction',
    'create_rule_reasoning_adapter',
]
