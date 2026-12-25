"""
Phase E9: 自主目标生成器

基于好奇心、能力边界和知识缺口自主生成学习目标
"""

from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import numpy as np


class GoalType(Enum):
    """目标类型"""
    EXPLORE_UNKNOWN = "explore_unknown"      # 探索未知区域
    IMPROVE_SKILL = "improve_skill"          # 提升已有技能
    DISCOVER_PATTERN = "discover_pattern"    # 发现新模式
    TEST_HYPOTHESIS = "test_hypothesis"      # 测试假设
    FILL_KNOWLEDGE_GAP = "fill_gap"          # 填补知识缺口
    CHALLENGE_BOUNDARY = "challenge_boundary" # 挑战能力边界


@dataclass
class AutonomousGoal:
    """自主生成的目标"""
    goal_id: str
    goal_type: GoalType
    description: str
    abstraction_level: int  # 1-4
    priority: float  # 0.0-1.0
    expected_learning: float  # 预期学习收益 0.0-1.0
    curiosity_score: float  # 好奇心得分 0.0-1.0
    difficulty: float  # 难度 0.0-1.0
    context: Dict  # 相关上下文
    generated_at: int  # 生成周期


class CuriosityDrivenGoalGenerator:
    """
    好奇心驱动的目标生成器
    
    核心机制：
    1. 好奇心来源：
       - 新奇性（novelty）：遇到从未见过的状态/情况
       - 不确定性（uncertainty）：预测误差大的区域
       - 惊讶度（surprise）：实际结果与预期差异大
       - 复杂性（complexity）：复杂但可学的模式
    
    2. 目标生成策略：
       - 探索未知：向好奇心高的区域移动
       - 提升技能：在不确定性高的任务上练习
       - 发现模式：在复杂区域寻找规律
       - 测试假设：验证不确定的概念
       - 填补缺口：学习缺失的知识
       - 挑战边界：尝试能力边界外的任务
    """
    
    def __init__(self):
        self.goal_counter = 0
        self.generated_goals: List[AutonomousGoal] = []
        
        # 好奇心状态
        self.novelty_scores: Dict[str, float] = {}  # 新奇性得分
        self.uncertainty_map: Dict[str, float] = {}  # 不确定性地图
        self.surprise_history: List[float] = []  # 惊讶历史
        
        # 知识状态
        self.explored_states: set = set()  # 已探索状态
        self.skill_performance: Dict[str, List[float]] = {}  # 技能表现历史
        self.known_patterns: List[Dict] = []  # 已知模式
        self.knowledge_gaps: List[Dict] = []  # 知识缺口
        
        # 能力边界
        self.capability_boundary: Dict[str, float] = {}  # 能力边界
        
    def generate_goals(
        self,
        current_state: Dict,
        agent_state: Dict,
        cycle: int,
        max_goals: int = 5
    ) -> List[AutonomousGoal]:
        """
        生成自主目标
        
        参数：
        - current_state: 当前环境状态
        - agent_state: 智能体状态（概念、技能、性能等）
        - cycle: 当前周期
        - max_goals: 最多生成目标数
        
        返回：目标列表，按优先级排序
        """
        goals = []
        
        # 更新内部状态
        self._update_curiosity_state(current_state, agent_state)
        self._update_knowledge_state(agent_state)
        self._update_capability_boundary(agent_state)
        
        # 1. 探索未知区域
        explore_goals = self._generate_exploration_goals(current_state, cycle)
        goals.extend(explore_goals)
        
        # 2. 提升技能
        skill_goals = self._generate_skill_improvement_goals(agent_state, cycle)
        goals.extend(skill_goals)
        
        # 3. 发现新模式
        pattern_goals = self._generate_pattern_discovery_goals(agent_state, cycle)
        goals.extend(pattern_goals)
        
        # 4. 测试假设
        hypothesis_goals = self._generate_hypothesis_testing_goals(agent_state, cycle)
        goals.extend(hypothesis_goals)
        
        # 5. 填补知识缺口
        gap_goals = self._generate_gap_filling_goals(agent_state, cycle)
        goals.extend(gap_goals)
        
        # 6. 挑战能力边界
        boundary_goals = self._generate_boundary_challenging_goals(agent_state, cycle)
        goals.extend(boundary_goals)
        
        # 排序并限制数量
        goals.sort(key=lambda g: g.priority, reverse=True)
        selected_goals = goals[:max_goals]
        
        # 记录
        self.generated_goals.extend(selected_goals)
        
        return selected_goals
    
    def _update_curiosity_state(self, current_state: Dict, agent_state: Dict):
        """更新好奇心状态"""
        # 计算新奇性
        state_signature = self._get_state_signature(current_state)
        if state_signature not in self.explored_states:
            self.novelty_scores[state_signature] = 1.0
            self.explored_states.add(state_signature)
        else:
            # 已见过，新奇性降低
            if state_signature in self.novelty_scores:
                self.novelty_scores[state_signature] *= 0.9
        
        # 计算不确定性（预测误差）
        prediction_errors = agent_state.get('prediction_errors', [])
        if prediction_errors:
            avg_error = np.mean(prediction_errors[-10:]) if len(prediction_errors) >= 10 else np.mean(prediction_errors)
            self.uncertainty_map[state_signature] = min(1.0, avg_error)
        
        # 记录惊讶度
        surprise = agent_state.get('surprise', 0.0)
        self.surprise_history.append(surprise)
    
    def _update_knowledge_state(self, agent_state: Dict):
        """更新知识状态"""
        # 更新已知模式
        concepts = agent_state.get('concepts', [])
        self.known_patterns = [
            c for c in concepts 
            if c.get('type') == 'rule' or c.get('type') == 'strategy'
        ]
        
        # 识别知识缺口
        # 缺口 = 高不确定性区域 + 低覆盖区域
        self.knowledge_gaps = []
        for state_sig, uncertainty in self.uncertainty_map.items():
            if uncertainty > 0.5:  # 高不确定性
                self.knowledge_gaps.append({
                    'state': state_sig,
                    'uncertainty': uncertainty,
                    'type': 'high_uncertainty'
                })
    
    def _update_capability_boundary(self, agent_state: Dict):
        """更新能力边界"""
        # 能力边界 = 技能成功率的边缘
        for skill_name, performance in self.skill_performance.items():
            if len(performance) >= 5:
                recent_perf = np.mean(performance[-5:])
                self.capability_boundary[skill_name] = recent_perf
    
    def _generate_exploration_goals(self, current_state: Dict, cycle: int) -> List[AutonomousGoal]:
        """生成探索目标"""
        goals = []
        
        # 找最新奇的区域
        if self.novelty_scores:
            top_novel = sorted(
                self.novelty_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )[:3]
            
            for state_sig, novelty in top_novel:
                if novelty > 0.3:  # 足够新奇
                    goal = AutonomousGoal(
                        goal_id=f"explore_{self.goal_counter}",
                        goal_type=GoalType.EXPLORE_UNKNOWN,
                        description=f"探索新奇区域 {state_sig[:20]}",
                        abstraction_level=1,
                        priority=novelty * 0.8,  # 探索优先级中等
                        expected_learning=novelty,
                        curiosity_score=novelty,
                        difficulty=0.5,
                        context={'target_state': state_sig, 'novelty': novelty},
                        generated_at=cycle
                    )
                    goals.append(goal)
                    self.goal_counter += 1
        
        return goals
    
    def _generate_skill_improvement_goals(self, agent_state: Dict, cycle: int) -> List[AutonomousGoal]:
        """生成技能提升目标"""
        goals = []
        
        # 找表现不佳的技能
        for skill_name, performance in self.skill_performance.items():
            if len(performance) >= 3:
                recent_perf = np.mean(performance[-3:])
                if recent_perf < 0.7:  # 表现不够好
                    improvement_potential = 1.0 - recent_perf
                    
                    goal = AutonomousGoal(
                        goal_id=f"improve_{self.goal_counter}",
                        goal_type=GoalType.IMPROVE_SKILL,
                        description=f"提升技能 {skill_name}",
                        abstraction_level=2,
                        priority=improvement_potential * 0.7,
                        expected_learning=improvement_potential * 0.8,
                        curiosity_score=0.5,
                        difficulty=0.6,
                        context={'skill': skill_name, 'current_perf': recent_perf},
                        generated_at=cycle
                    )
                    goals.append(goal)
                    self.goal_counter += 1
        
        return goals
    
    def _generate_pattern_discovery_goals(self, agent_state: Dict, cycle: int) -> List[AutonomousGoal]:
        """生成模式发现目标"""
        goals = []
        
        # 在高不确定性但有结构的区域寻找模式
        complex_regions = [
            (sig, unc) for sig, unc in self.uncertainty_map.items()
            if 0.4 < unc < 0.8  # 不太确定但不是完全随机
        ]
        
        if complex_regions:
            # 选最有希望的
            complex_regions.sort(key=lambda x: x[1], reverse=True)
            for sig, unc in complex_regions[:2]:
                goal = AutonomousGoal(
                    goal_id=f"pattern_{self.goal_counter}",
                    goal_type=GoalType.DISCOVER_PATTERN,
                    description=f"发现区域 {sig[:20]} 的模式",
                    abstraction_level=3,
                    priority=unc * 0.9,  # 高优先级
                    expected_learning=unc,
                    curiosity_score=unc,
                    difficulty=0.7,
                    context={'region': sig, 'uncertainty': unc},
                    generated_at=cycle
                )
                goals.append(goal)
                self.goal_counter += 1
        
        return goals
    
    def _generate_hypothesis_testing_goals(self, agent_state: Dict, cycle: int) -> List[AutonomousGoal]:
        """生成假设测试目标"""
        goals = []
        
        # 测试低质量的概念（假设）
        concepts = agent_state.get('concepts', [])
        uncertain_concepts = [
            c for c in concepts
            if c.get('quality', 1.0) < 0.6 and c.get('type') == 'rule'
        ]
        
        for concept in uncertain_concepts[:2]:
            goal = AutonomousGoal(
                goal_id=f"test_{self.goal_counter}",
                goal_type=GoalType.TEST_HYPOTHESIS,
                description=f"验证假设: {concept.get('name', 'unknown')}",
                abstraction_level=2,
                priority=0.8,
                expected_learning=0.7,
                curiosity_score=0.8,
                difficulty=0.5,
                context={'concept': concept},
                generated_at=cycle
            )
            goals.append(goal)
            self.goal_counter += 1
        
        return goals
    
    def _generate_gap_filling_goals(self, agent_state: Dict, cycle: int) -> List[AutonomousGoal]:
        """生成知识缺口填补目标"""
        goals = []
        
        # 针对每个知识缺口生成目标
        for gap in self.knowledge_gaps[:2]:
            goal = AutonomousGoal(
                goal_id=f"fill_{self.goal_counter}",
                goal_type=GoalType.FILL_KNOWLEDGE_GAP,
                description=f"填补知识缺口: {gap['type']}",
                abstraction_level=2,
                priority=gap['uncertainty'] * 0.85,
                expected_learning=gap['uncertainty'],
                curiosity_score=0.7,
                difficulty=0.6,
                context=gap,
                generated_at=cycle
            )
            goals.append(goal)
            self.goal_counter += 1
        
        return goals
    
    def _generate_boundary_challenging_goals(self, agent_state: Dict, cycle: int) -> List[AutonomousGoal]:
        """生成能力边界挑战目标"""
        goals = []
        
        # 挑战接近但未达到的能力
        for skill, boundary in self.capability_boundary.items():
            if 0.5 < boundary < 0.8:  # 中等水平，有提升空间
                challenge_level = 1.0 - boundary
                
                goal = AutonomousGoal(
                    goal_id=f"challenge_{self.goal_counter}",
                    goal_type=GoalType.CHALLENGE_BOUNDARY,
                    description=f"挑战 {skill} 的能力边界",
                    abstraction_level=3,
                    priority=challenge_level * 0.75,
                    expected_learning=challenge_level * 0.9,
                    curiosity_score=challenge_level,
                    difficulty=0.8,
                    context={'skill': skill, 'boundary': boundary},
                    generated_at=cycle
                )
                goals.append(goal)
                self.goal_counter += 1
        
        return goals
    
    def _get_state_signature(self, state: Dict) -> str:
        """获取状态签名（用于新奇性判断）"""
        # 简化：使用状态的字符串表示
        # 实际应用中可以用更精细的特征提取
        return str(sorted(state.items()))
    
    def update_goal_outcome(
        self,
        goal_id: str,
        success: bool,
        learning_gain: float,
        skill_name: Optional[str] = None
    ):
        """
        更新目标结果
        
        用于学习：哪些类型的目标带来更多学习收益
        """
        # 更新技能表现
        if skill_name:
            if skill_name not in self.skill_performance:
                self.skill_performance[skill_name] = []
            self.skill_performance[skill_name].append(1.0 if success else 0.0)
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        if not self.generated_goals:
            return {
                'total_goals': 0,
                'by_type': {},
                'avg_priority': 0.0,
                'avg_curiosity': 0.0
            }
        
        by_type = {}
        for goal in self.generated_goals:
            type_name = goal.goal_type.value
            by_type[type_name] = by_type.get(type_name, 0) + 1
        
        return {
            'total_goals': len(self.generated_goals),
            'by_type': by_type,
            'avg_priority': np.mean([g.priority for g in self.generated_goals]),
            'avg_curiosity': np.mean([g.curiosity_score for g in self.generated_goals]),
            'explored_states': len(self.explored_states),
            'knowledge_gaps': len(self.knowledge_gaps),
        }


if __name__ == "__main__":
    # 演示
    print("=== 测试自主目标生成器 ===\n")
    
    generator = CuriosityDrivenGoalGenerator()
    
    # 模拟10个周期
    for cycle in range(10):
        # 模拟状态
        current_state = {
            'position': cycle,
            'value': np.random.randint(0, 10)
        }
        
        agent_state = {
            'concepts': [
                {'name': 'rule_1', 'type': 'rule', 'quality': 0.5},
                {'name': 'action_1', 'type': 'action', 'quality': 0.8},
            ],
            'prediction_errors': [0.3, 0.4, 0.5],
            'surprise': 0.6 if cycle == 5 else 0.2,
        }
        
        # 生成目标
        goals = generator.generate_goals(current_state, agent_state, cycle, max_goals=3)
        
        print(f"周期 {cycle}: 生成 {len(goals)} 个目标")
        for goal in goals:
            print(f"  - [{goal.goal_type.value}] {goal.description}")
            print(f"    优先级={goal.priority:.2f}, 好奇心={goal.curiosity_score:.2f}, 预期学习={goal.expected_learning:.2f}")
        print()
    
    # 统计
    stats = generator.get_statistics()
    print("\n### 统计信息")
    print(f"总目标数: {stats['total_goals']}")
    print(f"探索状态数: {stats['explored_states']}")
    print(f"平均优先级: {stats['avg_priority']:.2f}")
    print(f"平均好奇心: {stats['avg_curiosity']:.2f}")
    print("\n按类型分布:")
    for goal_type, count in stats['by_type'].items():
        print(f"  {goal_type}: {count}")
