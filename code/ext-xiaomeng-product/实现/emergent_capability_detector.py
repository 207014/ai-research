"""
Phase E9: 能力涌现检测器

实时检测新能力的涌现：组合能力、跨域迁移、抽象推理等
"""

from typing import List, Dict, Optional, Set, Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np


class EmergentCapability(Enum):
    """涌现能力类型"""
    COMBINATION = "combination"        # 组合能力：A+B→C
    CROSS_DOMAIN = "cross_domain"      # 跨域迁移：领域X→领域Y
    ABSTRACTION = "abstraction"        # 抽象推理：L1→L3
    GENERALIZATION = "generalization"  # 泛化能力：特例→通用
    META_LEARNING = "meta_learning"    # 元学习：学会学习
    CREATIVITY = "creativity"          # 创造力：生成新模式
    ANALOGICAL = "analogical"          # 类比推理：A:B::C:D
    HIERARCHICAL = "hierarchical"      # 层次规划：目标分解


@dataclass
class CapabilityEvent:
    """能力涌现事件"""
    event_id: str
    capability_type: EmergentCapability
    description: str
    detected_at: int  # 检测周期
    confidence: float  # 0.0-1.0
    evidence: List[Dict]  # 支持证据
    related_concepts: List[str]  # 相关概念ID
    performance_gain: float  # 性能提升
    
    def __repr__(self):
        return f"<{self.capability_type.value} @ cycle {self.detected_at}, conf={self.confidence:.2f}>"


class EmergentCapabilityDetector:
    """
    能力涌现检测器
    
    核心机制：
    1. 组合能力检测：
       - 检测是否能组合使用多个技能
       - A单独、B单独都不能，但A+B可以
    
    2. 跨域迁移检测：
       - 在领域X学习，在领域Y成功应用
       - 监控跨环境的知识复用
    
    3. 抽象推理检测：
       - 从具体案例推导出抽象规则
       - L1→L2→L3的层次跃迁
    
    4. 泛化能力检测：
       - 从训练集泛化到测试集
       - 在未见组合上成功
    
    5. 元学习检测：
       - 学习速度加快
       - 学习策略改进
    
    6. 创造力检测：
       - 生成训练数据中不存在的模式
       - 组合创新
    
    7. 类比推理检测：
       - A:B::C:D类型的推理
       - 结构相似性识别
    
    8. 层次规划检测：
       - 目标自动分解
       - 多层次执行
    """
    
    def __init__(self):
        self.event_counter = 0
        self.detected_events: List[CapabilityEvent] = []
        
        # 历史记录
        self.skill_usage_history: Dict[str, List[Tuple[int, bool]]] = {}  # skill -> [(cycle, success)]
        self.combination_history: Dict[str, List[bool]] = {}  # "skill1+skill2" -> [success]
        self.domain_transfer_history: Dict[str, List[Dict]] = {}  # "domain1->domain2" -> [events]
        self.abstraction_history: List[Dict] = []  # 抽象层次变化
        self.learning_speed_history: List[float] = []  # 学习速度
        
        # 基线
        self.baseline_learning_speed: Optional[float] = None
        self.baseline_success_rate: Optional[float] = None
    
    def detect_capabilities(
        self,
        agent_state: Dict,
        cycle: int,
        environment: Optional[str] = None
    ) -> List[CapabilityEvent]:
        """
        检测能力涌现
        
        参数：
        - agent_state: 智能体状态（概念、技能、性能等）
        - cycle: 当前周期
        - environment: 当前环境（可选）
        
        返回：检测到的涌现事件列表
        """
        events = []
        
        # 更新历史
        self._update_history(agent_state, cycle, environment)
        
        # 1. 组合能力检测
        combination_events = self._detect_combination_capability(agent_state, cycle)
        events.extend(combination_events)
        
        # 2. 跨域迁移检测
        if environment:
            transfer_events = self._detect_cross_domain_transfer(agent_state, cycle, environment)
            events.extend(transfer_events)
        
        # 3. 抽象推理检测
        abstraction_events = self._detect_abstraction_capability(agent_state, cycle)
        events.extend(abstraction_events)
        
        # 4. 泛化能力检测
        generalization_events = self._detect_generalization_capability(agent_state, cycle)
        events.extend(generalization_events)
        
        # 5. 元学习检测
        meta_learning_events = self._detect_meta_learning(agent_state, cycle)
        events.extend(meta_learning_events)
        
        # 6. 创造力检测
        creativity_events = self._detect_creativity(agent_state, cycle)
        events.extend(creativity_events)
        
        # 7. 类比推理检测
        analogical_events = self._detect_analogical_reasoning(agent_state, cycle)
        events.extend(analogical_events)
        
        # 8. 层次规划检测
        hierarchical_events = self._detect_hierarchical_planning(agent_state, cycle)
        events.extend(hierarchical_events)
        
        # 记录
        self.detected_events.extend(events)
        
        return events
    
    def _update_history(self, agent_state: Dict, cycle: int, environment: Optional[str]):
        """更新历史记录"""
        # 更新技能使用历史
        for skill in agent_state.get('skills', []):
            skill_name = skill.get('name', 'unknown')
            success = skill.get('last_success', False)
            if skill_name not in self.skill_usage_history:
                self.skill_usage_history[skill_name] = []
            self.skill_usage_history[skill_name].append((cycle, success))
        
        # 更新学习速度
        learning_rate = agent_state.get('learning_rate', 0.0)
        self.learning_speed_history.append(learning_rate)
        
        # 建立基线（前100周期）
        if cycle == 100:
            if self.learning_speed_history:
                self.baseline_learning_speed = np.mean(self.learning_speed_history)
            success_rates = [
                sum(1 for _, s in history if s) / len(history)
                for history in self.skill_usage_history.values()
                if len(history) > 0
            ]
            if success_rates:
                self.baseline_success_rate = np.mean(success_rates)
    
    def _detect_combination_capability(self, agent_state: Dict, cycle: int) -> List[CapabilityEvent]:
        """检测组合能力"""
        events = []
        
        # 检查是否有成功的技能组合
        combinations = agent_state.get('skill_combinations', [])
        for combo in combinations:
            skill1 = combo.get('skill1')
            skill2 = combo.get('skill2')
            success = combo.get('success', False)
            
            if not success or not skill1 or not skill2:
                continue
            
            combo_key = f"{skill1}+{skill2}"
            
            # 记录
            if combo_key not in self.combination_history:
                self.combination_history[combo_key] = []
            self.combination_history[combo_key].append(success)
            
            # 检测：组合成功率 > 单独成功率
            if len(self.combination_history[combo_key]) >= 3:
                combo_success_rate = np.mean(self.combination_history[combo_key])
                
                skill1_success = self._get_skill_success_rate(skill1)
                skill2_success = self._get_skill_success_rate(skill2)
                
                # 涌现：组合效果 > 单独效果之和
                if combo_success_rate > 0.7 and combo_success_rate > max(skill1_success, skill2_success) + 0.2:
                    event = CapabilityEvent(
                        event_id=f"emerge_{self.event_counter}",
                        capability_type=EmergentCapability.COMBINATION,
                        description=f"组合能力涌现: {skill1}+{skill2}",
                        detected_at=cycle,
                        confidence=combo_success_rate,
                        evidence=[{
                            'combo_success': combo_success_rate,
                            'skill1_success': skill1_success,
                            'skill2_success': skill2_success
                        }],
                        related_concepts=[skill1, skill2],
                        performance_gain=combo_success_rate - max(skill1_success, skill2_success)
                    )
                    events.append(event)
                    self.event_counter += 1
        
        return events
    
    def _detect_cross_domain_transfer(
        self,
        agent_state: Dict,
        cycle: int,
        current_environment: str
    ) -> List[CapabilityEvent]:
        """检测跨域迁移"""
        events = []
        
        # 检查是否有跨环境的概念应用
        transfers = agent_state.get('concept_transfers', [])
        for transfer in transfers:
            source_env = transfer.get('source_environment')
            target_env = transfer.get('target_environment', current_environment)
            concept = transfer.get('concept')
            success = transfer.get('success', False)
            
            if not source_env or source_env == target_env:
                continue
            
            transfer_key = f"{source_env}->{target_env}"
            
            if transfer_key not in self.domain_transfer_history:
                self.domain_transfer_history[transfer_key] = []
            self.domain_transfer_history[transfer_key].append({
                'cycle': cycle,
                'concept': concept,
                'success': success
            })
            
            # 检测：成功迁移率 > 70%
            recent_transfers = self.domain_transfer_history[transfer_key][-5:]
            if len(recent_transfers) >= 3:
                success_rate = sum(1 for t in recent_transfers if t['success']) / len(recent_transfers)
                
                if success_rate > 0.7:
                    event = CapabilityEvent(
                        event_id=f"emerge_{self.event_counter}",
                        capability_type=EmergentCapability.CROSS_DOMAIN,
                        description=f"跨域迁移能力: {source_env}→{target_env}",
                        detected_at=cycle,
                        confidence=success_rate,
                        evidence=[{'transfers': recent_transfers}],
                        related_concepts=[concept],
                        performance_gain=success_rate
                    )
                    events.append(event)
                    self.event_counter += 1
        
        return events
    
    def _detect_abstraction_capability(self, agent_state: Dict, cycle: int) -> List[CapabilityEvent]:
        """检测抽象推理能力"""
        events = []
        
        # 检查概念的抽象层次分布
        concepts = agent_state.get('concepts', [])
        if not concepts:
            return events
        
        level_counts = {1: 0, 2: 0, 3: 0, 4: 0}
        for concept in concepts:
            level = concept.get('abstraction_level', 1)
            level_counts[level] = level_counts.get(level, 0) + 1
        
        total = sum(level_counts.values())
        if total == 0:
            return events
        
        # 计算高层次概念占比
        high_level_ratio = (level_counts.get(3, 0) + level_counts.get(4, 0)) / total
        
        # 记录历史
        self.abstraction_history.append({
            'cycle': cycle,
            'high_level_ratio': high_level_ratio,
            'level_counts': level_counts
        })
        
        # 检测：高层次占比突然提升
        if len(self.abstraction_history) >= 10:
            recent_ratio = np.mean([h['high_level_ratio'] for h in self.abstraction_history[-5:]])
            baseline_ratio = np.mean([h['high_level_ratio'] for h in self.abstraction_history[-10:-5]])
            
            if recent_ratio > baseline_ratio + 0.2 and recent_ratio > 0.3:
                event = CapabilityEvent(
                    event_id=f"emerge_{self.event_counter}",
                    capability_type=EmergentCapability.ABSTRACTION,
                    description=f"抽象推理能力涌现 (高层次概念占比: {recent_ratio:.1%})",
                    detected_at=cycle,
                    confidence=min(1.0, recent_ratio),
                    evidence=[{'level_counts': level_counts, 'ratio_increase': recent_ratio - baseline_ratio}],
                    related_concepts=[],
                    performance_gain=recent_ratio - baseline_ratio
                )
                events.append(event)
                self.event_counter += 1
        
        return events
    
    def _detect_generalization_capability(self, agent_state: Dict, cycle: int) -> List[CapabilityEvent]:
        """检测泛化能力"""
        events = []
        
        # 检查未见组合的成功率
        unseen_success_rate = agent_state.get('unseen_combination_success_rate', 0.0)
        
        if unseen_success_rate > 0.6:
            event = CapabilityEvent(
                event_id=f"emerge_{self.event_counter}",
                capability_type=EmergentCapability.GENERALIZATION,
                description=f"泛化能力涌现 (未见组合成功率: {unseen_success_rate:.1%})",
                detected_at=cycle,
                confidence=unseen_success_rate,
                evidence=[{'unseen_success': unseen_success_rate}],
                related_concepts=[],
                performance_gain=unseen_success_rate
            )
            events.append(event)
            self.event_counter += 1
        
        return events
    
    def _detect_meta_learning(self, agent_state: Dict, cycle: int) -> List[CapabilityEvent]:
        """检测元学习能力"""
        events = []
        
        # 检测学习速度加快
        if len(self.learning_speed_history) < 20 or self.baseline_learning_speed is None:
            return events
        
        recent_speed = np.mean(self.learning_speed_history[-10:])
        
        # 涌现：学习速度提升50%以上
        if recent_speed > self.baseline_learning_speed * 1.5:
            speedup = recent_speed / self.baseline_learning_speed
            
            event = CapabilityEvent(
                event_id=f"emerge_{self.event_counter}",
                capability_type=EmergentCapability.META_LEARNING,
                description=f"元学习能力涌现 (学习加速{speedup:.1f}x)",
                detected_at=cycle,
                confidence=min(1.0, speedup / 2.0),
                evidence=[{
                    'baseline_speed': self.baseline_learning_speed,
                    'recent_speed': recent_speed,
                    'speedup': speedup
                }],
                related_concepts=[],
                performance_gain=speedup - 1.0
            )
            events.append(event)
            self.event_counter += 1
        
        return events
    
    def _detect_creativity(self, agent_state: Dict, cycle: int) -> List[CapabilityEvent]:
        """检测创造力"""
        events = []
        
        # 检测生成的新模式数量
        new_patterns = agent_state.get('new_patterns_generated', 0)
        
        if new_patterns >= 3:
            event = CapabilityEvent(
                event_id=f"emerge_{self.event_counter}",
                capability_type=EmergentCapability.CREATIVITY,
                description=f"创造力涌现 (生成{new_patterns}个新模式)",
                detected_at=cycle,
                confidence=min(1.0, new_patterns / 5.0),
                evidence=[{'new_patterns': new_patterns}],
                related_concepts=[],
                performance_gain=float(new_patterns) / 5.0
            )
            events.append(event)
            self.event_counter += 1
        
        return events
    
    def _detect_analogical_reasoning(self, agent_state: Dict, cycle: int) -> List[CapabilityEvent]:
        """检测类比推理能力"""
        events = []
        
        # 检测类比推理的成功次数
        analogies = agent_state.get('successful_analogies', [])
        
        if len(analogies) >= 3:
            event = CapabilityEvent(
                event_id=f"emerge_{self.event_counter}",
                capability_type=EmergentCapability.ANALOGICAL,
                description=f"类比推理能力涌现 ({len(analogies)}次成功)",
                detected_at=cycle,
                confidence=min(1.0, len(analogies) / 5.0),
                evidence=[{'analogies': analogies}],
                related_concepts=[],
                performance_gain=len(analogies) / 5.0
            )
            events.append(event)
            self.event_counter += 1
        
        return events
    
    def _detect_hierarchical_planning(self, agent_state: Dict, cycle: int) -> List[CapabilityEvent]:
        """检测层次规划能力"""
        events = []
        
        # 检测目标分解层次
        goal_hierarchy_depth = agent_state.get('goal_hierarchy_depth', 0)
        
        if goal_hierarchy_depth >= 3:
            event = CapabilityEvent(
                event_id=f"emerge_{self.event_counter}",
                capability_type=EmergentCapability.HIERARCHICAL,
                description=f"层次规划能力涌现 (分解深度={goal_hierarchy_depth})",
                detected_at=cycle,
                confidence=min(1.0, goal_hierarchy_depth / 5.0),
                evidence=[{'depth': goal_hierarchy_depth}],
                related_concepts=[],
                performance_gain=goal_hierarchy_depth / 5.0
            )
            events.append(event)
            self.event_counter += 1
        
        return events
    
    def _get_skill_success_rate(self, skill_name: str) -> float:
        """获取技能成功率"""
        if skill_name not in self.skill_usage_history:
            return 0.0
        
        history = self.skill_usage_history[skill_name]
        if not history:
            return 0.0
        
        # 最近10次
        recent = history[-10:]
        return sum(1 for _, success in recent if success) / len(recent)
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        if not self.detected_events:
            return {
                'total_events': 0,
                'by_type': {},
                'avg_confidence': 0.0,
            }
        
        by_type = {}
        for event in self.detected_events:
            type_name = event.capability_type.value
            by_type[type_name] = by_type.get(type_name, 0) + 1
        
        return {
            'total_events': len(self.detected_events),
            'by_type': by_type,
            'avg_confidence': np.mean([e.confidence for e in self.detected_events]),
            'avg_performance_gain': np.mean([e.performance_gain for e in self.detected_events]),
        }


if __name__ == "__main__":
    # 演示
    print("=== 测试能力涌现检测器 ===\n")
    
    detector = EmergentCapabilityDetector()
    
    # 模拟200个周期
    for cycle in range(200):
        # 模拟智能体状态
        agent_state = {
            'concepts': [
                {'abstraction_level': np.random.choice([1,2,3,4]) if cycle > 50 else np.random.choice([1,2])}
                for _ in range(10)
            ],
            'learning_rate': 0.1 + (0.15 if cycle > 100 else 0.0) + np.random.uniform(-0.02, 0.02),
            'unseen_combination_success_rate': 0.3 + (0.4 if cycle > 80 else 0.0),
        }
        
        # 检测
        events = detector.detect_capabilities(agent_state, cycle)
        
        if events:
            print(f"周期 {cycle}:")
            for event in events:
                print(f"  🎉 {event.description} (置信度={event.confidence:.2f})")
    
    # 统计
    stats = detector.get_statistics()
    print(f"\n### 检测到 {stats['total_events']} 个涌现事件")
    print(f"平均置信度: {stats['avg_confidence']:.2f}")
    print(f"平均性能提升: {stats['avg_performance_gain']:.2f}")
    print("\n按类型分布:")
    for cap_type, count in stats['by_type'].items():
        print(f"  {cap_type}: {count}")
