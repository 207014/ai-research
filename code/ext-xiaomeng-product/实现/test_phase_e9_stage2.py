"""
Phase E9 阶段2: 自主成长能力 - 集成测试
"""

import pytest
import numpy as np
from autonomous_goal_generator import CuriosityDrivenGoalGenerator, GoalType
from continuous_concept_accumulator import ContinuousConceptAccumulator
from emergent_capability_detector import EmergentCapabilityDetector, EmergentCapability


class TestAutonomousGoalGenerator:
    """测试自主目标生成器"""
    
    def test_initialization(self):
        """测试初始化"""
        generator = CuriosityDrivenGoalGenerator()
        assert generator.goal_counter == 0
        assert len(generator.generated_goals) == 0
    
    def test_generate_goals(self):
        """测试目标生成"""
        generator = CuriosityDrivenGoalGenerator()
        
        current_state = {'position': 0, 'value': 5}
        agent_state = {
            'concepts': [{'name': 'rule_1', 'type': 'rule', 'quality': 0.5}],
            'prediction_errors': [0.3, 0.4],
            'surprise': 0.5,
        }
        
        goals = generator.generate_goals(current_state, agent_state, cycle=0, max_goals=5)
        
        assert len(goals) <= 5
        assert all(hasattr(g, 'goal_id') for g in goals)
        assert all(hasattr(g, 'priority') for g in goals)
    
    def test_goal_types_diversity(self):
        """测试目标类型多样性"""
        generator = CuriosityDrivenGoalGenerator()
        
        # 模拟多个周期
        all_types = set()
        for cycle in range(20):
            current_state = {'position': cycle, 'value': np.random.randint(0, 10)}
            agent_state = {
                'concepts': [
                    {'name': 'rule_1', 'type': 'rule', 'quality': 0.5},
                    {'name': 'action_1', 'type': 'action', 'quality': 0.7},
                ],
                'prediction_errors': [0.3, 0.4, 0.5],
                'surprise': 0.6,
            }
            
            goals = generator.generate_goals(current_state, agent_state, cycle, max_goals=3)
            for goal in goals:
                all_types.add(goal.goal_type)
        
        # 应该生成多种类型的目标
        assert len(all_types) >= 2
    
    def test_statistics(self):
        """测试统计信息"""
        generator = CuriosityDrivenGoalGenerator()
        
        for cycle in range(5):
            current_state = {'position': cycle}
            agent_state = {'concepts': [], 'prediction_errors': [0.3]}
            generator.generate_goals(current_state, agent_state, cycle, max_goals=2)
        
        stats = generator.get_statistics()
        
        assert 'total_goals' in stats
        assert stats['total_goals'] > 0
        assert 'by_type' in stats


class TestContinuousConceptAccumulator:
    """测试持续概念积累器"""
    
    def test_initialization(self):
        """测试初始化"""
        accumulator = ContinuousConceptAccumulator(max_concepts=100)
        assert len(accumulator.concepts) == 0
        assert accumulator.total_added == 0
    
    def test_add_concept(self):
        """测试添加概念"""
        accumulator = ContinuousConceptAccumulator()
        
        concept_id, is_new = accumulator.add_concept(
            name="test_concept",
            concept_type="action",
            abstraction_level=2,
            quality=0.7,
            attributes={'value': 1.0},
            cycle=0
        )
        
        assert is_new
        assert concept_id in accumulator.concepts
        assert accumulator.total_added == 1
    
    def test_deduplication(self):
        """测试去重"""
        accumulator = ContinuousConceptAccumulator()
        
        # 添加相同概念两次
        id1, is_new1 = accumulator.add_concept(
            name="same_concept",
            concept_type="rule",
            abstraction_level=2,
            quality=0.6,
            attributes={'a': 1},
            cycle=0
        )
        
        id2, is_new2 = accumulator.add_concept(
            name="same_concept",
            concept_type="rule",
            abstraction_level=2,
            quality=0.7,
            attributes={'a': 1},
            cycle=1
        )
        
        assert is_new1
        assert not is_new2  # 第二次是合并，不是新概念
        assert id1 == id2
        assert len(accumulator.concepts) == 1
        assert accumulator.total_merged == 1
    
    def test_quality_update(self):
        """测试质量更新"""
        accumulator = ContinuousConceptAccumulator()
        
        concept_id, _ = accumulator.add_concept(
            name="test",
            concept_type="action",
            abstraction_level=1,
            quality=0.5,
            attributes={},
            cycle=0
        )
        
        # 使用概念并成功
        accumulator.use_concept(concept_id, success=True, cycle=1)
        accumulator.use_concept(concept_id, success=True, cycle=2)
        
        concept = accumulator.get_concept(concept_id)
        assert concept.usage_count == 2
        assert concept.success_count == 2
        assert concept.quality > 0.5  # 质量应该提升
    
    def test_capacity_management(self):
        """测试容量管理"""
        accumulator = ContinuousConceptAccumulator(max_concepts=10)
        
        # 添加20个概念
        for i in range(20):
            accumulator.add_concept(
                name=f"concept_{i}",
                concept_type="action",
                abstraction_level=1,
                quality=np.random.uniform(0.3, 0.9),
                attributes={'i': i},
                cycle=i
            )
        
        # 应该被限制在max_concepts附近
        assert len(accumulator.concepts) <= 12  # 允许一些缓冲
    
    def test_get_by_type(self):
        """测试按类型获取"""
        accumulator = ContinuousConceptAccumulator()
        
        accumulator.add_concept("action1", "action", 1, 0.7, {}, 0)
        accumulator.add_concept("rule1", "rule", 2, 0.6, {}, 0)
        accumulator.add_concept("action2", "action", 1, 0.8, {}, 0)
        
        actions = accumulator.get_concepts_by_type("action")
        rules = accumulator.get_concepts_by_type("rule")
        
        assert len(actions) == 2
        assert len(rules) == 1
    
    def test_statistics(self):
        """测试统计信息"""
        accumulator = ContinuousConceptAccumulator()
        
        for i in range(5):
            accumulator.add_concept(f"c{i}", "action", 1, 0.7, {}, i)
        
        stats = accumulator.get_statistics()
        
        assert stats['total_concepts'] == 5
        assert stats['total_added'] == 5
        assert 'avg_quality' in stats


class TestEmergentCapabilityDetector:
    """测试能力涌现检测器"""
    
    def test_initialization(self):
        """测试初始化"""
        detector = EmergentCapabilityDetector()
        assert detector.event_counter == 0
        assert len(detector.detected_events) == 0
    
    def test_detect_capabilities(self):
        """测试能力检测"""
        detector = EmergentCapabilityDetector()
        
        agent_state = {
            'concepts': [
                {'abstraction_level': 1},
                {'abstraction_level': 2},
            ],
            'learning_rate': 0.1,
        }
        
        events = detector.detect_capabilities(agent_state, cycle=0)
        
        # 初始周期可能没有检测到涌现
        assert isinstance(events, list)
    
    def test_abstraction_detection(self):
        """测试抽象能力检测"""
        detector = EmergentCapabilityDetector()
        
        # 模拟抽象层次提升
        for cycle in range(50):
            if cycle < 10:
                # 前10个周期：低层次
                concepts = [{'abstraction_level': 1} for _ in range(10)]
            else:
                # 后续周期：高层次增加
                concepts = [
                    {'abstraction_level': np.random.choice([1, 2, 3, 4])}
                    for _ in range(10)
                ]
            
            agent_state = {'concepts': concepts, 'learning_rate': 0.1}
            events = detector.detect_capabilities(agent_state, cycle)
            
            if events:
                # 检查是否检测到抽象能力
                abstraction_events = [
                    e for e in events
                    if e.capability_type == EmergentCapability.ABSTRACTION
                ]
                if abstraction_events:
                    assert abstraction_events[0].confidence > 0
    
    def test_meta_learning_detection(self):
        """测试元学习检测"""
        detector = EmergentCapabilityDetector()
        
        # 模拟学习速度加快
        for cycle in range(150):
            if cycle < 100:
                learning_rate = 0.1 + np.random.uniform(-0.01, 0.01)
            else:
                learning_rate = 0.25 + np.random.uniform(-0.01, 0.01)  # 显著加快
            
            agent_state = {
                'concepts': [{'abstraction_level': 1}],
                'learning_rate': learning_rate,
            }
            
            events = detector.detect_capabilities(agent_state, cycle)
            
            if cycle > 105:  # 在加速之后
                meta_events = [
                    e for e in events
                    if e.capability_type == EmergentCapability.META_LEARNING
                ]
                if meta_events:
                    assert meta_events[0].performance_gain > 0
                    break
    
    def test_statistics(self):
        """测试统计信息"""
        detector = EmergentCapabilityDetector()
        
        # 模拟一些检测
        for cycle in range(20):
            agent_state = {
                'concepts': [{'abstraction_level': np.random.choice([1, 2, 3, 4])}],
                'learning_rate': 0.1,
                'unseen_combination_success_rate': 0.7,
            }
            detector.detect_capabilities(agent_state, cycle)
        
        stats = detector.get_statistics()
        
        assert 'total_events' in stats
        assert 'by_type' in stats


class TestIntegration:
    """集成测试"""
    
    def test_full_growth_cycle(self):
        """测试完整成长周期"""
        # 初始化所有组件
        goal_gen = CuriosityDrivenGoalGenerator()
        concept_accum = ContinuousConceptAccumulator()
        capability_detector = EmergentCapabilityDetector()
        
        # 模拟10个周期
        for cycle in range(10):
            # 1. 生成目标
            current_state = {'position': cycle}
            agent_state = {
                'concepts': [
                    c.__dict__ for c in concept_accum.concepts.values()
                ][:10],  # 传递前10个概念
                'prediction_errors': [0.3],
                'surprise': 0.5,
                'learning_rate': 0.1,
            }
            
            goals = goal_gen.generate_goals(current_state, agent_state, cycle, max_goals=3)
            
            # 2. 积累概念
            for i in range(2):
                concept_accum.add_concept(
                    name=f"concept_{cycle}_{i}",
                    concept_type=np.random.choice(['action', 'rule', 'strategy']),
                    abstraction_level=np.random.randint(1, 4),
                    quality=np.random.uniform(0.5, 0.9),
                    attributes={'cycle': cycle},
                    cycle=cycle
                )
            
            # 3. 检测能力涌现
            events = capability_detector.detect_capabilities(agent_state, cycle)
        
        # 验证
        assert len(goal_gen.generated_goals) > 0
        assert len(concept_accum.concepts) > 0
        # events可能为空（涌现需要时间）


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
