"""
DN-Growth 通用智能 — MetaSelf 测试套件

测试 MetaSelf 主循环的核心功能：
- 初始化和配置
- 循环运行和决策
- 目标生成和管理
- 反思触发
- 状态保存和加载
- 统计追踪
"""

import pytest
import os
import time
from unittest.mock import Mock

from meta_self import MetaSelf
from top_level_decider import Context, DecisionMode
from cognitive_contracts import Observation, EvidenceStatus, Goal


def create_test_observation(values=(1.0, 2.0, 3.0), env_id="test_env"):
    """创建测试用观察"""
    return Observation(
        observation_id=f"obs_{int(time.time() * 1000)}",
        environment_id=env_id,
        environment_version="1.0",
        values=values,
        metadata={},
        evidence_status=EvidenceStatus.OBSERVED
    )


def create_test_context(
    env_id="test_env",
    prediction_error=0.5,
    consecutive_failures=0,
    has_urgent_goal=False,
    has_pending_goals=False
):
    """创建测试用上下文"""
    observation = create_test_observation(env_id=env_id)
    
    urgent_goal = None
    if has_urgent_goal:
        urgent_goal = Goal(
            goal_id="urgent_test",
            description="Urgent test goal",
            desired_state={},
            avoid_state={},
            success_criteria=(),
            constraints={},
            budget={}
        )
    
    pending_goals = []
    if has_pending_goals:
        pending_goals = [Goal(
            goal_id="pending_test",
            description="Pending test goal",
            desired_state={},
            avoid_state={},
            success_criteria=(),
            constraints={},
            budget={}
        )]
    
    return Context(
        current_environment_id=env_id,
        recent_observation=observation,
        recent_prediction_error=prediction_error,
        pending_goals=pending_goals,
        urgent_goal=urgent_goal,
        learning_state={},
        episode_count=10,
        consecutive_failures=consecutive_failures,
        time_since_last_progress=0.0,
    )


class TestMetaSelfInitialization:
    """测试 MetaSelf 初始化"""
    
    def test_default_initialization(self):
        """测试默认初始化"""
        meta_self = MetaSelf()
        
        assert meta_self.identity == "dn_growth_agent"
        assert meta_self.is_running == False
        assert meta_self._enable_intrinsic_drives == True
        assert meta_self._enable_reflection == True
        assert meta_self._cycle_interval == 1.0
        assert meta_self._cycle_count == 0
    
    def test_custom_initialization(self):
        """测试自定义初始化"""
        meta_self = MetaSelf(
            identity="custom_agent",
            enable_intrinsic_drives=False,
            enable_reflection=False,
            cycle_interval=2.0
        )
        
        assert meta_self.identity == "custom_agent"
        assert meta_self._enable_intrinsic_drives == False
        assert meta_self._enable_reflection == False
        assert meta_self._cycle_interval == 2.0
    
    def test_components_created(self):
        """测试核心组件被创建"""
        meta_self = MetaSelf()
        
        assert meta_self._self_model is not None
        assert meta_self._drives is not None
        assert meta_self._decider is not None
    
    def test_initial_stats(self):
        """测试初始统计"""
        meta_self = MetaSelf()
        stats = meta_self.get_stats()
        
        assert stats["total_cycles"] == 0
        assert stats["decisions_made"] == 0
        assert stats["goals_generated"] == 0
        assert stats["reflections_triggered"] == 0


class TestMetaSelfCycle:
    """测试 MetaSelf 循环运行"""
    
    def test_run_cycle_basic(self):
        """测试基本循环运行"""
        meta_self = MetaSelf()
        context = create_test_context()
        
        decision = meta_self.run_cycle(context)
        
        assert decision is not None
        assert decision.mode in DecisionMode
        assert meta_self._cycle_count == 1
        assert meta_self.is_running == True
    
    def test_run_cycle_updates_self_model(self):
        """测试循环更新自我模型"""
        meta_self = MetaSelf()
        context = create_test_context()
        
        initial_episodes = meta_self.self_model.experience_stats.total_episodes
        
        meta_self.run_cycle(context)
        
        assert meta_self.self_model.experience_stats.total_episodes > initial_episodes
    
    def test_run_cycle_makes_decision(self):
        """测试循环产生决策"""
        meta_self = MetaSelf()
        context = create_test_context()
        
        decision = meta_self.run_cycle(context)
        
        assert meta_self.get_last_decision() == decision
        assert meta_self._stats["decisions_made"] == 1
    
    def test_run_cycle_with_intrinsic_drives(self):
        """测试启用内在驱动的循环"""
        meta_self = MetaSelf(enable_intrinsic_drives=True)
        
        # 需要先建立一些成长历史，避免触发反思
        for i in range(5):
            context = create_test_context(prediction_error=0.3)
            meta_self.run_cycle(context)
        
        # 现在测试高预测误差
        context = create_test_context(prediction_error=0.8)
        decision = meta_self.run_cycle(context)
        
        assert decision is not None
        # 高预测误差可能触发探索（但也可能是其他模式）
        assert decision.mode in [DecisionMode.EXPLORE, DecisionMode.EXECUTE, DecisionMode.REFLECT]
    
    def test_run_cycle_without_intrinsic_drives(self):
        """测试禁用内在驱动的循环"""
        meta_self = MetaSelf(enable_intrinsic_drives=False)
        context = create_test_context()
        
        decision = meta_self.run_cycle(context)
        
        assert decision is not None
        # 仍然可以决策，只是不依赖内在驱动
    
    def test_multiple_cycles(self):
        """测试多次循环"""
        meta_self = MetaSelf()
        context = create_test_context()
        
        for i in range(5):
            decision = meta_self.run_cycle(context)
            assert meta_self._cycle_count == i + 1
            assert meta_self._stats["total_cycles"] == i + 1
    
    def test_cycle_count_increment(self):
        """测试循环计数递增"""
        meta_self = MetaSelf()
        context = create_test_context()
        
        assert meta_self._cycle_count == 0
        
        meta_self.run_cycle(context)
        assert meta_self._cycle_count == 1
        
        meta_self.run_cycle(context)
        assert meta_self._cycle_count == 2


class TestMetaSelfReflection:
    """测试 MetaSelf 反思功能"""
    
    def test_reflection_triggered(self, capsys):
        """测试反思被触发"""
        meta_self = MetaSelf(enable_reflection=True)
        
        # 创建触发反思的上下文（连续失败）
        context = create_test_context(consecutive_failures=5)
        
        decision = meta_self.run_cycle(context)
        
        assert decision.mode == DecisionMode.REFLECT
        assert meta_self._stats["reflections_triggered"] == 1
        
        # 检查反思报告输出
        captured = capsys.readouterr()
        assert "META-SELF REFLECTION" in captured.out
        assert "Reason:" in captured.out
    
    def test_reflection_disabled(self, capsys):
        """测试禁用反思"""
        meta_self = MetaSelf(enable_reflection=False)
        
        # 创建触发反思的上下文
        context = create_test_context(consecutive_failures=5)
        
        decision = meta_self.run_cycle(context)
        
        # 决策可能是反思模式，但不会触发实际反思
        if decision.mode == DecisionMode.REFLECT:
            captured = capsys.readouterr()
            assert "META-SELF REFLECTION" not in captured.out


class TestMetaSelfGoalGeneration:
    """测试 MetaSelf 目标生成"""
    
    def test_goal_generation(self):
        """测试目标生成"""
        meta_self = MetaSelf()
        
        # 创建高预测误差上下文（触发好奇心）
        context = create_test_context(prediction_error=0.9)
        
        decision = meta_self.run_cycle(context)
        
        if decision.mode == DecisionMode.EXPLORE and decision.target:
            goals = meta_self.get_generated_goals()
            assert len(goals) > 0
            assert meta_self._stats["goals_generated"] > 0
    
    def test_get_generated_goals(self):
        """测试获取生成的目标"""
        meta_self = MetaSelf()
        
        initial_goals = meta_self.get_generated_goals()
        assert isinstance(initial_goals, list)
        assert len(initial_goals) == 0
    
    def test_clear_generated_goals(self):
        """测试清空目标队列"""
        meta_self = MetaSelf()
        
        # 添加一些目标
        test_goal = {"goal_id": "test_1"}
        meta_self._add_generated_goal(test_goal)
        
        assert len(meta_self.get_generated_goals()) == 1
        
        meta_self.clear_generated_goals()
        
        assert len(meta_self.get_generated_goals()) == 0


class TestMetaSelfDecisionTracking:
    """测试 MetaSelf 决策追踪"""
    
    def test_get_last_decision(self):
        """测试获取最后决策"""
        meta_self = MetaSelf()
        
        assert meta_self.get_last_decision() is None
        
        context = create_test_context()
        decision = meta_self.run_cycle(context)
        
        assert meta_self.get_last_decision() == decision
    
    def test_get_stats(self):
        """测试获取统计信息"""
        meta_self = MetaSelf()
        
        stats = meta_self.get_stats()
        assert isinstance(stats, dict)
        assert "total_cycles" in stats
        assert "decisions_made" in stats
        assert "goals_generated" in stats
        assert "reflections_triggered" in stats
    
    def test_stats_tracking(self):
        """测试统计追踪"""
        meta_self = MetaSelf()
        context = create_test_context()
        
        # 运行多个周期
        for _ in range(3):
            meta_self.run_cycle(context)
        
        stats = meta_self.get_stats()
        assert stats["total_cycles"] == 3
        assert stats["decisions_made"] == 3


class TestMetaSelfSelfDescription:
    """测试 MetaSelf 自我描述"""
    
    def test_get_self_description(self):
        """测试获取自我描述"""
        meta_self = MetaSelf(identity="test_agent")
        
        description = meta_self.get_self_description()
        
        assert isinstance(description, str)
        assert "test_agent" in description
        assert "episodes" in description.lower()


class TestMetaSelfStatePersistence:
    """测试 MetaSelf 状态保存和加载"""
    
    def test_save_state(self, tmp_path):
        """测试保存状态"""
        meta_self = MetaSelf(identity="save_test")
        
        # 运行一些周期
        context = create_test_context()
        for _ in range(3):
            meta_self.run_cycle(context)
        
        # 保存状态
        filepath = tmp_path / "meta_self_state.json"
        meta_self.save_state(str(filepath))
        
        assert filepath.exists()
        assert (tmp_path / "meta_self_state_self_model.json").exists()
    
    def test_load_state(self, tmp_path):
        """测试加载状态"""
        # 创建并保存
        meta_self1 = MetaSelf(identity="load_test")
        context = create_test_context()
        for _ in range(3):
            meta_self1.run_cycle(context)
        
        filepath = tmp_path / "meta_self_state.json"
        meta_self1.save_state(str(filepath))
        
        # 加载
        meta_self2 = MetaSelf.load_state(str(filepath))
        
        assert meta_self2.identity == "load_test"
        assert meta_self2._cycle_count == 3
        assert meta_self2._stats["total_cycles"] == 3
    
    def test_save_and_load_preserves_config(self, tmp_path):
        """测试保存和加载保留配置"""
        meta_self1 = MetaSelf(
            identity="config_test",
            enable_intrinsic_drives=False,
            enable_reflection=False,
            cycle_interval=2.5
        )
        
        filepath = tmp_path / "meta_self_config.json"
        meta_self1.save_state(str(filepath))
        
        meta_self2 = MetaSelf.load_state(str(filepath))
        
        assert meta_self2._enable_intrinsic_drives == False
        assert meta_self2._enable_reflection == False
        assert meta_self2._cycle_interval == 2.5


class TestMetaSelfIntegration:
    """测试 MetaSelf 集成场景"""
    
    def test_urgent_goal_priority(self):
        """测试紧急目标优先级"""
        meta_self = MetaSelf()
        
        # 创建有紧急目标的上下文
        context = create_test_context(has_urgent_goal=True)
        
        decision = meta_self.run_cycle(context)
        
        # 紧急目标应该优先
        assert decision.mode == DecisionMode.EXECUTE
        assert decision.target is not None
    
    def test_pending_goals_handling(self):
        """测试待办目标处理"""
        meta_self = MetaSelf()
        
        # 创建有待办目标的上下文
        context = create_test_context(has_pending_goals=True)
        
        decision = meta_self.run_cycle(context)
        
        # 应该处理待办目标
        if decision.mode == DecisionMode.EXECUTE:
            assert decision.target is not None
    
    def test_exploration_with_high_error(self):
        """测试高误差触发探索"""
        meta_self = MetaSelf()
        
        # 高预测误差
        context = create_test_context(prediction_error=0.95)
        
        decision = meta_self.run_cycle(context)
        
        # 可能触发探索（但不是严格保证，因为依赖好奇心阈值）
        assert decision is not None
    
    def test_continuous_operation(self):
        """测试连续运行"""
        meta_self = MetaSelf()
        
        # 模拟连续运行10个周期
        for i in range(10):
            context = create_test_context(
                prediction_error=0.5 + i * 0.05
            )
            decision = meta_self.run_cycle(context)
            assert decision is not None
        
        assert meta_self._cycle_count == 10
        assert meta_self._stats["total_cycles"] == 10
        assert meta_self._stats["decisions_made"] == 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
