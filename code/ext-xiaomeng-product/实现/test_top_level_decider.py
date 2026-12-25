"""
Test suite for TopLevelDecider

测试覆盖：
- 初始化和配置
- 决策优先级逻辑
- 反思触发条件
- 内在驱动整合
- 探索目标生成
- 置信度和元数据
"""

import pytest
from unittest.mock import Mock, MagicMock
from types import MappingProxyType

from top_level_decider import (
    TopLevelDecider,
    DecisionMode,
    Context,
    Decision,
)
from self_model import SelfModel, GrowthTrajectory
from intrinsic_drives import IntrinsicDrives
from cognitive_contracts import Goal, Observation, EvidenceStatus


# === Test 1: Initialization ===

def test_decider_initialization():
    """验证初始化参数"""
    decider = TopLevelDecider(
        reflection_trigger_threshold=0.002,
        stagnation_window=15,
        failure_threshold=3
    )
    
    assert decider._reflection_trigger_threshold == 0.002
    assert decider._stagnation_window == 15
    assert decider._failure_threshold == 3
    assert decider._decision_history == []


# === Test 2: Urgent goal priority ===

def test_decide_urgent_goal_priority():
    """紧急目标优先级最高"""
    decider = TopLevelDecider()
    self_model = Mock(spec=SelfModel)
    drives = Mock(spec=IntrinsicDrives)
    
    urgent_goal = Goal(
        goal_id="urgent_1",
        description="Critical task",
        desired_state=MappingProxyType({}),
        avoid_state=MappingProxyType({}),
        success_criteria=(),
        constraints=MappingProxyType({}),
        budget=MappingProxyType({})
    )
    
    context = Context(urgent_goal=urgent_goal)
    
    decision = decider.decide(self_model, drives, context)
    
    assert decision.mode == DecisionMode.EXECUTE
    assert decision.target == urgent_goal
    assert decision.reason == "urgent_external_goal"
    assert decision.confidence == 1.0
    assert decision.metadata["priority"] == "urgent"


# === Test 3-5: Reflection triggers ===

def test_decide_reflection_on_stagnation():
    """停滞触发反思"""
    decider = TopLevelDecider(
        reflection_trigger_threshold=0.001,
        stagnation_window=20
    )
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = True
    self_model.growth_trajectory = growth_trajectory
    
    drives = Mock(spec=IntrinsicDrives)
    context = Context()
    
    decision = decider.decide(self_model, drives, context)
    
    assert decision.mode == DecisionMode.REFLECT
    assert decision.reason == "growth_stagnation_detected"
    assert decision.confidence == 0.9
    assert decision.metadata["trigger"] == "stagnation_or_failure"
    
    # 验证调用参数
    growth_trajectory.stagnation_detected.assert_called_with(
        threshold=0.001,
        window=20
    )


def test_decide_reflection_on_failures():
    """连续失败触发反思"""
    decider = TopLevelDecider(failure_threshold=5)
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = False
    self_model.growth_trajectory = growth_trajectory
    
    drives = Mock(spec=IntrinsicDrives)
    context = Context(consecutive_failures=5)
    
    decision = decider.decide(self_model, drives, context)
    
    assert decision.mode == DecisionMode.REFLECT
    assert decision.reason == "consecutive_failures_5"
    assert decision.confidence == 0.9
    assert decision.metadata["consecutive_failures"] == 5


def test_decide_reflection_on_no_progress():
    """长期无进展触发反思"""
    decider = TopLevelDecider()
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = False
    self_model.growth_trajectory = growth_trajectory
    
    drives = Mock(spec=IntrinsicDrives)
    context = Context(
        consecutive_failures=0,
        time_since_last_progress=350  # 超过 300 秒
    )
    
    decision = decider.decide(self_model, drives, context)
    
    assert decision.mode == DecisionMode.REFLECT
    assert decision.reason == "prolonged_no_progress"
    assert decision.confidence == 0.9


# === Test 6-7: Intrinsic drive ===

def test_decide_intrinsic_drive_high_error():
    """高预测误差生成探索目标"""
    decider = TopLevelDecider()
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = False
    self_model.growth_trajectory = growth_trajectory
    
    drives = Mock(spec=IntrinsicDrives)
    
    # 创建观察对象
    observation = Observation(
        observation_id="obs_1",
        environment_id="env_1",
        environment_version="1.0",
        values=(0.5, 0.8),
        metadata=MappingProxyType({}),
        evidence_status=EvidenceStatus.OBSERVED
    )
    
    # Mock 生成的目标
    intrinsic_goal = Goal(
        goal_id="curiosity_1",
        description="Explore",
        desired_state=MappingProxyType({}),
        avoid_state=MappingProxyType({}),
        success_criteria=(),
        constraints=MappingProxyType({}),
        budget=MappingProxyType({})
    )
    drives.generate_goal.return_value = intrinsic_goal
    
    context = Context(
        recent_observation=observation,
        recent_prediction_error=0.7
    )
    
    decision = decider.decide(self_model, drives, context)
    
    assert decision.mode == DecisionMode.EXPLORE
    assert decision.target == intrinsic_goal
    assert decision.reason == "curiosity_driven"
    assert decision.confidence == 0.8
    assert decision.metadata["drive"] == "curiosity"
    assert decision.metadata["prediction_error"] == 0.7


def test_decide_intrinsic_drive_low_error():
    """低预测误差不触发内在驱动"""
    decider = TopLevelDecider()
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = False
    self_model.growth_trajectory = growth_trajectory
    self_model.identify_knowledge_gaps.return_value = []
    
    drives = Mock(spec=IntrinsicDrives)
    
    observation = Observation(
        observation_id="obs_1",
        environment_id="env_1",
        environment_version="1.0",
        values=(0.5, 0.8),
        metadata=MappingProxyType({}),
        evidence_status=EvidenceStatus.OBSERVED
    )
    
    # 低误差不生成目标
    drives.generate_goal.return_value = None
    
    context = Context(
        recent_observation=observation,
        recent_prediction_error=0.1
    )
    
    decision = decider.decide(self_model, drives, context)
    
    # 应该跳过内在驱动，进入自由探索
    assert decision.mode == DecisionMode.EXPLORE
    assert decision.reason == "free_exploration"


# === Test 8: Pending goals ===

def test_decide_pending_goal_execution():
    """有待办目标时执行"""
    decider = TopLevelDecider()
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = False
    self_model.growth_trajectory = growth_trajectory
    
    drives = Mock(spec=IntrinsicDrives)
    
    pending_goal = Goal(
        goal_id="pending_1",
        description="Pending task",
        desired_state=MappingProxyType({}),
        avoid_state=MappingProxyType({}),
        success_criteria=(),
        constraints=MappingProxyType({}),
        budget=MappingProxyType({})
    )
    
    context = Context(
        pending_goals=[pending_goal],
        recent_prediction_error=0.0  # 低误差，不触发好奇心
    )
    
    decision = decider.decide(self_model, drives, context)
    
    assert decision.mode == DecisionMode.EXECUTE
    assert decision.target == pending_goal
    assert decision.reason == "pending_goal_available"
    assert decision.confidence == 0.7
    assert decision.metadata["queue_size"] == 1
    assert decision.metadata["goal_id"] == "pending_1"


# === Test 9: Default exploration ===

def test_decide_free_exploration_default():
    """无其他条件时自由探索"""
    decider = TopLevelDecider()
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = False
    self_model.growth_trajectory = growth_trajectory
    self_model.identify_knowledge_gaps.return_value = []
    
    drives = Mock(spec=IntrinsicDrives)
    
    context = Context()  # 空上下文
    
    decision = decider.decide(self_model, drives, context)
    
    assert decision.mode == DecisionMode.EXPLORE
    assert decision.reason == "free_exploration"
    assert decision.confidence == 0.5
    assert decision.metadata["default"] is True


# === Test 10: Priority order ===

def test_decision_priority_order():
    """验证优先级顺序：紧急 > 反思 > 好奇 > 待办 > 探索"""
    decider = TopLevelDecider(failure_threshold=5)
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = False
    self_model.growth_trajectory = growth_trajectory
    
    drives = Mock(spec=IntrinsicDrives)
    intrinsic_goal = Goal(
        goal_id="curiosity_1",
        description="Curious",
        desired_state=MappingProxyType({}),
        avoid_state=MappingProxyType({}),
        success_criteria=(),
        constraints=MappingProxyType({}),
        budget=MappingProxyType({})
    )
    drives.generate_goal.return_value = intrinsic_goal
    
    pending_goal = Goal(
        goal_id="pending_1",
        description="Pending",
        desired_state=MappingProxyType({}),
        avoid_state=MappingProxyType({}),
        success_criteria=(),
        constraints=MappingProxyType({}),
        budget=MappingProxyType({})
    )
    
    urgent_goal = Goal(
        goal_id="urgent_1",
        description="Urgent",
        desired_state=MappingProxyType({}),
        avoid_state=MappingProxyType({}),
        success_criteria=(),
        constraints=MappingProxyType({}),
        budget=MappingProxyType({})
    )
    
    observation = Observation(
        observation_id="obs_1",
        environment_id="env_1",
        environment_version="1.0",
        values=(0.5,),
        metadata=MappingProxyType({}),
        evidence_status=EvidenceStatus.OBSERVED
    )
    
    # 场景1：紧急目标覆盖失败
    context1 = Context(
        urgent_goal=urgent_goal,
        consecutive_failures=5,
        pending_goals=[pending_goal]
    )
    decision1 = decider.decide(self_model, drives, context1)
    assert decision1.reason == "urgent_external_goal"
    
    # 场景2：失败覆盖好奇心和待办
    context2 = Context(
        consecutive_failures=5,
        recent_observation=observation,
        recent_prediction_error=0.8,
        pending_goals=[pending_goal]
    )
    decision2 = decider.decide(self_model, drives, context2)
    assert decision2.reason == "consecutive_failures_5"
    
    # 场景3：好奇心覆盖待办
    context3 = Context(
        recent_observation=observation,
        recent_prediction_error=0.8,
        pending_goals=[pending_goal]
    )
    decision3 = decider.decide(self_model, drives, context3)
    assert decision3.reason == "curiosity_driven"
    
    # 场景4：待办覆盖自由探索
    context4 = Context(pending_goals=[pending_goal])
    decision4 = decider.decide(self_model, drives, context4)
    assert decision4.reason == "pending_goal_available"


# === Test 11-12: Reflection reasons ===

def test_reflection_reason_stagnation():
    """反思原因正确：停滞"""
    decider = TopLevelDecider()
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = True
    self_model.growth_trajectory = growth_trajectory
    
    context = Context()
    
    reason = decider._get_reflection_reason(self_model, context)
    assert reason == "growth_stagnation_detected"


def test_reflection_reason_failures():
    """反思原因正确：失败"""
    decider = TopLevelDecider(failure_threshold=5)
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = False
    self_model.growth_trajectory = growth_trajectory
    
    context = Context(consecutive_failures=5)
    
    reason = decider._get_reflection_reason(self_model, context)
    assert reason == "consecutive_failures_5"


# === Test 13: Confidence levels ===

def test_confidence_levels():
    """不同决策的置信度不同"""
    decider = TopLevelDecider()
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = False
    self_model.growth_trajectory = growth_trajectory
    self_model.identify_knowledge_gaps.return_value = []
    
    drives = Mock(spec=IntrinsicDrives)
    
    # 紧急目标：1.0
    urgent_goal = Goal(
        goal_id="urgent",
        description="Urgent goal",
        desired_state=MappingProxyType({}),
        avoid_state=MappingProxyType({}),
        success_criteria=(),
        constraints=MappingProxyType({}),
        budget=MappingProxyType({})
    )
    context1 = Context(urgent_goal=urgent_goal)
    assert decider.decide(self_model, drives, context1).confidence == 1.0
    
    # 反思：0.9
    context2 = Context(consecutive_failures=5)
    assert decider.decide(self_model, drives, context2).confidence == 0.9
    
    # 好奇心：0.8
    observation = Observation(
        observation_id="obs",
        environment_id="env",
        environment_version="1.0",
        values=(0.5,),
        metadata=MappingProxyType({}),
        evidence_status=EvidenceStatus.OBSERVED
    )
    intrinsic_goal = Goal(
        goal_id="curiosity",
        description="Curiosity goal",
        desired_state=MappingProxyType({}),
        avoid_state=MappingProxyType({}),
        success_criteria=(),
        constraints=MappingProxyType({}),
        budget=MappingProxyType({})
    )
    drives.generate_goal.return_value = intrinsic_goal
    context3 = Context(recent_observation=observation, recent_prediction_error=0.8)
    assert decider.decide(self_model, drives, context3).confidence == 0.8
    
    # 待办：0.7
    pending = Goal(
        goal_id="pending",
        description="Pending goal",
        desired_state=MappingProxyType({}),
        avoid_state=MappingProxyType({}),
        success_criteria=(),
        constraints=MappingProxyType({}),
        budget=MappingProxyType({})
    )
    context4 = Context(pending_goals=[pending])
    assert decider.decide(self_model, drives, context4).confidence == 0.7
    
    # 自由探索：0.5
    context5 = Context()
    assert decider.decide(self_model, drives, context5).confidence == 0.5


# === Test 14-15: Exploration goal generation ===

def test_generate_exploration_goal_with_gaps():
    """有盲区时生成盲区探索"""
    decider = TopLevelDecider()
    
    self_model = Mock(spec=SelfModel)
    self_model.identify_knowledge_gaps.return_value = ["physics", "navigation"]
    
    goal = decider.generate_exploration_goal(self_model)
    
    assert goal["goal_id"] == "explore_gap_physics"
    assert goal["description"] == "Explore knowledge gap: physics"
    assert goal["motivation"] == "gap_filling"
    assert goal["target_domain"] == "physics"


def test_generate_exploration_goal_no_gaps():
    """无盲区时随机探索"""
    decider = TopLevelDecider()
    
    self_model = Mock(spec=SelfModel)
    self_model.identify_knowledge_gaps.return_value = []
    
    goal = decider.generate_exploration_goal(self_model)
    
    assert goal["goal_id"] == "random_exploration"
    assert goal["description"] == "Random exploration to discover new patterns"
    assert goal["motivation"] == "novelty_seeking"
    assert goal["target_domain"] == "unknown"


# === Test 16: Multiple reflection triggers ===

def test_should_reflect_multiple_triggers():
    """多个触发条件同时满足"""
    decider = TopLevelDecider(failure_threshold=3)
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = True
    self_model.growth_trajectory = growth_trajectory
    
    # 三个条件都满足
    context = Context(
        consecutive_failures=5,
        time_since_last_progress=400
    )
    
    # 应该触发反思
    assert decider._should_reflect(self_model, context) is True
    
    # 原因应该是第一个检测到的（停滞）
    reason = decider._get_reflection_reason(self_model, context)
    assert reason == "growth_stagnation_detected"


# === Test 17: Metadata contains relevant info ===

def test_metadata_contains_relevant_info():
    """metadata 包含相关信息"""
    decider = TopLevelDecider()
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = False
    self_model.growth_trajectory = growth_trajectory
    
    drives = Mock(spec=IntrinsicDrives)
    
    # 测试反思的 metadata
    context1 = Context(
        consecutive_failures=7,
        time_since_last_progress=100
    )
    decision1 = decider.decide(self_model, drives, context1)
    assert "consecutive_failures" in decision1.metadata
    assert decision1.metadata["consecutive_failures"] == 7
    assert "time_since_progress" in decision1.metadata
    
    # 测试好奇心的 metadata
    observation = Observation(
        observation_id="obs",
        environment_id="env",
        environment_version="1.0",
        values=(0.5,),
        metadata=MappingProxyType({}),
        evidence_status=EvidenceStatus.OBSERVED
    )
    intrinsic_goal = Goal(
        goal_id="curiosity",
        description="Curiosity goal",
        desired_state=MappingProxyType({}),
        avoid_state=MappingProxyType({}),
        success_criteria=(),
        constraints=MappingProxyType({}),
        budget=MappingProxyType({})
    )
    drives.generate_goal.return_value = intrinsic_goal
    context2 = Context(recent_observation=observation, recent_prediction_error=0.65)
    decision2 = decider.decide(self_model, drives, context2)
    assert decision2.metadata["drive"] == "curiosity"
    assert decision2.metadata["prediction_error"] == 0.65
    
    # 测试待办的 metadata
    pending_goal = Goal(
        goal_id="pending_123",
        description="Pending task",
        desired_state=MappingProxyType({}),
        avoid_state=MappingProxyType({}),
        success_criteria=(),
        constraints=MappingProxyType({}),
        budget=MappingProxyType({})
    )
    context3 = Context(pending_goals=[pending_goal])
    decision3 = decider.decide(self_model, drives, context3)
    assert decision3.metadata["queue_size"] == 1
    assert decision3.metadata["goal_id"] == "pending_123"


# === Bonus: Decision history ===

def test_decision_history_recording():
    """决策历史正确记录"""
    decider = TopLevelDecider()
    
    self_model = Mock(spec=SelfModel)
    growth_trajectory = Mock(spec=GrowthTrajectory)
    growth_trajectory.stagnation_detected.return_value = False
    self_model.growth_trajectory = growth_trajectory
    self_model.identify_knowledge_gaps.return_value = []
    
    drives = Mock(spec=IntrinsicDrives)
    
    # 做3个决策
    context = Context()
    decider.decide(self_model, drives, context)
    decider.decide(self_model, drives, context)
    decider.decide(self_model, drives, context)
    
    history = decider.get_decision_history()
    assert len(history) == 3
    
    stats = decider.get_decision_stats()
    assert stats["total_decisions"] == 3
    assert DecisionMode.EXPLORE.value in stats["mode_distribution"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
