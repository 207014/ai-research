"""
DN-Growth 通用智能 — Goal Adapter Tests

测试 Phase E2 目标适配器的核心功能
"""

import pytest
import time
from goal_adapter import GoalAdapter, GoalStatus, GoalValidationResult
from event_system import Event, EventType, EventBus
from cognitive_contracts import Goal


# 模拟目标对象
class MockGoal:
    def __init__(self, goal_id: str, description: str, metadata=None):
        self.goal_id = goal_id
        self.description = description
        self.metadata = metadata or {}


@pytest.fixture(autouse=True)
def reset_environment():
    """每个测试前重置环境"""
    EventBus.clear_history()
    EventBus.clear_subscribers()
    EventBus.enable()
    yield


def test_goal_adapter_initialization():
    """测试初始化"""
    adapter = GoalAdapter()
    
    stats = adapter.get_stats()
    assert stats["total"] == 0
    assert stats["pending"] == 0
    
    # 确认订阅了相关事件
    assert EventBus.get_subscriber_count(EventType.GOAL_COMPLETED) > 0
    assert EventBus.get_subscriber_count(EventType.GOAL_FAILED) > 0
    assert EventBus.get_subscriber_count(EventType.GOAL_PROGRESS) > 0


def test_validate_goal_valid():
    """测试验证合法目标"""
    adapter = GoalAdapter()
    goal = MockGoal("g1", "Explore environment")
    
    result = adapter.validate_goal(goal)
    assert result == GoalValidationResult.VALID


def test_validate_goal_invalid_format():
    """测试拒绝格式错误"""
    adapter = GoalAdapter()
    
    # 缺少 goal_id
    goal_no_id = MockGoal("", "test")
    assert adapter.validate_goal(goal_no_id) == GoalValidationResult.INVALID_FORMAT
    
    # 缺少 description
    goal_no_desc = MockGoal("g1", "")
    assert adapter.validate_goal(goal_no_desc) == GoalValidationResult.INVALID_FORMAT


def test_validate_goal_duplicate():
    """测试拒绝重复目标"""
    adapter = GoalAdapter()
    goal = MockGoal("g1", "Learn rule")
    
    # 第一次提交成功
    adapter.submit_goal(goal)
    
    # 第二次应该被检测为重复
    result = adapter.validate_goal(goal)
    assert result == GoalValidationResult.DUPLICATE


def test_submit_goal_accepted():
    """测试接受目标"""
    adapter = GoalAdapter()
    goal = MockGoal("g1", "Test goal")
    
    success = adapter.submit_goal(goal)
    assert success is True
    
    # 检查状态
    status = adapter.get_goal_status("g1")
    assert status is not None
    assert status.status == "accepted"
    
    # 检查事件发布
    history = EventBus.get_history(event_type=EventType.GOAL_PROPOSED)
    assert len(history) == 1
    
    accepted_history = EventBus.get_history(event_type=EventType.GOAL_ACCEPTED)
    assert len(accepted_history) == 1


def test_submit_goal_rejected():
    """测试拒绝目标"""
    adapter = GoalAdapter()
    
    # 提交格式错误的目标
    bad_goal = MockGoal("", "")
    success = adapter.submit_goal(bad_goal)
    
    assert success is False
    
    # 检查拒绝事件
    history = EventBus.get_history(event_type=EventType.GOAL_REJECTED)
    assert len(history) == 1


def test_goal_status_tracking():
    """测试状态追踪"""
    adapter = GoalAdapter()
    goal = MockGoal("g1", "Track me")
    
    adapter.submit_goal(goal)
    
    status = adapter.get_goal_status("g1")
    assert status is not None
    assert status.goal_id == "g1"
    assert status.original_goal == goal
    assert status.status == "accepted"
    assert status.progress == 0.0
    assert status.created_at > 0


def test_goal_completion_event():
    """测试完成事件处理"""
    adapter = GoalAdapter()
    goal = MockGoal("g1", "Complete me")
    
    adapter.submit_goal(goal)
    
    # 发布完成事件
    EventBus.publish(Event(
        type=EventType.GOAL_COMPLETED,
        source="test",
        timestamp=time.time(),
        data={"goal_id": "g1"}
    ))
    
    # 检查状态更新
    status = adapter.get_goal_status("g1")
    assert status.status == "completed"
    assert status.progress == 1.0
    assert status.completed_at is not None


def test_goal_failure_event():
    """测试失败事件处理"""
    adapter = GoalAdapter()
    goal = MockGoal("g1", "Fail me")
    
    adapter.submit_goal(goal)
    
    # 发布失败事件
    EventBus.publish(Event(
        type=EventType.GOAL_FAILED,
        source="test",
        timestamp=time.time(),
        data={"goal_id": "g1", "reason": "timeout"}
    ))
    
    # 检查状态更新
    status = adapter.get_goal_status("g1")
    assert status.status == "failed"
    assert status.failure_reason == "timeout"
    assert status.completed_at is not None


def test_goal_progress_event():
    """测试进度事件处理"""
    adapter = GoalAdapter()
    goal = MockGoal("g1", "Progress me")
    
    adapter.submit_goal(goal)
    
    # 发布进度事件
    EventBus.publish(Event(
        type=EventType.GOAL_PROGRESS,
        source="test",
        timestamp=time.time(),
        data={"goal_id": "g1", "progress": 0.5}
    ))
    
    # 检查状态更新
    status = adapter.get_goal_status("g1")
    assert status.status == "running"
    assert status.progress == 0.5
    assert status.started_at is not None


def test_get_active_goals():
    """测试获取活跃目标"""
    adapter = GoalAdapter()
    
    # 提交多个目标
    adapter.submit_goal(MockGoal("g1", "Active 1"))
    adapter.submit_goal(MockGoal("g2", "Active 2"))
    adapter.submit_goal(MockGoal("g3", "Will complete"))
    
    # 完成一个目标
    EventBus.publish(Event(
        type=EventType.GOAL_COMPLETED,
        source="test",
        timestamp=time.time(),
        data={"goal_id": "g3"}
    ))
    
    # 获取活跃目标
    active = adapter.get_active_goals()
    assert len(active) == 2
    assert all(g.status in ["pending", "accepted", "running"] for g in active)


def test_get_completed_goals():
    """测试获取完成目标"""
    adapter = GoalAdapter()
    
    # 提交多个目标
    for i in range(5):
        adapter.submit_goal(MockGoal(f"g{i}", f"Goal {i}"))
    
    # 完成其中3个
    for i in range(3):
        EventBus.publish(Event(
            type=EventType.GOAL_COMPLETED,
            source="test",
            timestamp=time.time(),
            data={"goal_id": f"g{i}"}
        ))
    
    # 获取完成目标
    completed = adapter.get_completed_goals()
    assert len(completed) == 3
    assert all(g.status == "completed" for g in completed)


def test_goal_adapter_stats():
    """测试统计信息"""
    adapter = GoalAdapter()
    
    # 提交多个目标
    adapter.submit_goal(MockGoal("g1", "Goal 1"))
    adapter.submit_goal(MockGoal("g2", "Goal 2"))
    adapter.submit_goal(MockGoal("g3", "Goal 3"))
    
    # 完成一个
    EventBus.publish(Event(
        type=EventType.GOAL_COMPLETED,
        source="test",
        timestamp=time.time(),
        data={"goal_id": "g1"}
    ))
    
    # 失败一个
    EventBus.publish(Event(
        type=EventType.GOAL_FAILED,
        source="test",
        timestamp=time.time(),
        data={"goal_id": "g2"}
    ))
    
    # 提交一个会被拒绝的目标
    adapter.submit_goal(MockGoal("", "Bad goal"))
    
    stats = adapter.get_stats()
    assert stats["total"] == 4
    assert stats["accepted"] == 1  # g3
    assert stats["completed"] == 1  # g1
    assert stats["failed"] == 1     # g2
    assert stats["rejected"] == 1   # bad goal


def test_event_bus_integration():
    """测试与事件总线集成"""
    adapter = GoalAdapter()
    events_received = []
    
    def capture_event(event: Event):
        events_received.append(event)
    
    # 订阅事件
    EventBus.subscribe(EventType.GOAL_PROPOSED, capture_event)
    EventBus.subscribe(EventType.GOAL_ACCEPTED, capture_event)
    
    # 提交目标
    adapter.submit_goal(MockGoal("g1", "Integration test"))
    
    # 应该收到 PROPOSED 和 ACCEPTED 事件
    assert len(events_received) >= 2
    types = [e.type for e in events_received]
    assert EventType.GOAL_PROPOSED in types
    assert EventType.GOAL_ACCEPTED in types


def test_goal_adapter_multiple_progress_updates():
    """测试多次进度更新"""
    adapter = GoalAdapter()
    goal = MockGoal("g1", "Progressive goal")
    
    adapter.submit_goal(goal)
    
    # 多次更新进度
    for progress in [0.2, 0.5, 0.8]:
        EventBus.publish(Event(
            type=EventType.GOAL_PROGRESS,
            source="test",
            timestamp=time.time(),
            data={"goal_id": "g1", "progress": progress}
        ))
    
    status = adapter.get_goal_status("g1")
    assert status.progress == 0.8
    assert status.status == "running"


def test_goal_validation_result_enum():
    """测试验证结果枚举"""
    assert GoalValidationResult.VALID.value == "valid"
    assert GoalValidationResult.INVALID_FORMAT.value == "invalid_format"
    assert GoalValidationResult.INVALID_PARAMETERS.value == "invalid_parameters"
    assert GoalValidationResult.DUPLICATE.value == "duplicate"
    assert GoalValidationResult.RESOURCE_CONFLICT.value == "resource_conflict"
