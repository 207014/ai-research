"""
DN-Growth 通用智能 — Event System Tests

测试 Phase E2 事件系统的核心功能
"""

import pytest
import time
from event_system import Event, EventType, EventBus


@pytest.fixture(autouse=True)
def reset_event_bus():
    """每个测试前重置事件总线"""
    EventBus.clear_history()
    EventBus.clear_subscribers()
    EventBus.enable()
    yield
    EventBus.clear_history()
    EventBus.clear_subscribers()


def test_event_creation():
    """测试事件创建"""
    event = Event(
        type=EventType.RULE_LEARNED,
        source="learning_engine",
        timestamp=time.time(),
        data={"rule": "if x > 5 then y = 1"}
    )
    
    assert event.type == EventType.RULE_LEARNED
    assert event.source == "learning_engine"
    assert "rule" in event.data
    assert event.event_id.startswith("evt_")


def test_event_bus_publish():
    """测试发布事件"""
    event = Event(
        type=EventType.GOAL_PROPOSED,
        source="meta_self",
        timestamp=time.time(),
        data={"goal_id": "g1"}
    )
    
    EventBus.publish(event)
    
    history = EventBus.get_history()
    assert len(history) == 1
    assert history[0].type == EventType.GOAL_PROPOSED


def test_event_bus_subscribe():
    """测试订阅事件"""
    received = []
    
    def handler(event: Event):
        received.append(event)
    
    EventBus.subscribe(EventType.RULE_LEARNED, handler)
    
    event = Event(
        type=EventType.RULE_LEARNED,
        source="test",
        timestamp=time.time(),
        data={}
    )
    EventBus.publish(event)
    
    assert len(received) == 1
    assert received[0].type == EventType.RULE_LEARNED


def test_event_bus_handler_called():
    """测试订阅者被调用"""
    call_count = [0]
    
    def handler(event: Event):
        call_count[0] += 1
    
    EventBus.subscribe(EventType.GOAL_COMPLETED, handler)
    
    # 发布3个事件
    for i in range(3):
        EventBus.publish(Event(
            type=EventType.GOAL_COMPLETED,
            source="test",
            timestamp=time.time(),
            data={"goal_id": f"g{i}"}
        ))
    
    assert call_count[0] == 3


def test_event_bus_multiple_subscribers():
    """测试多个订阅者"""
    received_a = []
    received_b = []
    
    def handler_a(event: Event):
        received_a.append(event)
    
    def handler_b(event: Event):
        received_b.append(event)
    
    EventBus.subscribe(EventType.STAGNATION_DETECTED, handler_a)
    EventBus.subscribe(EventType.STAGNATION_DETECTED, handler_b)
    
    event = Event(
        type=EventType.STAGNATION_DETECTED,
        source="test",
        timestamp=time.time(),
        data={}
    )
    EventBus.publish(event)
    
    assert len(received_a) == 1
    assert len(received_b) == 1


def test_event_bus_unsubscribe():
    """测试取消订阅"""
    received = []
    
    def handler(event: Event):
        received.append(event)
    
    EventBus.subscribe(EventType.GOAL_STARTED, handler)
    
    # 发布第一个事件
    EventBus.publish(Event(
        type=EventType.GOAL_STARTED,
        source="test",
        timestamp=time.time(),
        data={}
    ))
    assert len(received) == 1
    
    # 取消订阅
    EventBus.unsubscribe(EventType.GOAL_STARTED, handler)
    
    # 发布第二个事件
    EventBus.publish(Event(
        type=EventType.GOAL_STARTED,
        source="test",
        timestamp=time.time(),
        data={}
    ))
    
    # 不应该收到第二个事件
    assert len(received) == 1


def test_event_bus_history():
    """测试历史记录"""
    for i in range(5):
        EventBus.publish(Event(
            type=EventType.PREDICTION_ERROR_HIGH,
            source="test",
            timestamp=time.time(),
            data={"error": i}
        ))
    
    history = EventBus.get_history()
    assert len(history) == 5


def test_event_bus_history_limit():
    """测试历史限制"""
    # 发布1500个事件（超过最大历史1000）
    for i in range(1500):
        EventBus.publish(Event(
            type=EventType.EPISODE_STARTED,
            source="test",
            timestamp=time.time(),
            data={"episode": i}
        ))
    
    history = EventBus.get_history(limit=2000)  # 请求超过最大历史
    # 应该只保留最近的1000个
    assert len(history) == 1000
    # 最后一个应该是1499
    assert history[-1].data["episode"] == 1499
    # 第一个应该是500 (1500 - 1000)
    assert history[0].data["episode"] == 500


def test_event_bus_get_history_filter_type():
    """测试按类型筛选历史"""
    # 发布不同类型的事件
    EventBus.publish(Event(
        type=EventType.RULE_LEARNED,
        source="test",
        timestamp=time.time(),
        data={}
    ))
    EventBus.publish(Event(
        type=EventType.GOAL_COMPLETED,
        source="test",
        timestamp=time.time(),
        data={}
    ))
    EventBus.publish(Event(
        type=EventType.RULE_LEARNED,
        source="test",
        timestamp=time.time(),
        data={}
    ))
    
    # 筛选 RULE_LEARNED
    history = EventBus.get_history(event_type=EventType.RULE_LEARNED)
    assert len(history) == 2
    assert all(e.type == EventType.RULE_LEARNED for e in history)


def test_event_bus_get_history_filter_source():
    """测试按来源筛选历史"""
    EventBus.publish(Event(
        type=EventType.GOAL_PROPOSED,
        source="meta_self",
        timestamp=time.time(),
        data={}
    ))
    EventBus.publish(Event(
        type=EventType.GOAL_PROPOSED,
        source="external",
        timestamp=time.time(),
        data={}
    ))
    EventBus.publish(Event(
        type=EventType.GOAL_ACCEPTED,
        source="meta_self",
        timestamp=time.time(),
        data={}
    ))
    
    # 筛选 meta_self
    history = EventBus.get_history(source="meta_self")
    assert len(history) == 2
    assert all(e.source == "meta_self" for e in history)


def test_event_bus_stats():
    """测试统计信息"""
    # 发布不同类型的事件
    EventBus.publish(Event(
        type=EventType.RULE_LEARNED,
        source="test",
        timestamp=time.time(),
        data={}
    ))
    EventBus.publish(Event(
        type=EventType.RULE_LEARNED,
        source="test",
        timestamp=time.time(),
        data={}
    ))
    EventBus.publish(Event(
        type=EventType.GOAL_COMPLETED,
        source="test",
        timestamp=time.time(),
        data={}
    ))
    
    stats = EventBus.get_stats()
    assert stats["total_events"] == 3
    assert stats["events_by_type"][EventType.RULE_LEARNED.value] == 2
    assert stats["events_by_type"][EventType.GOAL_COMPLETED.value] == 1


def test_event_bus_error_handling():
    """测试错误处理（某个handler抛异常不影响其他）"""
    received_a = []
    received_b = []
    
    def handler_a(event: Event):
        raise ValueError("Handler A failed")
    
    def handler_b(event: Event):
        received_b.append(event)
    
    EventBus.subscribe(EventType.CAPABILITY_IMPROVED, handler_a)
    EventBus.subscribe(EventType.CAPABILITY_IMPROVED, handler_b)
    
    # 发布事件
    EventBus.publish(Event(
        type=EventType.CAPABILITY_IMPROVED,
        source="test",
        timestamp=time.time(),
        data={}
    ))
    
    # handler_b 应该仍然收到事件
    assert len(received_b) == 1


def test_event_bus_enable_disable():
    """测试启用/禁用"""
    # 禁用
    EventBus.disable()
    
    EventBus.publish(Event(
        type=EventType.REFLECTION_STARTED,
        source="test",
        timestamp=time.time(),
        data={}
    ))
    
    history = EventBus.get_history()
    assert len(history) == 0
    
    # 启用
    EventBus.enable()
    
    EventBus.publish(Event(
        type=EventType.REFLECTION_COMPLETED,
        source="test",
        timestamp=time.time(),
        data={}
    ))
    
    history = EventBus.get_history()
    assert len(history) == 1


def test_event_types_coverage():
    """测试所有事件类型定义"""
    expected_types = [
        "GOAL_PROPOSED",
        "REFLECTION_STARTED",
        "REFLECTION_COMPLETED",
        "GOAL_ACCEPTED",
        "GOAL_REJECTED",
        "GOAL_STARTED",
        "GOAL_PROGRESS",
        "GOAL_COMPLETED",
        "GOAL_FAILED",
        "RULE_LEARNED",
        "PREDICTION_ERROR_HIGH",
        "PREDICTION_ACCURACY_IMPROVED",
        "EPISODE_STARTED",
        "EPISODE_COMPLETED",
        "CAPABILITY_IMPROVED",
        "STAGNATION_DETECTED",
    ]
    
    defined_types = [e.name for e in EventType]
    for expected in expected_types:
        assert expected in defined_types


def test_event_id_unique():
    """测试事件ID唯一性"""
    event_ids = set()
    
    for _ in range(100):
        event = Event(
            type=EventType.GOAL_PROPOSED,
            source="test",
            timestamp=time.time(),
            data={}
        )
        event_ids.add(event.event_id)
    
    # 所有ID应该唯一
    assert len(event_ids) == 100
