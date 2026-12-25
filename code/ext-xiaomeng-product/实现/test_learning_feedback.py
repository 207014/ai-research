"""
Tests for Learning Feedback Channel

验证学习反馈通道的功能：
- 规律学习事件
- 预测误差事件
- 准确率提升事件
- 事件发布
- 历史记录
- 统计追踪
"""

import pytest
import time
from learning_feedback import LearningFeedbackChannel
from event_system import Event, EventType, EventBus


@pytest.fixture
def feedback_channel():
    """创建测试用反馈通道"""
    EventBus.reset()
    channel = LearningFeedbackChannel()
    yield channel
    channel.reset()
    EventBus.reset()


def test_learning_feedback_initialization(feedback_channel):
    """测试初始化"""
    assert feedback_channel is not None
    assert feedback_channel.get_stats() == {
        "rules_learned": 0,
        "high_errors_detected": 0,
        "accuracy_improvements": 0,
    }
    assert feedback_channel.get_recent_learning() == []


def test_on_rule_learned(feedback_channel):
    """测试规律学习回调"""
    feedback_channel.on_rule_learned(
        rule_id="rule-001",
        domain="env-test",
        confidence=0.8,
        evidence_count=5
    )
    
    # 检查统计
    stats = feedback_channel.get_stats()
    assert stats["rules_learned"] == 1
    
    # 检查历史
    history = feedback_channel.get_recent_learning(limit=10)
    assert len(history) == 1
    assert history[0]["type"] == "rule_learned"
    assert history[0]["rule_id"] == "rule-001"
    assert history[0]["domain"] == "env-test"
    assert history[0]["confidence"] == 0.8
    assert history[0]["evidence_count"] == 5


def test_on_prediction_error_high(feedback_channel):
    """测试高预测误差回调"""
    feedback_channel.on_prediction_error_high(
        observation="test_obs",
        prediction_error=0.75,
        action_id="action-001"
    )
    
    # 检查统计
    stats = feedback_channel.get_stats()
    assert stats["high_errors_detected"] == 1
    
    # 检查历史
    history = feedback_channel.get_recent_learning(limit=10)
    assert len(history) == 1
    assert history[0]["type"] == "high_error"
    assert history[0]["prediction_error"] == 0.75
    assert history[0]["action_id"] == "action-001"


def test_on_accuracy_improved(feedback_channel):
    """测试准确率提升回调"""
    feedback_channel.on_accuracy_improved(
        domain="env-test",
        old_accuracy=0.6,
        new_accuracy=0.8
    )
    
    # 检查统计
    stats = feedback_channel.get_stats()
    assert stats["accuracy_improvements"] == 1
    
    # 检查历史
    history = feedback_channel.get_recent_learning(limit=10)
    assert len(history) == 1
    assert history[0]["type"] == "accuracy_improved"
    assert history[0]["domain"] == "env-test"
    assert abs(history[0]["improvement"] - 0.2) < 0.001
    assert history[0]["new_accuracy"] == 0.8


def test_event_publishing(feedback_channel):
    """测试事件发布"""
    # 收集发布的事件
    received_events = []
    
    def handler(event: Event):
        received_events.append(event)
    
    EventBus.subscribe(EventType.RULE_LEARNED, handler)
    
    # 触发事件
    feedback_channel.on_rule_learned(
        rule_id="rule-002",
        domain="env-test",
        confidence=0.9,
        evidence_count=10
    )
    
    # 验证事件
    assert len(received_events) == 1
    event = received_events[0]
    assert event.type == EventType.RULE_LEARNED
    assert event.source == "learning_engine"
    assert event.data["rule_id"] == "rule-002"
    assert event.data["confidence"] == 0.9


def test_learning_history(feedback_channel):
    """测试学习历史记录"""
    # 添加多个事件
    for i in range(5):
        feedback_channel.on_rule_learned(
            rule_id=f"rule-{i:03d}",
            domain="env-test",
            confidence=0.5 + i * 0.1,
            evidence_count=i + 1
        )
    
    # 获取历史
    history = feedback_channel.get_recent_learning(limit=10)
    assert len(history) == 5
    
    # 验证顺序（最近的在后）
    assert history[0]["rule_id"] == "rule-000"
    assert history[-1]["rule_id"] == "rule-004"
    
    # 限制数量
    limited = feedback_channel.get_recent_learning(limit=3)
    assert len(limited) == 3
    assert limited[0]["rule_id"] == "rule-002"


def test_stats_tracking(feedback_channel):
    """测试统计追踪"""
    # 触发各种事件
    feedback_channel.on_rule_learned("r1", "env", 0.8, 5)
    feedback_channel.on_rule_learned("r2", "env", 0.9, 7)
    feedback_channel.on_prediction_error_high("obs", 0.6, "a1")
    feedback_channel.on_accuracy_improved("env", 0.5, 0.7)
    
    stats = feedback_channel.get_stats()
    assert stats["rules_learned"] == 2
    assert stats["high_errors_detected"] == 1
    assert stats["accuracy_improvements"] == 1


def test_multiple_rules_learned(feedback_channel):
    """测试多次规律学习"""
    # 学习10个规律
    for i in range(10):
        feedback_channel.on_rule_learned(
            rule_id=f"rule-{i:03d}",
            domain=f"env-{i % 3}",
            confidence=0.6 + i * 0.03,
            evidence_count=i + 1
        )
    
    stats = feedback_channel.get_stats()
    assert stats["rules_learned"] == 10
    
    # 历史应该包含所有记录
    history = feedback_channel.get_recent_learning(limit=20)
    assert len(history) == 10


def test_get_recent_learning(feedback_channel):
    """测试获取最近学习记录"""
    # 添加15个事件
    for i in range(15):
        feedback_channel.on_rule_learned(
            rule_id=f"rule-{i:03d}",
            domain="env-test",
            confidence=0.8,
            evidence_count=5
        )
    
    # 默认返回最近10个
    recent = feedback_channel.get_recent_learning()
    assert len(recent) == 10
    assert recent[0]["rule_id"] == "rule-005"
    assert recent[-1]["rule_id"] == "rule-014"
    
    # 自定义数量
    recent_5 = feedback_channel.get_recent_learning(limit=5)
    assert len(recent_5) == 5
    assert recent_5[-1]["rule_id"] == "rule-014"


def test_event_bus_integration(feedback_channel):
    """测试与事件总线的集成"""
    # 订阅多种事件
    rule_events = []
    error_events = []
    accuracy_events = []
    
    EventBus.subscribe(EventType.RULE_LEARNED, lambda e: rule_events.append(e))
    EventBus.subscribe(EventType.PREDICTION_ERROR_HIGH, lambda e: error_events.append(e))
    EventBus.subscribe(EventType.PREDICTION_ACCURACY_IMPROVED, lambda e: accuracy_events.append(e))
    
    # 触发各种事件
    feedback_channel.on_rule_learned("r1", "env1", 0.8, 5)
    feedback_channel.on_prediction_error_high("obs1", 0.7, "a1")
    feedback_channel.on_accuracy_improved("env1", 0.6, 0.8)
    
    # 验证所有事件都被发布
    assert len(rule_events) == 1
    assert len(error_events) == 1
    assert len(accuracy_events) == 1
    
    # 验证事件数据
    assert rule_events[0].data["rule_id"] == "r1"
    assert error_events[0].data["prediction_error"] == 0.7
    assert abs(accuracy_events[0].data["improvement"] - 0.2) < 0.001


def test_history_max_limit(feedback_channel):
    """测试历史记录最大限制"""
    # 添加超过最大限制的记录（max_history=100）
    for i in range(150):
        feedback_channel.on_rule_learned(
            rule_id=f"rule-{i:03d}",
            domain="env-test",
            confidence=0.8,
            evidence_count=5
        )
    
    # 历史应该只保留最后100个
    history = feedback_channel.get_recent_learning(limit=200)
    assert len(history) == 100
    assert history[0]["rule_id"] == "rule-050"  # 从50开始
    assert history[-1]["rule_id"] == "rule-149"


def test_reset(feedback_channel):
    """测试重置功能"""
    # 添加一些数据
    feedback_channel.on_rule_learned("r1", "env", 0.8, 5)
    feedback_channel.on_prediction_error_high("obs", 0.7, "a1")
    
    assert feedback_channel.get_stats()["rules_learned"] == 1
    assert len(feedback_channel.get_recent_learning()) == 2
    
    # 重置
    feedback_channel.reset()
    
    # 验证重置后状态
    assert feedback_channel.get_stats() == {
        "rules_learned": 0,
        "high_errors_detected": 0,
        "accuracy_improvements": 0,
    }
    assert feedback_channel.get_recent_learning() == []


def test_timestamp_ordering(feedback_channel):
    """测试时间戳顺序"""
    # 添加事件并检查时间戳
    t1 = time.time()
    feedback_channel.on_rule_learned("r1", "env", 0.8, 5)
    time.sleep(0.01)
    feedback_channel.on_rule_learned("r2", "env", 0.9, 7)
    t2 = time.time()
    
    history = feedback_channel.get_recent_learning()
    assert len(history) == 2
    
    # 验证时间戳递增
    assert history[0]["timestamp"] < history[1]["timestamp"]
    assert t1 <= history[0]["timestamp"] <= t2
    assert t1 <= history[1]["timestamp"] <= t2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
