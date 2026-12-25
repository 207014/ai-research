"""
Tests for Progress Monitor

验证进展监控器的功能：
- 快照拍摄
- 停滞检测
- 事件响应
- 进展率计算
- 多维度进展追踪
"""

import pytest
import time
from progress_monitor import ProgressMonitor, ProgressSnapshot
from event_system import Event, EventType, EventBus


@pytest.fixture
def monitor():
    """创建测试用监控器"""
    EventBus.reset()
    mon = ProgressMonitor(
        stagnation_window=5,
        stagnation_threshold=0.001
    )
    yield mon
    mon.reset()
    EventBus.reset()


def test_progress_monitor_initialization(monitor):
    """测试初始化"""
    assert monitor is not None
    summary = monitor.get_progress_summary()
    assert summary["rules_count"] == 0
    assert summary["goals_completed"] == 0
    assert summary["goals_failed"] == 0
    assert summary["stagnation_detected"] is False


def test_take_snapshot(monitor):
    """测试拍摄快照"""
    # 拍摄快照
    monitor.take_snapshot()
    
    summary = monitor.get_progress_summary()
    assert summary["rules_count"] == 0
    assert summary["goals_completed"] == 0


def test_stagnation_detection_no_progress(monitor):
    """测试停滞检测 - 无进展情况"""
    # 订阅停滞事件
    stagnation_events = []
    EventBus.subscribe(EventType.STAGNATION_DETECTED, lambda e: stagnation_events.append(e))
    
    # 拍摄多个无进展的快照
    for i in range(6):
        monitor.take_snapshot()
        time.sleep(0.01)
    
    # 应该检测到停滞
    summary = monitor.get_progress_summary()
    assert summary["stagnation_detected"] is True
    assert len(stagnation_events) >= 1


def test_stagnation_detection_with_progress(monitor):
    """测试停滞检测 - 有进展情况"""
    stagnation_events = []
    EventBus.subscribe(EventType.STAGNATION_DETECTED, lambda e: stagnation_events.append(e))
    
    # 拍摄快照，期间有规律学习
    for i in range(3):
        monitor.take_snapshot()
        time.sleep(0.01)
    
    # 触发规律学习事件
    EventBus.publish(Event(
        type=EventType.RULE_LEARNED,
        timestamp=time.time(),
        source="test",
        data={"rule_id": "r1", "domain": "env", "confidence": 0.8, "evidence_count": 5}
    ))
    
    # 继续拍摄快照
    for i in range(3):
        monitor.take_snapshot()
        time.sleep(0.01)
    
    # 不应该检测到停滞
    summary = monitor.get_progress_summary()
    assert summary["stagnation_detected"] is False


def test_on_rule_learned_updates_count(monitor):
    """测试规律学习事件更新计数"""
    # 发布规律学习事件
    EventBus.publish(Event(
        type=EventType.RULE_LEARNED,
        timestamp=time.time(),
        source="test",
        data={"rule_id": "r1", "domain": "env", "confidence": 0.8, "evidence_count": 5}
    ))
    
    monitor.take_snapshot()
    
    summary = monitor.get_progress_summary()
    assert summary["rules_count"] == 1


def test_on_goal_completed(monitor):
    """测试目标完成事件"""
    # 先接受一个目标
    EventBus.publish(Event(
        type=EventType.GOAL_ACCEPTED,
        timestamp=time.time(),
        source="test",
        data={"goal_id": "g1"}
    ))
    
    monitor.take_snapshot()
    summary = monitor.get_progress_summary()
    assert summary["active_goals"] == 1
    
    # 完成目标
    EventBus.publish(Event(
        type=EventType.GOAL_COMPLETED,
        timestamp=time.time(),
        source="test",
        data={"goal_id": "g1"}
    ))
    
    monitor.take_snapshot()
    summary = monitor.get_progress_summary()
    assert summary["goals_completed"] == 1
    assert summary["active_goals"] == 0


def test_on_goal_failed(monitor):
    """测试目标失败事件"""
    # 先接受一个目标
    EventBus.publish(Event(
        type=EventType.GOAL_ACCEPTED,
        timestamp=time.time(),
        source="test",
        data={"goal_id": "g1"}
    ))
    
    monitor.take_snapshot()
    assert monitor.get_progress_summary()["active_goals"] == 1
    
    # 目标失败
    EventBus.publish(Event(
        type=EventType.GOAL_FAILED,
        timestamp=time.time(),
        source="test",
        data={"goal_id": "g1"}
    ))
    
    monitor.take_snapshot()
    summary = monitor.get_progress_summary()
    assert summary["goals_failed"] == 1
    assert summary["active_goals"] == 0


def test_on_accuracy_improved(monitor):
    """测试准确率提升事件"""
    # 发布准确率提升事件
    EventBus.publish(Event(
        type=EventType.PREDICTION_ACCURACY_IMPROVED,
        timestamp=time.time(),
        source="test",
        data={"domain": "env", "old_accuracy": 0.6, "new_accuracy": 0.8, "improvement": 0.2}
    ))
    
    monitor.take_snapshot()
    
    summary = monitor.get_progress_summary()
    assert summary["avg_accuracy"] == 0.8


def test_get_progress_summary(monitor):
    """测试获取进展摘要"""
    # 触发各种事件
    EventBus.publish(Event(
        type=EventType.RULE_LEARNED,
        timestamp=time.time(),
        source="test",
        data={"rule_id": "r1", "domain": "env", "confidence": 0.8, "evidence_count": 5}
    ))
    
    EventBus.publish(Event(
        type=EventType.GOAL_ACCEPTED,
        timestamp=time.time(),
        source="test",
        data={"goal_id": "g1"}
    ))
    
    EventBus.publish(Event(
        type=EventType.GOAL_COMPLETED,
        timestamp=time.time(),
        source="test",
        data={"goal_id": "g1"}
    ))
    
    EventBus.publish(Event(
        type=EventType.PREDICTION_ACCURACY_IMPROVED,
        timestamp=time.time(),
        source="test",
        data={"domain": "env", "old_accuracy": 0.5, "new_accuracy": 0.7, "improvement": 0.2}
    ))
    
    monitor.take_snapshot()
    
    summary = monitor.get_progress_summary()
    assert summary["rules_count"] == 1
    assert summary["goals_completed"] == 1
    assert summary["goals_failed"] == 0
    assert summary["avg_accuracy"] == 0.7
    assert summary["active_goals"] == 0
    assert "time_since_progress" in summary


def test_get_progress_rate(monitor):
    """测试计算进展率"""
    # 没有快照时返回0
    assert monitor.get_progress_rate() == 0.0
    
    # 拍摄初始快照
    monitor.take_snapshot()
    time.sleep(0.01)
    
    # 添加一些进展
    EventBus.publish(Event(
        type=EventType.RULE_LEARNED,
        timestamp=time.time(),
        source="test",
        data={"rule_id": "r1", "domain": "env", "confidence": 0.8, "evidence_count": 5}
    ))
    
    time.sleep(0.01)
    monitor.take_snapshot()
    
    # 进展率应该大于0
    rate = monitor.get_progress_rate(window=2)
    assert rate > 0


def test_stagnation_event_published(monitor):
    """测试停滞事件发布"""
    stagnation_events = []
    
    def handler(event: Event):
        stagnation_events.append(event)
    
    EventBus.subscribe(EventType.STAGNATION_DETECTED, handler)
    
    # 拍摄足够多的无进展快照
    for i in range(10):
        monitor.take_snapshot()
        time.sleep(0.01)
    
    # 应该至少有一个停滞事件
    assert len(stagnation_events) >= 1
    event = stagnation_events[0]
    assert event.type == EventType.STAGNATION_DETECTED
    assert event.source == "progress_monitor"
    assert "window" in event.data
    assert "threshold" in event.data


def test_progress_rate_calculation(monitor):
    """测试进展率计算"""
    # 拍摄初始快照
    monitor.take_snapshot()
    time.sleep(0.05)
    
    # 添加多个进展事件
    for i in range(5):
        EventBus.publish(Event(
        timestamp=time.time(),
            type=EventType.RULE_LEARNED,
            source="test",
            data={"rule_id": f"r{i}", "domain": "env", "confidence": 0.8, "evidence_count": 5}
        ))
        time.sleep(0.01)
        monitor.take_snapshot()
    
    # 计算进展率
    rate = monitor.get_progress_rate(window=5)
    assert rate > 0
    
    # 大窗口
    rate_big = monitor.get_progress_rate(window=10)
    assert rate_big > 0


def test_multiple_snapshots(monitor):
    """测试多次快照"""
    # 拍摄20个快照
    for i in range(20):
        if i % 5 == 0:
            EventBus.publish(Event(
        timestamp=time.time(),
                type=EventType.RULE_LEARNED,
                source="test",
                data={"rule_id": f"r{i}", "domain": "env", "confidence": 0.8, "evidence_count": 5}
            ))
        monitor.take_snapshot()
        time.sleep(0.01)
    
    summary = monitor.get_progress_summary()
    assert summary["rules_count"] == 4  # 0, 5, 10, 15


def test_reset(monitor):
    """测试重置功能"""
    # 添加一些数据
    EventBus.publish(Event(
        type=EventType.RULE_LEARNED,
        timestamp=time.time(),
        source="test",
        data={"rule_id": "r1", "domain": "env", "confidence": 0.8, "evidence_count": 5}
    ))
    
    EventBus.publish(Event(
        type=EventType.GOAL_COMPLETED,
        timestamp=time.time(),
        source="test",
        data={"goal_id": "g1"}
    ))
    
    monitor.take_snapshot()
    
    summary = monitor.get_progress_summary()
    assert summary["rules_count"] > 0
    
    # 重置
    monitor.reset()
    
    # 验证重置后状态
    summary = monitor.get_progress_summary()
    assert summary["rules_count"] == 0
    assert summary["goals_completed"] == 0
    assert summary["goals_failed"] == 0


def test_active_goals_tracking(monitor):
    """测试活跃目标追踪"""
    # 接受3个目标
    for i in range(3):
        EventBus.publish(Event(
        timestamp=time.time(),
            type=EventType.GOAL_ACCEPTED,
            source="test",
            data={"goal_id": f"g{i}"}
        ))
    
    monitor.take_snapshot()
    assert monitor.get_progress_summary()["active_goals"] == 3
    
    # 完成1个
    EventBus.publish(Event(
        type=EventType.GOAL_COMPLETED,
        timestamp=time.time(),
        source="test",
        data={"goal_id": "g0"}
    ))
    
    monitor.take_snapshot()
    assert monitor.get_progress_summary()["active_goals"] == 2
    
    # 失败1个
    EventBus.publish(Event(
        type=EventType.GOAL_FAILED,
        timestamp=time.time(),
        source="test",
        data={"goal_id": "g1"}
    ))
    
    monitor.take_snapshot()
    assert monitor.get_progress_summary()["active_goals"] == 1


def test_accuracy_history_averaging(monitor):
    """测试准确率历史平均"""
    # 发布多个准确率提升事件
    accuracies = [0.5, 0.6, 0.7, 0.8, 0.9]
    for acc in accuracies:
        EventBus.publish(Event(
        type=EventType.PREDICTION_ACCURACY_IMPROVED,
        timestamp=time.time(),
        source="test",
        data={"domain": "env", "old_accuracy": acc - 0.1, "new_accuracy": acc, "improvement": 0.1}
    ))
    
    monitor.take_snapshot()
    
    summary = monitor.get_progress_summary()
    expected_avg = sum(accuracies) / len(accuracies)
    assert abs(summary["avg_accuracy"] - expected_avg) < 0.001


def test_stagnation_with_window(monitor):
    """测试基于窗口的停滞检测"""
    # 创建更大窗口的监控器
    monitor_big = ProgressMonitor(
        stagnation_window=10,
        stagnation_threshold=0.001
    )
    
    stagnation_events = []
    EventBus.subscribe(EventType.STAGNATION_DETECTED, lambda e: stagnation_events.append(e))
    
    # 拍摄少于窗口大小的快照
    for i in range(5):
        monitor_big.take_snapshot()
        time.sleep(0.01)
    
    # 不应该检测到停滞（快照数不足）
    assert len(stagnation_events) == 0
    
    # 继续拍摄到超过窗口大小
    for i in range(10):
        monitor_big.take_snapshot()
        time.sleep(0.01)
    
    # 现在应该检测到停滞
    summary = monitor_big.get_progress_summary()
    assert summary["stagnation_detected"] is True
    
    monitor_big.reset()


def test_progress_summary_empty_state(monitor):
    """测试空状态下的进展摘要"""
    summary = monitor.get_progress_summary()
    
    assert summary["rules_count"] == 0
    assert summary["goals_completed"] == 0
    assert summary["goals_failed"] == 0
    assert summary["avg_accuracy"] == 0.0
    assert summary["active_goals"] == 0
    assert summary["stagnation_detected"] is False


def test_time_since_progress_tracking(monitor):
    """测试进展时间追踪"""
    # 初始时间
    summary1 = monitor.get_progress_summary()
    time1 = summary1["time_since_progress"]
    
    # 等待一段时间
    time.sleep(0.1)
    
    # 无进展，时间应该增加
    monitor.take_snapshot()
    summary2 = monitor.get_progress_summary()
    time2 = summary2["time_since_progress"]
    assert time2 > time1
    
    # 添加进展
    EventBus.publish(Event(
        type=EventType.RULE_LEARNED,
        timestamp=time.time(),
        source="test",
        data={"rule_id": "r1", "domain": "env", "confidence": 0.8, "evidence_count": 5}
    ))
    
    # 时间应该重置
    summary3 = monitor.get_progress_summary()
    time3 = summary3["time_since_progress"]
    assert time3 < time2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
