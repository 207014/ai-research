"""
Phase E2 学习反馈通道和进展监控器 - 使用示例

演示如何使用 LearningFeedbackChannel 和 ProgressMonitor
"""

from learning_feedback import LearningFeedbackChannel
from progress_monitor import ProgressMonitor
from event_system import EventBus, EventType

# 1. 初始化反馈通道
feedback = LearningFeedbackChannel()

# 2. 初始化进展监控器
monitor = ProgressMonitor(
    stagnation_window=20,
    stagnation_threshold=0.001
)

# 3. 订阅停滞事件
def on_stagnation(event):
    print(f"[WARNING] 检测到停滞！")
    print(f"  窗口: {event.data['window']} 个周期")
    print(f"  阈值: {event.data['threshold']}")
    print(f"  距离上次进展: {event.data['time_since_progress']:.2f}秒")

EventBus.subscribe(EventType.STAGNATION_DETECTED, on_stagnation)

# 4. 模拟学习过程
print("=== 模拟学习过程 ===\n")

# 学习新规律
print("1. 学习新规律...")
feedback.on_rule_learned(
    rule_id="rule-001",
    domain="env-test",
    confidence=0.85,
    evidence_count=10
)
print(f"   统计: {feedback.get_stats()}")

# 拍摄进展快照
monitor.take_snapshot()
summary = monitor.get_progress_summary()
print(f"   进展: {summary['rules_count']} 规律, {summary['goals_completed']} 目标完成")

# 检测到高预测误差
print("\n2. 检测到高预测误差...")
feedback.on_prediction_error_high(
    observation="state-123",
    prediction_error=0.75,
    action_id="action-001"
)

# 准确率提升
print("\n3. 准确率提升...")
feedback.on_accuracy_improved(
    domain="env-test",
    old_accuracy=0.6,
    new_accuracy=0.8
)

# 拍摄快照
monitor.take_snapshot()

# 5. 查看学习历史
print("\n=== 学习历史 ===")
history = feedback.get_recent_learning(limit=5)
for record in history:
    print(f"  [{record['type']}] 时间: {record['timestamp']:.2f}")

# 6. 查看进展率
print(f"\n=== 进展率 ===")
rate = monitor.get_progress_rate(window=5)
print(f"进展率: {rate:.4f} (每秒)")

print("\n=== 使用示例完成 ===")
