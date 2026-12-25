"""
DN-Growth 通用智能 — Progress Monitor (进展监控器)

Phase E2: 追踪系统整体进展，检测停滞

职责：
1. 监听各种进展事件（目标完成、规律学习等）
2. 计算综合进展指标
3. 检测长期停滞
4. 发布停滞事件

设计原则：
- 事件驱动（订阅关键事件）
- 多维度进展评估（规律数、目标完成率、准确率）
- 基于时间窗口的停滞检测
"""

from typing import List, Dict, Any, Optional
import time
from dataclasses import dataclass, field

from event_system import Event, EventType, EventBus


@dataclass
class ProgressSnapshot:
    """进展快照"""
    timestamp: float
    rules_count: int
    goals_completed: int
    goals_failed: int
    avg_prediction_accuracy: float
    active_goals_count: int


class ProgressMonitor:
    """
    进展监控器：追踪系统整体进展
    
    职责：
    1. 监听各种进展事件（目标完成、规律学习等）
    2. 计算综合进展指标
    3. 检测长期停滞
    4. 发布停滞事件
    """
    
    def __init__(
        self,
        stagnation_window: int = 20,  # 停滞检测窗口（快照数量）
        stagnation_threshold: float = 0.001,  # 停滞阈值（进展率）
    ):
        """
        初始化
        
        参数：
        - stagnation_window: 停滞检测窗口（快照数量）
        - stagnation_threshold: 停滞阈值（进展率）
        """
        self._stagnation_window = stagnation_window
        self._stagnation_threshold = stagnation_threshold
        
        # 进展数据
        self._snapshots: List[ProgressSnapshot] = []
        self._max_snapshots = 100
        
        # 当前状态
        self._current_rules_count = 0
        self._current_goals_completed = 0
        self._current_goals_failed = 0
        self._current_active_goals = 0
        self._accuracy_history: List[float] = []
        
        # 停滞检测
        self._last_significant_progress = time.time()
        self._stagnation_detected = False
        
        # 订阅事件
        EventBus.subscribe(EventType.RULE_LEARNED, self._on_rule_learned)
        EventBus.subscribe(EventType.GOAL_COMPLETED, self._on_goal_completed)
        EventBus.subscribe(EventType.GOAL_FAILED, self._on_goal_failed)
        EventBus.subscribe(EventType.GOAL_ACCEPTED, self._on_goal_accepted)
        EventBus.subscribe(EventType.PREDICTION_ACCURACY_IMPROVED, self._on_accuracy_improved)
    
    def take_snapshot(self) -> None:
        """
        拍摄进展快照
        
        通常在每个 Meta-Self 周期结束时调用
        """
        avg_accuracy = (
            sum(self._accuracy_history) / len(self._accuracy_history)
            if self._accuracy_history
            else 0.0
        )
        
        snapshot = ProgressSnapshot(
            timestamp=time.time(),
            rules_count=self._current_rules_count,
            goals_completed=self._current_goals_completed,
            goals_failed=self._current_goals_failed,
            avg_prediction_accuracy=avg_accuracy,
            active_goals_count=self._current_active_goals,
        )
        
        self._snapshots.append(snapshot)
        if len(self._snapshots) > self._max_snapshots:
            self._snapshots = self._snapshots[-self._max_snapshots:]
        
        # 检测停滞
        if self._check_stagnation():
            if not self._stagnation_detected:
                self._stagnation_detected = True
                self._publish_stagnation_event()
        else:
            self._stagnation_detected = False
    
    def _check_stagnation(self) -> bool:
        """
        检测停滞
        
        方法：比较最近 N 个快照的进展率
        """
        if len(self._snapshots) < self._stagnation_window:
            return False
        
        recent = self._snapshots[-self._stagnation_window:]
        
        # 计算进展
        start = recent[0]
        end = recent[-1]
        
        time_delta = end.timestamp - start.timestamp
        if time_delta == 0:
            return True  # 时间未变化 = 停滞
        
        # 多维进展
        rules_progress = end.rules_count - start.rules_count
        goals_progress = end.goals_completed - start.goals_completed
        accuracy_progress = end.avg_prediction_accuracy - start.avg_prediction_accuracy
        
        # 综合进展率
        total_progress = rules_progress + goals_progress + (accuracy_progress * 10)
        progress_rate = total_progress / time_delta
        
        return progress_rate < self._stagnation_threshold
    
    def _publish_stagnation_event(self) -> None:
        """发布停滞事件"""
        event = Event(
            type=EventType.STAGNATION_DETECTED,
            source="progress_monitor",
            timestamp=time.time(),
            data={
                "window": self._stagnation_window,
                "threshold": self._stagnation_threshold,
                "time_since_progress": time.time() - self._last_significant_progress,
            }
        )
        EventBus.publish(event)
    
    def _on_rule_learned(self, event: Event) -> None:
        """处理规律学习事件"""
        self._current_rules_count += 1
        self._last_significant_progress = event.timestamp
    
    def _on_goal_completed(self, event: Event) -> None:
        """处理目标完成事件"""
        self._current_goals_completed += 1
        self._current_active_goals = max(0, self._current_active_goals - 1)
        self._last_significant_progress = event.timestamp
    
    def _on_goal_failed(self, event: Event) -> None:
        """处理目标失败事件"""
        self._current_goals_failed += 1
        self._current_active_goals = max(0, self._current_active_goals - 1)
    
    def _on_goal_accepted(self, event: Event) -> None:
        """处理目标接受事件"""
        self._current_active_goals += 1
    
    def _on_accuracy_improved(self, event: Event) -> None:
        """处理准确率提升事件"""
        new_accuracy = event.data.get("new_accuracy", 0.0)
        self._accuracy_history.append(new_accuracy)
        if len(self._accuracy_history) > 20:
            self._accuracy_history = self._accuracy_history[-20:]
        self._last_significant_progress = event.timestamp
    
    def get_progress_summary(self) -> Dict[str, Any]:
        """获取进展摘要"""
        if not self._snapshots:
            return {
                "rules_count": 0,
                "goals_completed": 0,
                "goals_failed": 0,
                "avg_accuracy": 0.0,
                "active_goals": 0,
                "stagnation_detected": False,
                "time_since_progress": time.time() - self._last_significant_progress,
            }
        
        latest = self._snapshots[-1]
        
        return {
            "rules_count": latest.rules_count,
            "goals_completed": latest.goals_completed,
            "goals_failed": latest.goals_failed,
            "avg_accuracy": latest.avg_prediction_accuracy,
            "active_goals": latest.active_goals_count,
            "stagnation_detected": self._stagnation_detected,
            "time_since_progress": time.time() - self._last_significant_progress,
        }
    
    def get_progress_rate(self, window: int = 10) -> float:
        """
        计算进展率
        
        参数：
        - window: 窗口大小（快照数量）
        
        返回：
        - 进展率（每秒）
        """
        if len(self._snapshots) < 2:
            return 0.0
        
        recent = self._snapshots[-min(window, len(self._snapshots)):]
        if len(recent) < 2:
            return 0.0
        
        start = recent[0]
        end = recent[-1]
        
        time_delta = end.timestamp - start.timestamp
        if time_delta == 0:
            return 0.0
        
        rules_progress = end.rules_count - start.rules_count
        goals_progress = end.goals_completed - start.goals_completed
        accuracy_progress = end.avg_prediction_accuracy - start.avg_prediction_accuracy
        
        total_progress = rules_progress + goals_progress + (accuracy_progress * 10)
        return total_progress / time_delta
    
    def reset(self) -> None:
        """重置（用于测试）"""
        self._snapshots.clear()
        self._current_rules_count = 0
        self._current_goals_completed = 0
        self._current_goals_failed = 0
        self._current_active_goals = 0
        self._accuracy_history.clear()
        self._last_significant_progress = time.time()
        self._stagnation_detected = False


__all__ = ["ProgressSnapshot", "ProgressMonitor"]
