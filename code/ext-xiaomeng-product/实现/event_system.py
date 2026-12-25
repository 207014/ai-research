"""
DN-Growth 通用智能 — Event System (事件系统)

Phase E2: Meta-Self 异步通信基础设施

职责：
1. 定义事件类型（Meta-Self ↔ 系统）
2. 提供发布/订阅机制
3. 事件历史查询
4. 解耦组件间依赖
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Any, Optional
import time
from collections import defaultdict


class EventType(Enum):
    """事件类型"""
    # Meta-Self → 系统
    GOAL_PROPOSED = "goal_proposed"              # Meta-Self 生成新目标
    REFLECTION_STARTED = "reflection_started"    # 进入反思模式
    REFLECTION_COMPLETED = "reflection_completed" # 反思完成
    
    # 系统 → Meta-Self
    GOAL_ACCEPTED = "goal_accepted"              # 目标被接受
    GOAL_REJECTED = "goal_rejected"              # 目标被拒绝
    GOAL_STARTED = "goal_started"                # 目标开始执行
    GOAL_PROGRESS = "goal_progress"              # 目标执行中
    GOAL_COMPLETED = "goal_completed"            # 目标完成
    GOAL_FAILED = "goal_failed"                  # 目标失败
    
    RULE_LEARNED = "rule_learned"                # 学到新规律
    PREDICTION_ERROR_HIGH = "prediction_error_high"  # 预测误差高
    PREDICTION_ACCURACY_IMPROVED = "prediction_accuracy_improved"  # 预测准确率提升
    
    EPISODE_STARTED = "episode_started"          # Episode 开始
    EPISODE_COMPLETED = "episode_completed"      # Episode 完成
    
    CAPABILITY_IMPROVED = "capability_improved"  # 能力提升
    STAGNATION_DETECTED = "stagnation_detected"  # 停滞检测


def _generate_event_id() -> str:
    """生成唯一事件ID"""
    import uuid
    return f"evt_{uuid.uuid4().hex[:12]}"


@dataclass
class Event:
    """事件"""
    type: EventType
    timestamp: float  # Unix timestamp
    source: str  # 事件来源（如 "meta_self", "learning_engine", "goal_system"）
    data: Dict[str, Any]  # 事件数据
    event_id: str = field(default_factory=_generate_event_id)


class EventBus:
    """
    事件总线：异步事件发布/订阅系统
    
    用法：
    1. 订阅事件：
       EventBus.subscribe(EventType.RULE_LEARNED, handler_func)
    
    2. 发布事件：
       event = Event(type=EventType.RULE_LEARNED, source="learning_engine", data={...})
       EventBus.publish(event)
    
    3. 查询历史：
       history = EventBus.get_history(event_type=EventType.RULE_LEARNED, limit=10)
    """
    
    _subscribers: Dict[EventType, List[Callable]] = defaultdict(list)
    _event_history: List[Event] = []
    _max_history: int = 1000
    _enabled: bool = True
    
    @classmethod
    def subscribe(cls, event_type: EventType, handler: Callable[[Event], None]):
        """
        订阅事件
        
        参数：
        - event_type: 事件类型
        - handler: 回调函数，接收 Event 对象
        """
        if handler not in cls._subscribers[event_type]:
            cls._subscribers[event_type].append(handler)
    
    @classmethod
    def unsubscribe(cls, event_type: EventType, handler: Callable):
        """取消订阅"""
        if handler in cls._subscribers[event_type]:
            cls._subscribers[event_type].remove(handler)
    
    @classmethod
    def publish(cls, event: Event):
        """
        发布事件
        
        1. 记录到历史
        2. 通知所有订阅者
        """
        if not cls._enabled:
            return
        
        # 记录历史
        cls._event_history.append(event)
        if len(cls._event_history) > cls._max_history:
            cls._event_history = cls._event_history[-cls._max_history:]
        
        # 通知订阅者
        for handler in cls._subscribers[event.type]:
            try:
                handler(event)
            except Exception as e:
                # 错误不应该阻止其他订阅者
                print(f"[EventBus] Error in handler for {event.type}: {e}")
    
    @classmethod
    def get_history(
        cls,
        event_type: Optional[EventType] = None,
        source: Optional[str] = None,
        limit: int = 100,
    ) -> List[Event]:
        """
        查询事件历史
        
        参数：
        - event_type: 筛选事件类型（None = 全部）
        - source: 筛选来源（None = 全部）
        - limit: 返回最多多少条（最新的）
        """
        filtered = cls._event_history
        
        if event_type:
            filtered = [e for e in filtered if e.type == event_type]
        
        if source:
            filtered = [e for e in filtered if e.source == source]
        
        return filtered[-limit:]
    
    @classmethod
    def clear_history(cls):
        """清空历史（用于测试）"""
        cls._event_history.clear()
    
    @classmethod
    def clear_subscribers(cls):
        """清空订阅者（用于测试）"""
        cls._subscribers.clear()
    
    @classmethod
    def reset(cls):
        """重置事件总线（测试用）"""
        cls._event_history.clear()
        cls._subscribers.clear()
        cls._enabled = True
    
    @classmethod
    def enable(cls):
        """启用事件总线"""
        cls._enabled = True
    
    @classmethod
    def disable(cls):
        """禁用事件总线（用于测试）"""
        cls._enabled = False
    
    @classmethod
    def get_subscriber_count(cls, event_type: EventType) -> int:
        """获取某类事件的订阅者数量"""
        return len(cls._subscribers[event_type])
    
    @classmethod
    def get_stats(cls) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_events": len(cls._event_history),
            "total_subscribers": sum(len(handlers) for handlers in cls._subscribers.values()),
            "events_by_type": {
                event_type.value: len([e for e in cls._event_history if e.type == event_type])
                for event_type in EventType
            },
        }
