"""
DN-Growth 通用智能 — Goal Adapter (目标适配器)

Phase E2: Meta-Self 和 GoalSystem 之间的桥梁

职责：
1. 验证 Meta-Self 生成的目标是否合法
2. 转换格式（如果需要）
3. 追踪目标状态
4. 发布相关事件
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any, List
from enum import Enum
import time

from event_system import Event, EventType, EventBus
from cognitive_contracts import Goal


class GoalValidationResult(Enum):
    """目标验证结果"""
    VALID = "valid"
    INVALID_FORMAT = "invalid_format"
    INVALID_PARAMETERS = "invalid_parameters"
    DUPLICATE = "duplicate"
    RESOURCE_CONFLICT = "resource_conflict"


@dataclass
class GoalStatus:
    """目标状态追踪"""
    goal_id: str
    original_goal: Any  # Meta-Self 生成的目标
    converted_goal: Optional[Goal]  # 转换后的目标
    status: str  # "pending" | "accepted" | "rejected" | "running" | "completed" | "failed"
    validation_result: Optional[GoalValidationResult]
    created_at: float
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    progress: float = 0.0  # [0, 1]
    failure_reason: Optional[str] = None


class GoalAdapter:
    """
    目标适配器：Meta-Self 和 GoalSystem 之间的桥梁
    
    职责：
    1. 验证 Meta-Self 生成的目标是否合法
    2. 转换格式（如果需要）
    3. 追踪目标状态
    4. 发布相关事件
    """
    
    def __init__(self):
        self._tracked_goals: Dict[str, GoalStatus] = {}
        
        # 订阅相关事件
        EventBus.subscribe(EventType.GOAL_COMPLETED, self._on_goal_completed)
        EventBus.subscribe(EventType.GOAL_FAILED, self._on_goal_failed)
        EventBus.subscribe(EventType.GOAL_PROGRESS, self._on_goal_progress)
    
    def _get_goal_field(self, goal: Any, field: str) -> Any:
        """获取目标字段（兼容字典和对象）"""
        if isinstance(goal, dict):
            return goal.get(field)
        else:
            return getattr(goal, field, None)
    
    def validate_goal(self, goal: Any) -> GoalValidationResult:
        """
        验证目标
        
        检查：
        - 格式完整性
        - 参数合法性
        - 重复性
        - 资源冲突
        """
        # 检查必要字段（兼容字典和对象）
        goal_id = self._get_goal_field(goal, 'goal_id')
        description = self._get_goal_field(goal, 'description')
        
        if not goal_id:
            return GoalValidationResult.INVALID_FORMAT
        
        if not description:
            return GoalValidationResult.INVALID_FORMAT
        
        # 检查重复
        if goal_id in self._tracked_goals:
            existing = self._tracked_goals[goal_id]
            if existing.status in ["pending", "accepted", "running"]:
                return GoalValidationResult.DUPLICATE
        
        # 参数检查（根据目标类型）
        # 简化版：假设都合法
        
        return GoalValidationResult.VALID
    
    def submit_goal(self, goal: Any, source: str = "meta_self") -> bool:
        """
        提交目标
        
        步骤：
        1. 验证
        2. 转换（如果需要）
        3. 记录追踪
        4. 发布 GOAL_PROPOSED 事件
        
        返回：
        - True: 接受
        - False: 拒绝
        """
        # 获取 goal_id（兼容字典和对象）
        goal_id = self._get_goal_field(goal, 'goal_id')
        
        # 验证
        validation = self.validate_goal(goal)
        
        if validation != GoalValidationResult.VALID:
            # 拒绝
            self._tracked_goals[goal_id] = GoalStatus(
                goal_id=goal_id,
                original_goal=goal,
                converted_goal=None,
                status="rejected",
                validation_result=validation,
                created_at=time.time(),
            )
            
            # 发布拒绝事件
            EventBus.publish(Event(
                type=EventType.GOAL_REJECTED,
                source="goal_adapter",
                timestamp=time.time(),
                data={
                    "goal_id": goal_id,
                    "reason": validation.value,
                }
            ))
            
            return False
        
        # 转换（如果需要）
        # 简化版：假设 Goal 格式已经兼容
        converted_goal = goal
        
        # 记录追踪
        self._tracked_goals[goal_id] = GoalStatus(
            goal_id=goal_id,
            original_goal=goal,
            converted_goal=converted_goal,
            status="pending",
            validation_result=validation,
            created_at=time.time(),
        )
        
        # 获取描述和元数据（兼容字典和对象）
        description = self._get_goal_field(goal, 'description') or ""
        metadata = self._get_goal_field(goal, 'metadata') or {}
        
        # 发布提议事件
        EventBus.publish(Event(
            type=EventType.GOAL_PROPOSED,
            source=source,
            timestamp=time.time(),
            data={
                "goal_id": goal_id,
                "goal": {
                    "goal_id": goal_id,
                    "description": description,
                    "metadata": metadata,
                }
            }
        ))
        
        # 标记为接受
        self._mark_accepted(goal_id)
        
        return True
    
    def _mark_accepted(self, goal_id: str):
        """标记目标为已接受"""
        if goal_id in self._tracked_goals:
            self._tracked_goals[goal_id].status = "accepted"
            
            EventBus.publish(Event(
                type=EventType.GOAL_ACCEPTED,
                source="goal_adapter",
                timestamp=time.time(),
                data={"goal_id": goal_id}
            ))
    
    def _on_goal_completed(self, event: Event):
        """处理目标完成事件"""
        goal_id = event.data.get("goal_id")
        if goal_id and goal_id in self._tracked_goals:
            status = self._tracked_goals[goal_id]
            status.status = "completed"
            status.completed_at = event.timestamp
            status.progress = 1.0
    
    def _on_goal_failed(self, event: Event):
        """处理目标失败事件"""
        goal_id = event.data.get("goal_id")
        if goal_id and goal_id in self._tracked_goals:
            status = self._tracked_goals[goal_id]
            status.status = "failed"
            status.completed_at = event.timestamp
            status.failure_reason = event.data.get("reason", "unknown")
    
    def _on_goal_progress(self, event: Event):
        """处理目标进度事件"""
        goal_id = event.data.get("goal_id")
        progress = event.data.get("progress", 0.0)
        
        if goal_id and goal_id in self._tracked_goals:
            status = self._tracked_goals[goal_id]
            status.progress = progress
            if status.status == "accepted":
                status.status = "running"
                status.started_at = event.timestamp
    
    def get_goal_status(self, goal_id: str) -> Optional[GoalStatus]:
        """查询目标状态"""
        return self._tracked_goals.get(goal_id)
    
    def get_active_goals(self) -> List[GoalStatus]:
        """获取活跃目标（pending, accepted, running）"""
        return [
            status for status in self._tracked_goals.values()
            if status.status in ["pending", "accepted", "running"]
        ]
    
    def get_completed_goals(self, limit: int = 10) -> List[GoalStatus]:
        """获取已完成目标"""
        completed = [
            status for status in self._tracked_goals.values()
            if status.status == "completed"
        ]
        # 按完成时间倒序
        completed.sort(key=lambda s: s.completed_at or 0, reverse=True)
        return completed[:limit]
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        total = len(self._tracked_goals)
        if total == 0:
            return {
                "total": 0,
                "pending": 0,
                "accepted": 0,
                "running": 0,
                "completed": 0,
                "failed": 0,
                "rejected": 0,
            }
        
        stats = {
            "total": total,
            "pending": sum(1 for s in self._tracked_goals.values() if s.status == "pending"),
            "accepted": sum(1 for s in self._tracked_goals.values() if s.status == "accepted"),
            "running": sum(1 for s in self._tracked_goals.values() if s.status == "running"),
            "completed": sum(1 for s in self._tracked_goals.values() if s.status == "completed"),
            "failed": sum(1 for s in self._tracked_goals.values() if s.status == "failed"),
            "rejected": sum(1 for s in self._tracked_goals.values() if s.status == "rejected"),
        }
        
        return stats
