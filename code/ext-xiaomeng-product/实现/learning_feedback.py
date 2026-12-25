"""
DN-Growth 通用智能 — Learning Feedback Channel (学习反馈通道)

Phase E2: 学习引擎到 Meta-Self 的反馈机制

职责：
1. 监听 CausalLearningEngine 的学习事件
2. 转换为标准事件格式
3. 推送到事件总线
4. 记录学习历史

设计原则：
- 主动推送（不是 Meta-Self 轮询）
- 只推送关键事件（筛选）
- 解耦 LearningEngine 和 Meta-Self
"""

from typing import Dict, Any, Optional, List
import time

from event_system import Event, EventType, EventBus


class LearningFeedbackChannel:
    """
    学习反馈通道：LearningEngine 到 Meta-Self 的通信
    
    职责：
    1. 监听 CausalLearningEngine 的学习事件
    2. 转换为标准事件格式
    3. 推送到事件总线
    4. 记录学习历史
    """
    
    def __init__(self, learning_engine: Optional[Any] = None):
        """
        初始化
        
        参数：
        - learning_engine: CausalLearningEngine 实例（可选，用于集成）
        """
        self._learning_engine = learning_engine
        self._learning_history: List[Dict[str, Any]] = []
        self._max_history = 100
        
        # 统计
        self._stats = {
            "rules_learned": 0,
            "high_errors_detected": 0,
            "accuracy_improvements": 0,
        }
    
    def on_rule_learned(
        self,
        rule_id: str,
        domain: str,
        confidence: float,
        evidence_count: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        规律学习回调
        
        当 LearningEngine 学到新规律时调用
        
        参数：
        - rule_id: 规律ID
        - domain: 学习域（environment_id）
        - confidence: 置信度 (0.0-1.0)
        - evidence_count: 证据数量
        - metadata: 额外元数据
        """
        # 记录历史
        record = {
            "timestamp": time.time(),
            "type": "rule_learned",
            "rule_id": rule_id,
            "domain": domain,
            "confidence": confidence,
            "evidence_count": evidence_count,
        }
        self._learning_history.append(record)
        if len(self._learning_history) > self._max_history:
            self._learning_history = self._learning_history[-self._max_history:]
        
        # 更新统计
        self._stats["rules_learned"] += 1
        
        # 发布事件
        event = Event(
            type=EventType.RULE_LEARNED,
            source="learning_engine",
            timestamp=record["timestamp"],
            data={
                "rule_id": rule_id,
                "domain": domain,
                "confidence": confidence,
                "evidence_count": evidence_count,
            }
        )
        EventBus.publish(event)
    
    def on_prediction_error_high(
        self,
        observation: Any,
        prediction_error: float,
        action_id: Optional[str] = None,
    ) -> None:
        """
        高预测误差回调
        
        当预测误差超过阈值时调用
        
        参数：
        - observation: 观察对象
        - prediction_error: 预测误差值
        - action_id: 相关动作ID（可选）
        """
        # 记录
        record = {
            "timestamp": time.time(),
            "type": "high_error",
            "prediction_error": prediction_error,
            "action_id": action_id,
        }
        self._learning_history.append(record)
        if len(self._learning_history) > self._max_history:
            self._learning_history = self._learning_history[-self._max_history:]
        
        # 更新统计
        self._stats["high_errors_detected"] += 1
        
        # 发布事件
        event = Event(
            type=EventType.PREDICTION_ERROR_HIGH,
            source="learning_engine",
            timestamp=record["timestamp"],
            data={
                "observation": observation,
                "prediction_error": prediction_error,
                "action_id": action_id,
            }
        )
        EventBus.publish(event)
    
    def on_accuracy_improved(
        self,
        domain: str,
        old_accuracy: float,
        new_accuracy: float,
    ) -> None:
        """
        预测准确率提升回调
        
        参数：
        - domain: 学习域
        - old_accuracy: 旧准确率
        - new_accuracy: 新准确率
        """
        improvement = new_accuracy - old_accuracy
        
        # 记录
        record = {
            "timestamp": time.time(),
            "type": "accuracy_improved",
            "domain": domain,
            "improvement": improvement,
            "new_accuracy": new_accuracy,
        }
        self._learning_history.append(record)
        if len(self._learning_history) > self._max_history:
            self._learning_history = self._learning_history[-self._max_history:]
        
        # 更新统计
        self._stats["accuracy_improvements"] += 1
        
        # 发布事件
        event = Event(
            type=EventType.PREDICTION_ACCURACY_IMPROVED,
            source="learning_engine",
            timestamp=record["timestamp"],
            data={
                "domain": domain,
                "old_accuracy": old_accuracy,
                "new_accuracy": new_accuracy,
                "improvement": improvement,
            }
        )
        EventBus.publish(event)
    
    def get_recent_learning(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        获取最近学习记录
        
        参数：
        - limit: 返回的最大记录数
        
        返回：
        - 学习记录列表（最近的在后）
        """
        return self._learning_history[-limit:]
    
    def get_stats(self) -> Dict[str, int]:
        """
        获取统计信息
        
        返回：
        - 统计字典副本
        """
        return self._stats.copy()
    
    def reset(self) -> None:
        """重置（测试用）"""
        self._learning_history.clear()
        self._stats = {
            "rules_learned": 0,
            "high_errors_detected": 0,
            "accuracy_improvements": 0,
        }


__all__ = ["LearningFeedbackChannel"]
