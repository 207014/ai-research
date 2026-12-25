"""
DN-Growth 通用智能 — TopLevelDecider (顶层决策器)

Meta-Self 的"大脑"：整合所有信息，决定"现在应该做什么"

决策优先级：
1. 紧急外部目标（如果有）
2. 需要反思（长期停滞或重复失败）
3. 内在驱动目标（好奇心触发）
4. 待办目标（如果有）
5. 自由探索（默认）
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Any

from self_model import SelfModel
from intrinsic_drives import IntrinsicDrives
from cognitive_contracts import Goal, Observation


class DecisionMode(str, Enum):
    """决策模式"""
    EXECUTE = "EXECUTE"      # 执行具体目标
    EXPLORE = "EXPLORE"      # 探索未知区域
    LEARN = "LEARN"          # 学习新能力
    REFLECT = "REFLECT"      # 反思和调整
    IDLE = "IDLE"            # 空闲/等待


@dataclass
class Context:
    """决策上下文"""
    current_environment_id: Optional[str] = None
    recent_observation: Optional[Observation] = None
    recent_prediction_error: float = 0.0
    pending_goals: List[Goal] = field(default_factory=list)
    urgent_goal: Optional[Goal] = None
    learning_state: Dict[str, Any] = field(default_factory=dict)
    episode_count: int = 0
    consecutive_failures: int = 0
    time_since_last_progress: float = 0.0  # 秒


@dataclass
class Decision:
    """决策结果"""
    mode: DecisionMode
    target: Optional[Any] = None  # Goal 对象或其他目标
    reason: str = ""  # 决策理由（机器可读）
    confidence: float = 0.0  # 决策置信度 [0, 1]
    metadata: Dict[str, Any] = field(default_factory=dict)  # 额外信息


class TopLevelDecider:
    """
    顶层决策器：决定系统下一步应该做什么
    
    这是 Meta-Self 的核心决策引擎，是整个系统的"意识中枢"
    """
    
    def __init__(
        self,
        reflection_trigger_threshold: float = 0.001,  # 成长率阈值
        stagnation_window: int = 20,  # 停滞检测窗口
        failure_threshold: int = 5,  # 连续失败触发反思
    ):
        """初始化顶层决策器
        
        Args:
            reflection_trigger_threshold: 成长率低于此值触发反思
            stagnation_window: 停滞检测的时间窗口（数据点数量）
            failure_threshold: 连续失败多少次触发反思
        """
        self._reflection_trigger_threshold = reflection_trigger_threshold
        self._stagnation_window = stagnation_window
        self._failure_threshold = failure_threshold
        
        # 决策历史（用于调试和分析）
        self._decision_history: List[Decision] = []
    
    def decide(
        self,
        self_model: SelfModel,
        drives: IntrinsicDrives,
        context: Context,
    ) -> Decision:
        """
        顶层决策：决定系统下一步应该做什么
        
        决策优先级：
        1. 紧急外部目标（如果有）
        2. 需要反思（长期停滞或重复失败）
        3. 内在驱动目标（好奇心触发）
        4. 待办目标（如果有）
        5. 自由探索（默认）
        
        Args:
            self_model: 自我模型
            drives: 内在驱动系统
            context: 决策上下文
        
        Returns:
            Decision 对象
        """
        # 优先级1：紧急目标
        if context.urgent_goal:
            decision = Decision(
                mode=DecisionMode.EXECUTE,
                target=context.urgent_goal,
                reason="urgent_external_goal",
                confidence=1.0,
                metadata={"priority": "urgent"}
            )
            self._record_decision(decision)
            return decision
        
        # 优先级2：需要反思
        if self._should_reflect(self_model, context):
            reason = self._get_reflection_reason(self_model, context)
            decision = Decision(
                mode=DecisionMode.REFLECT,
                target=None,
                reason=reason,
                confidence=0.9,
                metadata={
                    "trigger": "stagnation_or_failure",
                    "consecutive_failures": context.consecutive_failures,
                    "time_since_progress": context.time_since_last_progress
                }
            )
            self._record_decision(decision)
            return decision
        
        # 优先级3：内在驱动（好奇心）
        if context.recent_observation and context.recent_prediction_error > 0:
            intrinsic_goal = drives.generate_goal(
                context.recent_observation,
                context.recent_prediction_error
            )
            if intrinsic_goal:
                decision = Decision(
                    mode=DecisionMode.EXPLORE,
                    target=intrinsic_goal,
                    reason="curiosity_driven",
                    confidence=0.8,
                    metadata={
                        "drive": "curiosity",
                        "prediction_error": context.recent_prediction_error
                    }
                )
                self._record_decision(decision)
                return decision
        
        # 优先级4：待办目标
        if context.pending_goals:
            first_goal = context.pending_goals[0]
            # 兼容字典和对象
            goal_id = first_goal.get('goal_id') if isinstance(first_goal, dict) else getattr(first_goal, 'goal_id', 'unknown')
            
            decision = Decision(
                mode=DecisionMode.EXECUTE,
                target=first_goal,
                reason="pending_goal_available",
                confidence=0.7,
                metadata={
                    "queue_size": len(context.pending_goals),
                    "goal_id": goal_id
                }
            )
            self._record_decision(decision)
            return decision
        
        # 优先级5：自由探索
        exploration_goal = self.generate_exploration_goal(self_model)
        decision = Decision(
            mode=DecisionMode.EXPLORE,
            target=exploration_goal,
            reason="free_exploration",
            confidence=0.5,
            metadata={"default": True}
        )
        self._record_decision(decision)
        return decision
    
    def _should_reflect(self, self_model: SelfModel, context: Context) -> bool:
        """判断是否需要进入反思模式
        
        触发条件：
        1. 成长停滞（成长率低于阈值）
        2. 连续失败次数过多
        3. 长时间无进展（超过 5 分钟）
        
        Args:
            self_model: 自我模型
            context: 决策上下文
        
        Returns:
            是否需要反思
        """
        # 条件1：成长停滞
        if self_model.growth_trajectory.stagnation_detected(
            threshold=self._reflection_trigger_threshold,
            window=self._stagnation_window
        ):
            return True
        
        # 条件2：连续失败
        if context.consecutive_failures >= self._failure_threshold:
            return True
        
        # 条件3：长时间无进展（5分钟 = 300秒）
        if context.time_since_last_progress > 300:
            return True
        
        return False
    
    def _get_reflection_reason(self, self_model: SelfModel, context: Context) -> str:
        """获取反思原因（机器可读的字符串）
        
        Args:
            self_model: 自我模型
            context: 决策上下文
        
        Returns:
            反思原因字符串
        """
        # 按优先级检查触发条件
        if self_model.growth_trajectory.stagnation_detected(
            threshold=self._reflection_trigger_threshold,
            window=self._stagnation_window
        ):
            return "growth_stagnation_detected"
        
        if context.consecutive_failures >= self._failure_threshold:
            return f"consecutive_failures_{context.consecutive_failures}"
        
        if context.time_since_last_progress > 300:
            return "prolonged_no_progress"
        
        return "reflection_needed"
    
    def generate_exploration_goal(self, self_model: SelfModel) -> Dict[str, Any]:
        """生成自由探索目标
        
        策略：
        - 如果有知识盲区，探索盲区
        - 否则进行随机探索
        
        Args:
            self_model: 自我模型
        
        Returns:
            探索目标字典
        """
        # 基于知识盲区生成探索目标
        gaps = self_model.identify_knowledge_gaps()
        
        if gaps:
            target_gap = gaps[0]
            return {
                "goal_id": f"explore_gap_{target_gap}",
                "description": f"Explore knowledge gap: {target_gap}",
                "motivation": "gap_filling",
                "target_domain": target_gap
            }
        else:
            return {
                "goal_id": "random_exploration",
                "description": "Random exploration to discover new patterns",
                "motivation": "novelty_seeking",
                "target_domain": "unknown"
            }
    
    def _record_decision(self, decision: Decision) -> None:
        """记录决策历史（用于调试和分析）
        
        Args:
            decision: 决策对象
        """
        self._decision_history.append(decision)
        
        # 限制历史长度（保留最近 1000 条）
        if len(self._decision_history) > 1000:
            self._decision_history = self._decision_history[-1000:]
    
    def get_decision_history(self, last_n: int = 10) -> List[Decision]:
        """获取最近的决策历史
        
        Args:
            last_n: 返回最近 N 条决策
        
        Returns:
            决策列表
        """
        return self._decision_history[-last_n:]
    
    def get_decision_stats(self) -> Dict[str, Any]:
        """获取决策统计信息
        
        Returns:
            统计信息字典
        """
        if not self._decision_history:
            return {
                "total_decisions": 0,
                "mode_distribution": {},
                "average_confidence": 0.0
            }
        
        # 统计各模式的决策数量
        mode_counts: Dict[DecisionMode, int] = {}
        total_confidence = 0.0
        
        for decision in self._decision_history:
            mode_counts[decision.mode] = mode_counts.get(decision.mode, 0) + 1
            total_confidence += decision.confidence
        
        return {
            "total_decisions": len(self._decision_history),
            "mode_distribution": {
                mode.value: count 
                for mode, count in mode_counts.items()
            },
            "average_confidence": total_confidence / len(self._decision_history)
        }
