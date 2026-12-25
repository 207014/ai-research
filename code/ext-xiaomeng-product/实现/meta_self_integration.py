"""
DN-Growth 通用智能 — Meta-Self Integration (集成版 Meta-Self)

将 Meta-Self 与事件系统、学习反馈、进展监控完整集成，实现端到端闭环

扩展 MetaSelf，增加：
1. 订阅学习事件
2. 通过 GoalAdapter 提交目标
3. 监控进展并检测停滞
4. 完整闭环逻辑
"""

from meta_self import MetaSelf
from event_system import Event, EventType, EventBus
from goal_adapter import GoalAdapter
from learning_feedback import LearningFeedbackChannel
from progress_monitor import ProgressMonitor
from top_level_decider import Context, DecisionMode
import time


class IntegratedMetaSelf(MetaSelf):
    """
    集成版 Meta-Self：连接事件系统、学习反馈、进展监控
    
    完整闭环：
    学习事件 → Meta-Self 决策 → 目标提交 → 进展监控 → 反思触发
    """
    
    def __init__(
        self,
        identity: str = "integrated_dn_growth",
        enable_intrinsic_drives: bool = True,
        enable_reflection: bool = True,
        cycle_interval: float = 1.0,
    ):
        # 初始化基类
        super().__init__(
            identity=identity,
            enable_intrinsic_drives=enable_intrinsic_drives,
            enable_reflection=enable_reflection,
            cycle_interval=cycle_interval,
        )
        
        # 集成组件
        self._goal_adapter = GoalAdapter()
        self._learning_feedback = LearningFeedbackChannel()
        self._progress_monitor = ProgressMonitor()
        
        # 订阅事件
        self._subscribe_events()
        
        # 反馈队列（事件→Context）
        self._recent_prediction_errors = []
        self._recent_rules_learned = []
    
    def _subscribe_events(self):
        """订阅关键事件"""
        EventBus.subscribe(EventType.RULE_LEARNED, self._on_rule_learned)
        EventBus.subscribe(EventType.PREDICTION_ERROR_HIGH, self._on_prediction_error_high)
        EventBus.subscribe(EventType.GOAL_COMPLETED, self._on_goal_completed)
        EventBus.subscribe(EventType.GOAL_FAILED, self._on_goal_failed)
        EventBus.subscribe(EventType.STAGNATION_DETECTED, self._on_stagnation_detected)
    
    def _on_rule_learned(self, event: Event):
        """处理规律学习事件"""
        domain = event.data.get("domain", "unknown")
        confidence = event.data.get("confidence", 0.0)
        
        # 更新自我模型能力
        self._self_model.update_capability(domain, success=True)
        
        # 记录
        self._recent_rules_learned.append(event)
        if len(self._recent_rules_learned) > 10:
            self._recent_rules_learned = self._recent_rules_learned[-10:]
    
    def _on_prediction_error_high(self, event: Event):
        """处理高预测误差事件"""
        # 记录到队列（用于下次 run_cycle）
        self._recent_prediction_errors.append(event)
        if len(self._recent_prediction_errors) > 5:
            self._recent_prediction_errors = self._recent_prediction_errors[-5:]
    
    def _on_goal_completed(self, event: Event):
        """处理目标完成事件"""
        goal_id = event.data.get("goal_id")
        # 更新统计
        self._stats["goals_completed"] = self._stats.get("goals_completed", 0) + 1
    
    def _on_goal_failed(self, event: Event):
        """处理目标失败事件"""
        goal_id = event.data.get("goal_id")
        reason = event.data.get("reason", "unknown")
        # 更新统计
        self._stats["goals_failed"] = self._stats.get("goals_failed", 0) + 1
    
    def _on_stagnation_detected(self, event: Event):
        """处理停滞检测事件"""
        # 标记需要反思
        # 下次 run_cycle 会自动触发反思
        pass
    
    def run_integrated_cycle(self) -> dict:
        """
        运行完整集成循环
        
        步骤：
        1. 构造 Context（从事件队列）
        2. 运行 Meta-Self 决策
        3. 提交目标（通过 GoalAdapter）
        4. 拍摄进展快照
        5. 返回循环报告
        """
        # 步骤1：构造 Context
        context = self._build_context()
        
        # 步骤2：运行决策
        decision = self.run_cycle(context)
        
        # 步骤3：提交目标
        if decision.target and decision.mode in [DecisionMode.EXPLORE, DecisionMode.EXECUTE]:
            submitted = self._goal_adapter.submit_goal(
                goal=decision.target,
                source="integrated_meta_self"
            )
            if submitted:
                self._stats["goals_submitted"] = self._stats.get("goals_submitted", 0) + 1
        
        # 步骤4：拍摄进展快照（旧接口不接受参数）
        self._progress_monitor.take_snapshot()
        
        # 步骤5：返回报告
        report = {
            "cycle": self._cycle_count,
            "decision": {
                "mode": decision.mode.value,
                "reason": decision.reason,
                "confidence": decision.confidence,
            },
            "progress": self._progress_monitor.get_progress_summary(),
            "goals": self._goal_adapter.get_stats(),
            "learning": self._learning_feedback.get_stats(),
        }
        
        return report
    
    def _build_context(self) -> Context:
        """从事件队列构造 Context"""
        # 获取最近的高误差事件
        recent_error = 0.0
        recent_observation = None
        
        if self._recent_prediction_errors:
            latest_error_event = self._recent_prediction_errors[-1]
            recent_error = latest_error_event.data.get("prediction_error", 0.0)
            recent_observation = latest_error_event.data.get("observation")
        
        # 获取活跃目标
        active_goals = self._goal_adapter.get_active_goals()
        pending_goals = [g.converted_goal for g in active_goals if g.converted_goal]
        
        # 构造学习状态（从 LearningFeedbackChannel 获取统计）
        learning_stats = self._learning_feedback.get_stats()
        learning_state = {
            "rules_learned": learning_stats.get("rules_learned", 0),
            "high_errors_detected": learning_stats.get("high_errors_detected", 0),
        }
        
        # 构造 Context
        context = Context(
            current_environment_id="integrated_env",
            recent_observation=recent_observation,
            recent_prediction_error=recent_error,
            pending_goals=pending_goals,
            urgent_goal=None,
            learning_state=learning_state,
            episode_count=self._cycle_count,
            consecutive_failures=self._stats.get("goals_failed", 0),
            time_since_last_progress=time.time() - self._progress_monitor._last_significant_progress,
        )
        
        return context
    
    def simulate_learning_event(self, rule_id: str, domain: str, confidence: float = 0.8):
        """模拟学习事件（用于演示和测试）"""
        self._learning_feedback.on_rule_learned(
            rule_id=rule_id,
            domain=domain,
            confidence=confidence,
            evidence_count=5,
        )
    
    def simulate_high_error(self, error: float = 0.8):
        """模拟高预测误差事件（用于演示和测试）"""
        from cognitive_contracts import Observation, EvidenceStatus
        
        obs = Observation(
            observation_id=f"sim_obs_{int(time.time())}",
            environment_id="sim_env",
            environment_version="v1",
            values=(1.0, 2.0, 3.0, 4.0),
            metadata={},
            evidence_status=EvidenceStatus.OBSERVED,
        )
        
        self._learning_feedback.on_prediction_error_high(
            observation=obs,
            prediction_error=error,
        )
    
    def get_integration_stats(self) -> dict:
        """获取集成统计"""
        return {
            "meta_self": self.get_stats(),
            "goals": self._goal_adapter.get_stats(),
            "learning": self._learning_feedback.get_stats(),
            "progress": self._progress_monitor.get_progress_summary(),
            "events": EventBus.get_stats(),
        }
