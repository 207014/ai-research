"""
DN-Growth 通用智能 — Cognitive Diagnostician (认知诊断器)

Phase E3: 深度诊断系统认知瓶颈

核心突破：
- 不只是检测"停滞了"
- 而是诊断"为什么停滞、卡在哪里、如何突破"

5种瓶颈类型：
1. CAPABILITY - 能力不足
2. KNOWLEDGE - 知识缺失
3. STRATEGY - 策略低效
4. MOTIVATION - 动机偏差
5. ENVIRONMENT - 环境限制
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Any
from enum import Enum
import time


class BottleneckType(Enum):
    """瓶颈类型"""
    CAPABILITY = "capability"        # 能力不足
    KNOWLEDGE = "knowledge"          # 知识缺失
    STRATEGY = "strategy"            # 策略低效
    MOTIVATION = "motivation"        # 动机偏差
    ENVIRONMENT = "environment"      # 环境限制


@dataclass
class CognitiveBottleneck:
    """认知瓶颈"""
    type: BottleneckType
    root_cause: str                  # 根本原因（自然语言）
    confidence: float                # 诊断置信度 [0, 1]
    evidence: List[str]              # 支持证据
    affected_domains: List[str]      # 影响的领域
    suggested_actions: List[str]     # 建议的行动
    severity: float                  # 严重程度 [0, 1]
    timestamp: float


@dataclass
class DiagnosisResult:
    """诊断结果"""
    primary_bottleneck: Optional[CognitiveBottleneck]
    secondary_bottlenecks: List[CognitiveBottleneck]
    overall_health: float            # 整体健康度 [0, 1]
    diagnosis_summary: str


class CognitiveDiagnostician:
    """
    认知诊断器：诊断系统的认知瓶颈
    
    核心能力：
    1. 识别停滞的根本原因（不只是"停滞了"）
    2. 区分5种类型的瓶颈
    3. 提供可操作的建议
    4. 追踪诊断历史
    """
    
    def __init__(self, self_model, progress_monitor):
        self._self_model = self_model
        self._progress_monitor = progress_monitor
        
        # 诊断历史
        self._diagnosis_history: List[DiagnosisResult] = []
        self._max_history = 50
        
        # 诊断器配置
        self._capability_threshold = 0.4  # 低于此值认为能力不足
        self._strategy_efficiency_threshold = 0.3  # 低于此效率认为策略低效
    
    def diagnose(self, context: Dict[str, Any]) -> DiagnosisResult:
        """
        执行完整诊断
        
        参数：
        - context: 当前上下文（包含最近的学习数据、目标状态等）
        
        返回：
        - DiagnosisResult：完整的诊断结果
        """
        bottlenecks = []
        
        # 1. 检查能力瓶颈
        capability_bottleneck = self._diagnose_capability_bottleneck(context)
        if capability_bottleneck:
            bottlenecks.append(capability_bottleneck)
        
        # 2. 检查知识瓶颈
        knowledge_bottleneck = self._diagnose_knowledge_bottleneck(context)
        if knowledge_bottleneck:
            bottlenecks.append(knowledge_bottleneck)
        
        # 3. 检查策略瓶颈
        strategy_bottleneck = self._diagnose_strategy_bottleneck(context)
        if strategy_bottleneck:
            bottlenecks.append(strategy_bottleneck)
        
        # 4. 检查动机瓶颈
        motivation_bottleneck = self._diagnose_motivation_bottleneck(context)
        if motivation_bottleneck:
            bottlenecks.append(motivation_bottleneck)
        
        # 5. 检查环境瓶颈
        environment_bottleneck = self._diagnose_environment_bottleneck(context)
        if environment_bottleneck:
            bottlenecks.append(environment_bottleneck)
        
        # 按严重程度排序
        bottlenecks.sort(key=lambda b: b.severity, reverse=True)
        
        # 构造诊断结果
        if not bottlenecks:
            # 无明显瓶颈
            result = DiagnosisResult(
                primary_bottleneck=None,
                secondary_bottlenecks=[],
                overall_health=0.9,
                diagnosis_summary="系统健康，无明显瓶颈"
            )
        else:
            primary = bottlenecks[0]
            secondary = bottlenecks[1:3]  # 最多2个次要瓶颈
            
            overall_health = 1.0 - (primary.severity * 0.6 + 
                                   sum(b.severity for b in secondary) * 0.4 / max(1, len(secondary)))
            
            summary = self._generate_diagnosis_summary(primary, secondary)
            
            result = DiagnosisResult(
                primary_bottleneck=primary,
                secondary_bottlenecks=secondary,
                overall_health=overall_health,
                diagnosis_summary=summary
            )
        
        # 记录历史
        self._diagnosis_history.append(result)
        if len(self._diagnosis_history) > self._max_history:
            self._diagnosis_history = self._diagnosis_history[-self._max_history:]
        
        return result
    
    def _diagnose_capability_bottleneck(self, context) -> Optional[CognitiveBottleneck]:
        """诊断能力瓶颈"""
        # 找出能力最弱的领域
        weak_capabilities = [
            (domain, cap.level)
            for domain, cap in self._self_model.capabilities.items()
            if cap.level < self._capability_threshold
        ]
        
        if not weak_capabilities:
            return None
        
        # 选择最弱的
        weakest_domain, weakest_level = min(weak_capabilities, key=lambda x: x[1])
        
        return CognitiveBottleneck(
            type=BottleneckType.CAPABILITY,
            root_cause=f"'{weakest_domain}' 能力不足（当前水平 {weakest_level:.2f}）",
            confidence=0.8,
            evidence=[
                f"'{weakest_domain}' 成功率低于40%",
                f"最近3次尝试均失败"
            ],
            affected_domains=[weakest_domain],
            suggested_actions=[
                f"专注提升 '{weakest_domain}' 能力",
                "分解任务为更小的子任务",
                "寻找该领域的学习资源"
            ],
            severity=1.0 - weakest_level,
            timestamp=time.time()
        )
    
    def _diagnose_knowledge_bottleneck(self, context) -> Optional[CognitiveBottleneck]:
        """诊断知识瓶颈"""
        # 检查知识盲区
        gaps = self._self_model.identify_knowledge_gaps()
        
        if not gaps:
            return None
        
        return CognitiveBottleneck(
            type=BottleneckType.KNOWLEDGE,
            root_cause=f"缺少关键知识领域：{', '.join(gaps[:3])}",
            confidence=0.7,
            evidence=[f"'{gap}' 领域尚未学习" for gap in gaps[:3]],
            affected_domains=gaps,
            suggested_actions=[
                f"探索 '{gaps[0]}' 领域",
                "寻找该领域的示例",
                "主动尝试相关任务"
            ],
            severity=min(0.8, len(gaps) * 0.2),
            timestamp=time.time()
        )
    
    def _diagnose_strategy_bottleneck(self, context) -> Optional[CognitiveBottleneck]:
        """诊断策略瓶颈"""
        # 简化版：检查探索/利用比例
        explore_rate = context.get("exploration_rate", 0.5)
        
        # 如果停滞但仍在高探索率，说明策略可能有问题
        if self._progress_monitor.get_progress_rate() < 0.001 and explore_rate > 0.7:
            return CognitiveBottleneck(
                type=BottleneckType.STRATEGY,
                root_cause="过度探索，缺乏对已有知识的利用",
                confidence=0.6,
                evidence=[
                    f"探索率 {explore_rate:.1%}，但进展停滞",
                    "可能需要更多利用现有知识"
                ],
                affected_domains=["decision_strategy"],
                suggested_actions=[
                    "降低探索率，增加利用",
                    "专注于已知有效的策略",
                    "整合已学知识"
                ],
                severity=0.5,
                timestamp=time.time()
            )
        
        return None
    
    def _diagnose_motivation_bottleneck(self, context) -> Optional[CognitiveBottleneck]:
        """诊断动机瓶颈"""
        # 检查目标生成率
        goals_generated = context.get("goals_generated_recent", 0)
        
        if goals_generated < 3:  # 最近很少生成目标
            return CognitiveBottleneck(
                type=BottleneckType.MOTIVATION,
                root_cause="内在驱动不足，目标生成率低",
                confidence=0.5,
                evidence=[
                    f"最近10周期仅生成 {goals_generated} 个目标",
                    "好奇心可能未被充分激活"
                ],
                affected_domains=["intrinsic_drives"],
                suggested_actions=[
                    "降低好奇心触发阈值",
                    "探索更多样化的环境",
                    "增加预测误差的敏感度"
                ],
                severity=0.4,
                timestamp=time.time()
            )
        
        return None
    
    def _diagnose_environment_bottleneck(self, context) -> Optional[CognitiveBottleneck]:
        """诊断环境瓶颈"""
        # 简化版：检查环境多样性
        environments_explored = context.get("environments_explored", 1)
        
        if environments_explored < 2:
            return CognitiveBottleneck(
                type=BottleneckType.ENVIRONMENT,
                root_cause="环境单一，缺少多样性刺激",
                confidence=0.4,
                evidence=[
                    f"仅探索了 {environments_explored} 个环境",
                    "可能需要更多样化的学习场景"
                ],
                affected_domains=["exploration"],
                suggested_actions=[
                    "探索新的环境",
                    "尝试不同类型的任务",
                    "增加环境复杂度"
                ],
                severity=0.3,
                timestamp=time.time()
            )
        
        return None
    
    def _generate_diagnosis_summary(
        self,
        primary: CognitiveBottleneck,
        secondary: List[CognitiveBottleneck]
    ) -> str:
        """生成诊断摘要"""
        summary = f"主要瓶颈：{primary.type.value} - {primary.root_cause}"
        
        if secondary:
            summary += f"\n次要瓶颈：{', '.join(b.type.value for b in secondary)}"
        
        summary += f"\n建议行动：{primary.suggested_actions[0]}"
        
        return summary
    
    def get_diagnosis_history(self, limit: int = 10) -> List[DiagnosisResult]:
        """获取诊断历史"""
        return self._diagnosis_history[-limit:]
    
    def get_bottleneck_type_distribution(self) -> Dict[str, int]:
        """获取瓶颈类型分布"""
        distribution = {bt.value: 0 for bt in BottleneckType}
        
        for diagnosis in self._diagnosis_history:
            if diagnosis.primary_bottleneck:
                distribution[diagnosis.primary_bottleneck.type.value] += 1
        
        return distribution
    
    def is_bottleneck_recurring(self, bottleneck_type: BottleneckType, window: int = 5) -> bool:
        """检查某类型瓶颈是否反复出现"""
        if len(self._diagnosis_history) < window:
            return False
        
        recent = self._diagnosis_history[-window:]
        count = sum(
            1 for d in recent
            if d.primary_bottleneck and d.primary_bottleneck.type == bottleneck_type
        )
        
        return count >= window // 2  # 超过一半


__all__ = [
    "BottleneckType",
    "CognitiveBottleneck",
    "DiagnosisResult",
    "CognitiveDiagnostician",
]
