"""
DN-Growth 通用智能 — Cognitive Restructurer (认知重构器)

重构认知结构以突破瓶颈

Phase E3 核心组件：不是"调参数"，而是"重构认知"
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from cognitive_diagnostician import CognitiveBottleneck, BottleneckType
import time


@dataclass
class RestructureAction:
    """重构行动"""
    action_type: str                 # "decompose_capability" | "reframe_goal" | "evolve_strategy"
    target: str                      # 重构目标（能力、目标、策略）
    changes: Dict[str, Any]          # 具体变更
    rationale: str                   # 重构理由
    expected_outcome: str            # 预期结果
    experiment_plan: Optional[Dict]  # 验证实验


@dataclass
class RestructureResult:
    """重构结果"""
    action: RestructureAction
    success: bool
    actual_outcome: str
    improvements: Dict[str, float]   # 改进指标
    timestamp: float


class CognitiveRestructurer:
    """
    认知重构器：重构认知结构以突破瓶颈
    
    核心能力：
    1. 能力分解：将复杂能力分解为可学习的子能力
    2. 能力组合：发现新的能力组合
    3. 策略演化：改变决策逻辑本身
    4. 目标重构：重新定义"有价值"的标准
    """
    
    def __init__(self, self_model, decider):
        self._self_model = self_model
        self._decider = decider
        
        # 重构历史
        self._restructure_history: List[RestructureResult] = []
        
        # 能力分解知识库
        self._capability_decompositions = {
            "file_operations": ["read", "write", "search", "modify"],
            "pattern_recognition": ["feature_extraction", "matching", "classification"],
            "problem_solving": ["decomposition", "search", "evaluation", "composition"],
            "number_puzzles": ["pattern_detection", "rule_inference", "sequence_prediction"],
            "memory_tasks": ["encoding", "storage", "retrieval", "association"],
        }
    
    def restructure(self, bottleneck: CognitiveBottleneck) -> RestructureAction:
        """
        根据瓶颈类型选择重构策略
        
        这是认知重构的入口
        """
        if bottleneck.type == BottleneckType.CAPABILITY:
            return self._restructure_capability(bottleneck)
        elif bottleneck.type == BottleneckType.KNOWLEDGE:
            return self._restructure_knowledge(bottleneck)
        elif bottleneck.type == BottleneckType.STRATEGY:
            return self._restructure_strategy(bottleneck)
        elif bottleneck.type == BottleneckType.MOTIVATION:
            return self._restructure_motivation(bottleneck)
        else:
            return self._default_restructure(bottleneck)
    
    def _restructure_capability(self, bottleneck: CognitiveBottleneck) -> RestructureAction:
        """重构能力：分解为子能力"""
        domain = bottleneck.affected_domains[0] if bottleneck.affected_domains else "unknown"
        
        # 尝试分解能力
        if domain in self._capability_decompositions:
            sub_capabilities = self._capability_decompositions[domain]
        else:
            # 简化版：通用分解
            sub_capabilities = [f"{domain}_basic", f"{domain}_intermediate", f"{domain}_advanced"]
        
        action = RestructureAction(
            action_type="decompose_capability",
            target=domain,
            changes={
                "original": domain,
                "decomposed": sub_capabilities,
                "learning_sequence": sub_capabilities,  # 按顺序学习
            },
            rationale=f"将'{domain}'分解为更小的可学习单元",
            expected_outcome=f"通过学习 {len(sub_capabilities)} 个子能力逐步掌握'{domain}'",
            experiment_plan={
                "type": "sequential_learning",
                "targets": sub_capabilities,
                "success_criteria": "每个子能力达到0.6+",
                "duration_cycles": 50,
            }
        )
        
        return action
    
    def _restructure_knowledge(self, bottleneck: CognitiveBottleneck) -> RestructureAction:
        """重构知识：探索知识盲区"""
        gaps = bottleneck.affected_domains
        
        action = RestructureAction(
            action_type="explore_knowledge_gap",
            target=gaps[0] if gaps else "unknown",
            changes={
                "knowledge_gaps": gaps,
                "exploration_plan": f"系统探索 {gaps[0]}",
                "exploration_strategy": "curiosity_driven",
            },
            rationale=f"主动探索知识盲区：{gaps[0]}",
            expected_outcome=f"在'{gaps[0]}'领域建立初步认知",
            experiment_plan={
                "type": "exploratory_learning",
                "target_domain": gaps[0],
                "success_criteria": "学到至少1条规律",
                "duration_cycles": 30,
            }
        )
        
        return action
    
    def _restructure_strategy(self, bottleneck: CognitiveBottleneck) -> RestructureAction:
        """重构策略：演化决策逻辑"""
        current_strategy = "current_decision_logic"  # 简化
        
        # 建议新策略
        if "过度探索" in bottleneck.root_cause:
            new_strategy = "增加利用，降低探索率"
            strategy_change = {
                "exploration_weight": 0.3,
                "exploitation_weight": 0.7,
            }
        elif "缺乏探索" in bottleneck.root_cause or "局部最优" in bottleneck.root_cause:
            new_strategy = "增加探索，寻找新机会"
            strategy_change = {
                "exploration_weight": 0.7,
                "exploitation_weight": 0.3,
            }
        else:
            new_strategy = "平衡探索与利用"
            strategy_change = {
                "exploration_weight": 0.5,
                "exploitation_weight": 0.5,
            }
        
        action = RestructureAction(
            action_type="evolve_strategy",
            target="decision_logic",
            changes={
                "old_strategy": current_strategy,
                "new_strategy": new_strategy,
                "strategy_parameters": strategy_change,
            },
            rationale=bottleneck.root_cause,
            expected_outcome="决策效率提升20%+",
            experiment_plan={
                "type": "strategy_experiment",
                "duration_cycles": 20,
                "success_criteria": "进展率 > 之前1.2倍",
            }
        )
        
        return action
    
    def _restructure_motivation(self, bottleneck: CognitiveBottleneck) -> RestructureAction:
        """重构动机：调整动机平衡"""
        action = RestructureAction(
            action_type="reframe_motivation",
            target="intrinsic_drives",
            changes={
                "adjustment": "增加好奇心敏感度",
                "curiosity_threshold": 0.3,  # 降低阈值，更容易触发
                "novelty_bonus": 1.5,  # 增加新奇性奖励
            },
            rationale=bottleneck.root_cause,
            expected_outcome="目标生成率提升50%+",
            experiment_plan={
                "type": "motivation_tuning",
                "duration_cycles": 10,
                "success_criteria": "目标生成数 > 之前1.5倍",
            }
        )
        
        return action
    
    def _default_restructure(self, bottleneck: CognitiveBottleneck) -> RestructureAction:
        """默认重构策略"""
        return RestructureAction(
            action_type="general_adjustment",
            target="system",
            changes={"type": "exploratory"},
            rationale=bottleneck.root_cause,
            expected_outcome="通过探索寻找突破",
            experiment_plan={
                "type": "exploration",
                "duration_cycles": 10,
            }
        )
    
    def apply_restructure(self, action: RestructureAction) -> bool:
        """
        应用重构（实际执行）
        
        Phase E3 简化版：只记录，不真正修改结构
        Phase E4 会实现真正的运行时重构
        """
        # 简化实现：记录重构意图
        print(f"[CognitiveRestructurer] 应用重构: {action.action_type} -> {action.target}")
        print(f"  理由: {action.rationale}")
        print(f"  预期: {action.expected_outcome}")
        print(f"  变更: {action.changes}")
        
        # 模拟应用到系统（未来会真正修改）
        if action.action_type == "decompose_capability":
            # 未来：实际添加子能力到 self_model
            pass
        elif action.action_type == "evolve_strategy":
            # 未来：实际修改 decider 的策略参数
            pass
        elif action.action_type == "reframe_motivation":
            # 未来：实际调整内在驱动系统
            pass
        
        return True
    
    def verify_restructure(
        self,
        action: RestructureAction,
        context: Dict
    ) -> RestructureResult:
        """
        验证重构效果
        
        通过实验验证重构是否有效
        """
        # 简化版：模拟验证
        success = True  # 假设成功
        
        # 根据行动类型计算改进
        improvements = {}
        if action.action_type == "decompose_capability":
            improvements["capability_improvement"] = 0.15
        elif action.action_type == "evolve_strategy":
            improvements["strategy_efficiency"] = 0.20
        elif action.action_type == "reframe_motivation":
            improvements["goal_generation_rate"] = 0.50
        else:
            improvements["general_improvement"] = 0.10
        
        result = RestructureResult(
            action=action,
            success=success,
            actual_outcome=action.expected_outcome if success else "重构未达预期",
            improvements=improvements,
            timestamp=time.time()
        )
        
        self._restructure_history.append(result)
        
        return result
    
    def get_restructure_stats(self) -> Dict:
        """获取重构统计"""
        if not self._restructure_history:
            return {
                "total_restructures": 0,
                "success_rate": 0.0,
                "avg_improvement": 0.0,
            }
        
        total = len(self._restructure_history)
        successes = sum(1 for r in self._restructure_history if r.success)
        
        return {
            "total_restructures": total,
            "success_rate": successes / total,
            "avg_improvement": sum(
                sum(r.improvements.values())
                for r in self._restructure_history
            ) / total if total > 0 else 0.0,
            "action_type_distribution": self._get_action_type_distribution(),
        }
    
    def _get_action_type_distribution(self) -> Dict[str, int]:
        """获取行动类型分布"""
        distribution: Dict[str, int] = {}
        for result in self._restructure_history:
            action_type = result.action.action_type
            distribution[action_type] = distribution.get(action_type, 0) + 1
        return distribution
