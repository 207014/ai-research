"""
meta_self_prototype.py - Meta-Self 原型实现

这是 DN-Growth 通用智能 的顶层"自我意识"中心的简化原型。
用于验证架构设计和核心概念。

核心理念：
- 从"工具集"到"智能体"的转变
- 回答三个根本问题：WHO AM I? WHAT DO I WANT? WHAT SHOULD I DO NOW?
- 1Hz 慢思考循环（vs AgentCore 的 60Hz 快思考）

使用方法：
    python meta_self_prototype.py

依赖：numpy（用于数值计算）
"""

from __future__ import annotations

import time
import json
import hashlib
import numpy as np
from collections import deque
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional, Any, Protocol


# ============================================================================
# 数据结构和枚举
# ============================================================================

class DecisionMode(str, Enum):
    """决策模式"""
    EXECUTE = "execute"
    EXPLORE = "explore"
    LEARN = "learn"
    REFLECT = "reflect"


@dataclass
class CapabilityLevel:
    """能力评估"""
    domain: str
    competence: float          # 能力水平 [0-1]
    confidence: float          # 置信度 [0-1]
    experience_count: int
    success_rate: float
    last_updated: float
    trend: str                 # "improving" | "stable" | "degrading"


@dataclass
class KnowledgeGap:
    """知识盲区"""
    domain: str
    importance: float
    accessibility: float
    detected_at: float


@dataclass
class ExperienceStats:
    """经验统计"""
    total_episodes: int = 0
    environments_explored: int = 0
    rules_learned: int = 0
    goals_achieved: int = 0
    goals_failed: int = 0
    average_episode_length: float = 0.0
    total_runtime_hours: float = 0.0


@dataclass
class GrowthTrajectory:
    """成长轨迹"""
    capability_history: list = field(default_factory=list)
    learning_rate: float = 0.0
    plateau_detected: bool = False
    stagnation_duration: float = 0.0


@dataclass
class Goal:
    """目标（简化版）"""
    goal_id: str
    description: str
    desired_state: dict
    motivation: str
    priority: float
    metadata: dict = field(default_factory=dict)


@dataclass
class Context:
    """当前情境"""
    current_environment: str
    recent_episode: Optional[dict]
    pending_goals: list
    prediction_error: Optional[float]
    prediction_error_trend: str
    learning_state: dict
    has_urgent: bool
    urgent_goal: Optional[Goal]
    observation_hash: Optional[str]
    pending_consolidation_count: int


@dataclass
class Decision:
    """顶层决策结果"""
    mode: DecisionMode
    target: Optional[Goal]
    reason: str
    confidence: float
    metadata: dict = field(default_factory=dict)


# ============================================================================
# SelfModel - 自我模型
# ============================================================================

class SelfModel:
    """
    系统对自己的认知模型
    
    回答：WHO AM I?
    """
    
    def __init__(self):
        self.identity: str = "learning_agent"
        self.capabilities: dict[str, CapabilityLevel] = {}
        self.knowledge_map: dict[str, set[str]] = {}
        self.knowledge_gaps: list[KnowledgeGap] = []
        self.experience_stats = ExperienceStats()
        self.growth_trajectory = GrowthTrajectory()
        self.preferences: dict[str, float] = {
            "exploration": 0.7,
            "exploitation": 0.3,
            "risk_tolerance": 0.5,
            "novelty_seeking": 0.6,
        }
        self.current_focus: str = "idle"
        self.current_state: str = "exploring"
        self.current_confidence: float = 0.5
    
    def assess_capability(self, domain: str) -> float:
        """评估我在某领域的能力（0-1）"""
        if domain not in self.capabilities:
            return 0.0
        cap = self.capabilities[domain]
        return cap.competence * cap.confidence
    
    def identify_knowledge_gaps(self) -> list[KnowledgeGap]:
        """识别我不知道的领域"""
        return sorted(self.knowledge_gaps, key=lambda g: g.importance, reverse=True)
    
    def update_from_episode(self, episode_result: dict):
        """从一次经历中更新自我认知"""
        domain = episode_result.get("domain", "unknown")
        success = episode_result.get("success", False)
        
        # 更新能力评估
        if domain not in self.capabilities:
            self.capabilities[domain] = CapabilityLevel(
                domain=domain,
                competence=0.5,
                confidence=0.3,
                experience_count=0,
                success_rate=0.0,
                last_updated=time.time(),
                trend="stable",
            )
        
        cap = self.capabilities[domain]
        cap.experience_count += 1
        
        # 更新成功率（EMA）
        alpha = 0.1
        cap.success_rate = (1 - alpha) * cap.success_rate + alpha * (1.0 if success else 0.0)
        
        # 更新能力水平
        if success:
            cap.competence = min(1.0, cap.competence + 0.01)
        else:
            cap.competence = max(0.0, cap.competence - 0.02)
        
        cap.confidence = min(1.0, cap.confidence + 0.01 * cap.experience_count / 100)
        cap.last_updated = time.time()
        
        # 更新趋势
        if len(self.growth_trajectory.capability_history) > 5:
            recent = [h.get(domain, 0.5) for h in self.growth_trajectory.capability_history[-5:]]
            if recent[-1] > recent[0] + 0.05:
                cap.trend = "improving"
            elif recent[-1] < recent[0] - 0.05:
                cap.trend = "degrading"
            else:
                cap.trend = "stable"
        
        # 更新经验统计
        self.experience_stats.total_episodes += 1
        if success:
            self.experience_stats.goals_achieved += 1
        else:
            self.experience_stats.goals_failed += 1
        
        # 记录历史快照
        snapshot = {domain: cap.competence for domain, cap in self.capabilities.items()}
        self.growth_trajectory.capability_history.append(snapshot)
        
        # 检测停滞
        self._detect_stagnation()
    
    def _detect_stagnation(self):
        """检测成长是否停滞"""
        if len(self.growth_trajectory.capability_history) < 20:
            return
        
        recent = self.growth_trajectory.capability_history[-10:]
        previous = self.growth_trajectory.capability_history[-20:-10]
        
        recent_avg = np.mean([np.mean(list(h.values())) for h in recent if h])
        prev_avg = np.mean([np.mean(list(h.values())) for h in previous if h])
        
        if recent_avg <= prev_avg + 0.01:
            self.growth_trajectory.plateau_detected = True
            self.growth_trajectory.stagnation_duration += 1.0
        else:
            self.growth_trajectory.plateau_detected = False
            self.growth_trajectory.stagnation_duration = 0.0
        
        self.growth_trajectory.learning_rate = recent_avg - prev_avg
    
    def get_identity_summary(self) -> str:
        """返回自我描述"""
        if not self.capabilities:
            strongest = ("none", None)
            weakest = ("none", None)
        else:
            strongest = max(self.capabilities.items(), key=lambda x: x[1].competence)
            weakest = min(self.capabilities.items(), key=lambda x: x[1].competence)
        
        return f"""
I am a {self.identity}.
I have experienced {self.experience_stats.total_episodes} episodes across {self.experience_stats.environments_explored} environments.
I have learned {self.experience_stats.rules_learned} rules and achieved {self.experience_stats.goals_achieved} goals.
My strongest capability is {strongest[0]} (competence: {strongest[1].competence:.2f if strongest[1] else 0:.2f}).
My weakest capability is {weakest[0]} (competence: {weakest[1].competence:.2f if weakest[1] else 0:.2f}).
I am currently {self.current_state}, focusing on {self.current_focus}.
My learning rate is {self.growth_trajectory.learning_rate:.3f} ({"stagnant" if self.growth_trajectory.plateau_detected else "growing"}).
I have {len(self.knowledge_gaps)} identified knowledge gaps.
        """.strip()
    
    def to_dict(self) -> dict:
        """序列化为字典"""
        return {
            "identity": self.identity,
            "capabilities": {
                domain: {
                    "competence": cap.competence,
                    "confidence": cap.confidence,
                    "experience_count": cap.experience_count,
                    "success_rate": cap.success_rate,
                    "trend": cap.trend,
                }
                for domain, cap in self.capabilities.items()
            },
            "experience_stats": asdict(self.experience_stats),
            "preferences": self.preferences,
            "current_state": self.current_state,
            "current_focus": self.current_focus,
        }


# ============================================================================
# IntrinsicDrives - 内在驱动系统
# ============================================================================

class CuriosityDrive:
    """好奇心驱动：对难以预测的现象感兴趣"""
    
    def __init__(self):
        self.strength = 0.5
        self.threshold = 0.7
        self.active = False
        self.prediction_error_history: deque = deque(maxlen=10)
    
    def update(self, context: Context, self_model: SelfModel):
        """更新好奇心强度"""
        if context.prediction_error is not None:
            self.prediction_error_history.append(context.prediction_error)
        
        if len(self.prediction_error_history) >= 5:
            recent_avg = np.mean(list(self.prediction_error_history)[-5:])
            if recent_avg > self.threshold:
                self.strength = min(1.0, self.strength + 0.1)
            else:
                self.strength = max(0.0, self.strength - 0.05)
    
    def is_triggered(self, context: Context, self_model: SelfModel) -> bool:
        """检测是否触发"""
        if context.prediction_error is None:
            return False
        return context.prediction_error > self.threshold and self.strength > 0.6
    
    def propose_goal(self, self_model: SelfModel, context: Context) -> Goal:
        """生成目标"""
        return Goal(
            goal_id=f"curiosity_{int(time.time())}",
            description="Understand the unpredictable phenomenon",
            desired_state={"knowledge_gap_filled": True},
            motivation="curiosity",
            priority=0.8,
            metadata={"drive": "curiosity", "trigger_error": context.prediction_error},
        )


class MasteryDrive:
    """掌握欲驱动：想把能做的事做得更好"""
    
    def __init__(self):
        self.strength = 0.4
        self.threshold_range = (0.5, 0.85)
        self.active = False
    
    def update(self, context: Context, self_model: SelfModel):
        """更新掌握欲强度"""
        improving_skills = [
            cap for cap in self_model.capabilities.values()
            if self.threshold_range[0] < cap.competence < self.threshold_range[1]
        ]
        self.strength = min(1.0, 0.2 + 0.1 * len(improving_skills))
    
    def is_triggered(self, context: Context, self_model: SelfModel) -> bool:
        """检测是否触发"""
        improving_skills = [
            cap for cap in self_model.capabilities.values()
            if self.threshold_range[0] < cap.competence < self.threshold_range[1]
        ]
        return len(improving_skills) > 0 and self.strength > 0.5
    
    def propose_goal(self, self_model: SelfModel, context: Context) -> Goal:
        """生成目标"""
        improving_skills = [
            (domain, cap) for domain, cap in self_model.capabilities.items()
            if self.threshold_range[0] < cap.competence < self.threshold_range[1]
        ]
        
        if not improving_skills:
            return None
        
        target_domain, target_cap = max(improving_skills, key=lambda x: x[1].competence)
        
        return Goal(
            goal_id=f"mastery_{target_domain}_{int(time.time())}",
            description=f"Master {target_domain} skill",
            desired_state={"capability": 0.90, "domain": target_domain},
            motivation="mastery",
            priority=0.7,
            metadata={"drive": "mastery", "domain": target_domain},
        )


class GrowthDrive:
    """成长欲驱动：想学习新能力"""
    
    def __init__(self):
        self.strength = 0.6
        self.threshold = 5.0
        self.active = False
    
    def update(self, context: Context, self_model: SelfModel):
        """更新成长欲强度"""
        if self_model.growth_trajectory.plateau_detected:
            self.strength = min(1.0, self.strength + 0.1)
        else:
            self.strength = max(0.3, self.strength - 0.02)
        
        if self_model.experience_stats.total_episodes > 0:
            recent_growth = self_model.growth_trajectory.learning_rate
            if recent_growth < 0.01:
                self.strength = min(1.0, self.strength + 0.05)
    
    def is_triggered(self, context: Context, self_model: SelfModel) -> bool:
        """检测是否触发"""
        return (
            self_model.growth_trajectory.plateau_detected
            or self_model.growth_trajectory.stagnation_duration > self.threshold
        ) and self.strength > 0.6
    
    def propose_goal(self, self_model: SelfModel, context: Context) -> Goal:
        """生成目标"""
        gaps = self_model.identify_knowledge_gaps()
        target = gaps[0].domain if gaps else "unknown_domain"
        
        return Goal(
            goal_id=f"growth_{target}_{int(time.time())}",
            description=f"Learn about {target}",
            desired_state={"new_capability_acquired": True, "domain": target},
            motivation="growth",
            priority=0.9,
            metadata={"drive": "growth", "target_domain": target},
        )


class NoveltyDrive:
    """新奇性驱动：寻求新体验"""
    
    def __init__(self):
        self.strength = 0.5
        self.threshold = 0.6
        self.active = False
        self.recent_observations: deque = deque(maxlen=20)
    
    def update(self, context: Context, self_model: SelfModel):
        """更新新奇性驱动强度"""
        if context.observation_hash:
            self.recent_observations.append(context.observation_hash)
        
        if len(self.recent_observations) >= 10:
            unique_ratio = len(set(self.recent_observations)) / len(self.recent_observations)
            if unique_ratio < 0.5:
                self.strength = min(1.0, self.strength + 0.1)
            else:
                self.strength = max(0.2, self.strength - 0.05)
    
    def is_triggered(self, context: Context, self_model: SelfModel) -> bool:
        """检测是否触发"""
        if len(self.recent_observations) < 10:
            return False
        unique_ratio = len(set(self.recent_observations)) / len(self.recent_observations)
        return unique_ratio < 0.5 and self.strength > self.threshold
    
    def propose_goal(self, self_model: SelfModel, context: Context) -> Goal:
        """生成目标"""
        return Goal(
            goal_id=f"novelty_{int(time.time())}",
            description="Explore novel situation or try new action",
            desired_state={"novelty_experienced": True},
            motivation="novelty",
            priority=0.6,
            metadata={"drive": "novelty"},
        )


class IntrinsicDrives:
    """
    内在驱动系统
    
    回答：WHAT DO I WANT?
    """
    
    def __init__(self):
        self._curiosity = CuriosityDrive()
        self._mastery = MasteryDrive()
        self._growth = GrowthDrive()
        self._novelty = NoveltyDrive()
        
        self.drives = {
            "curiosity": self._curiosity,
            "mastery": self._mastery,
            "growth": self._growth,
            "novelty": self._novelty,
        }
    
    def update(self, context: Context, self_model: SelfModel):
        """更新所有驱动的状态"""
        for drive in self.drives.values():
            drive.update(context, self_model)
    
    def generate_goal(
        self,
        self_model: SelfModel,
        current_context: Context,
    ) -> Optional[Goal]:
        """基于内在驱动生成目标"""
        for drive_name in ["growth", "curiosity", "mastery", "novelty"]:
            drive = self.drives[drive_name]
            if drive.is_triggered(current_context, self_model):
                goal = drive.propose_goal(self_model, current_context)
                if goal:
                    return goal
        return None
    
    def get_strongest_drive(self) -> tuple[str, float]:
        """返回当前最强的驱动"""
        strongest = max(self.drives.items(), key=lambda x: x[1].strength)
        return strongest[0], strongest[1].strength


# ============================================================================
# TopLevelDecider - 顶层决策器
# ============================================================================

class TopLevelDecider:
    """
    顶层决策器
    
    回答：WHAT SHOULD I DO NOW?
    """
    
    def __init__(self):
        self.decision_history: deque = deque(maxlen=100)
        self.reflection_interval = 60.0
        self.last_reflection_time = time.time()
        self.consecutive_failures = 0
        self.last_success_time = time.time()
    
    def decide(
        self,
        self_model: SelfModel,
        drives: IntrinsicDrives,
        context: Context,
        goal_system: Any = None,
        learning_engine: Any = None,
    ) -> Decision:
        """顶层决策循环"""
        
        # 1. 紧急情况
        if context.has_urgent:
            return Decision(
                mode=DecisionMode.EXECUTE,
                target=context.urgent_goal,
                reason="Responding to urgent external goal",
                confidence=0.9,
                metadata={"source": "urgent"},
            )
        
        # 2. 需要反思
        if self._should_reflect(self_model, context):
            return Decision(
                mode=DecisionMode.REFLECT,
                target=None,
                reason="Need reflection: stagnation or failures detected",
                confidence=1.0,
                metadata={"failures": self.consecutive_failures},
            )
        
        # 3. 内在驱动产生新目标
        intrinsic_goal = drives.generate_goal(self_model, context)
        if intrinsic_goal:
            return Decision(
                mode=DecisionMode.EXPLORE,
                target=intrinsic_goal,
                reason=f"Intrinsic drive ({intrinsic_goal.motivation}) generated goal",
                confidence=0.8,
                metadata={"drive": intrinsic_goal.motivation},
            )
        
        # 4. 未完成的目标
        if context.pending_goals:
            next_goal = self._select_best_goal(context.pending_goals, self_model)
            return Decision(
                mode=DecisionMode.EXECUTE,
                target=next_goal,
                reason="Continuing existing goal",
                confidence=0.7,
                metadata={"goal_id": next_goal.goal_id},
            )
        
        # 5. 需要学习巩固
        if self._should_consolidate(learning_engine, self_model, context):
            return Decision(
                mode=DecisionMode.LEARN,
                target=None,
                reason="Consolidation needed",
                confidence=0.75,
                metadata={"pending": context.pending_consolidation_count},
            )
        
        # 6. 默认：自由探索
        return Decision(
            mode=DecisionMode.EXPLORE,
            target=self._generate_exploration_goal(self_model, context),
            reason="No specific goal, exploring freely",
            confidence=0.5,
            metadata={"source": "default"},
        )
    
    def _should_reflect(self, self_model: SelfModel, context: Context) -> bool:
        """判断是否需要反思"""
        if time.time() - self.last_reflection_time > self.reflection_interval:
            return True
        if self.consecutive_failures >= 3:
            return True
        if self_model.growth_trajectory.plateau_detected:
            return True
        if context.prediction_error_trend == "increasing":
            return True
        return False
    
    def _select_best_goal(self, active_goals: list, self_model: SelfModel) -> Goal:
        """选择最佳目标"""
        scored_goals = []
        for goal in active_goals:
            domain = goal.metadata.get("domain", "unknown")
            feasibility = self_model.assess_capability(domain)
            score = goal.priority * (0.3 + 0.7 * feasibility)
            scored_goals.append((goal, score))
        
        best_goal, _ = max(scored_goals, key=lambda x: x[1])
        return best_goal
    
    def _should_consolidate(self, learning_engine: Any, self_model: SelfModel, context: Context) -> bool:
        """判断是否需要巩固"""
        if context.pending_consolidation_count > 50:
            return True
        return False
    
    def _generate_exploration_goal(self, self_model: SelfModel, context: Context) -> Goal:
        """生成默认探索目标"""
        return Goal(
            goal_id=f"explore_default_{int(time.time())}",
            description="Free exploration to gather experience",
            desired_state={"exploration_done": True},
            motivation="exploration",
            priority=0.4,
            metadata={"source": "default_exploration"},
        )
    
    def record_outcome(self, decision: Decision, success: bool):
        """记录决策结果"""
        self.decision_history.append({
            "decision": decision,
            "success": success,
            "timestamp": time.time(),
        })
        
        if success:
            self.consecutive_failures = 0
            self.last_success_time = time.time()
        else:
            self.consecutive_failures += 1


# ============================================================================
# MetaSelf - 主类
# ============================================================================

class MetaSelf:
    """
    Meta-Self 主类：系统的"自我意识"中心
    
    整合 SelfModel, IntrinsicDrives, TopLevelDecider
    实现 1Hz 慢思考循环
    """
    
    def __init__(
        self,
        agent_core: Any = None,
        goal_system: Any = None,
        learning_engine: Any = None,
        knowledge_store: Any = None,
    ):
        # 核心组件
        self._self_model = SelfModel()
        self._drives = IntrinsicDrives()
        self._decider = TopLevelDecider()
        
        # 下层系统
        self._agent_core = agent_core
        self._goal_system = goal_system
        self._learning = learning_engine
        self._knowledge = knowledge_store
        
        # 状态追踪
        self._cycle_count = 0
        self._start_time = time.time()
        self._last_cycle_time = time.time()
        
        # 持久化
        self._checkpoint_interval = 100
        self._checkpoint_path = "meta_self_checkpoint.json"
    
    def run_cycle(self):
        """Meta-Self 主循环（1Hz）"""
        try:
            # 1. 感知当前状态
            context = self._perceive_context()
            
            # 2. 更新自我模型
            if context.recent_episode:
                self._self_model.update_from_episode(context.recent_episode)
            
            # 3. 更新内在驱动
            self._drives.update(context, self._self_model)
            
            # 4. 顶层决策
            decision = self._decider.decide(
                self._self_model,
                self._drives,
                context,
                self._goal_system,
                self._learning,
            )
            
            # 5. 执行决策
            success = self._execute_decision(decision)
            
            # 6. 记录结果
            self._decider.record_outcome(decision, success)
            
            # 7. 更新状态
            self._cycle_count += 1
            self._last_cycle_time = time.time()
            
            # 8. 定期保存
            if self._cycle_count % self._checkpoint_interval == 0:
                self._save_checkpoint()
        
        except Exception as e:
            print(f"[Meta-Self] Cycle error: {e}")
            import traceback
            traceback.print_exc()
    
    def _perceive_context(self) -> Context:
        """感知当前情况"""
        # 简化版：构造模拟context
        return Context(
            current_environment="simulation",
            recent_episode=None,
            pending_goals=[],
            prediction_error=np.random.rand() if np.random.rand() > 0.7 else None,
            prediction_error_trend="stable",
            learning_state={},
            has_urgent=False,
            urgent_goal=None,
            observation_hash=hashlib.md5(str(time.time()).encode()).hexdigest()[:8],
            pending_consolidation_count=0,
        )
    
    def _execute_decision(self, decision: Decision) -> bool:
        """执行决策"""
        try:
            if decision.mode == DecisionMode.EXECUTE:
                return self._execute_goal(decision.target)
            elif decision.mode == DecisionMode.EXPLORE:
                return self._initiate_exploration(decision.target)
            elif decision.mode == DecisionMode.LEARN:
                return self._initiate_learning()
            elif decision.mode == DecisionMode.REFLECT:
                return self._enter_reflection()
            return False
        except Exception as e:
            print(f"[Meta-Self] Decision execution error: {e}")
            return False
    
    def _execute_goal(self, goal: Goal) -> bool:
        """执行目标"""
        if not goal:
            return False
        
        self._self_model.current_state = "executing"
        self._self_model.current_focus = goal.description
        
        print(f"[Meta-Self] Executing: {goal.description}")
        
        # 模拟执行（随机成功/失败）
        success = np.random.rand() > 0.3
        
        # 更新经验
        self._self_model.update_from_episode({
            "domain": goal.metadata.get("domain", "general"),
            "success": success,
        })
        
        return success
    
    def _initiate_exploration(self, goal: Optional[Goal]) -> bool:
        """发起探索"""
        if not goal:
            return False
        
        self._self_model.current_state = "exploring"
        self._self_model.current_focus = goal.description
        
        print(f"[Meta-Self] Exploring: {goal.description}")
        
        # 模拟探索
        success = np.random.rand() > 0.2
        
        self._self_model.update_from_episode({
            "domain": "exploration",
            "success": success,
        })
        
        return success
    
    def _initiate_learning(self) -> bool:
        """触发学习"""
        self._self_model.current_state = "learning"
        self._self_model.current_focus = "consolidating experiences"
        
        print("[Meta-Self] Learning: Consolidating experiences")
        
        # 模拟学习
        self._self_model.experience_stats.rules_learned += np.random.randint(1, 5)
        
        return True
    
    def _enter_reflection(self) -> bool:
        """进入反思模式"""
        print("\n" + "="*60)
        print("META-SELF REFLECTION")
        print("="*60)
        
        # 自我描述
        print(self._self_model.get_identity_summary())
        
        # 驱动状态
        print("\n--- Intrinsic Drives ---")
        for drive_name, drive in self._drives.drives.items():
            status = "ACTIVE" if drive.strength > 0.6 else "inactive"
            print(f"{drive_name.capitalize()}: {drive.strength:.2f} ({status})")
        
        # 最近决策
        print("\n--- Recent Decisions ---")
        recent = list(self._decider.decision_history)[-5:]
        for record in recent:
            dec = record["decision"]
            status = "✓" if record["success"] else "✗"
            print(f"{status} {dec.mode.value}: {dec.reason}")
        
        # 诊断问题
        print("\n--- Diagnosed Issues ---")
        issues = self._diagnose_issues()
        for issue in issues:
            print(f"• {issue}")
        
        # 策略调整
        print("\n--- Strategy Adjustments ---")
        for issue in issues:
            adjustment = self._adjust_strategy(issue)
            print(f"• {adjustment}")
        
        print("="*60 + "\n")
        
        self._self_model.current_state = "reflecting"
        self._decider.last_reflection_time = time.time()
        
        return True
    
    def _diagnose_issues(self) -> list[str]:
        """诊断问题"""
        issues = []
        
        if self._self_model.growth_trajectory.plateau_detected:
            issues.append("Learning stagnation detected")
        
        if self._decider.consecutive_failures >= 3:
            issues.append(f"Consecutive failures: {self._decider.consecutive_failures}")
        
        gaps = self._self_model.identify_knowledge_gaps()
        if len(gaps) > 5:
            issues.append(f"Too many knowledge gaps: {len(gaps)}")
        
        drive_values = [d.strength for d in self._drives.drives.values()]
        if drive_values and max(drive_values) > 0.9:
            strongest_drive = self._drives.get_strongest_drive()[0]
            issues.append(f"Drive imbalance: {strongest_drive} too strong")
        
        return issues if issues else ["No major issues detected"]
    
    def _adjust_strategy(self, issue: str) -> str:
        """调整策略"""
        if "stagnation" in issue.lower():
            self._self_model.preferences["exploration"] = min(0.9, self._self_model.preferences["exploration"] + 0.1)
            return "Increased exploration preference"
        elif "failure" in issue.lower():
            self._self_model.preferences["risk_tolerance"] = max(0.2, self._self_model.preferences["risk_tolerance"] - 0.1)
            return "Reduced risk tolerance"
        elif "knowledge gap" in issue.lower():
            self._drives.drives["growth"].strength = min(1.0, self._drives.drives["growth"].strength + 0.2)
            return "Strengthened growth drive"
        elif "imbalance" in issue.lower():
            avg_strength = np.mean([d.strength for d in self._drives.drives.values()])
            for drive in self._drives.drives.values():
                drive.strength = 0.7 * drive.strength + 0.3 * avg_strength
            return "Rebalanced drive strengths"
        return "No adjustment needed"
    
    def _save_checkpoint(self):
        """保存检查点"""
        checkpoint = {
            "self_model": self._self_model.to_dict(),
            "cycle_count": self._cycle_count,
            "runtime_hours": (time.time() - self._start_time) / 3600,
            "timestamp": time.time(),
        }
        
        try:
            with open(self._checkpoint_path, "w") as f:
                json.dump(checkpoint, f, indent=2)
            print(f"[Meta-Self] Checkpoint saved: cycle {self._cycle_count}")
        except Exception as e:
            print(f"[Meta-Self] Checkpoint save failed: {e}")
    
    def get_self_description(self) -> str:
        """返回自我描述"""
        return self._self_model.get_identity_summary()
    
    def get_status(self) -> dict:
        """返回状态"""
        return {
            "cycle_count": self._cycle_count,
            "runtime_hours": (time.time() - self._start_time) / 3600,
            "current_state": self._self_model.current_state,
            "current_focus": self._self_model.current_focus,
            "strongest_drive": self._drives.get_strongest_drive(),
            "total_episodes": self._self_model.experience_stats.total_episodes,
            "goals_achieved": self._self_model.experience_stats.goals_achieved,
            "learning_rate": self._self_model.growth_trajectory.learning_rate,
        }


# ============================================================================
# 演示程序
# ============================================================================

def run_demo(cycles: int = 50, speed: float = 1.0):
    """
    运行 Meta-Self 演示
    
    Args:
        cycles: 运行周期数
        speed: 速度倍数（1.0 = 1Hz，2.0 = 2Hz）
    """
    print("\n" + "="*60)
    print("META-SELF PROTOTYPE DEMO")
    print("="*60)
    print(f"Running {cycles} cycles at {speed}x speed")
    print("="*60 + "\n")
    
    meta_self = MetaSelf()
    
    # 注入一些初始能力（模拟已有经验）
    for domain, competence in [("navigation", 0.6), ("dialogue", 0.3), ("planning", 0.7)]:
        meta_self._self_model.capabilities[domain] = CapabilityLevel(
            domain=domain,
            competence=competence,
            confidence=0.5,
            experience_count=10,
            success_rate=competence,
            last_updated=time.time(),
            trend="stable",
        )
    
    meta_self._self_model.experience_stats.environments_explored = 2
    meta_self._self_model.experience_stats.rules_learned = 15
    
    # 运行循环
    for i in range(cycles):
        print(f"\n--- Cycle {i+1}/{cycles} ---")
        
        meta_self.run_cycle()
        
        # 每10个周期显示状态
        if (i + 1) % 10 == 0:
            status = meta_self.get_status()
            print(f"\n[Status] State: {status['current_state']}, Episodes: {status['total_episodes']}, Achieved: {status['goals_achieved']}")
        
        # 控制速度
        time.sleep(1.0 / speed)
    
    # 最终状态
    print("\n" + "="*60)
    print("FINAL STATUS")
    print("="*60)
    print(json.dumps(meta_self.get_status(), indent=2))
    print("\n" + meta_self.get_self_description())
    print("="*60 + "\n")


if __name__ == "__main__":
    import sys
    
    # 解析命令行参数
    cycles = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    speed = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    
    run_demo(cycles=cycles, speed=speed)
