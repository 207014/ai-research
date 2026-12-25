"""
DN-Growth 通用智能 — MetaSelf (Meta-Self 主循环)

系统的"意识中枢"：整合自我模型、内在驱动、顶层决策器，运行 1Hz "慢思考"循环

职责：
1. 整合 SelfModel、IntrinsicDrives、TopLevelDecider
2. 运行 1Hz "慢思考"循环（与 AgentCore 的 60Hz "快思考"互补）
3. 生成自主目标、触发反思、协调系统行为
4. 提供自我描述和元认知能力

设计原则：
- 与现有系统协作（不替代 AgentCore）
- 支持可选启用/关闭
- 清晰的主循环逻辑
"""

from typing import Optional, List, Dict, Any
import time
import json

from self_model import SelfModel
from intrinsic_drives import IntrinsicDrives
from top_level_decider import TopLevelDecider, DecisionMode, Context, Decision
from cognitive_contracts import Observation


class MetaSelf:
    """
    Meta-Self 主类：DN-Growth 通用智能 的"意识中枢"
    
    职责：
    1. 整合 SelfModel、IntrinsicDrives、TopLevelDecider
    2. 运行 1Hz "慢思考"循环（与 AgentCore 的 60Hz "快思考"互补）
    3. 生成自主目标、触发反思、协调系统行为
    4. 提供自我描述和元认知能力
    """
    
    def __init__(
        self,
        identity: str = "dn_growth_agent",
        enable_intrinsic_drives: bool = True,
        enable_reflection: bool = True,
        cycle_interval: float = 1.0,  # 秒，1Hz
    ):
        """
        初始化 MetaSelf
        
        参数：
        - identity: 系统身份标识
        - enable_intrinsic_drives: 是否启用内在驱动
        - enable_reflection: 是否启用反思模式
        - cycle_interval: 慢思考循环间隔（秒）
        """
        # 核心组件
        self._self_model = SelfModel(identity=identity)
        self._drives = IntrinsicDrives(
            learning_engine=None,  # Phase E2 集成
            self_model=self._self_model
        )
        self._decider = TopLevelDecider()
        
        # 配置
        self._enable_intrinsic_drives = enable_intrinsic_drives
        self._enable_reflection = enable_reflection
        self._cycle_interval = cycle_interval
        
        # 状态
        self._is_running = False
        self._cycle_count = 0
        self._last_decision: Optional[Decision] = None
        self._generated_goals: List[Any] = []  # Goal 对象列表
        
        # 统计
        self._stats = {
            "total_cycles": 0,
            "decisions_made": 0,
            "goals_generated": 0,
            "reflections_triggered": 0,
        }
    
    @property
    def self_model(self) -> SelfModel:
        """获取自我模型（只读访问）"""
        return self._self_model
    
    @property
    def identity(self) -> str:
        """获取系统身份"""
        return self._self_model.identity
    
    @property
    def is_running(self) -> bool:
        """是否正在运行"""
        return self._is_running
    
    def run_cycle(
        self,
        context: Context,
    ) -> Decision:
        """
        运行一次 Meta-Self 循环（1Hz 慢思考）
        
        步骤：
        1. 更新自我模型（基于 context）
        2. 顶层决策
        3. 执行决策（生成目标、触发反思等）
        4. 记录统计
        
        参数：
        - context: 决策上下文（包含观察、误差、待办目标等）
        
        返回：
        - Decision 对象
        """
        self._cycle_count += 1
        self._stats["total_cycles"] += 1
        self._is_running = True
        
        # 步骤1：更新自我模型
        self._update_self_model(context)
        
        # 步骤2：顶层决策
        if self._enable_intrinsic_drives:
            decision = self._decider.decide(
                self._self_model,
                self._drives,
                context
            )
        else:
            # 关闭内在驱动时，简化决策（传递 None）
            decision = self._decider.decide(
                self._self_model,
                self._drives,  # 仍传递，但决策器可以检测并简化
                context
            )
        
        self._last_decision = decision
        self._stats["decisions_made"] += 1
        
        # 步骤3：执行决策
        self._execute_decision(decision, context)
        
        # 步骤4：记录状态
        self._self_model.current_state = decision.mode.value.lower()
        
        return decision
    
    def _update_self_model(self, context: Context):
        """
        更新自我模型
        
        从 context 提取信息，更新经验统计和能力评估
        """
        # 更新经验统计
        episode_data = {
            "actions_count": 1,  # 简化：每个周期算1个 action
            "learned": False,  # Phase E2 从 learning_engine 获取
            "goal_achieved": False,  # Phase E2 从目标系统获取
            "was_exploration": context.recent_prediction_error > 0.5,
        }
        
        self._self_model.update_from_episode(episode_data)
        
        # 如果有连续失败，更新能力评估
        if context.consecutive_failures > 0 and context.current_environment_id:
            self._self_model.update_capability(
                domain=context.current_environment_id,
                success=False
            )
    
    def _execute_decision(self, decision: Decision, context: Context):
        """
        执行决策
        
        根据决策模式执行相应操作：
        - REFLECT: 触发反思
        - EXPLORE: 生成并记录探索目标
        - EXECUTE: 由外部系统执行目标
        """
        if decision.mode == DecisionMode.REFLECT:
            self._trigger_reflection(decision.reason)
        elif decision.mode == DecisionMode.EXPLORE and decision.target:
            self._add_generated_goal(decision.target)
        elif decision.mode == DecisionMode.EXECUTE:
            # 由外部系统执行目标（AgentCore）
            pass
    
    def _trigger_reflection(self, reason: str):
        """
        触发反思模式
        
        生成反思报告，分析系统状态，识别问题和改进方向
        """
        if not self._enable_reflection:
            return
        
        self._stats["reflections_triggered"] += 1
        
        # 生成反思报告
        reflection_report = {
            "timestamp": time.time(),
            "reason": reason,
            "identity": self._self_model.get_identity_summary(),
            "capabilities": {
                domain: cap.level
                for domain, cap in self._self_model.capabilities.items()
            },
            "growth_rate": self._self_model.growth_trajectory.recent_growth_rate(),
            "knowledge_gaps": self._self_model.identify_knowledge_gaps(),
        }
        
        # 反思是重要事件，总是打印报告（反思很少发生，不会产生大量输出）
        print("\n" + "="*80)
        print("META-SELF REFLECTION")
        print("="*80)
        print(f"Reason: {reason}")
        print(f"Cycle: {self._cycle_count}")
        print(f"Growth Rate: {reflection_report['growth_rate']:.6f}/s")
        print(f"Knowledge Gaps: {reflection_report['knowledge_gaps']}")
        print("="*80 + "\n")
    
    def _add_generated_goal(self, goal: Any):
        """添加生成的目标到队列"""
        self._generated_goals.append(goal)
        self._stats["goals_generated"] += 1
    
    def get_generated_goals(self) -> List[Any]:
        """获取所有生成的目标（返回副本）"""
        return self._generated_goals.copy()
    
    def clear_generated_goals(self):
        """清空生成的目标队列"""
        self._generated_goals.clear()
    
    def get_last_decision(self) -> Optional[Decision]:
        """获取最后一次决策"""
        return self._last_decision
    
    def get_stats(self) -> Dict[str, int]:
        """获取统计信息（返回副本）"""
        return self._stats.copy()
    
    def get_self_description(self) -> str:
        """获取自我描述（元认知能力）"""
        return self._self_model.get_identity_summary()
    
    def save_state(self, filepath: str):
        """
        保存 MetaSelf 状态
        
        保存配置、统计、循环计数等，并委托 SelfModel 保存其自身状态
        """
        state = {
            "identity": self._self_model.identity,
            "cycle_count": self._cycle_count,
            "stats": self._stats,
            "self_model_path": filepath.replace(".json", "_self_model.json"),
            "config": {
                "enable_intrinsic_drives": self._enable_intrinsic_drives,
                "enable_reflection": self._enable_reflection,
                "cycle_interval": self._cycle_interval,
            }
        }
        
        # 保存 MetaSelf 状态
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2)
        
        # 保存 SelfModel
        self._self_model.save_checkpoint(state["self_model_path"])
    
    @classmethod
    def load_state(cls, filepath: str) -> "MetaSelf":
        """
        加载 MetaSelf 状态
        
        从文件恢复 MetaSelf 配置和状态，包括 SelfModel
        """
        with open(filepath, 'r') as f:
            state = json.load(f)
        
        # 重建 MetaSelf
        meta_self = cls(
            identity=state["identity"],
            enable_intrinsic_drives=state["config"]["enable_intrinsic_drives"],
            enable_reflection=state["config"]["enable_reflection"],
            cycle_interval=state["config"]["cycle_interval"],
        )
        
        # 恢复状态
        meta_self._cycle_count = state["cycle_count"]
        meta_self._stats = state["stats"]
        
        # 加载 SelfModel
        meta_self._self_model = SelfModel.load_checkpoint(state["self_model_path"])
        
        return meta_self
