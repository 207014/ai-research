# -*- coding: utf-8 -*-
"""
planner_long.py — 长程规划器（V8 9.4 目标回归）

施工手册引用：
  第 9 章：EFE 预期自由能规划
  9.4：长程分层规划（手段-目的链，目标回归）
  9.4.1：手段-目的分析（前提-效果表）
  9.4.2：分层结构（目标栈，深度≤16）
  9.4.3：执行监控与失败自反思器
  25.4 Step 6a：补建 planner_long（长链条目标分解，栈深≤16）
  25.5 Step 6a：验收——长链条目标分解（栈深≤16）

接线：
  IN:  J33（来自 planner.py 的 Intent{action_sequence, goal_stack_ref, expected_outcome}）
        J20（信念/F，用于状态评估）
  OUT: J33（扩展后的长程计划，含置信度传播链）
        J40（置信度/F/失败统计 -> metacognition.py）

核心功能：
  - 目标回归算法（逆向搜索，递归限深≤16）
  - 成功率沿链传播 P(plan) = Π P(effect_i | precond_i)
  - 子目标置信度传播（每步置信度 = 条件成功率 × 上游置信度）
  - 环检测回退（维护已访问子目标哈希集合）
  - 多步路径搜索（BFS 变体，从当前状态到目标状态）
"""
import math
import warnings
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Any


# =====================================================================
# 全局常量
# =====================================================================

GOAL_STACK_MAX_DEPTH = 16          # 目标栈最大深度（9.4.2）
MAX_FAILURES_BEFORE_SUSPEND = 5    # 最大失败次数（9.4.2）
PLAN_HISTORY_MAX = 1000            # t42: 长程计划历史上限
SUSPEND_DURATION = 1800            # 挂起时长（秒，30min）
PLAN_SUCCESS_THRESHOLD = 0.2       # 计划成功率下限 θ_plan（低于此标记为"低可行"）
CONFIDENCE_LOW_THRESHOLD = 0.5     # 子目标置信度下限（低于此需附加验证动作）
EFFECT_TABLE_CAPACITY = 200        # 前提-效果表最大条目数


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class EffectEntry:
    """
    前提-效果条目（9.4.1）

    Fields:
        action: 动作标识符
        preconditions: 前提条件列表
        effects: 效果描述列表
        success_rate: 条件成功率 P(effect | precond)
        confidence: 条目置信度
        usage_count: 使用次数
    """
    action: str
    preconditions: list = field(default_factory=list)
    effects: list = field(default_factory=list)
    success_rate: float = 0.8
    confidence: float = 0.8
    usage_count: int = 0

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "preconditions": list(self.preconditions),
            "effects": list(self.effects),
            "success_rate": self.success_rate,
            "confidence": self.confidence,
            "usage_count": self.usage_count,
        }


@dataclass
class GoalNode:
    """
    目标节点（目标回归树中的节点）

    Fields:
        goal_id: 目标唯一标识
        description: 目标描述
        action: 达成该目标的动作
        preconditions: 前提条件列表
        success_rate: 本步条件成功率
        confidence: 传播置信度（上游置信度 × 本步成功率）
        children: 子目标列表
        depth: 递归深度
    """
    goal_id: str
    description: str = ""
    action: Optional[str] = None
    preconditions: list = field(default_factory=list)
    success_rate: float = 1.0
    confidence: float = 1.0
    children: list = field(default_factory=list)
    depth: int = 0

    def to_dict(self) -> dict:
        return {
            "goal_id": self.goal_id,
            "description": self.description,
            "action": self.action,
            "success_rate": self.success_rate,
            "confidence": self.confidence,
            "depth": self.depth,
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class PlanResult:
    """
    计划结果（包含动作序列与置信度传播链）

    Fields:
        action_sequence: 动作序列（从当前状态到目标）
        confidence_chain: 每步置信度列表
        overall_success_rate: 计划总成功率 P = Π P(effect_i|precond_i)
        goal_node: 目标回归树的根节点
        depth: 搜索深度
        is_feasible: 是否可行（success_rate >= θ_plan）
    """
    action_sequence: list = field(default_factory=list)
    confidence_chain: list = field(default_factory=list)
    overall_success_rate: float = 1.0
    goal_node: Optional[GoalNode] = None
    depth: int = 0
    is_feasible: bool = True

    def to_dict(self) -> dict:
        return {
            "action_sequence": list(self.action_sequence),
            "confidence_chain": list(self.confidence_chain),
            "overall_success_rate": self.overall_success_rate,
            "goal_node": self.goal_node.to_dict() if self.goal_node else None,
            "depth": self.depth,
            "is_feasible": self.is_feasible,
        }


@dataclass
class GoalStackEntry:
    """
    目标栈条目（9.4.2）

    Fields:
        goal_id: 目标 ID
        depth: 栈深度
        description: 目标描述
        attempts: 尝试次数
        consecutive_failures: 连续失败次数
        suspended: 是否挂起
        suspend_until: 挂起到期时间戳
        failure_reason_last: 上次失败原因
    """
    goal_id: str
    depth: int = 0
    description: str = ""
    attempts: int = 0
    consecutive_failures: int = 0
    suspended: bool = False
    suspend_until: float = 0.0
    failure_reason_last: str = ""


# =====================================================================
# 前提-效果表（9.4.1）
# =====================================================================

class EffectTable:
    """
    前提-效果表（从图式库与 L0 因果图派生）

    核心数据结构：{ effect: [EffectEntry, ...] }
    每个效果对应一组能产生该效果的动作及其前提条件。

    V8 扩展：
      - 成功率注册与查询 P(effect|precond)
      - 置信度传播（上游置信度 × 本步成功率）
      - 环检测（已访问目标哈希集合）
    """

    def __init__(self, capacity: int = EFFECT_TABLE_CAPACITY):
        self._table: dict[str, list[EffectEntry]] = {}
        self.capacity = capacity
        self._total_entries = 0

    def register(self, action: str, preconditions: list, effects: list,
                 success_rate: float = 0.8, confidence: float = 0.8) -> bool:
        """
        注册一个前提-效果条目。

        Args:
            action: 动作标识符
            preconditions: 前提条件列表
            effects: 效果列表（每个效果独立注册）
            success_rate: 条件成功率 P(effect|precond)
            confidence: 条目置信度

        Returns:
            bool: 注册是否成功
        """
        if self._total_entries >= self.capacity:
            warnings.warn(f"[EffectTable] Capacity limit reached ({self.capacity})")
            return False

        entry = EffectEntry(
            action=action,
            preconditions=list(preconditions),
            effects=list(effects),
            success_rate=success_rate,
            confidence=confidence,
        )

        for effect in effects:
            if effect not in self._table:
                self._table[effect] = []
            self._table[effect].append(entry)
            self._total_entries += 1

        return True

    def query(self, effect: str) -> list[EffectEntry]:
        """
        查询能产生指定效果的动作条目。

        Args:
            effect: 目标效果

        Returns:
            list[EffectEntry]: 候选条目列表（按成功率降序排列）
        """
        candidates = self._table.get(effect, [])
        # 按成功率降序排列（优先选成功率高的）
        candidates = sorted(candidates, key=lambda e: -e.success_rate)
        return candidates

    def update_success_rate(self, action: str, effect: str, new_rate: float):
        """更新指定条目成功率"""
        entries = self._table.get(effect, [])
        for entry in entries:
            if entry.action == action:
                entry.success_rate = new_rate
                entry.usage_count += 1
                break

    def update_confidence(self, action: str, effect: str, delta: float):
        """更新指定条目置信度（限幅 [0, 1]）"""
        entries = self._table.get(effect, [])
        for entry in entries:
            if entry.action == action:
                entry.confidence = max(0.0, min(1.0, entry.confidence + delta))
                break

    def get_entry(self, action: str, effect: str) -> Optional[EffectEntry]:
        """获取指定条目"""
        entries = self._table.get(effect, [])
        for entry in entries:
            if entry.action == action:
                return entry
        return None

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "total_effects": len(self._table),
            "total_entries": self._total_entries,
            "capacity": self.capacity,
        }

    def clear(self):
        """清空表"""
        self._table.clear()
        self._total_entries = 0


# =====================================================================
# 目标栈（9.4.2）
# =====================================================================

class GoalStack:
    """
    目标栈（V8 9.4.2）

    分层结构：
      L_远：终极目标
      L_中：阶段子目标
      L_近：即时目标

    V8 约束：
      - 深度 ≤ 16
      - 同一目标连续失败 N=5 次 -> 强制挂起 30min
      - 挂起 3 次 -> 转用户确认
      - 环检测回退
    """

    def __init__(self, max_depth: int = GOAL_STACK_MAX_DEPTH,
                 max_failures: int = MAX_FAILURES_BEFORE_SUSPEND,
                 suspend_duration: float = SUSPEND_DURATION):
        self.max_depth = max_depth
        self.max_failures = max_failures
        self.suspend_duration = suspend_duration

        self._stack: list[GoalStackEntry] = []
        self._top_goal_quota: dict[str, dict] = {}

    def push(self, goal_id: str, description: str = "") -> bool:
        """
        压栈。

        Args:
            goal_id: 目标 ID
            description: 目标描述

        Returns:
            bool: 压栈是否成功（深度超限时拒绝）
        """
        if len(self._stack) >= self.max_depth:
            warnings.warn(
                f"[GoalStack] Depth limit reached ({self.max_depth}), "
                f"goal '{goal_id}' rejected"
            )
            return False

        entry = GoalStackEntry(
            goal_id=goal_id,
            depth=len(self._stack),
            description=description,
        )
        self._stack.append(entry)
        return True

    def pop(self) -> Optional[GoalStackEntry]:
        """弹栈"""
        if self._stack:
            return self._stack.pop()
        return None

    def peek(self) -> Optional[GoalStackEntry]:
        """查看栈顶"""
        if self._stack:
            return self._stack[-1]
        return None

    def get_top_goal(self) -> Optional[GoalStackEntry]:
        """获取顶层目标（L_远）"""
        if self._stack:
            return self._stack[0]
        return None

    def get_stack_snapshot(self) -> list[dict]:
        """返回栈快照"""
        return [{
            "goal_id": e.goal_id,
            "depth": e.depth,
            "description": e.description,
            "suspended": e.suspended,
        } for e in self._stack]

    def report_failure(self, goal_id: str, reason: str = "") -> str:
        """
        报告目标失败。

        Returns:
            str: "continue" | "suspend" | "escalate"
        """
        # 查找栈内目标
        for entry in self._stack:
            if entry.goal_id == goal_id:
                entry.consecutive_failures += 1
                entry.attempts += 1
                entry.failure_reason_last = reason
                break

        # 顶层目标配额检查
        if goal_id not in self._top_goal_quota:
            self._top_goal_quota[goal_id] = {
                "failures": 0,
                "suspensions": 0,
                "suspend_until": 0.0,
            }

        quota = self._top_goal_quota[goal_id]
        quota["failures"] += 1

        # 查找栈内对应条目
        target_entry = None
        for entry in self._stack:
            if entry.goal_id == goal_id:
                target_entry = entry
                break

        if quota["failures"] >= self.max_failures:
            # 强制挂起
            quota["suspensions"] += 1
            quota["suspend_until"] = quota.get("suspend_until", 0.0) + self.suspend_duration
            quota["failures"] = 0

            # 标记挂起
            if target_entry:
                target_entry.suspended = True
                target_entry.suspend_until = quota["suspend_until"]

            # 清空该目标下的子目标
            self._clear_sub_goals(goal_id)

            if quota["suspensions"] >= 3:
                return "escalate"  # 转用户确认
            return "suspend"

        return "continue"

    def report_success(self, goal_id: str):
        """报告目标成功（重置连续失败计数）"""
        for entry in self._stack:
            if entry.goal_id == goal_id:
                entry.consecutive_failures = 0
                break

    def _clear_sub_goals(self, top_goal_id: str):
        """清空指定顶层目标下的子目标"""
        top_idx = None
        for i, entry in enumerate(self._stack):
            if entry.goal_id == top_goal_id:
                top_idx = i
                break

        if top_idx is not None:
            self._stack = self._stack[:top_idx + 1]

    def is_suspended(self, goal_id: str) -> bool:
        """检查目标是否挂起"""
        for entry in self._stack:
            if entry.goal_id == goal_id:
                return entry.suspended
        return False

    def get_depth(self) -> int:
        """当前栈深度"""
        return len(self._stack)

    def clear(self):
        """清空栈"""
        self._stack.clear()
        self._top_goal_quota.clear()

    def get_stats(self) -> dict:
        return {
            "depth": len(self._stack),
            "max_depth": self.max_depth,
            "entries": [e.goal_id for e in self._stack],
        }


# =====================================================================
# 目标回归引擎（9.4.1 目标回归算法）
# =====================================================================

class GoalRegressor:
    """
    目标回归引擎（逆向搜索）。

    V8 9.4.1 规格：
      - 前提-效果表驱动
      - 成功率沿链传播 P(plan) = Π P(effect_i|precond_i)
      - 子目标置信度传播 = 本步条件成功率 × 上游置信度
      - 递归限深 ≤ 16
      - 环检测回退
      - 多步路径搜索（BFS 变体）
    """

    def __init__(self, effect_table: Optional[EffectTable] = None):
        self.effect_table = effect_table or EffectTable()

    def regress(self, goal_effect: str, current_state: dict,
                visited: Optional[set] = None,
                depth: int = 0,
                upstream_confidence: float = 1.0) -> Optional[PlanResult]:
        """
        目标回归算法（递归逆向搜索）。

        Args:
            goal_effect: 目标效果描述
            current_state: 当前状态描述 {state_key: value, ...}
            visited: 已访问目标集合（环检测）
            depth: 当前递归深度
            upstream_confidence: 上游传播置信度

        Returns:
            Optional[PlanResult]: 计划结果，None 表示不可达
        """
        if visited is None:
            visited = set()

        # 递归限深（9.4.1 约束③）
        if depth > GOAL_STACK_MAX_DEPTH:
            return None

        # 检查目标是否已满足
        if self._is_satisfied(goal_effect, current_state):
            return PlanResult(
                action_sequence=[],
                confidence_chain=[],
                overall_success_rate=1.0,
                goal_node=GoalNode(
                    goal_id="__satisfied__",
                    description=f"Already satisfied: {goal_effect}",
                    success_rate=1.0,
                    confidence=1.0,
                    depth=depth,
                ),
                depth=depth,
                is_feasible=True,
            )

        # 环检测（9.4.1 约束④）
        if goal_effect in visited:
            return None
        visited.add(goal_effect)

        # 查表：哪些动作能产生该效果
        candidates = self.effect_table.query(goal_effect)
        if not candidates:
            return None

        best_plan = None
        best_rate = -1.0

        for candidate in candidates:
            action = candidate.action
            preconditions = candidate.preconditions
            success_rate = candidate.success_rate

            # 对每个前提，递归回归
            plan_steps = []
            confidence_chain = []
            feasible = True
            cumulative_rate = upstream_confidence

            for prec in preconditions:
                if self._is_satisfied(prec, current_state):
                    continue

                subplan = self.regress(
                    prec, current_state,
                    visited.copy(),  # 每分支独立 visited 副本
                    depth + 1,
                    upstream_confidence=cumulative_rate * success_rate,
                )
                if subplan is None:
                    feasible = False
                    break

                plan_steps.extend(subplan.action_sequence)
                confidence_chain.extend(subplan.confidence_chain)
                cumulative_rate *= subplan.overall_success_rate

            if not feasible:
                continue

            # 追加本步动作
            plan_steps.append(action)

            # 置信度传播：本步置信度 = 上游置信度 × 本步成功率
            step_confidence = upstream_confidence * success_rate
            confidence_chain.append({
                "action": action,
                "effect": goal_effect,
                "success_rate": success_rate,
                "confidence": step_confidence,
                "depth": depth,
            })

            # 计划总成功率 P = Π P(effect_i|precond_i)
            overall_rate = success_rate
            for cc in confidence_chain:
                overall_rate *= cc.get("success_rate", 1.0)

            # 构建目标节点
            goal_node = GoalNode(
                goal_id=f"goal_{goal_effect}_{depth}",
                description=f"Achieve: {goal_effect}",
                action=action,
                preconditions=list(preconditions),
                success_rate=success_rate,
                confidence=step_confidence,
                depth=depth,
            )

            plan = PlanResult(
                action_sequence=plan_steps,
                confidence_chain=confidence_chain,
                overall_success_rate=overall_rate,
                goal_node=goal_node,
                depth=depth,
                is_feasible=overall_rate >= PLAN_SUCCESS_THRESHOLD,
            )

            # 选择成功率最高的计划
            if overall_rate > best_rate:
                best_rate = overall_rate
                best_plan = plan

        return best_plan

    def _is_satisfied(self, condition: str, state: dict) -> bool:
        """
        检查条件在当前状态是否已满足。

        Args:
            condition: 条件描述（字符串，如 "has_resource"）
            state: 当前状态字典

        Returns:
            bool: 是否满足
        """
        if condition in state:
            return bool(state[condition])
        # 也支持对 state 中的键做部分匹配
        for key, val in state.items():
            if condition in key and val:
                return True
        return False

    def multi_step_search(self, goal_effect: str, current_state: dict,
                          max_depth: int = GOAL_STACK_MAX_DEPTH) -> Optional[PlanResult]:
        """
        多步路径搜索（BFS 变体）。

        从当前状态出发，在前提-效果表中执行宽度优先搜索，
        找到从当前状态到目标状态的动作序列。

        Args:
            goal_effect: 目标效果
            current_state: 当前状态
            max_depth: 最大搜索深度

        Returns:
            Optional[PlanResult]: 搜索结果
        """
        if self._is_satisfied(goal_effect, current_state):
            return PlanResult(
                action_sequence=[],
                overall_success_rate=1.0,
                is_feasible=True,
            )

        # BFS 队列：(效果, 已走路径, 累积成功率, 已访问集合)
        from collections import deque
        queue = deque()
        queue.append((goal_effect, [], 1.0, set()))

        while queue:
            effect, path, cum_rate, visited = queue.popleft()
            depth = len(path)

            if depth > max_depth:
                continue

            candidates = self.effect_table.query(effect)
            for candidate in candidates:
                action = candidate.action
                preconditions = candidate.preconditions
                success_rate = candidate.success_rate

                # 检查前提是否全部满足
                all_preconds_satisfied = all(
                    self._is_satisfied(p, current_state) for p in preconditions
                )

                if all_preconds_satisfied:
                    # 找到可行路径
                    full_path = path + [action]
                    overall_rate = cum_rate * success_rate
                    return PlanResult(
                        action_sequence=full_path,
                        confidence_chain=[{
                            "action": action,
                            "effect": effect,
                            "success_rate": success_rate,
                            "confidence": success_rate,
                        }],
                        overall_success_rate=overall_rate,
                        depth=depth + 1,
                        is_feasible=overall_rate >= PLAN_SUCCESS_THRESHOLD,
                    )

                # 否则对未满足的前提入队
                for prec in preconditions:
                    if not self._is_satisfied(prec, current_state):
                        if prec not in visited:
                            new_visited = visited | {prec}
                            queue.append((prec, path + [action],
                                         cum_rate * success_rate, new_visited))

        return None

    def get_stats(self) -> dict:
        return {
            "effect_table": self.effect_table.get_stats(),
        }


# =====================================================================
# 长程规划器（整合 GoalStack + GoalRegressor）
# =====================================================================

class PlannerLong:
    """
    长程规划器（V8 9.4 完整实现）。

    整合：
      - 前提-效果表（EffectTable）
      - 目标栈（GoalStack）
      - 目标回归引擎（GoalRegressor）

    接线：
      IN:  J33（Intent from planner.py）
      OUT: J33（扩展长程计划）, J40（置信度/失败统计）
    """

    def __init__(self, effect_table: Optional[EffectTable] = None,
                 goal_stack: Optional[GoalStack] = None):
        self.effect_table = effect_table or EffectTable()
        self.goal_stack = goal_stack or GoalStack()
        self.regressor = GoalRegressor(self.effect_table)

        # 当前长程计划
        self.current_plan: Optional[PlanResult] = None
        self.plan_history: deque = deque(maxlen=PLAN_HISTORY_MAX)   # t42: deque 上限

    def set_long_term_goal(self, goal_effect: str, description: str = "") -> bool:
        """
        设置长程目标。

        Args:
            goal_effect: 目标效果
            description: 目标描述

        Returns:
            bool: 是否成功压栈
        """
        return self.goal_stack.push(goal_effect, description=description)

    def decompose(self, current_state: dict,
                  use_bfs: bool = False) -> Optional[PlanResult]:
        """
        分解当前目标栈栈顶目标为可执行动作序列。

        Args:
            current_state: 当前状态
            use_bfs: 是否使用 BFS 多步搜索（默认用递归回归）

        Returns:
            Optional[PlanResult]: 分解结果
        """
        top = self.goal_stack.get_top_goal()
        if top is None:
            return None

        goal_effect = top.goal_id
        description = top.description

        if use_bfs:
            plan = self.regressor.multi_step_search(goal_effect, current_state)
        else:
            plan = self.regressor.regress(goal_effect, current_state)

        if plan is not None:
            self.current_plan = plan
            self.plan_history.append(plan)

        return plan

    def report_action_result(self, goal_id: str, success: bool,
                             reason: str = "") -> str:
        """
        报告动作执行结果。

        Returns:
            str: "continue" | "suspend" | "escalate"
        """
        if success:
            self.goal_stack.report_success(goal_id)
            # 成功后弹栈（子目标完成）
            if self.goal_stack.peek() and self.goal_stack.peek().goal_id == goal_id:
                self.goal_stack.pop()
            return "continue"
        else:
            return self.goal_stack.report_failure(goal_id, reason=reason)

    def get_plan_snapshot(self) -> Optional[dict]:
        """获取当前计划快照"""
        if self.current_plan is None:
            return None
        return self.current_plan.to_dict()

    def get_goal_stack_snapshot(self) -> list[dict]:
        """获取目标栈快照"""
        return self.goal_stack.get_stack_snapshot()

    def get_stats(self) -> dict:
        return {
            "goal_stack": self.goal_stack.get_stats(),
            "effect_table": self.effect_table.get_stats(),
            "plans_generated": len(self.plan_history),
            "has_current_plan": self.current_plan is not None,
        }

    def clear(self):
        """重置"""
        self.current_plan = None
        self.plan_history.clear()
        self.goal_stack.clear()


# =====================================================================
# 自测
# =====================================================================

def _test_planner_long_effect_table():
    """前提-效果表测试"""
    print("\n[TEST] planner_long.py — EffectTable")
    et = EffectTable()

    # 注册条目
    et.register("refine", ["has_raw_material", "has_furnace", "has_fuel"],
                ["refined_material"], success_rate=0.7)
    et.register("extract", ["has_pickaxe", "vein_visible", "position_reachable"],
                ["raw_material"], success_rate=0.85)

    # 查询
    candidates = et.query("refined_material")
    assert len(candidates) == 1, f"Should find 1 candidate, got {len(candidates)}"
    assert candidates[0].action == "refine"
    assert abs(candidates[0].success_rate - 0.7) < 1e-6
    print("  [PASS] EffectTable register & query")

    # 空效果查询
    empty = et.query("nonexistent")
    assert len(empty) == 0
    print("  [PASS] EffectTable empty query")

    # 更新成功率
    et.update_success_rate("extract", "raw_material", 0.9)
    entry = et.get_entry("extract", "raw_material")
    assert entry is not None
    assert abs(entry.success_rate - 0.9) < 1e-6
    print("  [PASS] EffectTable update_success_rate")

    # 统计
    stats = et.get_stats()
    assert stats["total_effects"] >= 2
    print("  [PASS] EffectTable get_stats")

    print("  [PASS] EffectTable 全部")
    return True


def _test_planner_long_goal_stack():
    """目标栈测试"""
    print("\n[TEST] planner_long.py — GoalStack")
    gs = GoalStack(max_depth=3, max_failures=3, suspend_duration=60.0)

    # 压栈
    assert gs.push("final_goal", "Build a tool")
    assert gs.push("mid_goal", "Get material")
    assert gs.get_depth() == 2
    print("  [PASS] GoalStack push (depth 2)")

    # 栈溢出
    assert gs.push("near_goal", "Move to spot")   # depth 3
    assert not gs.push("overflow", "Overflow")      # depth >= 3 -> reject
    print(f"  [PASS] GoalStack overflow reject (depth={gs.get_depth()})")

    # 栈顶
    top = gs.peek()
    assert top is not None and top.goal_id == "near_goal"
    print("  [PASS] GoalStack peek")

    # 顶层目标
    top_goal = gs.get_top_goal()
    assert top_goal is not None and top_goal.goal_id == "final_goal"
    print("  [PASS] GoalStack get_top_goal")

    # 失败配额
    status = gs.report_failure("mid_goal")
    assert status == "continue", f"Expected continue, got {status}"

    for _ in range(2):
        status = gs.report_failure("mid_goal")
    assert status == "suspend", f"Expected suspend (3 failures), got {status}"
    print("  [PASS] GoalStack failure -> suspend (3 failures)")

    # 挂起检测
    assert gs.is_suspended("mid_goal")
    print("  [PASS] GoalStack is_suspended")

    # 再次挂起 -> escalate（3 次挂起后）
    # 重置再试
    gs2 = GoalStack(max_depth=5, max_failures=1, suspend_duration=1.0)
    gs2.push("test_goal")
    for _ in range(3):
        gs2.report_failure("test_goal")
    status = gs2.report_failure("test_goal")
    assert status == "escalate", f"Expected escalate after 3 suspensions, got {status}"
    print("  [PASS] GoalStack 3 suspensions -> escalate")

    # 快照
    snapshot = gs.get_stack_snapshot()
    assert len(snapshot) >= 2
    print("  [PASS] GoalStack get_stack_snapshot")

    # 清空
    gs.clear()
    assert gs.get_depth() == 0
    print("  [PASS] GoalStack clear")

    # 统计
    stats = gs.get_stats()
    assert "depth" in stats
    print("  [PASS] GoalStack get_stats")

    print("  [PASS] GoalStack 全部")
    return True


def _test_planner_long_goal_regressor():
    """目标回归引擎测试"""
    print("\n[TEST] planner_long.py — GoalRegressor")
    et = EffectTable()

    # 注册工具制造链
    # 最终目标: crafted_tool
    # 路径: has_raw_material -> refine -> refined_material
    #       + has_component -> assemble -> crafted_tool
    et.register("extract", ["has_pickaxe", "vein_visible", "position_reachable"],
                ["has_raw_material"], success_rate=0.85)
    et.register("refine", ["has_raw_material", "has_furnace", "has_fuel"],
                ["refined_material"], success_rate=0.75)
    et.register("assemble", ["refined_material", "has_component"],
                ["crafted_tool"], success_rate=0.9)

    regressor = GoalRegressor(et)

    # 回归测试：从空状态到 crafted_tool
    current_state = {"has_pickaxe": True, "vein_visible": True,
                     "position_reachable": True}
    plan = regressor.regress("crafted_tool", current_state)

    # 因为缺少前提（has_raw_material, has_furnace, has_fuel, refined_material, has_component）
    # 所以计划应该不可达（或者部分可达）
    # 但 extract 的前提全满足 -> has_raw_material
    # refine 的前提不全（缺 has_furnace, has_fuel）
    # assemble 的前提不全（缺 has_component, refined_material）
    # 所以计划应该不可达
    assert plan is None, "Should be None (preconditions not satisfied)"
    print("  [PASS] GoalRegressor regress — unreachable (missing preconditions)")

    # 富裕状态
    full_state = {
        "has_pickaxe": True, "vein_visible": True, "position_reachable": True,
        "has_furnace": True, "has_fuel": True,
        "has_component": True,
    }
    plan2 = regressor.regress("crafted_tool", full_state)
    assert plan2 is not None, "Should be reachable"
    assert len(plan2.action_sequence) > 0
    assert plan2.overall_success_rate > 0
    print(f"  [PASS] GoalRegressor regress — reachable: "
          f"actions={plan2.action_sequence}, rate={plan2.overall_success_rate:.4f}")

    # 置信度传播检查
    assert len(plan2.confidence_chain) > 0
    last_conf = plan2.confidence_chain[-1]
    assert "confidence" in last_conf
    print(f"  [PASS] GoalRegressor confidence propagation: last={last_conf['confidence']:.4f}")

    # 成功率沿链传播
    assert plan2.overall_success_rate <= 1.0
    print(f"  [PASS] GoalRegressor overall_success_rate={plan2.overall_success_rate:.4f}")

    # 环检测
    et.register("cycle_a", ["has_cycle_b"], ["has_cycle_a"], success_rate=0.5)
    et.register("cycle_b", ["has_cycle_a"], ["has_cycle_b"], success_rate=0.5)
    cycle_plan = regressor.regress("has_cycle_a", {"nothing": True})
    assert cycle_plan is None, "Cycle should return None"
    print("  [PASS] GoalRegressor cycle detection")

    # 递归限深
    deep_et = EffectTable()
    for i in range(20):
        deep_et.register(f"step_{i}", [f"need_step_{i+1}"], [f"step_{i}_done"], success_rate=0.5)
    deep_et.register(f"step_19", [], [f"step_19_done"], success_rate=0.5)
    deep_r = GoalRegressor(deep_et)
    deep_plan = deep_r.regress("step_0_done", {})
    # 深度超 16 应返回 None
    assert deep_plan is None, "Deep chain (>16) should fail"
    print("  [PASS] GoalRegressor depth limit (<=16)")

    # 多步 BFS 搜索
    bfs_plan = regressor.multi_step_search("crafted_tool", full_state)
    assert bfs_plan is not None
    print(f"  [PASS] GoalRegressor multi_step_search: {bfs_plan.action_sequence}")

    # 空状态 BFS
    bfs_empty = regressor.multi_step_search("crafted_tool", {})
    assert bfs_empty is None
    print("  [PASS] GoalRegressor multi_step_search unreachable")

    # 统计
    stats = regressor.get_stats()
    assert "effect_table" in stats
    print("  [PASS] GoalRegressor get_stats")

    print("  [PASS] GoalRegressor 全部")
    return True


def _test_planner_long_integration():
    """长程规划器整合测试"""
    print("\n[TEST] planner_long.py — PlannerLong integration")
    planner = PlannerLong()

    # 注册工具制造链
    planner.effect_table.register(
        "extract", ["has_pickaxe", "vein_visible", "position_reachable"],
        ["has_raw_material"], success_rate=0.85)
    planner.effect_table.register(
        "refine", ["has_raw_material", "has_furnace", "has_fuel"],
        ["refined_material"], success_rate=0.75)
    planner.effect_table.register(
        "assemble", ["refined_material", "has_component"],
        ["crafted_tool"], success_rate=0.9)

    # 设置长程目标
    assert planner.set_long_term_goal("crafted_tool", "Craft a tool")
    print("  [PASS] PlannerLong set_long_term_goal")

    # 栈快照
    snap = planner.get_goal_stack_snapshot()
    assert len(snap) == 1
    assert snap[0]["goal_id"] == "crafted_tool"
    print("  [PASS] PlannerLong goal stack snapshot")

    # 分解（富裕状态）
    full_state = {
        "has_pickaxe": True, "vein_visible": True, "position_reachable": True,
        "has_furnace": True, "has_fuel": True, "has_component": True,
    }
    plan = planner.decompose(full_state)
    assert plan is not None
    assert len(plan.action_sequence) >= 3  # extract -> refine -> assemble
    print(f"  [PASS] PlannerLong decompose: {plan.action_sequence}")

    # 计划快照
    psnap = planner.get_plan_snapshot()
    assert psnap is not None
    assert "action_sequence" in psnap
    print("  [PASS] PlannerLong get_plan_snapshot")

    # 报告成功
    status = planner.report_action_result("crafted_tool", success=True)
    assert status == "continue"
    print("  [PASS] PlannerLong report_action_result success")

    # 统计
    stats = planner.get_stats()
    assert stats["plans_generated"] >= 1
    print("  [PASS] PlannerLong get_stats")

    # 清空
    planner.clear()
    assert planner.current_plan is None
    print("  [PASS] PlannerLong clear")

    # 空栈分解
    empty_plan = planner.decompose(full_state)
    assert empty_plan is None
    print("  [PASS] PlannerLong decompose (empty stack)")

    print("  [PASS] PlannerLong 全部")
    return True


def run_all_tests():
    """运行全部自测"""
    print("=" * 60)
    print("planner_long.py -- Self Tests")
    print("=" * 60)

    tests = [
        ("EffectTable", _test_planner_long_effect_table),
        ("GoalStack", _test_planner_long_goal_stack),
        ("GoalRegressor", _test_planner_long_goal_regressor),
        ("Integration", _test_planner_long_integration),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nResult: {passed}/{len(tests)} passed")
    return passed == len(tests)


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)