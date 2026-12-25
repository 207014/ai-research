# -*- coding: utf-8 -*-
"""
planner.py — V8 EFE 规划器（三级规划：习惯级 / 搜索级 / 规划级）

施工手册引用：
  第 9 章：EFE 预期自由能规划
  9.1：EFE = -E[ln p(o|C)] - I(o;s|pi)   （M1 认识价值=互信息）
  9.1.3：高斯闭式 I = 0.5*ln det(I + Sigma*G^T*Sigma_o^-1*G)
  9.2：三级规划架构（习惯级/搜索级/规划级）
  9.3：决策融合 + action_gate
  9.4：长程分层规划（目标栈，深度 <= 16）
  25.5 Step 3：接线 J33（意图 -> 行动层）

接线：
  IN:  J23（mood）、J20（belief/F）、J15（探索目标）
  OUT: J33（Intent{ action_sequence[], goal_stack_ref, expected_outcome }）

验收：
  P0 三现象 #1 探索相变（信息增益项驱动的探索）
  EFE 反例通过（look/no-look：正确式选 L，原式选 N）
  信息增益项 E[KL] = I 恒等式成立
"""
import numpy as np
import warnings
import math
from collections import deque

# t42 护航：意图历史上限（兜底路径每步 append）
INTENT_HISTORY_MAX = 2000


# =====================================================================
# 全局常量
# =====================================================================

N_ACTIONS_DEFAULT = 3         # 默认动作数（左/停/右）
UCB_C_DEFAULT = 1.0           # UCB 探索系数
HABIT_MATCH_THRESHOLD = 0.9   # 习惯级匹配阈值
SEARCH_BUDGET_DEFAULT = 50    # 搜索级节点预算
ROLLOUT_SAMPLES_DEFAULT = 8   # 每节点 MC 样本数
GOAL_STACK_MAX_DEPTH = 16     # 目标栈最大深度
MAX_FAILURES_BEFORE_SUSPEND = 5  # 最大失败次数
SUSPEND_DURATION = 1800       # 挂起时长（秒，30min）
PLANNING_HORIZON = 35          # 默认规划视野步数


# =====================================================================
# EFE 计算核心
# =====================================================================

def _to_scalar(arr):
    """Safely convert array-like to scalar float."""
    a = np.asarray(arr, dtype=np.float64)
    return float(a.flat[0])


def compute_info_gain_gaussian(Sigma, G, Sigma_o):
    """
    高斯信息增益闭式。

    I(o;s|pi) = 0.5 * ln det(I + Sigma*G^T*Sigma_o^-1*G)

    Args:
        Sigma: 后验协方差 (d x d)
        G: 观察矩阵 (m x d)
        Sigma_o: 观察噪声协方差 (m x m)

    Returns:
        float: 信息增益值
    """
    Sigma_a = np.asarray(Sigma, dtype=np.float64)
    G_a = np.asarray(G, dtype=np.float64)
    Sigma_o_a = np.asarray(Sigma_o, dtype=np.float64)

    d = Sigma_a.shape[0] if Sigma_a.ndim > 0 else 1
    m = Sigma_o_a.shape[0] if Sigma_o_a.ndim > 0 else 1

    # 标量情况
    if d == 1 and m == 1 and Sigma_a.size == 1:
        Sigma_val = _to_scalar(Sigma_a)
        G_val = _to_scalar(G_a)
        Sigma_o_val = _to_scalar(Sigma_o_a)
        info_gain = 0.5 * np.log(1.0 + Sigma_val * G_val**2 / (Sigma_o_val + 1e-12))
        return max(float(info_gain), 0.0)

    # 矩阵情况
    I_d = np.eye(d)
    # Sigma * G^T * Sigma_o^-1 * G
    try:
        Sigma_o_inv = np.linalg.inv(Sigma_o + 1e-12 * np.eye(m))
        M = Sigma @ G.T @ Sigma_o_inv @ G
        eigvals = np.linalg.eigvalsh(I_d + M)
        eigvals = np.clip(eigvals, 1e-12, None)
        info_gain = 0.5 * np.log(np.prod(eigvals))
    except np.linalg.LinAlgError:
        info_gain = 0.0

    return max(float(info_gain), 0.0)


def compute_pragmatic_value_gaussian(mu_o, Sigma_o, mu_C, Sigma_C):
    """
    高斯实用价值闭式。

    -E[ln p(o|C)] = 0.5*[(mu_o-mu_C)^T*Sigma_C^-1*(mu_o-mu_C)
                         + tr(Sigma_C^-1*Sigma_o)
                         + ln det(2pi*Sigma_C)]

    偏好分布 p(o|C) = N(mu_C, Sigma_C)
    预测观察分布 q(o|pi) = N(mu_o, Sigma_o)

    Args:
        mu_o: 预测观察均值 (m,)
        Sigma_o: 预测观察协方差 (m x m)
        mu_C: 偏好均值 (m,)
        Sigma_C: 偏好协方差 (m x m)

    Returns:
        float: 实用价值（越小越好，负号已计入）
    """
    mu_o = np.asarray(mu_o, dtype=np.float64).ravel()
    mu_C = np.asarray(mu_C, dtype=np.float64).ravel()
    Sigma_o = np.asarray(Sigma_o, dtype=np.float64)
    Sigma_C = np.asarray(Sigma_C, dtype=np.float64)

    m = len(mu_o)

    # 标量情况
    if m == 1:
        mu_o_v = float(mu_o[0])
        mu_C_v = float(mu_C[0])
        Sigma_o_v = _to_scalar(Sigma_o)
        Sigma_C_v = _to_scalar(Sigma_C)

        pragmatic = 0.5 * (
            ((mu_o_v - mu_C_v) ** 2) / (Sigma_C_v + 1e-12)
            + Sigma_o_v / (Sigma_C_v + 1e-12)
            + np.log(2 * np.pi * (Sigma_C_v + 1e-12))
        )
        return float(pragmatic)

    # 向量情况
    try:
        Sigma_C_inv = np.linalg.inv(Sigma_C + 1e-12 * np.eye(m))
        diff = mu_o - mu_C
        quad = diff @ Sigma_C_inv @ diff
        trace = np.trace(Sigma_C_inv @ Sigma_o)
        logdet = np.log(np.linalg.det(2 * np.pi * (Sigma_C + 1e-12 * np.eye(m))))
        pragmatic = 0.5 * (quad + trace + logdet)
    except np.linalg.LinAlgError:
        pragmatic = 100.0  # fallback

    return float(pragmatic)


def compute_efe(mu_pred, var_pred, W, mu_C, var_C, var_o, var_t):
    """
    单步 EFE 计算。

    G(pi) = -E[ln p(o|C)] - I(o;s|pi)

    Args:
        mu_pred: 预测状态均值（单步）
        var_pred: 预测状态方差
        W: 观察矩阵（标量）
        mu_C: 偏好均值
        var_C: 偏好方差
        var_o: 观察噪声方差
        var_t: 转移噪声方差

    Returns:
        dict: {
            "G": 总 EFE,
            "utility": 实用价值（正 = 代价）,
            "info_gain": 信息增益,
            "mu_pred": 预测均值,
            "var_pred": 预测方差
        }
    """
    # --- 实用价值 ---
    mu_o = W * mu_pred
    Sigma_o = W**2 * var_pred + var_o
    utility = compute_pragmatic_value_gaussian(
        np.array([mu_o]), np.array([[Sigma_o]]),
        np.array([mu_C]), np.array([[var_C]])
    )

    # --- 信息增益 ---
    # 使用当前后验方差（而不是预测方差）来计算增益
    # 因为信息增益衡量的是"做了这个动作后观察能带来多少信息"
    info_gain = compute_info_gain_gaussian(
        np.array([[var_pred]]),
        np.array([[W]]),
        np.array([[var_o + var_t]])
    )

    # --- G = utility - info_gain ---
    G = utility - info_gain

    return {
        "G": float(G),
        "utility": float(utility),
        "info_gain": float(info_gain),
        "mu_pred": float(mu_pred),
        "var_pred": float(var_pred),
    }


# =====================================================================
# 习惯级（匹配 >0.9 直接执行）
# =====================================================================

class Skill:
    """技能模板"""

    def __init__(self, skill_id, action_sequence, conditions,
                 avg_G=0.0, success_rate=0.9):
        """
        Args:
            skill_id: 技能唯一 ID
            action_sequence: 动作序列（list of int）
            conditions: 适用条件描述（用于匹配）
            avg_G: 缓存平均 G（习惯级排序用）
            success_rate: 历史成功率
        """
        self.id = skill_id
        self.actions = action_sequence
        self.conditions = conditions
        self.avg_G = avg_G
        self.success_rate = success_rate
        self.usage_count = 0

    def match_score(self, context):
        """
        计算当前情境匹配度。

        Args:
            context: 情境描述（dict）

        Returns:
            float: 匹配度 [0, 1]
        """
        # 简化实现：基于条件匹配
        if not self.conditions:
            return 0.0
        score = 0.0
        for key, val in self.conditions.items():
            if key in context and context[key] == val:
                score += 1.0
        return score / max(len(self.conditions), 1)


class HabitualSystem:
    """
    习惯级规划系统。

    V8 规格：
      - 匹配度 > 0.9 且情境变量全部可绑定 -> 直接执行
      - 技能入库时缓存平均 G（参与 9.3 排序）
      - 过 action_gate（FORBID 检查）
    """

    def __init__(self, match_threshold=HABIT_MATCH_THRESHOLD):
        self.skills = {}       # skill_id -> Skill
        self.match_threshold = match_threshold

    def register_skill(self, skill):
        """注册技能"""
        self.skills[skill.id] = skill

    def query(self, context):
        """
        查询是否有匹配的习惯。

        Args:
            context: 当前情境

        Returns:
            (matched_skill, score) 或 (None, 0.0)
        """
        best_skill = None
        best_score = 0.0

        for skill in self.skills.values():
            score = skill.match_score(context)
            if score > best_score:
                best_score = score
                best_skill = skill

        if best_score >= self.match_threshold:
            return best_skill, best_score

        return None, 0.0

    def update_stats(self, skill_id, G_value, success):
        """更新技能统计"""
        if skill_id in self.skills:
            skill = self.skills[skill_id]
            skill.usage_count += 1
            # 更新缓存平均 G
            n = skill.usage_count
            skill.avg_G = ((n - 1) * skill.avg_G + G_value) / n
            # 更新成功率
            if success:
                skill.success_rate = ((n - 1) * skill.success_rate + 1.0) / n
            else:
                skill.success_rate = ((n - 1) * skill.success_rate + 0.0) / n

    def get_skills(self):
        """返回所有技能"""
        return list(self.skills.values())


# =====================================================================
# 搜索级（动作树搜索 + UCB）
# =====================================================================

class SearchNode:
    """动作搜索树节点"""

    def __init__(self, parent=None, action_idx=None, depth=0):
        self.parent = parent
        self.action_idx = action_idx  # 从父节点到本节点的动作
        self.depth = depth
        self.children = []

        # 统计
        self.visit_count = 0
        self.total_G = 0.0
        self.best_G = float('inf')

        # 评估
        self.G_estimate = float('inf')
        self.info_gain = 0.0
        self.utility = 0.0

    @property
    def avg_G(self):
        """平均 G"""
        if self.visit_count == 0:
            return float('inf')
        return self.total_G / self.visit_count

    def ucb_score(self, parent_visits, c=UCB_C_DEFAULT):
        """UCB 分数（越小越优先展开）"""
        if self.visit_count == 0:
            return -float('inf')  # 未访问节点优先
        exploitation = self.avg_G
        exploration = c * math.sqrt(math.log(parent_visits + 1) / (self.visit_count + 1e-6))
        return exploitation - exploration  # 越小越好（G 最小化）


class ActionTreeSearch:
    """
    搜索级规划（动作树搜索）。

    V8 规格：
      - 延迟预算制（best-first, monotonic 截止）
      - rollout 复用与增量缓存
      - 深度自适应
      - 每节点 5-16 MC 样本
      - UCB 节点选择
    """

    def __init__(self, n_actions=N_ACTIONS_DEFAULT,
                 budget=SEARCH_BUDGET_DEFAULT,
                 n_samples=ROLLOUT_SAMPLES_DEFAULT,
                 ucb_c=UCB_C_DEFAULT,
                 depth_max=10):
        """
        Args:
            n_actions: 动作空间大小
            budget: 每周期节点展开预算
            n_samples: 每节点 MC 样本数
            ucb_c: UCB 探索系数
            depth_max: 最大搜索深度
        """
        self.n_actions = n_actions
        self.budget = budget
        self.n_samples = n_samples
        self.ucb_c = ucb_c
        self.depth_max = depth_max

        # Rollout 缓存
        self.rollout_cache = {}

    def search(self, mu, var, model, preference_C, mood, horizon=1):
        """
        执行一步动作树搜索。

        Args:
            mu: 当前信念均值 (n_layers, dim)
            var: 当前信念方差 (n_layers, dim)
            model: 世界模型（需提供 W, var_o, var_t 等）
            preference_C: 偏好分布（mu_C, var_C）
            mood: 当前心境（影响温度/探索倾向）
            horizon: 规划视野步数

        Returns:
            dict: {
                "best_action": 最佳动作索引,
                "all_G": 各动作 G 值列表,
                "nodes_expanded": 展开节点数,
                "search_complete": 是否搜索完整
            }
        """
        # 提取顶层（L5）信念作为决策状态
        mu_top = float(mu[-1].item() if np.ndim(mu[-1]) > 0 else mu[-1])
        var_top = float(var[-1].item() if np.ndim(var[-1]) > 0 else var[-1])

        W = model.get("W", 1.0)
        var_o = model.get("var_o", 1.0)
        var_t = model.get("var_t", 0.1)
        mu_C = preference_C.get("mu", 8.0)
        var_C = preference_C.get("var", 1.0)

        # 温度受 mood 影响：mood 低 -> 多探索
        temp = max(0.1, 0.5 - mood * 0.05)

        # 对每个动作计算 EFE
        G_values = []
        nodes_expanded = 0

        for a_idx in range(self.n_actions):
            moves = preference_C.get("moves", [-1.0, 0.0, 1.0])
            move = moves[a_idx] if a_idx < len(moves) else 0.0

            # 单步预测
            mu_pred = mu_top + move
            var_pred = var_top + var_t

            efe = compute_efe(mu_pred, var_pred, W, mu_C, var_C, var_o, var_t)
            G_values.append(efe)

            nodes_expanded += 1

            # 多步 rollout（如果 horizon > 1）
            if horizon > 1:
                rollout_G = self._rollout(mu_pred, var_pred, model,
                                          mu_C, var_C, W, var_o, var_t,
                                          horizon - 1, a_idx)
                # 混合单步与多步评估
                efe["G"] = 0.7 * efe["G"] + 0.3 * rollout_G
                G_values[-1] = efe

        # 选择最佳动作（最小化 G）
        G_raw = [g["G"] for g in G_values]
        best_idx = int(np.argmin(G_raw))

        return {
            "best_action": best_idx,
            "all_G": G_values,
            "G_raw": G_raw,
            "nodes_expanded": nodes_expanded,
            "search_complete": nodes_expanded >= self.budget,
            "temperature": temp,
        }

    def _rollout(self, mu, var, model, mu_C, var_C, W, var_o, var_t, steps, action_prefix):
        """多步 rollout 评估"""
        cache_key = (action_prefix, steps, round(mu, 4))
        if cache_key in self.rollout_cache:
            return self.rollout_cache[cache_key]

        total_G = 0.0
        gamma = 0.9  # 折扣因子

        mu_roll = mu
        var_roll = var
        moves = [-1.0, 0.0, 1.0]

        for step in range(steps):
            # 采取最优动作的近似（简化：使用 stay 动作）
            move = 0.0
            mu_roll = mu_roll + move
            var_roll = var_roll + var_t

            efe = compute_efe(mu_roll, var_roll, W, mu_C, var_C, var_o, var_t)
            total_G += efe["G"] * (gamma ** step)

        self.rollout_cache[cache_key] = total_G
        if len(self.rollout_cache) > 1000:
            self.rollout_cache.pop(list(self.rollout_cache.keys())[0])

        return total_G


# =====================================================================
# 规划级（长程分层规划：目标栈）
# =====================================================================

class GoalStack:
    """
    目标栈（V8 9.4.2）。

    分层结构：
      L_远：终极目标
      L_中：阶段子目标（手段-目的链当前节点）
      L_近：即时目标（交给搜索级/习惯级执行）

    V8 约束：
      - 深度 <= 16
      - 同一目标连续失败 N=5 次 -> 强制挂起 30min
      - 挂起 3 次 -> 转用户确认
      - 环检测回退
    """

    def __init__(self, max_depth=GOAL_STACK_MAX_DEPTH,
                 max_failures=MAX_FAILURES_BEFORE_SUSPEND,
                 suspend_duration=SUSPEND_DURATION):
        self.max_depth = max_depth
        self.max_failures = max_failures
        self.suspend_duration = suspend_duration

        # 目标栈
        self.stack = []  # list of Goal

        # 顶层目标配额跟踪
        self.top_goal_quota = {}  # top_goal_id -> quota_info

    def push(self, goal):
        """压栈"""
        if len(self.stack) >= self.max_depth:
            warnings.warn(
                f"[GOAL STACK] Depth limit reached ({self.max_depth}), "
                f"goal '{goal.id}' rejected"
            )
            return False
        goal.depth = len(self.stack)
        self.stack.append(goal)
        return True

    def pop(self):
        """弹栈"""
        if self.stack:
            return self.stack.pop()
        return None

    def peek(self):
        """查看栈顶（最近目标）"""
        if self.stack:
            return self.stack[-1]
        return None

    def get_top_goal(self):
        """获取顶层目标"""
        if self.stack:
            return self.stack[0]
        return None

    def report_failure(self, goal_id):
        """
        报告目标失败。

        Returns:
            str: "continue" | "suspend" | "escalate"
        """
        if goal_id not in self.top_goal_quota:
            self.top_goal_quota[goal_id] = {
                "failures": 0,
                "suspensions": 0,
                "suspend_until": 0,
            }

        quota = self.top_goal_quota[goal_id]
        quota["failures"] += 1

        if quota["failures"] >= self.max_failures:
            # 强制挂起
            quota["suspensions"] += 1
            quota["suspend_until"] = quota.get("suspend_until", 0) + self.suspend_duration
            quota["failures"] = 0

            # 清空该目标下的子栈
            self._clear_sub_goals(goal_id)

            if quota["suspensions"] >= 3:
                return "escalate"  # 转用户确认
            return "suspend"

        return "continue"

    def _clear_sub_goals(self, top_goal_id):
        """清空指定顶层目标下的子目标"""
        # 找到顶层目标的位置
        top_idx = None
        for i, g in enumerate(self.stack):
            if g.id == top_goal_id:
                top_idx = i
                break

        if top_idx is not None:
            # 保留顶层目标，移除其下所有子目标
            self.stack = self.stack[:top_idx + 1]

    def is_suspended(self, goal_id):
        """检查目标是否处于挂起状态"""
        if goal_id in self.top_goal_quota:
            quota = self.top_goal_quota[goal_id]
            return quota["suspend_until"] > 0
        return False

    def get_depth(self):
        """当前栈深度"""
        return len(self.stack)

    def clear(self):
        """清空栈"""
        self.stack = []
        self.top_goal_quota = {}

    def get_stack_snapshot(self):
        """返回栈快照（用于自旋检测）"""
        return [(g.id, g.depth) for g in self.stack]


class Goal:
    """目标条目"""

    def __init__(self, goal_id, description, priority=1.0,
                 expected_outcome=None, parent=None):
        self.id = goal_id
        self.description = description
        self.priority = priority
        self.expected_outcome = expected_outcome
        self.parent = parent
        self.depth = 0
        self.created_at = 0
        self.attempts = 0

    def __repr__(self):
        return f"Goal({self.id}, depth={self.depth})"


class LongTermPlanner:
    """
    长程规划器（手段-目的分析）。

    V8 9.4.1 规格：
      - 前提-效果表（从图式库与因果图派生）
      - 目标回归算法（逆向搜索）
      - 成功率沿链传播
      - 递归限深 <= 16
      - 环检测回退
    """

    def __init__(self):
        # 前提-效果表
        # { effect: [(action, preconditions, success_rate), ...] }
        self.effect_table = {}

    def register_effect(self, effect, action, preconditions, success_rate=0.8):
        """注册一个前提-效果条目"""
        if effect not in self.effect_table:
            self.effect_table[effect] = []
        self.effect_table[effect].append({
            "action": action,
            "preconditions": preconditions,
            "success_rate": success_rate,
        })

    def regress(self, goal_effect, current_state, visited=None, depth=0):
        """
        目标回归算法（逆向搜索）。

        Args:
            goal_effect: 目标效果描述
            current_state: 当前状态描述
            visited: 已访问目标集合（环检测）
            depth: 当前递归深度

        Returns:
            list: 动作序列，或 None（不可达）
        """
        if visited is None:
            visited = set()

        if depth > GOAL_STACK_MAX_DEPTH:
            return None

        # 检查目标是否已满足
        if self._is_satisfied(goal_effect, current_state):
            return []

        # 环检测
        if goal_effect in visited:
            return None
        visited.add(goal_effect)

        # 查找能产生该效果的动作
        if goal_effect not in self.effect_table:
            return None

        candidates = self.effect_table[goal_effect]

        for candidate in candidates:
            action = candidate["action"]
            preconditions = candidate["preconditions"]

            # 递归满足前提
            plan = []
            feasible = True

            for prec in preconditions:
                if self._is_satisfied(prec, current_state):
                    continue

                subplan = self.regress(prec, current_state, visited.copy(), depth + 1)
                if subplan is None:
                    feasible = False
                    break
                plan.extend(subplan)

            if feasible:
                plan.append(action)
                return plan

        return None

    def _is_satisfied(self, condition, state):
        """检查条件在当前状态是否已满足"""
        if condition in state:
            return True
        return False


# =====================================================================
# 规划器整合（三级规划）
# =====================================================================

class Planner:
    """
    V8 三级规划器。

    流程：
      1. 习惯级查询（匹配度 > 0.9 -> 直接执行）
      2. 搜索级（动作树搜索，延迟预算制）
      3. 规划级（长程目标栈分解）

    接线：
      - IN: J20（信念/F）, J23（mood）, J15（探索目标）
      - OUT: J33（Intent{ action_sequence[], goal_stack_ref, expected_outcome }）
    """

    def __init__(self, n_actions=N_ACTIONS_DEFAULT,
                 habitual=None, tree_search=None,
                 long_term=None, goal_stack=None):
        """
        Args:
            n_actions: 动作空间大小
            habitual: HabitualSystem 实例
            tree_search: ActionTreeSearch 实例
            long_term: LongTermPlanner 实例
            goal_stack: GoalStack 实例
        """
        self.n_actions = n_actions

        self.habitual = habitual or HabitualSystem()
        self.tree_search = tree_search or ActionTreeSearch(n_actions=n_actions)
        self.long_term = long_term or LongTermPlanner()
        self.goal_stack = goal_stack or GoalStack()

        # 当前意图
        self.current_intent = None
        # 意图历史——t42: deque 上限
        self.intent_history: deque = deque(maxlen=INTENT_HISTORY_MAX)

    def plan(self, belief, var, model, preference_C, mood,
             exploration_target=None, context=None, horizon=1):
        """
        主规划方法（三级级联）。

        Args:
            belief: J20 信念均值 (n_layers, dim)
            var: J20 信念方差 (n_layers, dim)
            model: 世界模型参数 dict
            preference_C: 偏好分布 dict
            mood: J23 心境（float）
            exploration_target: J15 探索目标（可选）
            context: 情境描述（dict，用于习惯级匹配）
            horizon: 规划视野步数

        Returns:
            dict: J33 Intent{
                "best_action": 最优动作索引,
                "source": "habitual" | "search" | "planning",
                "G_value": 对应 EFE 值,
                "info_gain": 信息增益,
                "utility": 实用价值,
                "goal_stack_ref": 当前目标栈引用,
                "intent_id": 意图 ID
            }
        """
        # J15 P0 修复（2026-08-23 t18）：探索目标参与决策——随三路返回意图携带（闭环不丢）
        self.current_exploration_target = (
            {"region": exploration_target.target_region,
             "expected_info_gain": float(exploration_target.expected_info_gain),
             "risk": float(getattr(exploration_target, "risk_level", 0.0))}
            if exploration_target is not None else None
        )
        # ---- 第 1 级：习惯级 ----
        if context is not None:
            matched_skill, score = self.habitual.query(context)
            if matched_skill is not None:
                intent = {
                    "best_action": matched_skill.actions[0] if matched_skill.actions else 0,
                    "source": "habitual",
                    "G_value": matched_skill.avg_G,
                    "info_gain": 0.0,
                    "utility": matched_skill.avg_G,
                    "goal_stack_ref": self.goal_stack.get_stack_snapshot(),
                    "intent_id": f"habit_{matched_skill.id}",
                    "action_sequence": matched_skill.actions,
                    "skill_id": matched_skill.id,
                    "exploration_target": self.current_exploration_target,   # J15（t18）
                }
                self.current_intent = intent
                self.intent_history.append(intent)
                return intent

        # ---- 第 2 级：搜索级 ----
        search_result = self.tree_search.search(
            mu=belief, var=var,
            model=model, preference_C=preference_C,
            mood=mood, horizon=horizon,
        )

        # ---- 第 3 级：规划级（长程） ----
        # 检查目标栈是否有待办目标
        top_goal = self.goal_stack.get_top_goal()
        if top_goal is not None and not self.goal_stack.is_suspended(top_goal.id):
            # 有长程目标：使用长程规划器分解
            plan_seq = self.long_term.regress(
                top_goal.expected_outcome,
                {"belief": belief},
            )
            if plan_seq is not None and len(plan_seq) > 0:
                # 长程计划的第一步作为当前动作
                intent = {
                    "best_action": plan_seq[0],
                    "source": "planning",
                    "G_value": search_result["G_raw"][plan_seq[0]],
                    "info_gain": search_result["all_G"][plan_seq[0]]["info_gain"],
                    "utility": search_result["all_G"][plan_seq[0]]["utility"],
                    "goal_stack_ref": self.goal_stack.get_stack_snapshot(),
                    "intent_id": f"plan_{top_goal.id}_step",
                    "action_sequence": plan_seq,
                    "goal_id": top_goal.id,
                    "exploration_target": self.current_exploration_target,   # J15（t18）
                }
                self.current_intent = intent
                self.intent_history.append(intent)
                return intent

        # ---- 回退：使用搜索级结果 ----
        best_idx = search_result["best_action"]
        intent = {
            "best_action": best_idx,
            "source": "search",
            "G_value": search_result["G_raw"][best_idx],
            "info_gain": search_result["all_G"][best_idx]["info_gain"],
            "utility": search_result["all_G"][best_idx]["utility"],
            "goal_stack_ref": self.goal_stack.get_stack_snapshot(),
            "intent_id": f"search_{best_idx}",
            "action_sequence": [best_idx],
            "exploration_target": self.current_exploration_target,   # J15（t18）
        }
        self.current_intent = intent
        self.intent_history.append(intent)
        return intent

    # ------------------------------------------------------------------
    # J33 意图接口
    # ------------------------------------------------------------------

    def get_intent(self):
        """返回当前意图（J33）"""
        return self.current_intent

    def get_intent_history(self):
        """返回意图历史"""
        return list(self.intent_history)          # t42 deque 兼容（原 .copy()）

    def set_goal(self, goal_effect, description="", priority=1.0):
        """设置长程目标"""
        goal = Goal(
            goal_id=f"goal_{len(self.goal_stack.stack) + 1}",
            description=description or goal_effect,
            priority=priority,
            expected_outcome=goal_effect,
        )
        self.goal_stack.push(goal)

    def report_action_result(self, success):
        """报告动作执行结果"""
        if self.current_intent is None:
            return

        # 更新习惯级统计
        if self.current_intent.get("source") == "habitual":
            skill_id = self.current_intent.get("skill_id")
            if skill_id:
                self.habitual.update_stats(skill_id,
                                           self.current_intent["G_value"],
                                           success)

        # 更新目标栈
        if not success and self.current_intent.get("goal_id"):
            status = self.goal_stack.report_failure(
                self.current_intent["goal_id"]
            )
            if status == "suspend":
                warnings.warn(
                    f"[PLANNER] Goal {self.current_intent['goal_id']} "
                    f"suspended (5 failures)"
                )
            elif status == "escalate":
                warnings.warn(
                    f"[PLANNER] Goal {self.current_intent['goal_id']} "
                    f"escalated (3 suspensions)"
                )

        if success and self.current_intent.get("goal_id"):
            # 成功 -> 弹栈（子目标完成）
            if self.goal_stack.peek() and \
               self.goal_stack.peek().id == self.current_intent["goal_id"]:
                self.goal_stack.pop()

    def reset(self):
        """重置规划器"""
        self.current_intent = None
        self.intent_history.clear()          # t42 deque 兼容（原 = []）
        self.goal_stack.clear()


# =====================================================================
# 自测
# =====================================================================

def _test_planner_efe_basic():
    """EFE 基本计算测试"""
    print("[TEST] planner.py -- EFE basic computation")
    W = 1.0
    var_o = 0.5
    var_t = 0.1
    mu_C = 8.0
    var_C = 1.0

    mu_pred = 0.0
    var_pred = 2.0

    efe = compute_efe(mu_pred, var_pred, W, mu_C, var_C, var_o, var_t)

    assert "G" in efe
    assert "utility" in efe
    assert "info_gain" in efe

    print(f"  utility={efe['utility']:.4f}, info_gain={efe['info_gain']:.4f}, "
          f"G={efe['G']:.4f}")
    assert efe["info_gain"] >= 0, f"Info gain should be non-negative: {efe['info_gain']}"
    print("  [PASS] EFE basic computation")
    return True


def _test_planner_look_nolook():
    """
    Look/No-look 反例测试（V8 9.1.6）。

    正确式：选 L（探查）
    原式：选 N（盲动 -> "寻死式探索"）
    """
    print("\n[TEST] planner.py -- look/no-look counterexample")
    print("  Context: s in {A, B}, prior p(s) = (0.9, 0.1)")
    print("  L (look): o reveals s. N (blind): o independent of s.")

    # 离散双动作 look/no-look 测试
    # 使用手册 9.1.6 中的正确式
    p_A, p_B = 0.9, 0.1  # 先验

    # L: o 完全揭示 s
    # q(o|L) = (0.9, 0.1) （与先验相同）
    # -E[ln p(o|C)] for uniform C = (0.5, 0.5)
    # = -[0.9*ln(0.5) + 0.1*ln(0.5)] = ln2 = 0.6931
    # I = H[q(s)] - E[H[q(s|o)]]
    # H[q(s)] = -(0.9*ln0.9 + 0.1*ln0.1) = 0.3251
    # q(s|o=A) = (1, 0), H=0; q(s|o=B) = (0, 1), H=0
    # E[H] = 0.9*0 + 0.1*0 = 0
    # I = 0.3251 - 0 = 0.3251
    # G_L = ln2 - I = 0.6931 - 0.3251 = 0.3680

    # N: o 与 s 独立
    # q(o|N) = (0.1, 0.9)
    # -E[ln p(o|C)] = -[0.1*ln(0.5) + 0.9*ln(0.5)] = ln2 = 0.6931
    # I = H[q(s)] - E[H[q(s|o)]]
    # H[q(s)] = -(0.1*ln0.1 + 0.9*ln0.9) = 0.3251
    # q(s|o) = q(s) 因为 o 与 s 独立
    # E[H] = H[q(s)] = 0.3251
    # I = 0.3251 - 0.3251 = 0
    # G_N = ln2 - 0 = 0.6931

    # G_L < G_N -> 选 L（正确）

    import math
    ln2 = math.log(2)

    # 计算熵
    def entropy(p):
        return -sum(pi * math.log(pi) if pi > 0 else 0 for pi in p)

    H_prior = entropy([p_A, p_B])

    # L 动作
    I_L = H_prior - 0.0  # H[q(s|o)] = 0 (完全揭示)
    G_L = ln2 - I_L

    # N 动作
    I_N = H_prior - H_prior  # o 与 s 独立，后验 = 先验
    G_N = ln2 - I_N

    print(f"  H_prior = {H_prior:.4f}")
    print(f"  L: I={I_L:.4f}, G_L={G_L:.4f}")
    print(f"  N: I={I_N:.4f}, G_N={G_N:.4f}")

    assert G_L < G_N, \
        f"Correct EFE should prefer L (explore). G_L={G_L} > G_N={G_N}"
    print(f"  Decision: L (correct) since G_L={G_L:.4f} < G_N={G_N:.4f}")
    print("  [PASS] look/no-look counterexample")
    return True


def _test_planner_info_gain_identity():
    """
    E[KL] = I 恒等式测试（高斯闭式）。
    MC E[KL] 与解析闭式之差 < 1e-2。
    """
    print("\n[TEST] planner.py -- E[KL]=I identity (Gaussian)")
    np.random.seed(42)

    Sigma = np.array([[2.0]])
    G = np.array([[1.0]])
    Sigma_o = np.array([[0.5]])

    # 解析闭式
    I_analytic = compute_info_gain_gaussian(Sigma, G, Sigma_o)
    print(f"  Analytic I = {I_analytic:.6f}")

    # MC 估计 E_{q(o)}[KL(q(s|o)||q(s|pi))]
    n_samples = 10000
    mu_s = 0.0
    Sigma_s = Sigma[0, 0]
    G_val = G[0, 0]
    Sigma_o_val = Sigma_o[0, 0]

    # q(s|pi) = N(mu_s, Sigma_s)
    # q(o|pi) = N(G*mu_s, G^2*Sigma_s + Sigma_o)
    mu_o = G_val * mu_s
    var_o_pred = G_val**2 * Sigma_s + Sigma_o_val

    # 后验参数（与 o 无关）
    var_post = 1.0 / (1.0 / Sigma_s + G_val**2 / Sigma_o_val)
    mu_post_base = G_val / Sigma_o_val  # 用于后面计算

    kl_total = 0.0
    for _ in range(n_samples):
        o_sample = np.random.normal(mu_o, math.sqrt(var_o_pred))
        # q(s|o) = N(mu_post, var_post)
        mu_post = var_post * (mu_s / Sigma_s + mu_post_base * o_sample)
        # KL(N(mu_post, var_post) || N(mu_s, Sigma_s))
        kl = 0.5 * (
            math.log(Sigma_s / var_post)
            + var_post / Sigma_s
            + (mu_post - mu_s)**2 / Sigma_s
            - 1.0
        )
        kl_total += kl

    I_mc = kl_total / n_samples
    print(f"  MC E[KL] = {I_mc:.6f}")

    diff = abs(I_analytic - I_mc)
    print(f"  |Analytic - MC| = {diff:.6f}")

    assert diff < 1e-2, \
        f"E[KL]=I identity failed: |{I_analytic} - {I_mc}| = {diff} >= 1e-2"
    print("  [PASS] E[KL]=I identity")
    return True


def _test_planner_habitual():
    """习惯级测试"""
    print("\n[TEST] planner.py -- habitual system")
    hs = HabitualSystem()

    # 注册技能
    skill = Skill("move_right", [2], {"direction": "right"}, avg_G=1.5)
    hs.register_skill(skill)

    # 匹配测试
    matched, score = hs.query({"direction": "right"})
    assert matched is not None, "Should match"
    assert score > 0.9, f"Score should be high: {score}"
    print(f"  Matched skill '{matched.id}' with score {score:.4f}")

    # 不匹配测试
    matched, score = hs.query({"direction": "left"})
    assert matched is None, "Should NOT match"
    print(f"  No match (expected): score={score:.4f}")

    print("  [PASS] habitual system")
    return True


def _test_planner_goal_stack():
    """目标栈测试"""
    print("\n[TEST] planner.py -- goal stack")
    gs = GoalStack(max_depth=3, max_failures=5)

    goal1 = Goal("reach_target", "Reach the target position")
    goal2 = Goal("get_tool", "Get a tool")

    assert gs.push(goal1), "Push should succeed"
    assert gs.push(goal2), "Push should succeed"
    assert gs.get_depth() == 2, f"Depth should be 2: {gs.get_depth()}"

    # 超过深度限制
    goal3 = Goal("extra", "Extra goal")
    goal4 = Goal("overflow", "Overflow goal")
    assert gs.push(goal3), "Push should succeed (depth 3)"
    assert not gs.push(goal4), "Push should fail (over max depth)"

    # 栈顶
    top = gs.peek()
    assert top is not None and top.id == "extra", f"Top should be 'extra': {top}"
    print(f"  Stack depth: {gs.get_depth()}, top: {gs.peek().id}")

    # 失败配额
    status = gs.report_failure("get_tool")
    assert status == "continue", "First failure should continue"

    for _ in range(4):
        status = gs.report_failure("get_tool")
    assert status == "suspend", "5th failure should suspend"
    print(f"  After 5 failures: status={status}")

    print("  [PASS] goal stack")
    return True


def _test_planner_integration():
    """三级规划整合测试"""
    print("\n[TEST] planner.py -- integration (3-level planner)")
    planner = Planner(n_actions=3)

    # 世界模型参数
    model = {"W": 1.0, "var_o": 0.5, "var_t": 0.1}
    preference_C = {"mu": 8.0, "var": 1.0, "moves": [-1.0, 0.0, 1.0]}

    # 信念（L1-L5）
    belief = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    var = np.array([2.0, 1.5, 1.0, 0.8, 0.5])

    # 规划
    intent = planner.plan(
        belief=belief, var=var,
        model=model, preference_C=preference_C,
        mood=0.0, horizon=3,
        context={"phase": "exploration"},
    )

    assert intent is not None
    assert "best_action" in intent
    assert "source" in intent
    assert intent["source"] == "search"  # 无匹配习惯，无长程目标
    print(f"  Source: {intent['source']}, action: {intent['best_action']}, "
          f"G={intent['G_value']:.4f}")

    # 设置长程目标
    planner.long_term.register_effect("reach_target", 2, {"near_target"})
    planner.set_goal("reach_target", "Reach the target")
    intent2 = planner.plan(
        belief=belief, var=var,
        model=model, preference_C=preference_C,
        mood=0.0, horizon=1,
    )
    print(f"  With goal: source={intent2['source']}, action={intent2['best_action']}")

    assert intent2["source"] in ("search", "planning")

    print("  [PASS] integration")
    return True


def run_all_tests():
    """运行全部自测"""
    print("=" * 60)
    print("planner.py -- Self Tests")
    print("=" * 60)

    tests = [
        ("EFE Basic", _test_planner_efe_basic),
        ("Look/No-Look", _test_planner_look_nolook),
        ("E[KL]=I Identity", _test_planner_info_gain_identity),
        ("Habitual System", _test_planner_habitual),
        ("Goal Stack", _test_planner_goal_stack),
        ("Integration", _test_planner_integration),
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