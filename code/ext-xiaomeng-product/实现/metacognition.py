# -*- coding: utf-8 -*-
"""
metacognition.py — V8 元认知与自我改进（M16：SelfModel + 监视器 + 自改进环 + 逻辑自旋检测）

施工手册引用：
  第 17 章：元认知与自我改进（M16）
  17.1：SelfModel（state_estimate, confidence, capability_map）
  17.2：元认知监视器（连续预测失败/工作记忆溢出/工具调用失败/用户纠正率）
        + 置信度桥（外部信息独立校验）
  17.3：自我改进环（变异 ±10% → 评估 ΔF → 选择）
  25.5 Step 6：接线 J40（置信度/F/失败统计）/ J41（超参数变异±10%）
  附录 B.11：class MetaCognition

接线：
  IN:  J40（全系统置信度/F/失败统计）
  OUT: J41（超参数变异候选 → 自我改进环）

验收标准：
  17.1：置信度 = 1/mean(var)，在 [0,1] 范围
  17.2：四项监视指标正确上报
  17.3：变异限幅 ±10%，适应度 = ΔF + 留出集 + MDL + 活度
  自指深度 ≤ 2（防止无限递归）
  逻辑自旋检测（状态哈希停滞 → 干预）
"""
import math
import time
import copy
import random
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Any
from enum import Enum

# t42 护航：适应度历史上限（低频，2000 条足够）
FITNESS_HISTORY_MAX = 2000


# =====================================================================
# 全局常量
# =====================================================================

CONFIDENCE_VAR_INIT = 0.25            # 初始置信度方差
MAX_SELF_REF_DEPTH = 2                # 自指递归最大深度
SPIN_DETECT_WINDOW = 3                # 自旋检测窗口（连续相同哈希次数）
MUTATION_STD = 0.05                   # 变异标准差
MAX_MUTATION = 0.10                   # 最大变异幅值 ±10%
ADAPTATION_FITNESS_ALPHA = 0.3        # 适应度 EMA 平滑系数
USER_CORRECTION_DECAY = 0.95          # 用户纠正率衰减
FAILURE_DECAY = 0.9                   # 失败率衰减
MAX_HYPERPARAMS = 12                  # 超参数最大数量

# 默认超参数集（17.3）
DEFAULT_HYPERPARAMS = {
    "epistemic_weight": 0.5,
    "temperature": 1.0,
    "learning_rate": 0.1,
    "exploration_noise": 0.1,
    "belief_update_gain": 0.3,
    "precision_init": 1.0,
}


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class SelfModel:
    """
    SelfModel（17.1）

    Fields:
        state_estimate: 对自身状态的信念分布 {维度: (均值, 方差)}
        confidence: 置信度 = 1 / mean(var)
        capability_map: {技能名: 成功率}
    """
    state_estimate: dict = field(default_factory=dict)
    confidence: float = 0.5
    capability_map: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "state_estimate": dict(self.state_estimate),
            "confidence": self.confidence,
            "capability_map": dict(self.capability_map),
        }


@dataclass
class MonitorReport:
    """
    监视器报告（17.2）

    Fields:
        consecutive_failures: 连续预测失败次数
        working_memory_overflow: 工作记忆溢出频率
        tool_failure_rate: 工具调用失败率
        user_correction_rate: 用户纠正率
        learning_demand: 生成的学习需求事件
        timestamp: 报告时间
    """
    consecutive_failures: int = 0
    working_memory_overflow: float = 0.0
    tool_failure_rate: float = 0.0
    user_correction_rate: float = 0.0
    learning_demand: str = ""
    timestamp: float = 0.0


@dataclass
class ParamDelta:
    """
    参数变异（17.3）

    Fields:
        deltas: {参数名: 变化量}
        rationale: 变异理由
    """
    deltas: dict = field(default_factory=dict)
    rationale: str = ""


# =====================================================================
# 元认知类
# =====================================================================

class MetaCognition:
    """
    元认知（J40/J41 接线点）

    自我模型、监视器、自我改进环、逻辑自旋检测。
    自指深度严格 ≤ 2（防无限递归）。
    """

    def __init__(self):
        self.self_model = SelfModel(
            state_estimate={
                "position": (0.0, 0.1),
                "energy": (1.0, 0.05),
                "competence": (0.5, CONFIDENCE_VAR_INIT),
            },
            confidence=1.0 / (1.0 + math.sqrt(CONFIDENCE_VAR_INIT)),
            capability_map={},
        )
        self.hyperparams = dict(DEFAULT_HYPERPARAMS)
        self._reflection_depth = 0
        self._max_reflection_depth = MAX_SELF_REF_DEPTH

        # 监视器状态
        self._consecutive_failures = 0
        self._working_memory_overflow_count = 0
        self._tool_calls_total = 0
        self._tool_calls_failed = 0
        self._user_corrections = 0
        self._user_interactions = 0

        # 自改进历史——t42: deque 上限
        self._fitness_history: deque = deque(maxlen=FITNESS_HISTORY_MAX)
        self._adopted_mutations: list[dict] = []
        self._rejected_mutations: int = 0
        self._total_mutations_proposed: int = 0
        self._last_adoption_time: float = 0.0

        # 逻辑自旋检测
        self._prev_state_hash: str = ""
        self._hash_streak: int = 0

        # 反省计数
        self._self_reflections: int = 0

    # =================================================================
    # 核心 API（B.11）
    # =================================================================

    def confidence(self) -> float:
        """
        confidence() — 返回系统置信度（17.1）

        置信度 = 1 / (1 + mean(var))
        值域 [0, 1]
        """
        variances = [v for _, v in self.self_model.state_estimate.values()]
        if not variances:
            return 0.5
        mean_var = np.mean(variances)
        c = 1.0 / (1.0 + mean_var)
        return max(0.0, min(1.0, c))

    # =================================================================
    # J40 决策链解释（S8 t22，图纸《施工图纸_决策可解释性》§2.2/附录E）
    # 解释 = 轨迹的投影：MI 只做 nats→bits 换算，不做任何 MI 计算（负控结构）
    # =================================================================

    def explain(self, trace: dict) -> dict:
        """从一条决策轨迹生成结构化解释（J40 升级）。

        解释字段（图纸 §2.2）:
          action / mi_contrib_bits（全候选，nats→bits）/ reason / causal / schema / memory
          / confidence（J40 既有）
        铁律：MI 数值 = 轨迹中的实际计算值 ÷ln2（同源同值），绝不另算。
        """
        assert trace is not None, "解释必须来自真实轨迹"
        try:
            import math as _math
            tr = dict(trace)
            mi_bits = {}
            for cand, mi_nats in (tr.get("mi_contrib") or {}).items():
                mi_bits[str(cand)] = float(mi_nats) / _math.log(2.0)
            expl = {
                "action": tr.get("action"),
                "intent_id": tr.get("intent_id"),
                "mi_contrib_bits": mi_bits,
                "reason": tr.get("reason", ""),
                "causal": tr.get("causal") or [],
                "schema": tr.get("schema") or [],
                "memory": tr.get("memory") or [],
                "confidence": tr.get("confidence")
                              if tr.get("confidence") is not None
                              else None,
            }
            return expl
        except Exception:
            return {"action": None, "mi_contrib_bits": {}, "reason": "",
                    "causal": [], "schema": [], "memory": [], "confidence": None}

    def monitor(self) -> dict:
        """
        monitor() — 元认知监视器（17.2）

        返回 {consecutive_failures, working_memory_overflow,
               tool_failure_rate, user_correction_rate, learning_demand}
        """
        # 计算工具失败率
        tool_fail_rate = 0.0
        if self._tool_calls_total > 0:
            tool_fail_rate = self._tool_calls_total / (
                self._tool_calls_total + self._tool_calls_failed + 1
            )
            tool_fail_rate = self._tool_calls_failed / max(1, self._tool_calls_total)

        # 计算用户纠正率
        correction_rate = 0.0
        if self._user_interactions > 0:
            correction_rate = self._user_corrections / max(1, self._user_interactions)

        # 生成学习需求
        learning_demand = ""
        if self._consecutive_failures >= 5:
            learning_demand = "连续预测失败超阈值 → 训练收件箱感知通道"
        elif tool_fail_rate > 0.3:
            learning_demand = "工具失败率高 → 训练收件箱技能通道"
        elif correction_rate > 0.4:
            learning_demand = "用户纠正率高 → 训练收件箱知识通道"
        elif self._working_memory_overflow_count > 3:
            learning_demand = "工作记忆频繁溢出 → 训练收件箱各通道"

        return {
            "consecutive_failures": self._consecutive_failures,
            "working_memory_overflow": self._working_memory_overflow_count,
            "tool_failure_rate": tool_fail_rate,
            "user_correction_rate": correction_rate,
            "learning_demand": learning_demand,
        }

    def propose_mutation(self) -> dict:
        """
        propose_mutation() — 提议超参数变异（17.3 / J41）

        对超参数集 θ 做小幅扰动 ±10%。
        返回 {参数名: 变化量}。
        """
        self._total_mutations_proposed += 1
        mutation = {}

        for param_name, current_val in self.hyperparams.items():
            # 高斯扰动，限幅 ±MAX_MUTATION
            delta = np.random.normal(0, MUTATION_STD)
            delta = max(-MAX_MUTATION, min(MAX_MUTATION, delta))
            # 相对扰动
            delta_abs = delta * abs(current_val) if abs(current_val) > 1e-12 else delta
            mutation[param_name] = delta_abs

        return mutation

    def evaluate(self, replay_set: dict) -> float:
        """
        evaluate() — 评估适应度（17.3 / J40）

        适应度 = ΔF + 留出集误差下降 + MDL 正则 + 活度约束

        Args:
            replay_set: {replay_episodes, ...}

        Returns:
            fitness_score (越高越好)
        """
        # 模拟适应度计算
        n_episodes = replay_set.get("replay_episodes", 100)

        # ΔF（自由能下降，模拟）
        delta_f = np.random.uniform(-2.0, 0.5)

        # 留出集误差（模拟）
        holdout_error = np.random.uniform(0.1, 0.5)

        # MDL 正则（复杂度惩罚，模拟）
        mdl_cost = 0.01 * len(self.hyperparams)

        # 活度约束（避免死锁）
        activity = 0.5 if self._consecutive_failures < 5 else -0.5

        # 综合
        fitness = -delta_f - holdout_error - mdl_cost + activity

        self._fitness_history.append(fitness)
        return float(fitness)

    def adopt_mutation(self, mutation: dict, fitness_gain: float):
        """采纳变异（17.3）"""
        for param_name, delta in mutation.items():
            if param_name in self.hyperparams:
                self.hyperparams[param_name] += delta
        self._adopted_mutations.append({
            "deltas": dict(mutation),
            "fitness_gain": fitness_gain,
            "timestamp": time.time(),
        })
        self._last_adoption_time = time.time()

    # =================================================================
    # 逻辑自旋检测（17.2 增强）
    # =================================================================

    def spin_detect(self, state_hash: str, progress_hash: str) -> bool:
        """
        spin_detect() — 逻辑自旋检测（V8 新增）

        状态哈希连续相同 → 判定为逻辑自旋。

        Args:
            state_hash: 当前状态哈希（系统状态摘要）
            progress_hash: 当前进度哈希（目标进展摘要）

        Returns:
            True 如果检测到自旋
        """
        # 检查状态哈希是否停滞
        if state_hash == self._prev_state_hash:
            self._hash_streak += 1
        else:
            self._hash_streak = 0
            self._prev_state_hash = state_hash

        # 连续相同超过窗口大小且无进展
        if self._hash_streak >= SPIN_DETECT_WINDOW and progress_hash == state_hash:
            return True

        return False

    # =================================================================
    # 自指深度约束
    # =================================================================

    def self_reflection_depth(self) -> int:
        """
        self_reflection_depth() — 返回当前自指嵌套深度

        自指深度严格 ≤ MAX_SELF_REF_DEPTH（默认 2）
        防止无限递归（\"我思考我思考我思考...\"）
        """
        return self._reflection_depth

    def engage_self_reflection(self) -> bool:
        """
        engage_self_reflection() — 进入一层自指

        如果已达最大深度则拒绝。
        Returns True 如果成功进入，False 如果被拒绝。
        """
        if self._reflection_depth >= self._max_reflection_depth:
            return False
        self._reflection_depth += 1
        self._self_reflections += 1
        return True

    def disengage_self_reflection(self) -> bool:
        """退出一层自指"""
        if self._reflection_depth <= 0:
            return False
        self._reflection_depth -= 1
        return True

    # =================================================================
    # 知识覆盖
    # =================================================================

    def knowledge_coverage(self) -> float:
        """
        knowledge_coverage() — 知识覆盖评估

        返回当前图式/规则对已知领域的覆盖比例 [0, 1]。
        """
        # 模拟：基于能力 map 和超参数数量的覆盖率
        n_capabilities = len(self.self_model.capability_map)
        n_params = len(self.hyperparams)
        base = 0.3 + 0.02 * n_capabilities + 0.01 * (n_params / MAX_HYPERPARAMS)
        return min(1.0, max(0.0, base))

    # =================================================================
    # 监视器事件记录
    # =================================================================

    def record_failure(self, count: int = 1):
        """记录预测失败"""
        self._consecutive_failures += count

    def record_tool_call(self, success: bool):
        """记录工具调用"""
        self._tool_calls_total += 1
        if not success:
            self._tool_calls_failed += 1

    def record_user_correction(self, corrected: bool):
        """记录用户纠正"""
        self._user_interactions += 1
        if corrected:
            self._user_corrections += 1

    def record_wm_overflow(self):
        """记录工作记忆溢出"""
        self._working_memory_overflow_count += 1

    def record_success(self):
        """记录成功（重置连续失败计数器）"""
        self._consecutive_failures = max(0, self._consecutive_failures - 1)

    # =================================================================
    # 统计
    # =================================================================

    def get_stats(self) -> dict:
        return {
            "confidence": self.confidence(),
            "self_reflections": self._self_reflections,
            "reflection_depth": self._reflection_depth,
            "consecutive_failures": self._consecutive_failures,
            "mutations_proposed": self._total_mutations_proposed,
            "mutations_adopted": len(self._adopted_mutations),
            "mutations_rejected": self._rejected_mutations,
            "hash_streak": self._hash_streak,
            "hyperparams": dict(self.hyperparams),
            "knowledge_coverage": self.knowledge_coverage(),
        }


# =====================================================================
# 辅助函数（置信度桥 17.2）
# =====================================================================

def confidence_bridge(external_judgment: Any,
                      source_reliability: float = 0.5,
                      belief_freedom_distance: float = 0.5,
                      cross_validation: int = 0) -> tuple:
    """
    置信度桥（17.2）— 外部信息进入信念系统前的独立校验

    Args:
        external_judgment: 外部判断值
        source_reliability: 来源可靠性先验 [0,1]
        belief_freedom_distance: 与当前信念的自由能距离 [0,1]
        cross_validation: 独立通道一致数

    Returns:
        (判断值, 校准置信度)
    """
    # 可信度 = 来源可靠性 × (1 - 冲突度) × 交叉验证增益
    conflict_penalty = belief_freedom_distance
    cross_gain = min(1.0, cross_validation / 2.0)  # ≥2 个独立通道给高置信

    calibrated = source_reliability * (1.0 - conflict_penalty) * (0.5 + 0.5 * cross_gain)
    calibrated = max(0.0, min(1.0, calibrated))

    # 低置信度判断只进假设池
    return (external_judgment, calibrated)


# =====================================================================
# 自测
# =====================================================================

def _test():
    """元认知自测"""
    print("\n[TEST] metacognition.py -- 元认知与自我改进")

    meta = MetaCognition()

    # T1: SelfModel
    assert 0 <= meta.confidence() <= 1
    sm = meta.self_model
    assert "position" in sm.state_estimate
    assert "competence" in sm.state_estimate

    # T2: monitor
    mon = meta.monitor()
    assert "consecutive_failures" in mon
    assert "tool_failure_rate" in mon
    assert "user_correction_rate" in mon
    assert "learning_demand" in mon

    # T3: propose_mutation
    mut = meta.propose_mutation()
    assert isinstance(mut, dict)
    for v in mut.values():
        assert -0.11 <= v <= 0.11, f"变异 {v} 超限±10%"

    # T4: evaluate
    fitness = meta.evaluate({"replay_episodes": 100})
    assert isinstance(fitness, float)

    # T5: spin_detect (无自旋)
    assert not meta.spin_detect("hash_a", "hash_b")
    # 自旋检测需要连续 SPIN_DETECT_WINDOW(3) + 1 次相同哈希
    meta._hash_streak = 0
    meta._prev_state_hash = ""
    assert not meta.spin_detect("hash_same", "hash_same")  # 第1次，重置streak=0，再设为0
    assert not meta.spin_detect("hash_same", "hash_same")  # 第2次，streak=1
    assert not meta.spin_detect("hash_same", "hash_same")  # 第3次，streak=2
    assert meta.spin_detect("hash_same", "hash_same")      # 第4次，streak=3≥窗口→触发

    # T6: 自指深度 ≤ 2
    assert meta.self_reflection_depth() == 0
    assert meta.engage_self_reflection()  # 1
    assert meta.engage_self_reflection()  # 2
    assert not meta.engage_self_reflection()  # 拒绝（达到上限）
    assert meta.self_reflection_depth() == 2
    assert meta.disengage_self_reflection()  # 1
    assert meta.disengage_self_reflection()  # 0
    assert not meta.disengage_self_reflection()  # 无法再退出
    assert meta.self_reflection_depth() == 0

    # T7: knowledge_coverage
    cov = meta.knowledge_coverage()
    assert 0 <= cov <= 1

    # T8: 事件记录
    meta.record_failure(3)
    meta.record_tool_call(False)
    meta.record_tool_call(True)
    meta.record_user_correction(True)
    meta.record_wm_overflow()

    mon2 = meta.monitor()
    assert mon2["consecutive_failures"] >= 3
    assert mon2["working_memory_overflow"] >= 1

    # T9: get_stats
    stats = meta.get_stats()
    assert "self_reflections" in stats
    assert "mutations_proposed" in stats
    assert stats["mutations_proposed"] >= 1

    # T10: 置信度桥
    judgment, cal_conf = confidence_bridge("result", 0.8, 0.2, 2)
    assert cal_conf > 0.5  # 高可靠 + 低冲突 + 交叉验证 → 高置信

    # T11: 采纳变异
    meta.adopt_mutation({"learning_rate": 0.02}, 0.5)
    assert len(meta._adopted_mutations) == 1

    # T12: record_success
    meta.record_success()

    print(f"  [PASS] metacognition 自测通过 ({12} checks)")


if __name__ == "__main__":
    _test()