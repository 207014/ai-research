# -*- coding: utf-8 -*-
"""
meta_learner.py — 算法级元学习（V8 N.4 算法级元学习与结构变异）

施工手册引用：
  N.4：算法级元学习与结构变异（防学习算法固化）
  N.4.1：学习效率评估（四项指标）
  N.4.2：效率下降检测（EMA + 中位数基线）
  N.4.3：结构变异候选池
  N.4.4：采纳与回滚
  17.3：自我改进环
  25.4 Step 6a：补建 meta_learner（算法级元学习：效率退化检测→结构变异）
  25.5 Step 6a：验收——算法级元学习（MetaLearner：效率退化检测→结构变异）

接线：
  IN:  J40（元认知监视器——连续预测失败/工作记忆溢出/工具失败/用户纠正率）
  OUT: J41（结构变异候选——算法切换提议、学习版本号）
        metacognition.py（学习效率监视：检测退化后触发自我改进环）

核心功能：
  - 学习效率评估四项指标（N.4.1）
  - 效率退化检测（N.4.2）：连续 3 周期 EMA 下降 > 20%
  - 结构变异候选池（N.4.3）：三种候选算法切换
  - 采纳与回滚（N.4.4）：保留版本号、旁路运行 3 周期
"""
import math
import time
import copy
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from collections import deque


# =====================================================================
# 全局常量
# =====================================================================

EMA_ALPHA = 0.4                       # EMA 平滑系数（N.4.2：ema_new = 0.4×cur + 0.6×ema_old）
DEGRADATION_THRESHOLD = 0.20          # 退化阈值：EMA 相对基线下降 > 20%
DEGRADATION_CONSECUTIVE_CYCLES = 3    # 连续周期数（N.4.2）
BASELINE_WINDOW = 10                  # 基线窗口：前 N 个周期取中位数（N.4.2）

# t42 护航：无界 history 容量上限（长跑内存收口）
EFFICIENCY_HISTORY_MAX = 2000         # 效率历史（保留 list+手动裁剪，兼容 [:window] 切片）
ROLLBACK_HISTORY_MAX = 1000           # 回滚历史（deque 上限）
HISTORY_WINDOW = 20                   # EMA 历史窗口
CANDIDATE_TRIAL_CYCLES = 3            # 候选试验周期数（N.4.4）
ROLLBACK_WATCH_CYCLES = 3             # 回滚监视周期（N.4.4）

# 四项评估指标的默认权重
DEFAULT_EFFICIENCY_WEIGHTS = {
    "schema_abstraction_time": 0.25,
    "schema_generalization_error": 0.25,
    "skill_improvement_rate": 0.25,
    "distillation_valid_rate": 0.25,
}

# 结构变异候选池（N.4.3）
STRUCTURE_CANDIDATES = [
    {
        "id": "mdl_to_information_bottleneck",
        "current_algorithm": "MDL Schema Abstraction (11.3)",
        "candidate_algorithm": "Information Bottleneck I(X;Z) ≤ β",
        "swap_condition": "generalization_error reduces ≥ 10%",
        "description": "Switch MDL schema abstraction to information bottleneck method",
    },
    {
        "id": "pysr_to_bayesian_structure",
        "current_algorithm": "PySR Symbolic Distillation (6.2)",
        "candidate_algorithm": "Bayesian Structure Discovery (MCMC)",
        "swap_condition": "fit improves without length increase",
        "description": "Switch PySR symbolic distillation to Bayesian MCMC structure discovery",
    },
    {
        "id": "freq_to_bayesian_incremental",
        "current_algorithm": "Frequency-based Skill Consolidation (10.4)",
        "candidate_algorithm": "Bayesian Incremental Learning (Beta)",
        "swap_condition": "confidence convergence improves ≥ 15%",
        "description": "Switch frequency statistics to Bayesian Beta distribution updates",
    },
]


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class LearningEfficiency:
    """
    学习效率评估（N.4.1）

    Fields:
        schema_abstraction_time: 本次巩固产生的图式数 / 消耗的 CPU 时间
        schema_generalization_error: 新图式在留出实例上的平均结构对齐残差
        skill_improvement_rate: 本次巩固后技能库平均置信度的提升幅度
        distillation_valid_rate: 本次蒸馏出的公式中通过公理校验的比例
    """
    schema_abstraction_time: float = 0.0
    schema_generalization_error: float = 0.0
    skill_improvement_rate: float = 0.0
    distillation_valid_rate: float = 0.0

    def to_dict(self) -> dict:
        return {
            "schema_abstraction_time": self.schema_abstraction_time,
            "schema_generalization_error": self.schema_generalization_error,
            "skill_improvement_rate": self.skill_improvement_rate,
            "distillation_valid_rate": self.distillation_valid_rate,
        }


@dataclass
class RegressionReport:
    """
    退化检测报告

    Fields:
        is_degraded: 是否退化
        consecutive_degraded: 连续退化周期数
        metrics: 各指标退化详情
        baseline: 基线中位数
        ema_values: 当前 EMA 值
    """
    is_degraded: bool = False
    consecutive_degraded: int = 0
    metrics: dict = field(default_factory=dict)
    baseline: dict = field(default_factory=dict)
    ema_values: dict = field(default_factory=dict)


# =====================================================================
# MetaLearner（算法级元学习）
# =====================================================================

class MetaLearner:
    """
    算法级元学习器（N.4）。

    每巩固周期执行：
    1. 评估学习效率（N.4.1）四项指标
    2. 检测效率退化（N.4.2）：连续 3 周期 EMA 下降 > 20%
    3. 提出结构变异候选（N.4.3）
    4. 采纳与回滚（N.4.4）：版本管理、旁路监视

    接线：
      IN: J40（元认知监视器数据）
      OUT: J41（结构变异候选）→ metacognition.py
    """

    def __init__(self, ema_alpha: float = EMA_ALPHA,
                 degradation_threshold: float = DEGRADATION_THRESHOLD,
                 consecutive_cycles: int = DEGRADATION_CONSECUTIVE_CYCLES,
                 baseline_window: int = BASELINE_WINDOW):
        self.ema_alpha = ema_alpha
        self.degradation_threshold = degradation_threshold
        self.consecutive_cycles = consecutive_cycles
        self.baseline_window = baseline_window

        # 效率历史（每巩固周期记录一次）
        self._efficiency_history: list[LearningEfficiency] = []

        # EMA 平滑值
        self._ema: dict[str, float] = {
            "schema_abstraction_time": 0.0,
            "schema_generalization_error": 0.0,
            "skill_improvement_rate": 0.0,
            "distillation_valid_rate": 0.0,
        }

        # 基线（前 baseline_window 周期中位数）
        self._baseline: dict[str, float] = {
            "schema_abstraction_time": 0.0,
            "schema_generalization_error": 0.0,
            "skill_improvement_rate": 0.0,
            "distillation_valid_rate": 0.0,
        }
        self._baseline_established: bool = False

        # 退化跟踪（按周期计数，每个 record_efficiency 后检测一次）
        self._consecutive_degraded: int = 0
        self._last_cycle_was_degraded: bool = False
        self._last_regression_report: Optional[RegressionReport] = None

        # 变异候选跟踪
        self._current_algorithm: str = "MDL Schema Abstraction (11.3)"
        self._learner_version: str = "learner_v1"
        self._versions: list[str] = ["learner_v1"]
        self._adopted_candidates: list[dict] = []
        self._proposed_candidate_ids: set = set()  # 已提议过的候选 ID
        self._rollback_history: deque = deque(maxlen=ROLLBACK_HISTORY_MAX)  # t42: deque 上限

        # 候选试验状态
        self._trial_active: bool = False
        self._trial_candidate_id: Optional[str] = None
        self._trial_cycles_remaining: int = 0
        self._trial_results: list[LearningEfficiency] = []
        self._watch_cycles_remaining: int = 0

        # 变异候选池
        self._candidates = list(STRUCTURE_CANDIDATES)

        # 外部输入（J40 接线点）
        self._consecutive_failures: int = 0
        self._tool_failure_rate: float = 0.0
        self._user_correction_rate: float = 0.0

    # =================================================================
    # N.4.1：学习效率评估
    # =================================================================

    def evaluate_learning_efficiency(self) -> LearningEfficiency:
        """
        评估当前巩固周期的学习效率（N.4.1）。

        基于内部状态和外部输入（J40）计算四项指标。

        Returns:
            LearningEfficiency: 四项效率指标
        """
        # 模拟评估（实际集成时从各模块收集真实数据）
        # schema_abstraction_time: 图式抽象速率（受模型复杂度影响）
        if self._ema.get("schema_abstraction_time", 0.0) > 0:
            base_sat = self._ema["schema_abstraction_time"]
        else:
            base_sat = 3.0  # 默认值

        # schema_generalization_error: 受置信度影响
        if self._consecutive_failures > 3:
            gen_error = min(0.8, 0.3 + self._consecutive_failures * 0.05)
        elif self._ema.get("schema_generalization_error", 0.0) > 0:
            gen_error = self._ema["schema_generalization_error"]
        else:
            gen_error = 0.2 + self._tool_failure_rate * 0.5

        # skill_improvement_rate: 受工具失败率影响
        if self._tool_failure_rate > 0.3:
            skill_rate = max(0.01, 0.15 - self._tool_failure_rate)
        elif self._ema.get("skill_improvement_rate", 0.0) > 0:
            skill_rate = self._ema["skill_improvement_rate"]
        else:
            skill_rate = 0.2

        # distillation_valid_rate: 受用户纠正率影响
        if self._user_correction_rate > 0.4:
            distill_rate = max(0.05, 0.5 - self._user_correction_rate)
        elif self._ema.get("distillation_valid_rate", 0.0) > 0:
            distill_rate = self._ema["distillation_valid_rate"]
        else:
            distill_rate = 0.6

        eff = LearningEfficiency(
            schema_abstraction_time=max(0.01, base_sat + np.random.normal(0, 0.1)),
            schema_generalization_error=max(0.01, min(1.0, gen_error + np.random.normal(0, 0.05))),
            skill_improvement_rate=max(0.001, skill_rate + np.random.normal(0, 0.02)),
            distillation_valid_rate=max(0.01, min(1.0, distill_rate + np.random.normal(0, 0.05))),
        )
        return eff

    # =================================================================
    # N.4.1：记录效率（供外部注入实际数据）
    # =================================================================

    def record_efficiency(self,
                          schema_abstraction_time: float = 0.0,
                          schema_generalization_error: float = 0.0,
                          skill_improvement_rate: float = 0.0,
                          distillation_valid_rate: float = 0.0):
        """
        记录一个巩固周期的实际效率数据。

        此方法供外部模块注入真实数据，替代 evaluate_learning_efficiency 的模拟评估。
        每记录一个周期，自动检测本周期是否退化，更新连续退化计数。

        Args:
            schema_abstraction_time: 图式抽象速率
            schema_generalization_error: 泛化误差
            skill_improvement_rate: 技能提升率
            distillation_valid_rate: 蒸馏有效比
        """
        eff = LearningEfficiency(
            schema_abstraction_time=schema_abstraction_time,
            schema_generalization_error=schema_generalization_error,
            skill_improvement_rate=skill_improvement_rate,
            distillation_valid_rate=distillation_valid_rate,
        )
        self._efficiency_history.append(eff)
        # t42: 手动裁剪（保留 list 兼容 [:baseline_window] 切片）
        if len(self._efficiency_history) > EFFICIENCY_HISTORY_MAX:
            del self._efficiency_history[:-EFFICIENCY_HISTORY_MAX]
        self._update_ema(eff)

        # 基线建立
        if not self._baseline_established:
            if len(self._efficiency_history) >= self.baseline_window:
                self._compute_baseline()
                self._baseline_established = True

        # 每周期退化检测（N.4.2）：更新连续退化计数
        if self._baseline_established:
            cycle_degraded = self._check_cycle_degraded()
            if cycle_degraded:
                self._consecutive_degraded += 1
                self._last_cycle_was_degraded = True
            else:
                self._consecutive_degraded = 0
                self._last_cycle_was_degraded = False

    def _update_ema(self, eff: LearningEfficiency):
        """更新 EMA 平滑值（N.4.2: ema_new = 0.4×cur + 0.6×ema_old）"""
        for metric in ["schema_abstraction_time", "schema_generalization_error",
                        "skill_improvement_rate", "distillation_valid_rate"]:
            current = getattr(eff, metric)
            if self._ema.get(metric, 0.0) == 0.0 and len(self._efficiency_history) <= 1:
                self._ema[metric] = current
            else:
                self._ema[metric] = (EMA_ALPHA * current +
                                     (1.0 - EMA_ALPHA) * self._ema.get(metric, 0.0))

    def _check_cycle_degraded(self) -> bool:
        """检查当前周期是否退化（EMA vs 基线比较）"""
        if not self._baseline_established:
            return False

        for metric in ["schema_abstraction_time", "skill_improvement_rate",
                        "distillation_valid_rate"]:
            ema_val = self._ema.get(metric, 0.0)
            baseline_val = self._baseline.get(metric, 0.0)
            if baseline_val <= 0:
                continue
            relative_decline = (baseline_val - ema_val) / baseline_val
            if relative_decline > self.degradation_threshold:
                return True

        # 泛化误差：上升 = 退化
        sge_ema = self._ema.get("schema_generalization_error", 0.0)
        sge_base = self._baseline.get("schema_generalization_error", 0.0)
        if sge_base > 0:
            relative_increase = (sge_ema - sge_base) / sge_base
            if relative_increase > self.degradation_threshold:
                return True

        return False

    def _compute_baseline(self):
        """计算基线：前 baseline_window 个周期的中位数"""
        history = self._efficiency_history[:self.baseline_window]
        for metric in ["schema_abstraction_time", "schema_generalization_error",
                        "skill_improvement_rate", "distillation_valid_rate"]:
            values = [getattr(h, metric) for h in history]
            self._baseline[metric] = float(np.median(values))

    # =================================================================
    # N.4.2：效率下降检测
    # =================================================================

    def detect_regression(self) -> bool:
        """
        检测学习效率是否退化（N.4.2）。

        若连续 N 个周期，EMA 相对基线下降超过阈值，判定为退化。
        退化计数由每个 record_efficiency 周期自动维护。

        Returns:
            bool: 是否检测到退化
        """
        if not self._baseline_established or len(self._efficiency_history) < self.consecutive_cycles:
            return False

        # 收集当前退化指标的详细信息用于报告
        degraded_metrics = []
        for metric in ["schema_abstraction_time", "schema_generalization_error",
                        "skill_improvement_rate", "distillation_valid_rate"]:
            ema_val = self._ema.get(metric, 0.0)
            baseline_val = self._baseline.get(metric, 0.0)
            if baseline_val <= 0:
                continue

            if metric == "schema_generalization_error":
                relative_change = (ema_val - baseline_val) / baseline_val
                is_degraded = relative_change > self.degradation_threshold
            else:
                relative_change = (baseline_val - ema_val) / baseline_val
                is_degraded = relative_change > self.degradation_threshold

            if is_degraded:
                degraded_metrics.append({
                    "metric": metric,
                    "baseline": baseline_val,
                    "ema": ema_val,
                    "relative_change": relative_change,
                })

        is_degraded = self._consecutive_degraded >= self.consecutive_cycles

        self._last_regression_report = RegressionReport(
            is_degraded=is_degraded,
            consecutive_degraded=self._consecutive_degraded,
            metrics=degraded_metrics,
            baseline=dict(self._baseline),
            ema_values=dict(self._ema),
        )

        return is_degraded

    def regression_report(self) -> Optional[dict]:
        """
        获取最近一次的退化检测报告。

        Returns:
            Optional[dict]: 退化报告字典，或 None（尚未执行检测）
        """
        if self._last_regression_report is None:
            return None
        return {
            "is_degraded": self._last_regression_report.is_degraded,
            "consecutive_degraded": self._last_regression_report.consecutive_degraded,
            "degraded_metrics": self._last_regression_report.metrics,
            "baseline": self._last_regression_report.baseline,
            "ema_values": self._last_regression_report.ema_values,
        }

    # =================================================================
    # N.4.3：结构变异候选
    # =================================================================

    def get_candidates(self) -> list[dict]:
        """
        获取结构变异候选池（N.4.3）。

        Returns:
            list[dict]: 候选列表，每项含 id / current_algorithm / candidate_algorithm / swap_condition
        """
        return list(self._candidates)

    def propose_mutation(self) -> Optional[dict]:
        """
        提出算法级结构变异（N.4.3）。

        检测到退化后，从候选池中选择第一个可用的候选。
        已提议过的候选标记跟踪，全部试过后返回 retrial。

        Returns:
            Optional[dict]: 变异提议，或 None（无可用候选）
        """
        if not self._candidates:
            return None

        # 找到第一个未提议过的候选
        for candidate in self._candidates:
            if candidate["id"] not in self._proposed_candidate_ids:
                self._proposed_candidate_ids.add(candidate["id"])
                return {
                    "candidate_id": candidate["id"],
                    "current_algorithm": candidate["current_algorithm"],
                    "candidate_algorithm": candidate["candidate_algorithm"],
                    "swap_condition": candidate["swap_condition"],
                    "description": candidate["description"],
                    "current_version": self._learner_version,
                }

        # 全部试过，回到第一个
        return {
            "candidate_id": self._candidates[0]["id"],
            "current_algorithm": self._candidates[0]["current_algorithm"],
            "candidate_algorithm": self._candidates[0]["candidate_algorithm"],
            "swap_condition": self._candidates[0]["swap_condition"],
            "description": "(retrial)",
            "current_version": self._learner_version,
        }

    # =================================================================
    # N.4.4：采纳与回滚
    # =================================================================

    def adopt(self, learner_version: str, candidate_id: str = "") -> dict:
        """
        采纳结构变异（N.4.4）。

        保留旧版本号，启动旁路监视。

        Args:
            learner_version: 新版本标识
            candidate_id: 被采纳的候选 ID

        Returns:
            dict: 采纳结果
        """
        self._learner_version = learner_version
        self._versions.append(learner_version)

        # 记录已采纳的候选
        if candidate_id:
            self._proposed_candidate_ids.add(candidate_id)

        # 开始旁路监视
        self._trial_active = True
        self._trial_cycles_remaining = CANDIDATE_TRIAL_CYCLES
        self._trial_results = []
        self._watch_cycles_remaining = ROLLBACK_WATCH_CYCLES

        result = {
            "learner_version": learner_version,
            "candidate_id": candidate_id or "",
            "previous_version": self._versions[-2] if len(self._versions) >= 2 else None,
            "watch_cycles": ROLLBACK_WATCH_CYCLES,
            "timestamp": time.time(),
        }

        self._adopted_candidates.append(result)
        return result

    def rollback(self, reason: str = "") -> dict:
        """
        回滚结构变异（N.4.4）。

        恢复上一个版本，记录回滚原因。

        Args:
            reason: 回滚原因

        Returns:
            dict: 回滚结果
        """
        if len(self._versions) < 2:
            return {"rollback": False, "reason": "No previous version to rollback to"}

        # 恢复到上一个版本
        previous = self._versions[-2]
        self._learner_version = previous

        rollback_record = {
            "rolled_back_from": self._versions[-1],
            "rolled_back_to": previous,
            "reason": reason,
            "timestamp": time.time(),
        }
        self._rollback_history.append(rollback_record)

        # 清除试验状态
        self._trial_active = False
        self._trial_candidate_id = None
        self._trial_cycles_remaining = 0
        self._trial_results = []

        return {
            "rollback": True,
            "previous_version": previous,
            "reason": reason,
        }

    # =================================================================
    # J40 输入接口（元认知监视器数据）
    # =================================================================

    def feed_monitor_data(self, consecutive_failures: int = 0,
                          tool_failure_rate: float = 0.0,
                          user_correction_rate: float = 0.0):
        """
        接收元认知监视器数据（J40）。

        Args:
            consecutive_failures: 连续预测失败次数
            tool_failure_rate: 工具调用失败率
            user_correction_rate: 用户纠正率
        """
        self._consecutive_failures = consecutive_failures
        self._tool_failure_rate = tool_failure_rate
        self._user_correction_rate = user_correction_rate

    # =================================================================
    # 自我改进环集成（metacognition.py J41）
    # =================================================================

    def run_cycle(self, monitor_data: Optional[dict] = None) -> dict:
        """
        执行一个完整的学习效率评估→检测→变异周期。

        这是面向 metacognition.py 的 J41 接线点。

        Args:
            monitor_data: J40 元认知监视器数据 {consecutive_failures, tool_failure_rate, ...}

        Returns:
            dict: {
                "efficiency": LearningEfficiency dict,
                "regression_detected": bool,
                "regression_report": RegressionReport dict or None,
                "mutation_proposed": dict or None,
                "learner_version": str,
            }
        """
        result = {
            "efficiency": None,
            "regression_detected": False,
            "regression_report": None,
            "mutation_proposed": None,
            "learner_version": self._learner_version,
        }

        # 注入监视器数据
        if monitor_data is not None:
            self.feed_monitor_data(
                consecutive_failures=monitor_data.get("consecutive_failures", 0),
                tool_failure_rate=monitor_data.get("tool_failure_rate", 0.0),
                user_correction_rate=monitor_data.get("user_correction_rate", 0.0),
            )

        # Step 1: 评估效率
        eff = self.evaluate_learning_efficiency()
        self._efficiency_history.append(eff)
        # t42: 手动裁剪（保留 list 兼容切片）
        if len(self._efficiency_history) > EFFICIENCY_HISTORY_MAX:
            del self._efficiency_history[:-EFFICIENCY_HISTORY_MAX]
        self._update_ema(eff)
        result["efficiency"] = eff.to_dict()

        # 基线建立
        if not self._baseline_established and len(self._efficiency_history) >= self.baseline_window:
            self._compute_baseline()
            self._baseline_established = True

        # Step 2: 检测退化
        is_degraded = self.detect_regression()
        result["regression_detected"] = is_degraded
        result["regression_report"] = self.regression_report()

        # Step 3: 退化时提出变异
        if is_degraded:
            mutation = self.propose_mutation()
            result["mutation_proposed"] = mutation

        return result

    # =================================================================
    # 统计
    # =================================================================

    def get_stats(self) -> dict:
        """获取元学习器统计信息"""
        return {
            "current_algorithm": self._current_algorithm,
            "learner_version": self._learner_version,
            "versions": list(self._versions),
            "baseline_established": self._baseline_established,
            "baseline": dict(self._baseline),
            "ema": dict(self._ema),
            "consecutive_degraded": self._consecutive_degraded,
            "efficiency_history_length": len(self._efficiency_history),
            "adopted_candidates": len(self._adopted_candidates),
            "rollbacks": len(self._rollback_history),
            "candidates_available": len(self._candidates),
            "trial_active": self._trial_active,
        }


# =====================================================================
# 自测
# =====================================================================

def _test_meta_learner_basic():
    """MetaLearner 基本功能测试"""
    print("\n[TEST] meta_learner.py — MetaLearner basic")
    ml = MetaLearner()

    # T1: 实例化
    assert ml is not None
    print("  [PASS] MetaLearner 实例化")

    # T2: evaluate_learning_efficiency
    eff = ml.evaluate_learning_efficiency()
    assert isinstance(eff, LearningEfficiency)
    assert eff.schema_abstraction_time > 0
    print(f"  [PASS] evaluate_learning_efficiency: "
          f"sat={eff.schema_abstraction_time:.4f}, "
          f"sge={eff.schema_generalization_error:.4f}")

    # T3: record_efficiency
    ml.record_efficiency(schema_abstraction_time=5.0,
                         schema_generalization_error=0.1,
                         skill_improvement_rate=0.3,
                         distillation_valid_rate=0.8)
    assert len(ml._efficiency_history) == 1
    print("  [PASS] record_efficiency")

    # T4: EMA 更新
    assert ml._ema["schema_abstraction_time"] == 5.0  # 首个值直接取
    print(f"  [PASS] EMA initial: sat={ml._ema['schema_abstraction_time']:.4f}")

    # T5: detect_regression（无基线时返回 False）
    assert not ml.detect_regression()
    print("  [PASS] detect_regression without baseline = False")

    # T6: 基线建立
    for i in range(9):
        ml.record_efficiency(schema_abstraction_time=4.0 + i * 0.1,
                             schema_generalization_error=0.1,
                             skill_improvement_rate=0.3,
                             distillation_valid_rate=0.8)
    assert ml._baseline_established
    assert ml._baseline["schema_abstraction_time"] > 0
    print(f"  [PASS] Baseline established: {ml._baseline['schema_abstraction_time']:.4f}")

    # T7: get_candidates
    candidates = ml.get_candidates()
    assert isinstance(candidates, list)
    assert len(candidates) >= 3
    print(f"  [PASS] get_candidates: {len(candidates)} candidates")

    # T8: propose_mutation（无退化时正常提议）
    mutation = ml.propose_mutation()
    assert mutation is not None
    assert "candidate_id" in mutation
    print(f"  [PASS] propose_mutation: {mutation['candidate_id']}")

    # T9: adopt
    adopt_result = ml.adopt("learner_v2")
    assert adopt_result["learner_version"] == "learner_v2"
    print("  [PASS] adopt")

    # T10: rollback
    rollback_result = ml.rollback("Performance degraded")
    assert rollback_result["rollback"]
    print("  [PASS] rollback")

    # T11: get_stats
    stats = ml.get_stats()
    assert "current_algorithm" in stats
    assert "learner_version" in stats
    print("  [PASS] get_stats")

    # T12: feed_monitor_data
    ml2 = MetaLearner()
    ml2.feed_monitor_data(consecutive_failures=5, tool_failure_rate=0.5,
                          user_correction_rate=0.3)
    assert ml2._consecutive_failures == 5
    assert abs(ml2._tool_failure_rate - 0.5) < 1e-6
    print("  [PASS] feed_monitor_data")

    # T13: run_cycle
    ml3 = MetaLearner()
    # 先建立基线
    for i in range(10):
        ml3.record_efficiency(schema_abstraction_time=5.0,
                              schema_generalization_error=0.1,
                              skill_improvement_rate=0.3,
                              distillation_valid_rate=0.8)
    # 注入退化数据 + 高失败率
    cycle_result = ml3.run_cycle({
        "consecutive_failures": 8,
        "tool_failure_rate": 0.6,
        "user_correction_rate": 0.5,
    })
    assert "efficiency" in cycle_result
    assert "regression_detected" in cycle_result
    assert "learner_version" in cycle_result
    print("  [PASS] run_cycle")

    # T14: regression_report
    report = ml3.regression_report()
    assert report is not None
    assert "is_degraded" in report
    print(f"  [PASS] regression_report: degraded={report['is_degraded']}")

    print("  [PASS] MetaLearner 基本功能全部")
    return True


def _test_meta_learner_degradation():
    """效率退化检测专项测试"""
    print("\n[TEST] meta_learner.py — Degradation detection")
    ml = MetaLearner()

    # 建立基线
    for i in range(10):
        ml.record_efficiency(schema_abstraction_time=5.0,
                             schema_generalization_error=0.1,
                             skill_improvement_rate=0.3,
                             distillation_valid_rate=0.8)

    # 基线正常
    assert not ml.detect_regression()
    print(f"  [PASS] Baseline: sat={ml._baseline['schema_abstraction_time']:.4f}")

    # 连续低效率注入（退化）
    for i in range(3):
        ml.record_efficiency(schema_abstraction_time=0.5,
                             schema_generalization_error=0.6,
                             skill_improvement_rate=0.02,
                             distillation_valid_rate=0.1)
    is_degraded = ml.detect_regression()
    assert is_degraded, "Should detect degradation after 3 low-efficiency cycles"
    print(f"  [PASS] Degradation detected after 3 cycles: consecutive_degraded={ml._consecutive_degraded}")

    # 报告验证
    report = ml.regression_report()
    assert report is not None
    assert report["is_degraded"]
    assert len(report.get("degraded_metrics", [])) > 0
    print(f"  [PASS] Regression report: {[m['metric'] for m in report['degraded_metrics']]}")

    # 恢复高效率（EMA 有惯性，需约 4+ 周期才能恢复到 <20% 阈值）→ 退化解除
    for i in range(6):
        ml.record_efficiency(schema_abstraction_time=5.0,
                             schema_generalization_error=0.1,
                             skill_improvement_rate=0.3,
                             distillation_valid_rate=0.8)
    assert not ml.detect_regression()
    print("  [PASS] Recovery after high-efficiency cycles (6 cycles)")

    # 边界测试：退化阈值刚超过 20%（考虑 EMA 平滑：3 周期后 EMA 约衰减至 68% 初始）
    ml2 = MetaLearner(degradation_threshold=0.20)
    for i in range(10):
        ml2.record_efficiency(schema_abstraction_time=10.0,
                              schema_generalization_error=0.05,
                              skill_improvement_rate=0.5,
                              distillation_valid_rate=0.9)
    # EMA 平滑后需更大幅度才能超过 20% 阈值
    for i in range(3):
        ml2.record_efficiency(schema_abstraction_time=5.0,   # 50% raw decline
                              schema_generalization_error=0.25,
                              skill_improvement_rate=0.15,
                              distillation_valid_rate=0.4)
    assert ml2.detect_regression()
    print("  [PASS] Threshold boundary (degradation detected)")

    # 轻微下降（EMA 平滑后 < 20%，不触发退化）
    ml3 = MetaLearner(degradation_threshold=0.20)
    for i in range(10):
        ml3.record_efficiency(schema_abstraction_time=10.0,
                              schema_generalization_error=0.05,
                              skill_improvement_rate=0.5,
                              distillation_valid_rate=0.9)
    # 12% raw decline → EMA 平滑后约 7-8% → 远低于 20%
    for i in range(3):
        ml3.record_efficiency(schema_abstraction_time=8.8,
                              schema_generalization_error=0.06,
                              skill_improvement_rate=0.44,
                              distillation_valid_rate=0.82)
    assert not ml3.detect_regression()
    print("  [PASS] Below threshold (mild decline — no regression)")

    print("  [PASS] Degradation detection 全部")
    return True


def _test_meta_learner_candidates():
    """结构变异候选测试"""
    print("\n[TEST] meta_learner.py — Structure mutation candidates")
    ml = MetaLearner()

    # 候选池
    candidates = ml.get_candidates()
    assert len(candidates) == 3
    ids = [c["id"] for c in candidates]
    assert "mdl_to_information_bottleneck" in ids
    assert "pysr_to_bayesian_structure" in ids
    assert "freq_to_bayesian_incremental" in ids
    print("  [PASS] 3 structure candidates available")

    # 依次提议
    for i in range(3):
        mut = ml.propose_mutation()
        assert mut is not None
        ml.adopt(f"learner_v{i+2}")
        print(f"  [PASS] Adopted {mut['candidate_id']} -> learner_v{i+2}")

    # 所有候选试过后，回到第一个
    mut_repeat = ml.propose_mutation()
    assert mut_repeat is not None
    assert "(retrial)" in mut_repeat.get("description", "")
    print(f"  [PASS] Retrial: {mut_repeat['candidate_id']}")

    # 版本记录
    assert len(ml._versions) == 4  # v1 + 3 adopted
    print(f"  [PASS] Versions: {ml._versions}")

    print("  [PASS] Structure mutation candidates 全部")
    return True


def _test_meta_learner_wiring():
    """接线测试（metacognition.py ↔ meta_learner.py）"""
    print("\n[TEST] meta_learner.py — Wiring to metacognition")

    # MetaLearner 的 run_cycle 输出可直接供 metacognition 使用
    ml = MetaLearner()
    for i in range(10):
        ml.record_efficiency(schema_abstraction_time=5.0,
                             schema_generalization_error=0.1,
                             skill_improvement_rate=0.3,
                             distillation_valid_rate=0.8)

    cycle_result = ml.run_cycle({
        "consecutive_failures": 3,
        "tool_failure_rate": 0.2,
        "user_correction_rate": 0.1,
    })

    # J41 输出格式：可被 metacognition 的自我改进环消费
    j41_output = {
        "learner_version": cycle_result["learner_version"],
        "regression_detected": cycle_result["regression_detected"],
        "mutation_proposed": cycle_result.get("mutation_proposed"),
        "efficiency": cycle_result.get("efficiency"),
    }
    assert "learner_version" in j41_output
    assert "regression_detected" in j41_output
    print(f"  [PASS] J41 output format: version={j41_output['learner_version']}, "
          f"regression={j41_output['regression_detected']}")

    # J40 输入：metacognition.monitor() 的输出 → feed_monitor_data
    mon_data = {
        "consecutive_failures": 5,
        "tool_failure_rate": 0.3,
        "user_correction_rate": 0.2,
    }
    ml.feed_monitor_data(**mon_data)
    assert ml._consecutive_failures == 5
    print("  [PASS] J40 feed_monitor_data from metacognition.monitor()")

    print("  [PASS] Wiring 全部")
    return True


def run_all_tests():
    """运行全部自测"""
    print("=" * 60)
    print("meta_learner.py -- Self Tests")
    print("=" * 60)

    tests = [
        ("Basic", _test_meta_learner_basic),
        ("Degradation", _test_meta_learner_degradation),
        ("Candidates", _test_meta_learner_candidates),
        ("Wiring", _test_meta_learner_wiring),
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