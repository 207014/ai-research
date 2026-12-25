# -*- coding: utf-8 -*-
"""内部价值 / 教学通道（"内感受 → 价值 → 教学"）——**闭式算术，不做统计估计**。

**它回答的问题**（用户 2026-09-25 的纠正）：判据不该向环境要——**脑子自带**。
脑的好坏来自**内部**：稳态/内感受（**身体锚定**）+ 奖励预测误差；教学**落在读出侧**。

形状（照果蝇的功能组织，不借规模）：

    身体锚定事实（她无法伪造） → 稳态偏差 ∈ [0,1]
                              → 价值 = 1 − 偏差
                              → 教学信号 = |预测偏差 − 实际偏差|（奖励预测误差的形状）
                              → **有界**打分项（复用既有的有界项实现，不另写一份）

**失败闭合**：没有任何可用的身体锚定量 ⇒ 偏差 ``None`` ⇒ 打分项 **0.0** + 稳定原因码。
**绝不**补一个值、**绝不**用"她自己的估计"顶替（否则内部判据自指，她会"自己感觉良好"）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from xiaomeng.learning.verified_binding import bounded_binding_term

__all__ = [
    "BASIS_VALUE_NO_ANCHOR",
    "BASIS_VALUE_OK",
    "BodyAnchoredFacts",
    "DECLARED_INTERNAL_VALUE_MODES",
    "INTERNAL_VALUE_MODE_BODY_EFFICACY",
    "INTERNAL_VALUE_SCHEMA",
    "INTERNAL_VALUE_TERM_SCHEMA",
    "INTERNAL_VALUE_VERSION",
    "bounded_internal_value_term",
    "homeostatic_deviation",
    "internal_value_fact",
]

INTERNAL_VALUE_SCHEMA = "internal-value-fact-v1"
INTERNAL_VALUE_TERM_SCHEMA = "internal-value-term-v1"
INTERNAL_VALUE_VERSION = "body-efficacy-homeostasis-v1"

# 声明的取值是一个**闭集**（与其它声明式机制同一条纪律）。
INTERNAL_VALUE_MODE_BODY_EFFICACY = "body-efficacy-v1"
DECLARED_INTERNAL_VALUE_MODES: tuple[str, ...] = (INTERNAL_VALUE_MODE_BODY_EFFICACY,)

# 设定点：所有锚点的"完全有效"= 1.0（不引入任何环境语义常量）。
INTERNAL_VALUE_SET_POINT = 1.0

# 稳定原因码（闭集）。
BASIS_VALUE_OK = "body-anchored-homeostatic-deviation"
BASIS_VALUE_NO_ANCHOR = "no-body-anchored-fact-available"


@dataclass(frozen=True)
class BodyAnchoredFacts:
    """**她无法伪造**的事实：全部来自身体与世界的真实记录，**不来自她自己的估计**。

    每一项都可以是 ``None``（取不到就是取不到）；``None`` 项**不参与**偏差计算。
    """

    capture_stream_continuous: bool | None = None
    action_dispatched: bool | None = None
    action_observed_in_window: bool | None = None
    body_contract_violation: bool | None = None
    rate_limited: bool | None = None
    world_changed_fraction: float | None = None

    def anchors(self) -> dict[str, float]:
        """把事实折成 [0,1] 的**效能锚点**（1.0 = 完全有效）；取不到的项不出现。"""
        out: dict[str, float] = {}
        if self.capture_stream_continuous is not None:
            out["capture_stream"] = 1.0 if self.capture_stream_continuous else 0.0
        if self.action_dispatched is not None:
            out["action_dispatched"] = 1.0 if self.action_dispatched else 0.0
        if self.action_observed_in_window is not None:
            out["action_observed"] = 1.0 if self.action_observed_in_window else 0.0
        if self.body_contract_violation is not None:
            out["body_contract"] = 0.0 if self.body_contract_violation else 1.0
        if self.rate_limited is not None:
            out["rate_limit"] = 0.0 if self.rate_limited else 1.0
        fraction = self.world_changed_fraction
        if isinstance(fraction, (int, float)) and not isinstance(fraction, bool):
            value = float(fraction)
            if value == value and 0.0 <= value <= 1.0:
                out["world_response"] = value
        return out


def homeostatic_deviation(facts: Any) -> dict[str, Any]:
    """**稳态偏差** = 设定点与各锚点的平均差，∈ [0,1]；无可用锚点 ⇒ ``None``（失败闭合）。

    只读闭式：不猜、不补、不用"她自己的估计"顶替。``basis`` 是稳定原因码。
    """
    record: dict[str, Any] = {
        "schema": INTERNAL_VALUE_SCHEMA,
        "mechanism": INTERNAL_VALUE_VERSION,
        "set_point": INTERNAL_VALUE_SET_POINT,
        "anchors": {},
        "anchor_count": 0,
        "deviation": None,
        "basis": BASIS_VALUE_NO_ANCHOR,
    }
    if not isinstance(facts, BodyAnchoredFacts):
        return record
    anchors = facts.anchors()
    record["anchors"] = {name: float(value) for name, value in sorted(anchors.items())}
    record["anchor_count"] = len(anchors)
    if not anchors:
        return record
    total = sum(INTERNAL_VALUE_SET_POINT - value for value in anchors.values())
    deviation = total / len(anchors)
    record["deviation"] = float(min(1.0, max(0.0, deviation)))
    record["basis"] = BASIS_VALUE_OK
    return record


def internal_value_fact(
    facts: Any, *, predicted_deviation: float | None,
) -> dict[str, Any]:
    """**内部价值事实**：价值、以及**教学信号**（奖励预测误差的形状）。

    * ``value`` = 1 − 偏差（偏差越大，价值越低）；
    * ``teaching_signal`` = |预测偏差 − 实际偏差|，**只在两边都有值时**才有定义；
      取不到 ⇒ ``None``（**不补 0**：0 会被误读成"完全预测准"）。
    """
    deviation = homeostatic_deviation(facts)
    actual = deviation["deviation"]
    record: dict[str, Any] = {
        "schema": INTERNAL_VALUE_TERM_SCHEMA,
        "mechanism": INTERNAL_VALUE_VERSION,
        "deviation": actual,
        "value": None,
        "predicted_deviation": None,
        "value_prediction_error": None,
        "basis": deviation["basis"],
        "anchors": deviation["anchors"],
    }
    if actual is None:
        return record
    record["value"] = float(1.0 - actual)
    if isinstance(predicted_deviation, (int, float)) \
            and not isinstance(predicted_deviation, bool):
        predicted = float(predicted_deviation)
        if predicted == predicted and 0.0 <= predicted <= 1.0:
            record["predicted_deviation"] = predicted
            record["value_prediction_error"] = float(abs(predicted - actual))
    return record


def bounded_internal_value_term(value: float, positive_mass: float) -> float:
    """把内部价值折算成**有界**打分项。

    **复用既有的有界项实现**（`bounded_binding_term`，同一份形状）：正侧 = 权重，
    负侧 ≤ 可达正质量的一半 ⇒ 绝不把整池压成非正（"永久沉默"是实测过的失败形状）。
    """
    return bounded_binding_term(float(value), float(positive_mass))
