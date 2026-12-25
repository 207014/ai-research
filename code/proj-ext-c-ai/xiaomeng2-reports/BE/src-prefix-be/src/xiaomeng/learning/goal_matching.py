# -*- coding: utf-8 -*-
"""声明的**目标匹配**通道：``做这个动作，下一帧会不会更像环境声明的目标段``。

**为什么需要它（实测事实，不是猜测）**

前馈学习通道只会正向预测"我做了这个动作，下一帧会变成什么"；Drive 的全部信号
（预测误差 / 分歧 / 证据缺口 / 疲劳 / 记录偏好）都在往**正方向**看，**没有任何
地方把预测与"我想要的样子"比对**。真机 ``data/text-practice-split-4``（两侧都是
"一位数答案、可一口答完"）上：见过的 ``+`` 判定率 17.09%、``*`` 16.39%，
**没见过的 ``-`` 只有 8.76%**，而动作域 11 个符号的均匀乱猜基线是 1/11 = 9.09%
——见过的高于乱猜，没见过的等于乱猜。缺的正是这条"倒着想"的通道。

**这条通道的形状（声明式的，主体侧不含任何位置/长度/符号）**

.. code-block:: text

    环境（身体）声明：目标段 = 观察里被声明的某一段子集
    主体（Drive）   ：对每个候选动作取**已登记成员**的下一观察预测，
                      与目标段比一个有界的距离；距离越小分越高

三件事各归各的：

1. **哪一段是目标**只由环境声明（:class:`GoalMatchingDeclaration` 的
   ``segment_locator`` + 参数），主体侧不出现任何窗口下标、长度或符号字面量——
   它读到的只有"哪些观察维度、它们的值、以及预测侧要跟哪一维比"这三件事实；
2. **怎么比**用**已有的**前向预测（``AdaptiveCore.member_predictions``，含 DN
   成员），不新建任何模型；预测值就是下一观察的声明维度值；
3. **声明非法就失败闭合**：未知机制 id / 未知定位器 / 越界参数 / 越界权重一律
   抛错；**目标缺失**（例如当前没有完整语句、或定位段落在窗口之外）时这一项
   **严格为 0.0**——"没有目标" ≠ "目标为空"，并在选择轨迹里如实标注缺失原因。

**这不是答案计算**

环境只声明"哪一段观察算目标"（例如"当前语句结束后第一个属于声明产出符号域的
码位"），它**不算答案**、不含任何算式规则；目标段的值就是观察向量自己在那个
维度上的值（声明符号身份值，见 ``environments/text/encoding.py``）。主体侧仍然
必须靠自己的前向预测把"我发 X"与"目标段显示的是 Y"连起来：这条通道只回答
"做了它，下一帧会不会更像目标"，不回答"答案是几"。

**有界性**

.. code-block:: text

    距离   = mean_i min(1, |预测_i - 目标_i| / declared_distance_scale)
    相似度 = 1 - 距离                       in [0, 1]
    打分项 = GOAL_MATCH_PREFERENCE_WEIGHT * 相似度   in [0, weight] ⊆ [0, 1]

正项、有界、且**永不扣分**：它不会把整池压成非正（"永久沉默"是本项目实测过的
失败形状），也只按候选自己可达的质量加分。没有任何已声明目标（或没有任何成员
预测出被比较的那一维）时这一项**严格为 0.0**，绝不用"相似度 0"或任何中立值顶替。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "DECLARED_GOAL_MATCHING_MECHANISMS",
    "DECLARED_GOAL_SEGMENT_LOCATORS",
    "GOAL_DIRECTED_MATCHING_MECHANISM",
    "GOAL_DIRECTED_MATCHING_SCHEMA",
    "GOAL_MATCH_ABSENT_INSTANCE_UNAVAILABLE",
    "GOAL_MATCH_ABSENT_NO_OBSERVATION_WINDOW",
    "GOAL_MATCH_ABSENT_NO_STATEMENT",
    "GOAL_MATCH_ABSENT_NOT_ENOUGH_SYMBOLS",
    "GOAL_MATCH_ABSENT_REASONS",
    "GOAL_MATCH_ABSENT_SEGMENT_OUTSIDE_WINDOW",
    "GOAL_MATCH_ABSENT_STATEMENT_AFTER_WINDOW",
    "GOAL_MATCH_ABSENT_STATEMENT_BEFORE_WINDOW",
    "GOAL_MATCH_NO_MEMBER_PREDICTION",
    "GOAL_MATCH_PREFERENCE_WEIGHT",
    "GOAL_MATCH_UNDECLARED",
    "GOAL_SEGMENT_DECLARATION_SCHEMA",
    "GOAL_SEGMENT_INSTANCE_SCHEMA",
    "GOAL_SEGMENT_LOCATOR_SYMBOL_AFTER_STATEMENT",
    "GoalMatchingDeclaration",
    "bounded_goal_match_term",
    "goal_match_distance",
    "goal_match_term",
    "goal_matching_declaration",
    "goal_matching_mechanism_schema",
    "goal_segment_instance",
    "require_declared_goal_locator",
    "require_goal_matching_mechanism",
]

# 机制 id 与它自己的结构 schema（写进描述符 metadata、事实、轨迹与事件；
# 变化即新结构，旧根不得混用）。
GOAL_DIRECTED_MATCHING_MECHANISM = "goal-directed-matching-v1"
GOAL_DIRECTED_MATCHING_SCHEMA = "goal-directed-matching-v1"
# 声明值闭集：``none``（不声明，旧路径逐位不变）或这条已声明机制。
# **一次只声明一个**：这个开关是单值解析（`goal_matching_declaration`），没有
# 任何"两个一起开"的形态。
DECLARED_GOAL_MATCHING_MECHANISMS: tuple[str, ...] = (
    "none", GOAL_DIRECTED_MATCHING_MECHANISM)
_MECHANISM_SCHEMAS = {
    GOAL_DIRECTED_MATCHING_MECHANISM: GOAL_DIRECTED_MATCHING_SCHEMA,
}
# 打分项的声明权重（一个**信号单位**：与既有的归一化正质量同一量级，也与既有的
# "治理记忆裁决"奖励同为 1.0 —— 本项目里"能决定目标的是什么"一直是这个量级）。
#
# 为什么不是 1/3（如实记录这份声明是怎么定的，不藏）：合成夹具上的端到端核对
# （`tests/integration/test_text_goal_matching_production.py`，前向已知的成员）显示，
# 权重 1/3 时这一项在所有候选之间的最大差距是 1/3，而"从未试过"的探索质量本身也是
# 1/3 量级——目标段说了什么**不足以**改变"这一轮发哪个符号"（跟着声明走的比例与乱猜
# 无异）。1.0 使这一项在**它自己的声明量级**上成为决定性的一条：它仍然只加分、仍然
# 有界、仍然不改任何门，但"环境声明的目标"真的能压过探索噪声。这是声明值，不是从
# 真机结果调出来的：真机跑的是同一个 1.0。
GOAL_MATCH_PREFERENCE_WEIGHT = 1.0

# 声明的**目标段**记录（环境侧写的说明性文档，写进描述符 metadata 与运行事实）。
GOAL_SEGMENT_DECLARATION_SCHEMA = "environment-declared-goal-segment-v1"
# 声明的**目标段实例**（环境侧每一帧解析出来的那一段；主体只读它）。
GOAL_SEGMENT_INSTANCE_SCHEMA = "environment-declared-goal-segment-instance-v1"
# 已声明的定位器（闭集；未知定位器失败闭合，绝不回退到另一个）。
# ``declared-symbol-after-statement-v1``：当前完整语句结束之后，观察窗口里第
# ``segment_offset`` 个（0 起）属于**声明产出符号域**的码位，从它开始取
# ``segment_length`` 个连续同类码位。它只按位置与声明域定位，不解析语义。
GOAL_SEGMENT_LOCATOR_SYMBOL_AFTER_STATEMENT = (
    "declared-symbol-after-statement-v1")
DECLARED_GOAL_SEGMENT_LOCATORS: tuple[str, ...] = (
    GOAL_SEGMENT_LOCATOR_SYMBOL_AFTER_STATEMENT,
)
# 目标缺失的**稳定原因码**（写进轨迹；"没有目标"永远不是"目标为空"）。
GOAL_MATCH_ABSENT_NO_OBSERVATION_WINDOW = "no-observation-window"
GOAL_MATCH_ABSENT_NO_STATEMENT = "no-complete-statement-current"
GOAL_MATCH_ABSENT_STATEMENT_BEFORE_WINDOW = "statement-ends-before-window"
GOAL_MATCH_ABSENT_STATEMENT_AFTER_WINDOW = "statement-ends-outside-window"
GOAL_MATCH_ABSENT_NOT_ENOUGH_SYMBOLS = "fewer-declared-symbols-after-statement"
GOAL_MATCH_ABSENT_SEGMENT_OUTSIDE_WINDOW = "declared-segment-outside-window"
# 声明了通道但这一帧根本没有目标段实例可读（身体没给出声明）：同样严格 0.0，
# 并如实标注——绝不拿一条旧实例顶替"这一帧的目标"。
GOAL_MATCH_ABSENT_INSTANCE_UNAVAILABLE = "no-declared-goal-segment-instance"
GOAL_MATCH_ABSENT_REASONS: tuple[str, ...] = (
    GOAL_MATCH_ABSENT_NO_OBSERVATION_WINDOW,
    GOAL_MATCH_ABSENT_NO_STATEMENT,
    GOAL_MATCH_ABSENT_STATEMENT_BEFORE_WINDOW,
    GOAL_MATCH_ABSENT_STATEMENT_AFTER_WINDOW,
    GOAL_MATCH_ABSENT_NOT_ENOUGH_SYMBOLS,
    GOAL_MATCH_ABSENT_SEGMENT_OUTSIDE_WINDOW,
    GOAL_MATCH_ABSENT_INSTANCE_UNAVAILABLE,
)
# 候选一侧的稳定原因码（"目标声明了，但没有任何成员预测出被比较的那一维"）。
GOAL_MATCH_NO_MEMBER_PREDICTION = "no-member-predicted-the-declared-dimension"
GOAL_MATCH_UNDECLARED = "goal-matching-undeclared"
_LOCATOR_RULE = (
    "locate the end of the complete statement that is current for this "
    "observation (its own source position and statement text, both the "
    "environment's recorded facts), walk forward inside the observation window "
    "and count code points that belong to the declared production-symbol domain; "
    "the (segment_offset+1)-th such code point starts the goal segment, which "
    "then takes segment_length consecutive declared-symbol code points; the "
    "segment's value is the declared symbol identity of each of its code points "
    "and is compared with the declared prediction dimension(s) that carry the "
    "subject's own production. The locator is pure position + declared domain: "
    "it computes no arithmetic, and the subject side hardcodes no position, "
    "length or symbol")


def require_goal_matching_mechanism(mechanism: Any) -> str:
    """机制取值闭集（失败闭合：未知 id 绝不回退到缺省或另一条机制）。"""
    if not isinstance(mechanism, str) \
            or mechanism not in _MECHANISM_SCHEMAS:
        raise ValueError(
            f"unknown goal-matching mechanism {mechanism!r}; the declared "
            f"mechanisms are {list(DECLARED_GOAL_MATCHING_MECHANISMS)}")
    return mechanism


def goal_matching_mechanism_schema(mechanism: str) -> str:
    """机制 → 它的结构 schema（未知机制没有 schema，失败闭合）。"""
    return _MECHANISM_SCHEMAS[require_goal_matching_mechanism(mechanism)]


def require_declared_goal_locator(locator: Any) -> str:
    """定位器取值闭集（失败闭合：未知定位器绝不回退到另一个）。"""
    if not isinstance(locator, str) or locator not in DECLARED_GOAL_SEGMENT_LOCATORS:
        raise ValueError(
            f"unknown declared goal-segment locator {locator!r}; the declared "
            f"locators are {list(DECLARED_GOAL_SEGMENT_LOCATORS)}")
    return locator


def _require_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"{name} must be a non-negative integer (a declared constant, got "
            f"{value!r})")
    return int(value)


def _require_positive_length(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            f"{name} must be a positive integer (a declared constant, got "
            f"{value!r})")
    return int(value)


def _require_finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number (got {value!r})")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive (got {value!r})")
    return number


@dataclass(frozen=True)
class GoalMatchingDeclaration:
    """本次运行声明的目标匹配通道（纯数据；**环境侧**声明，主体只读）。

    字段全部是声明事实，不是规则：

    - ``mechanism`` / ``schema``：机制 id 与它自己的结构 schema（必须成对）；
    - ``segment_locator``：闭集里的定位器 id；``segment_offset`` /
      ``segment_length`` 是它的**声明参数**（第几段、取多长）；
    - ``predicted_dimensions``：预测侧要跟目标段逐项比较的观察维度名（由环境
      声明——"我自己的产出显示在哪一维"，主体不认识这个名字的来历）；
    - ``distance_scale``：距离的声明归一尺度（正数）；距离除以它再截到 [0, 1]，
      因此打分项恒有界。环境按自己的观察编码声明给出这个常量；
    - ``value_range``：目标段与预测值所在的声明取值范围（只读事实，写进轨迹）。

    任何一项越界 / 未知（机制、schema、定位器、参数、权重）都在构造时抛错：
    绝不静默换一个值。**权重越界**（非有限或不在 ``[0, 1]``）一律拒绝。
    """

    mechanism: str
    segment_locator: str
    predicted_dimensions: tuple[str, ...]
    distance_scale: float
    segment_offset: int = 0
    segment_length: int = 1
    value_range: tuple[float, float] = (-1.0, 1.0)
    schema: str | None = None
    preference_weight: float = GOAL_MATCH_PREFERENCE_WEIGHT

    def __post_init__(self) -> None:
        require_goal_matching_mechanism(self.mechanism)
        declared_schema = goal_matching_mechanism_schema(self.mechanism)
        if self.schema is None:
            object.__setattr__(self, "schema", declared_schema)
        elif self.schema != declared_schema:
            raise ValueError(
                f"declared goal-matching schema {self.schema!r} is not the "
                f"schema of mechanism {self.mechanism!r} ({declared_schema!r})")
        require_declared_goal_locator(self.segment_locator)
        object.__setattr__(self, "segment_offset", _require_non_negative_int(
            self.segment_offset, "segment_offset"))
        object.__setattr__(self, "segment_length", _require_positive_length(
            self.segment_length, "segment_length"))
        dimensions = tuple(self.predicted_dimensions)
        if not dimensions or any(
                not isinstance(item, str) or not item.strip()
                for item in dimensions):
            raise ValueError(
                "predicted_dimensions must be a non-empty tuple of non-empty "
                "observation dimension names")
        if len(set(dimensions)) != len(dimensions):
            raise ValueError("predicted_dimensions cannot repeat a dimension")
        object.__setattr__(self, "predicted_dimensions", dimensions)
        object.__setattr__(self, "distance_scale", _require_finite_positive(
            self.distance_scale, "distance_scale"))
        low, high = (float(self.value_range[0]), float(self.value_range[1]))
        if not (math.isfinite(low) and math.isfinite(high)) or not low < high:
            raise ValueError(
                "value_range must be a finite ordered (low, high) pair with "
                "low < high")
        object.__setattr__(self, "value_range", (low, high))
        weight = float(self.preference_weight)
        if isinstance(self.preference_weight, bool) \
                or not isinstance(self.preference_weight, (int, float)) \
                or not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
            raise ValueError(
                "the declared goal-matching preference weight must be finite and "
                f"inside [0, 1] (got {self.preference_weight!r}); an out-of-range "
                "weight is refused instead of being clamped")
        object.__setattr__(self, "preference_weight", weight)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "mechanism": self.mechanism,
            "segment_locator": self.segment_locator,
            "segment_offset": int(self.segment_offset),
            "segment_length": int(self.segment_length),
            "segment_locator_rule": _LOCATOR_RULE,
            "declared_by": "text-environment-body",
            "predicted_dimensions": list(self.predicted_dimensions),
            "distance_scale": float(self.distance_scale),
            "value_range": [float(self.value_range[0]),
                            float(self.value_range[1])],
            "goal_segment_declaration_schema": GOAL_SEGMENT_DECLARATION_SCHEMA,
            "preference_weight": float(self.preference_weight),
            "penalty_max_fraction": 0.0,
            "changes_any_weight": False,
            "changes_any_verdict": False,
            "task_credit": False,
            "absent_value": 0.0,
        }


def goal_matching_declaration(
    mechanism: str | None, *,
    segment_locator: str = GOAL_SEGMENT_LOCATOR_SYMBOL_AFTER_STATEMENT,
    segment_offset: int = 0,
    segment_length: int = 1,
    predicted_dimensions: tuple[str, ...] = (),
    distance_scale: float = 1.0,
    value_range: tuple[float, float] = (-1.0, 1.0),
) -> GoalMatchingDeclaration | None:
    """声明解析（失败闭合）：``None``/``"none"`` → 不声明；未知 id → 抛错。

    "一次只声明一个"：返回值只有 ``None`` 或**一条**声明，没有列表形态。
    """
    if mechanism is None:
        return None
    if not isinstance(mechanism, str):
        raise ValueError("a declared goal-matching mechanism must be a string")
    if mechanism == "none":
        return None
    return GoalMatchingDeclaration(
        mechanism=mechanism, segment_locator=segment_locator,
        segment_offset=segment_offset, segment_length=segment_length,
        predicted_dimensions=tuple(predicted_dimensions),
        distance_scale=distance_scale, value_range=value_range)


def goal_segment_instance(record: Any) -> dict[str, Any]:
    """校验并读出环境声明的**目标段实例**（失败闭合的唯一读取入口）。

    合法实例必须写明：schema、声明机制、定位器与它的参数、``declared``（这一帧
    到底有没有目标）、以及与声明一致的 ``goal_dimensions`` / ``goal_values`` /
    ``predicted_dimensions``。**缺失是一个合法实例**（``declared=False`` +
    ``absent_reason`` 在闭集里），缺失时该项严格为 0.0；而**结构非法**（schema 不
    对、维度与值长度不符、值非有限、声明的缺失原因不在闭集里）一律抛错——绝不把
    一份坏声明读成"没有目标"。
    """
    if not isinstance(record, Mapping):
        raise ValueError(
            "a declared goal-segment instance must be a mapping of declared "
            "facts; a missing instance is refused instead of being read as 'no "
            "goal'")
    if record.get("schema") != GOAL_SEGMENT_INSTANCE_SCHEMA:
        raise ValueError(
            f"unknown goal-segment instance schema {record.get('schema')!r}; the "
            f"declared schema is {GOAL_SEGMENT_INSTANCE_SCHEMA!r}")
    mechanism = require_goal_matching_mechanism(record.get("mechanism"))
    locator = require_declared_goal_locator(record.get("segment_locator"))
    offset = _require_non_negative_int(record.get("segment_offset"),
                                       "segment_offset")
    length = _require_positive_length(record.get("segment_length"),
                                      "segment_length")
    declared = record.get("declared")
    if not isinstance(declared, bool):
        raise ValueError(
            "a declared goal-segment instance must state 'declared' as a real "
            "boolean (a missing goal is declared=False with a declared reason, "
            "never an absent field)")
    reason = record.get("absent_reason")
    dimensions = tuple(record.get("goal_dimensions") or ())
    values = tuple(record.get("goal_values") or ())
    predicted = tuple(record.get("predicted_dimensions") or ())
    if any(not isinstance(item, str) or not item.strip() for item in predicted):
        raise ValueError(
            "predicted_dimensions must be a tuple of non-empty observation "
            "dimension names")
    if declared:
        if reason is not None:
            raise ValueError(
                "a declared goal segment cannot carry an absence reason")
        if not dimensions or len(dimensions) != len(values):
            raise ValueError(
                "a declared goal segment needs one goal dimension per declared "
                "value")
        if any(not isinstance(item, str) or not item.strip()
               for item in dimensions):
            raise ValueError(
                "goal_dimensions must be non-empty observation dimension names")
        if not predicted:
            raise ValueError(
                "a declared goal segment must name the prediction dimension(s) "
                "it is compared with")
        numbers: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)):
                raise ValueError(
                    f"a declared goal value must be a finite real number "
                    f"(got {value!r})")
            numbers.append(float(value))
        values = tuple(numbers)
    else:
        if reason not in GOAL_MATCH_ABSENT_REASONS:
            raise ValueError(
                f"a missing goal segment must carry one of the declared absence "
                f"reasons {list(GOAL_MATCH_ABSENT_REASONS)} (got {reason!r}); an "
                "undeclared reason is never read as 'no goal'")
        if dimensions or values:
            raise ValueError(
                "a missing goal segment cannot carry goal dimensions or values; "
                "'no goal' is not 'an empty goal'")
    return {
        "schema": record["schema"],
        "mechanism": mechanism,
        "segment_locator": locator,
        "segment_offset": offset,
        "segment_length": length,
        "declared": declared,
        "absent_reason": reason,
        "goal_dimensions": tuple(str(item) for item in dimensions),
        "goal_values": tuple(values),
        "predicted_dimensions": tuple(str(item) for item in predicted),
        "source": (None if not isinstance(record.get("source"), Mapping)
                   else dict(record["source"])),
    }


def bounded_goal_match_term(
    distance: float, *, weight: float = GOAL_MATCH_PREFERENCE_WEIGHT,
) -> float:
    """把**有界距离**折算成打分的正项（唯一实现）。

    ``term = weight * (1 - distance)``，其中 ``distance`` 已在 [0, 1] 内：

    - 距离越小分越高（"做了它，下一帧会不会更像目标"）；
    - 恒在 ``[0, weight] ⊆ [0, 1]``：正项、有界，**永不扣分**，因此它不会把整池
      压成非正（"永久沉默"是本项目实测过的失败形状）；
    - ``distance`` 非有限时抛错（绝不静默当成 0 或 1）。
    """
    if isinstance(distance, bool) or not isinstance(distance, (int, float)):
        raise TypeError("a goal-match distance must be a real number")
    value = float(distance)
    if not math.isfinite(value):
        raise ValueError("a goal-match distance must be finite")
    declared_weight = float(weight)
    if not math.isfinite(declared_weight) or not 0.0 <= declared_weight <= 1.0:
        raise ValueError(
            "the goal-match weight must be finite and inside [0, 1] (got "
            f"{weight!r})")
    bounded = min(1.0, max(0.0, value))
    return declared_weight * (1.0 - bounded)


def goal_match_distance(
    predicted: float, goal: float, *, distance_scale: float,
) -> float:
    """一对（预测值, 目标值）的**有界归一距离**（唯一实现）。

    ``min(1, |预测 - 目标| / distance_scale)``：预测与目标都在同一条声明编码的
    值空间里（例如声明符号身份值），``distance_scale`` 是环境声明的正尺度（两个
    声明符号身份值之间的最大间距），因此距离恰好落在 ``[0, 1]``。任何非有限输入
    一律抛错：绝不把 NaN 当成 0（"距离为零"是最像目标的那一端，它必须来自真实的
    相等，而不是来自一个坏数）。
    """
    numbers: list[float] = []
    for value in (predicted, goal):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("a goal-match value must be a real number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("a goal-match value must be finite")
        numbers.append(number)
    scale = float(distance_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("the declared distance scale must be finite and positive")
    return min(1.0, abs(numbers[0] - numbers[1]) / scale)


def goal_match_term(
    pairs: Any, *, distance_scale: float,
    weight: float = GOAL_MATCH_PREFERENCE_WEIGHT,
) -> tuple[float, float, tuple[float, ...]]:
    """一组 ``(预测值, 目标值)`` 对 → ``(距离, 相似度, 每对的距离)``（唯一实现）。

    距离 = 各对归一距离的算术平均；相似度 = ``1 - 距离``；打分项 =
    ``weight * 相似度``（见 :func:`bounded_goal_match_term`）。空序列抛错：
    "没有目标"必须由调用方显式处理为严格 0.0，绝不从这里拿到一个"完美的空目标"。
    """
    items = tuple(pairs)
    if not items:
        raise ValueError(
            "a goal-match term needs at least one (predicted, goal) pair; an "
            "empty goal is not a goal that is already matched")
    distances = tuple(
        goal_match_distance(predicted, goal, distance_scale=distance_scale)
        for predicted, goal in items)
    distance = sum(distances) / float(len(distances))
    return (distance, 1.0 - distance, distances)
