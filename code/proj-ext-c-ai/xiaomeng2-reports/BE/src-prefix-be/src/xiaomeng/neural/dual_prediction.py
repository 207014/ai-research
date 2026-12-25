# -*- coding: utf-8 -*-
"""DN 双预测对比：让同一次真实转移同时产出加性表预测与 DN 前向预测。

**本模块做什么**

`AdaptiveCore` 的加性表预测是既有路径，本模块不参与、不替换、不削弱它。本模块
只做三件可观测、可审计的事：

1. 把真实观察向量**确定性**地投影到 DN 计算子图的输入宽度（无随机、无壁钟、
   无设备、无数据统计量、无任务特化）；
2. 记录 DN 计算子图的前向预测；
3. 用与 `AdaptiveCore.compute_error` **同构**的残差语义
   （``residual = observed - predicted``、``absolute_residual = |residual|``、
   场级 ``total = Σ absolute_residual``）计算 DN 预测与真实 after 观察的误差。

**为什么必须做投影**

DN 节点激活被约束在 [0, 1]（`graph.py:145-146`），前激活是
``Σ_k x_k · latent_k``，输入节点 latent 取 ``1/input_dim``，因此前激活等于输入
的均值。若直接喂原始观察（``luma_mean`` 可达 255），前激活必然饱和到 1.0，DN
的预测就与输入完全无关。因此这里使用**固定、单调、有界**的压缩：

.. code-block:: text

    squash(v) = v / (1 + |v|)        ∈ (-1, 1)

它不依赖数据统计量，也不针对任何具体维度、具体输入或 133 这个维数做特化。
负值在 DN 侧会被激活钳制到 0，本模块如实保留该事实，不做掩盖。

**误差为什么在原始观察空间度量**

DN 预测与真实 after 观察必须在**同一单位、同一维度集**上比较，才能与既有
`compute_error` 的误差直接对照，而不是各说各话。因此误差的 observed 一侧取
**原始**观察值的桶均值（不 squash），predicted 一侧取 DN 的前向输出。输出节点
的 latent 是实数向量（`graph.py:125`，无 [0,1] 约束），所以"原始幅度"对 DN 而言
并非硬上限——本模块不替 DN 预设它能否表达该幅度，只如实测量。

**诚实边界**

- 本模块不修改 `AdaptiveCore`，不写 P1 账本，不改变 episode/验证语义；
- 本模块只**读**计算子图（`ComputeSubgraph.predict` 内部只读 VERIFIED 拓扑，
  不产生任何图变异）；
- 本模块不宣称 DN 已具备表达力，也不宣称 DN 优于加性表。实测中 DN 前向存在
  1 维信息瓶颈（见 `docs/architecture/DN前向信息瓶颈-单标量激活-20260909.md`），
  双预测对比的作用正是**如实暴露**该差距，而不是掩盖它。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from xiaomeng.modalities.vision.observation_encoding import OBSERVATION_DIMENSIONS

__all__ = [
    "DN_ERROR_SPACE",
    "DN_INPUT_DIMENSIONS",
    "DN_PROJECTION_TAG",
    "DN_RELATION_ID",
    "DNErrorCell",
    "DNErrorField",
    "DualPredictionError",
    "dn_abstain_field",
    "dn_dimension_names",
    "dn_error_field",
    "dn_input_vector",
    "dn_scale_comparison",
    "observation_bucket_means",
    "squash_observation_value",
]

# "观察量级 vs DN 输出量级"事实的身份标签（写进读取路径记录与既有事件）。
DN_SCALE_COMPARISON_SCHEMA = "dn-observation-scale-comparison-v1"

# DN 输入通道的**规范维序**：`dn_input_vector` 按它构造输入，因此"第 k 个输入位"
# 永远对应 `DN_INPUT_DIMENSIONS[k]`。逐维命名（`dn_prediction_values`）与它**必须
# 用同一个序列**，否则"第 k 维预测"配到的不是"第 k 维观察"。
#
# 反例（T32 修复的既有缺陷）：按**映射插入顺序**命名。`encode_visual_observation`
# 的插入顺序在索引 7 起与规范维序不同（先 spatial 块、后 sig 块），于是 104/148 维
# 被贴上了别的通道的预测值；而误差场（本模块 `dn_error_field`）与生长残差
# （`growth.systematic_residuals`）都是按**位置**（规范序）取用——同一个维度名
# 在两处会得到不同的预测值。
DN_INPUT_DIMENSIONS: tuple[str, ...] = OBSERVATION_DIMENSIONS

# 投影规则的身份标签：写入记录以便审计"这批 DN 预测是怎么喂进去的"。
DN_PROJECTION_TAG = "dn-observation-projection-v1"
# 误差所在单位空间：原始观察单位（与 compute_error 同空间，可直接对照）。
DN_ERROR_SPACE = "observation-raw"
# DN 的**观察-only** 前向关系标识（与 `compute_subgraph.OBSERVATION_ONLY_RELATION_ID`
# 同字面）。动作条件化前向有它自己的关系标识
# （`compute_subgraph.ACTION_RELATION_PREFIX + 动作规范串`），调用方必须显式传入，
# 否则误差格会把一个与动作有关的预测标成"只吃观察"。
DN_RELATION_ID = "dn-forward:observation-only"

ALIGNMENT_ALIGNED = "ALIGNED"
ALIGNMENT_MISSING = "MISSING"
ALIGNMENT_MISALIGNED = "MISALIGNED"
_ALIGNMENTS = (ALIGNMENT_ALIGNED, ALIGNMENT_MISSING, ALIGNMENT_MISALIGNED)

_TOLERANCE = 1e-9


class DualPredictionError(ValueError):
    """双预测对比的输入不合法：宁可拒绝，也不伪造观察维度或残差。"""


def squash_observation_value(value: float) -> float:
    """把无界观察值确定性压缩到 (-1, 1)，单调且不依赖任何数据统计量。"""
    number = _finite(value, "observation value")
    return number / (1.0 + abs(number))


def dn_dimension_names(
    width: int, *, dimensions: Sequence[str] = DN_INPUT_DIMENSIONS
) -> tuple[str, ...]:
    """给出 DN 输出各维对应的观察维度名。

    当宽度与观察维数一致时，映射是一对一的，直接沿用规范维度名（审计可读）；
    否则各维是若干观察维度的桶，用确定性的桶名。
    """
    _positive_int(width, "width")
    names = tuple(str(name) for name in dimensions)
    if not names:
        raise DualPredictionError("observation dimensions cannot be empty")
    if width == len(names):
        return names
    return tuple(f"dn_bucket_{index:03d}" for index in range(width))


def dn_input_vector(
    values: Mapping[str, float],
    width: int,
    *,
    dimensions: Sequence[str] = DN_INPUT_DIMENSIONS,
) -> tuple[float, ...]:
    """把一次真实观察投影成 DN 计算子图的输入向量。

    规则（固定、可复现）：

    1. 按规范维度顺序取值；缺少任何规范维度即拒绝，绝不以 0 冒充缺失的观察；
    2. 每个值先做 ``squash``，再按 ``bucket = (index * width) // len(values)``
       归入桶并取桶内均值，使前激活落在 [0, 1] 内而不饱和；
    3. 宽度大于观察维数时，多出的输入位取 0.0（结构占位，不是观察值）。
    """
    _positive_int(width, "width")
    ordered = _ordered_values(values, dimensions)
    count = len(ordered)
    totals = [0.0] * width
    counts = [0] * width
    for index, raw in enumerate(ordered):
        bucket = (index * width) // count
        totals[bucket] += squash_observation_value(raw)
        counts[bucket] += 1
    return tuple(totals[index] / counts[index] if counts[index] else 0.0
                 for index in range(width))


def observation_bucket_means(
    values: Mapping[str, float],
    width: int,
    *,
    dimensions: Sequence[str] = DN_INPUT_DIMENSIONS,
) -> tuple[float, ...]:
    """按同一分桶规则给出**原始单位**的观察桶均值，用于误差对齐。

    这里不做 squash：误差必须与既有 `compute_error` 落在同一单位空间。若要求
    的宽度大于观察维数，则存在没有观察支撑的桶——此时拒绝计算，不伪造 0。
    """
    _positive_int(width, "width")
    ordered = _ordered_values(values, dimensions)
    count = len(ordered)
    if width > count:
        raise DualPredictionError(
            "cannot align more prediction dimensions than observed dimensions: "
            f"{width} > {count}")
    totals = [0.0] * width
    counts = [0] * width
    for index, raw in enumerate(ordered):
        bucket = (index * width) // count
        totals[bucket] += raw
        counts[bucket] += 1
    for index in range(width):
        if not counts[index]:
            raise DualPredictionError(
                f"observation bucket {index} has no observed dimension")
    return tuple(totals[index] / counts[index] for index in range(width))


@dataclass(frozen=True)
class DNErrorCell:
    """一个 DN 预测维度上的冻结误差格；绝不伪造数值残差。

    字段与 `adaptive_core.ErrorCell` 同构（同样的对齐语义、同样的
    ``residual = observed - predicted`` 约定），但它是**独立类型**：DN 误差
    不是 `AdaptiveCore` 的误差，不能混入 P1 账本的误差身份链。
    """

    dimension: str
    time_index: int
    environment_id: str
    relation_id: str
    alignment: str
    predicted: float | None = None
    observed: float | None = None
    residual: float | None = None
    absolute_residual: float | None = None

    def __post_init__(self) -> None:
        dimension = _text(self.dimension, "dimension")
        time_index = _int(self.time_index, "time_index")
        environment_id = _text(self.environment_id, "environment_id")
        relation_id = _text(self.relation_id, "relation_id")
        alignment = _text(self.alignment, "alignment")
        if alignment not in _ALIGNMENTS:
            raise DualPredictionError(f"unsupported alignment: {alignment}")
        predicted = None if self.predicted is None else _finite(self.predicted, "predicted")
        observed = None if self.observed is None else _finite(self.observed, "observed")
        if alignment == ALIGNMENT_ALIGNED:
            if predicted is None or observed is None:
                raise DualPredictionError(
                    "ALIGNED dn error cell requires predicted and observed")
            residual = float(observed) - float(predicted)
            absolute = abs(residual)
            if self.residual is None or not _close(self.residual, residual):
                raise DualPredictionError(
                    "ALIGNED residual must equal observed - predicted")
            if self.absolute_residual is None or not _close(self.absolute_residual, absolute):
                raise DualPredictionError(
                    "ALIGNED absolute_residual must equal abs(residual)")
        else:
            if self.residual is not None or self.absolute_residual is not None:
                raise DualPredictionError(
                    "MISALIGNED/MISSING dn error cells must not fabricate residuals")
            residual = None
            absolute = None
        for name, value in (("dimension", dimension), ("time_index", time_index),
                            ("environment_id", environment_id),
                            ("relation_id", relation_id), ("alignment", alignment),
                            ("predicted", predicted), ("observed", observed),
                            ("residual", residual), ("absolute_residual", absolute)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"dimension": self.dimension, "time_index": self.time_index,
                "environment_id": self.environment_id, "relation_id": self.relation_id,
                "alignment": self.alignment, "predicted": self.predicted,
                "observed": self.observed, "residual": self.residual,
                "absolute_residual": self.absolute_residual}


@dataclass(frozen=True)
class DNErrorField:
    """一次转移的 DN 侧误差场；场级汇总只能由格推导，不能外部编造。

    ``alignment_status`` 与格集合一致：全 ALIGNED → ALIGNED；无格 → MISSING。
    ``diagnostic`` 记录"为什么没有数值残差"（abstain 或对比源不可用），
    因此 abstain 是被**如实记录**的，而不是被悄悄吞掉。
    """

    prediction_id: str
    cells: tuple[DNErrorCell, ...] = ()
    space: str = DN_ERROR_SPACE
    diagnostic: str | None = None
    total_absolute_residual: float | None = None
    alignment_status: str | None = None

    def __post_init__(self) -> None:
        prediction_id = _text(self.prediction_id, "prediction_id")
        cells = tuple(self.cells)
        if not all(isinstance(cell, DNErrorCell) for cell in cells):
            raise DualPredictionError("dn error cells must be DNErrorCell objects")
        space = _text(self.space, "space")
        if self.diagnostic is not None:
            diagnostic = _text(self.diagnostic, "diagnostic")
        else:
            diagnostic = None
        total = sum(0.0 if cell.absolute_residual is None
                    else float(cell.absolute_residual) for cell in cells)
        alignments = {cell.alignment for cell in cells}
        if not cells:
            field_status = ALIGNMENT_MISSING
        elif alignments == {ALIGNMENT_ALIGNED}:
            field_status = ALIGNMENT_ALIGNED
        elif alignments == {ALIGNMENT_MISSING}:
            field_status = ALIGNMENT_MISSING
        elif alignments == {ALIGNMENT_MISALIGNED}:
            field_status = ALIGNMENT_MISALIGNED
        else:
            field_status = "MIXED"
        if self.total_absolute_residual is None:
            total_value = total
        else:
            total_value = _finite(self.total_absolute_residual,
                                  "total_absolute_residual")
            if total_value < 0.0 or not _close(total_value, total):
                raise DualPredictionError(
                    "total_absolute_residual must equal the derived cell summary")
        if self.alignment_status is not None and self.alignment_status != field_status:
            raise DualPredictionError(
                "alignment_status must equal the derived field alignment")
        for name, value in (("prediction_id", prediction_id), ("cells", cells),
                            ("space", space), ("diagnostic", diagnostic),
                            ("total_absolute_residual", total_value),
                            ("alignment_status", field_status)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"prediction_id": self.prediction_id,
                "cells": [cell.to_dict() for cell in self.cells],
                "space": self.space, "diagnostic": self.diagnostic,
                "total_absolute_residual": self.total_absolute_residual,
                "alignment_status": self.alignment_status}


def dn_error_field(
    *,
    prediction_id: str,
    prediction: Sequence[float],
    observed_values: Mapping[str, float],
    time_index: int,
    environment_id: str,
    dimensions: Sequence[str] = DN_INPUT_DIMENSIONS,
    relation_id: str = DN_RELATION_ID,
) -> DNErrorField:
    """用真实 after 观察计算 DN 预测的误差场。

    公式（与 `compute_error` 同构）：

    .. code-block:: text

        residual_i          = observed_bucket_i - dn_prediction_i
        absolute_residual_i = |residual_i|
        total_absolute_residual = Σ_i absolute_residual_i

    ``observed_bucket_i`` 是**真实 after 观察**的原始值（按同一分桶规则），
    因此换一帧输入，误差必然随之改变。

    ``relation_id`` 默认是修复前的 ``dn-forward:observation-only``（既有调用
    逐位不变）。动作条件化的预测必须传入它自己的关系标识，否则误差格会把一个
    与动作有关的预测标成"只吃观察"，那是错误的审计事实。
    """
    pid = _text(prediction_id, "prediction_id")
    relation = _text(relation_id, "relation_id")
    values = tuple(_finite(item, "prediction") for item in prediction)
    if not values:
        raise DualPredictionError("dn prediction must contain at least one dimension")
    targets = observation_bucket_means(observed_values, len(values),
                                       dimensions=dimensions)
    names = dn_dimension_names(len(values), dimensions=dimensions)
    report_time = _int(time_index, "time_index")
    environment = _text(environment_id, "environment_id")
    cells = []
    for index, predicted in enumerate(values):
        observed = targets[index]
        residual = observed - predicted
        cells.append(DNErrorCell(
            dimension=names[index], time_index=report_time,
            environment_id=environment, relation_id=relation,
            alignment=ALIGNMENT_ALIGNED, predicted=predicted, observed=observed,
            residual=residual, absolute_residual=abs(residual)))
    return DNErrorField(prediction_id=pid, cells=tuple(cells))


def dn_abstain_field(*, prediction_id: str, diagnostic: str) -> DNErrorField:
    """DN 侧没有可靠预测时的**如实记录**：零格、MISSING、保留原因。"""
    return DNErrorField(prediction_id=_text(prediction_id, "prediction_id"),
                        cells=(), diagnostic=diagnostic)


def dn_scale_comparison(field: DNErrorField) -> dict[str, Any] | None:
    """从一次转移的 DN 误差场里读出**两侧量级与比值**（纯事实，绝不外推）。

    为什么必须有它（实测，2026-09-17）：旧文字编码下窗口观察
    ``mean|obs| ≈ 0.0207`` 而 DN 创世输出 ``mean|pred| ≈ 0.258``，比值 ≈ 12.5；
    Drive 的声明可比带是 ``[0.2, 5]``，于是 DN 成员被排除、候选分数全同——
    "是否可比"这件事当时只能靠事后反推。把它写成事实之后，任何运行都能一眼诊断。

    量纲与误差场逐格对齐（同一批维度、同样的桶均值观察），因此这里的两个均值
    与 `total_absolute_residual` 属于同一个单位空间。没有格（弃权/未测量）时返回
    ``None``：**不许**编一个比值。
    """
    if not isinstance(field, DNErrorField):
        raise DualPredictionError("dn_scale_comparison requires a DNErrorField")
    cells = [cell for cell in field.cells
             if cell.predicted is not None and cell.observed is not None]
    if not cells:
        return None
    count = float(len(cells))
    prediction_mean = sum(abs(float(cell.predicted)) for cell in cells) / count
    observation_mean = sum(abs(float(cell.observed)) for cell in cells) / count
    return {
        "schema": DN_SCALE_COMPARISON_SCHEMA,
        "observation_dimensions": len(cells),
        "observation_mean_abs": observation_mean,
        "prediction_mean_abs": prediction_mean,
        "ratio": (None if observation_mean <= 0.0
                  else prediction_mean / observation_mean),
        "unit": "observation-encoded-units",
    }


def _ordered_values(
    values: Mapping[str, float], dimensions: Sequence[str]
) -> tuple[float, ...]:
    if not isinstance(values, Mapping):
        raise DualPredictionError("observation values must be a mapping")
    names = tuple(str(name) for name in dimensions)
    if not names:
        raise DualPredictionError("observation dimensions cannot be empty")
    missing = [name for name in names if name not in values]
    if missing:
        raise DualPredictionError(
            f"observation is missing {len(missing)} canonical dimensions; "
            f"first missing: {missing[0]}")
    return tuple(_finite(values[name], name) for name in names)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DualPredictionError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise DualPredictionError(f"{name} must be finite")
    return number


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DualPredictionError(f"{name} must be a non-empty string")
    return value.strip()


def _int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DualPredictionError(f"{name} must be an integer")
    return int(value)


def _positive_int(value: Any, name: str) -> int:
    number = _int(value, name)
    if number < 1:
        raise DualPredictionError(f"{name} must be a positive integer")
    return number


def _close(left: Any, right: float) -> bool:
    try:
        return abs(float(left) - float(right)) <= _TOLERANCE
    except (TypeError, ValueError):
        return False
