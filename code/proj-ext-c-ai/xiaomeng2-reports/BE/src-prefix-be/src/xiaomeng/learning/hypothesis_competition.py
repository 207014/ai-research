# -*- coding: utf-8 -*-
"""假设竞争的似然规则：由**假设自己的残差历史**导出，没有温度/权重常数。

**本模块解决什么问题**

`AdaptiveCore.settle_probe` 原来的后验规则是"预测与观测**逐位精确相等**才保留该
假设"。148 维连续观测上逐位相等的概率是 0，因此 `total` 恒为 0、每次结算都是
`UNRESOLVED`、belief 永不移动（见
`docs/architecture/关键缺口-假设竞争在连续观测上从未生效-20260909.md`）。
本模块提供**唯一**的替换规则：一个由残差导出的似然，它只依赖每个假设**自己过去
的残差**，不引入任何人为温度、先验、权重或可训练参数。

**似然推导（为什么是这个式子，而不是"看起来合理"的式子）**

对第 ``h`` 个假设、第 ``i`` 条已结算的转移、第 ``d`` 个预测维，残差
``r_i,d = observed_i,d - prediction_i,d``（原始观察单位）。假设每个残差来自
**零均值正态** ``N(0, σ_h,d²)``，且 ``σ_h,d²`` 未知。对未知方差的正确贝叶斯处理是
把方差积分掉，得到的不是正态而是**自由度 ν_h = n_h - 1 的学生 t 分布**
（``n_h`` = 该假设已结算的转移条数）：

.. code-block:: text

    p(r_i,d | h) = Γ((ν+1)/2) / [ Γ(ν/2) · sqrt(ν·π) · s_h,d ]
                   · ( 1 + r_i,d² / (ν · s_h,d²) ) ^ ( -(ν+1)/2 )

    s_h,d² = (1/n_h) Σ_i r_i,d²          ← 方差由**该假设自己的残差**估计

因此**没有任何温度或权重常数**：尺度 ``s_h,d`` 就是该假设在该维上的残差平方均值，
它随经历自己变化。ν = n_h - 1 也由证据决定（n_h 是真实结算条数）。

逐维、逐转移取对数并相加（t 分布是可乘的），只保留**与假设有关**的项（分母中的
常数项对所有假设相同，会在后验归一化时约掉）：

.. code-block:: text

    log ℓ_h = - Σ_d [ n_h·log s_h,d + ((n_h-1)/2 + n_h) · log( 1 + q_h,d ) ]
    q_h,d   = Σ_i r_i,d² / ((n_h-1) · Σ_i r_i,d²)      ← 与量纲无关的比值

推导细节：``Σ_i log(1 + r_i,d²/(ν s_h,d²))`` 无法逐条计算（只保存了充分统计量），
因此用同一维上残差同分布的一阶近似
``Σ_i log(1 + x_i) ≈ n_h · log(1 + mean(x))``。这一步是**唯一的近似**，它保持
"残差越大、似然越低""样本越多、判别越锐"两条单调性，并且不需要保存每一条残差。

**关于 n_h = 1**：ν = 0 时学生 t 没有定义，因此本模块要求 ``n_h ≥ 2``
（见 `MIN_RESIDUAL_SAMPLES`），n_h = 1 的假设**如实弃权**（该假设不参与本次后验，
竞争整体判为证据不足）。这不是放水，而是"一个样本估不出方差"这一统计事实。

**尺度为什么可以小到 0**：``s_h,d = 0`` 表示该假设在该维上**从未错过**。此时
``log(1 + q) = 0``（q 分母为 0 的极限），且 ``n_h·log s`` 项发散到 -∞——即"完美
预测"被赋予最高似然，而不是被替换成一个任意下限。这是式子本身的结果，不是常数。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Optional

from xiaomeng.core.action_identity import canonical_action_parameters_json
from xiaomeng.neural.action_parameters import ACTION_ENCODING_DECLARED_SCHEMA
from xiaomeng.neural.dual_prediction import (
    DN_INPUT_DIMENSIONS,
    dn_dimension_names,
    dn_input_vector,
)
__all__ = [
    "DN_HYPOTHESIS_ID",
    "DN_HYPOTHESIS_RELATION_KIND",
    "DN_DIMENSION_CONTRACT_VERSION",
    "MIN_RESIDUAL_SAMPLES",
    "CANDIDATE_SCORING_SCHEMA",
    "HOLDOUT_FRACTION",
    "DNHypothesisError",
    "DNHypothesisBinding",
    "HypothesisResidualStats",
    "aggregate_log_likelihood",
    "candidate_action_scoring",
    "dimension_contract_report",
    "dimension_order_digest",
    "dn_prediction_values",
    "holdout_window_size",
    "influence_weights",
    "log_sum_exp",
    "member_residual_scale",
    "normalized_prediction_shift",
    "paired_dn_weight_replay",
    "posterior_from_likelihoods",
    "uniform_prior",
]

# 竞争规则的身份标签：写进既有事件负载，便于审计"这一次用哪条规则结算的"。
DN_HYPOTHESIS_RELATION_KIND = "dn-compute-subgraph-forward"
DN_HYPOTHESIS_ID = "dn-subgraph-forward"

# 候选动作评分链的 schema 标签（T31，L1）。它只写进**既有**事件负载。
CANDIDATE_SCORING_SCHEMA = "candidate-action-scoring-v1"
# 留出比例：与 T19 的 `SUPPORT_FRACTION=0.8` **同一口径**——留出 = 时间上最近的 20%。
# 这里用它决定"影响权门槛"的留出窗口，因此留出证据真的参与权重，不是旁注。
HOLDOUT_FRACTION = 0.8

# 证据下限：n = 1 时学生 t 的自由度 ν = n - 1 = 0 无定义（一个样本估不出方差），
# 因此一个假设至少要**两条**已结算的真实转移才允许参与后验。低于该下限时本模块
# 不返回任何后验，`settle_probe` 如实判 UNRESOLVED 且 belief 不变。
MIN_RESIDUAL_SAMPLES = 2

# DN 逐维命名契约的**身份标签**（T33 起写进运行事件、检查点与运行摘要）。
#
# 含义：`DNHypothesisBinding` 构造 DN 输入所用的序，与它给输出通道命名所用的序
# 是**同一个**序，且该序在运行时实例上逐位等于 `DN_INPUT_DIMENSIONS`（T32 的
# 规范维序）。它只在契约本身改变时递增，不是可调参数，也不参与任何计算：它的
# 唯一作用是让每条 L2 证据**自证**自己是在哪一条契约下生成的——旧口径（按观察
# 映射插入顺序命名）下累积的残差统计与评分记录，因此不可能被误当成当前证据。
DN_DIMENSION_CONTRACT_VERSION = "dn-canonical-dimension-order-v1"


def dimension_order_digest(order: Any) -> str:
    """一个**实际被使用的**维序的确定性摘要（只用于审计比对，不参与任何计算）。

    摘要只依赖"有序的维度名序列"本身（连同它的长度），因此任何一方都能从
    自己的序列独立重算：探针用自己的 `DN_INPUT_DIMENSIONS` 重算出的摘要，与
    运行事件里记下的摘要相等，就证明"运行时实例当时用的就是这个序"。
    """
    names = tuple(str(name) for name in order)
    payload = json.dumps({"count": len(names), "dimensions": list(names)},
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dimension_contract_report(order: Any, *, expected: Any = None) -> dict[str, Any]:
    """把"运行时实例上的实际维序"折算成可写进事件的契约报告（纯函数，只读）。

    - ``order``：**运行时实例自己**暴露的序（例如
      ``DNHypothesisBinding.dimension_order``），不是"默认参数应该是什么"；
    - ``expected``：期望的规范序，默认 `DN_INPUT_DIMENSIONS`；
    - ``matches_canonical``：逐位相等才为真；不等时给出**第一个不同的下标**
      （长度不同也算不同，缺失位置记 ``None``），供失败闭合与审计定位使用。

    本函数**不**判定"哪个序更好"，也不修改任何输入：它只是把事实写下来。
    """
    names = tuple(str(name) for name in order)
    canonical = tuple(str(name) for name in
                      (DN_INPUT_DIMENSIONS if expected is None else expected))
    first_mismatch: Optional[int] = None
    for index in range(max(len(names), len(canonical))):
        left = names[index] if index < len(names) else None
        right = canonical[index] if index < len(canonical) else None
        if left != right:
            first_mismatch = index
            break
    matches = names == canonical
    return {
        "contract_version": DN_DIMENSION_CONTRACT_VERSION,
        "order_source": "runtime-instance-order",
        "dimension_count": len(names),
        "canonical_dimension_count": len(canonical),
        "dimension_order_digest": dimension_order_digest(names),
        "canonical_dimension_order_digest": dimension_order_digest(canonical),
        "matches_canonical": matches,
        "first_mismatch_index": (None if matches else first_mismatch),
    }


class DNHypothesisError(ValueError):
    """DN 假设成员无法给出诚实预测（弃权/形状不符）时抛出，绝不返回伪造预测。"""


@dataclass(frozen=True)
class HypothesisResidualStats:
    """一个假设的残差充分统计量（按维累计），**唯一**的尺度来源。

    ``counts[d]`` 是该假设在第 d 维上已结算的转移条数，``sum_squares[d]`` 是同一维上
    ``Σ r²``（原始观察单位的平方）。两者都是**证据的汇总**，不是可学习参数：
    本类没有任何更新规则，只有 `observe` 之外的纯加法，且不保存任何权重。
    """

    counts: Mapping[str, int]
    sum_squares: Mapping[str, float]

    def __post_init__(self) -> None:
        counts: dict[str, int] = {}
        for dim, value in dict(self.counts).items():
            if not isinstance(dim, str) or not dim:
                raise DNHypothesisError("residual dimension names must be non-empty")
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DNHypothesisError("residual counts must be non-negative integers")
            counts[dim] = value
        sums: dict[str, float] = {}
        for dim, value in dict(self.sum_squares).items():
            if dim not in counts:
                raise DNHypothesisError(
                    "residual sum_squares must cover exactly the counted dimensions")
            number = float(value)
            if not math.isfinite(number) or number < 0.0:
                raise DNHypothesisError(
                    "residual sum_squares must be finite and non-negative")
            sums[dim] = number
        for dim in counts:
            if dim not in sums:
                sums[dim] = 0.0
        object.__setattr__(self, "counts", MappingProxyType(counts))
        object.__setattr__(self, "sum_squares", MappingProxyType(sums))

    @property
    def total_samples(self) -> int:
        """该假设已结算的转移条数（各维计数一致，取最大值即证据条数）。"""
        return max(self.counts.values()) if self.counts else 0

    @property
    def dimensions(self) -> tuple[str, ...]:
        return tuple(sorted(self.counts))

    def observe(self, residuals: Mapping[str, float]) -> "HypothesisResidualStats":
        """把**一条**真实转移的逐维残差累加进去（返回新对象，绝不原地改写）。"""
        counts = dict(self.counts)
        sums = dict(self.sum_squares)
        for dim, value in residuals.items():
            number = float(value)
            if not math.isfinite(number):
                raise DNHypothesisError("residuals must be finite")
            counts[dim] = counts.get(dim, 0) + 1
            sums[dim] = sums.get(dim, 0.0) + number * number
        return HypothesisResidualStats(counts=counts, sum_squares=sums)

    def to_dict(self) -> dict[str, Any]:
        return {"counts": dict(self.counts), "sum_squares": dict(self.sum_squares)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "HypothesisResidualStats":
        if not isinstance(value, Mapping) or set(value) != {"counts", "sum_squares"}:
            raise DNHypothesisError("residual stats fields are invalid")
        counts = value["counts"]
        sums = value["sum_squares"]
        if not isinstance(counts, Mapping) or not isinstance(sums, Mapping):
            raise DNHypothesisError("residual stats mappings are invalid")
        return cls(counts=dict(counts), sum_squares=dict(sums))


def aggregate_log_likelihood(
    stats: HypothesisResidualStats,
    residuals: Mapping[str, float],
) -> Optional[float]:
    """该假设在**这一条**观测上的对数似然（**逐观测归一**，式见模块文档）。

    只使用 ``stats`` 里的充分统计量（该假设自己的残差历史）与 ``residuals``
    （本次预测误差），不使用任何外部常数。证据不足（``n_h < MIN_RESIDUAL_SAMPLES``）
    或没有共同维度时返回 ``None``——调用方必须如实判为"证据不足"，不得补默认值。

    **为什么除以参与维数**（这是本轮修复的核心，理由不是"让数字好看"）：

    .. code-block:: text

        完整联合对数似然 = Σ_d [ -n·log s_d² - (ν/2 + n)·log(1 + q_d) ]

    其中 ``-n·log s_d²`` 这一项**只随证据量 n 增长**，与"这一次预测得多准"无关。
    在 148 维上，两名成员只要残差尺度相差百分之几十，n = 2 时这一项就已经把似然差
    推到数万量级，后验在浮点上直接成为一点分布（实测见文档 §5.3）。一旦某成员
    后验变成 0，它**再也无法靠证据回到竞争里**——权威只能失去、不能重新赢得，
    这直接违反"权威靠证据挣"。

    因此本函数返回的是**单条观测的平均对数似然**
    ``(1/|D|)·Σ_d [ -(ν/2 + n)·log(1 + q_d) ]``，其中
    ``q_d = r_d² / (ν·s_d²)``。它仍然完全由证据决定（``s_d`` 是该假设自己残差平方
    均值，``n`` 是它自己的结算条数），但**有界**：只取决于"这一次的残差相对该成员
    自己的历史尺度有多大"，不随 n 累积放大。代价是比完整联合似然**更保守**（不会
    越攒越自信），换来的正是**可逆**：证据变好，belief 就能重新升上去。

    ``-n·log s_d²`` 项被去掉是因为它是"尺度的绝对量级"，把观察单位的量纲差异
    （例如像素坐标与 [0,1] 特征）直接当成证据强度；保留 ``q_d`` 只比较**相对**误差。
    """
    if not isinstance(stats, HypothesisResidualStats):
        raise DNHypothesisError("stats must be HypothesisResidualStats")
    n = stats.total_samples
    if n < MIN_RESIDUAL_SAMPLES:
        return None
    nu = float(n - 1)
    total = 0.0
    used = 0
    # 成员自己**跨维**的残差 RMS（只用它自己的残差，不含任何外部量）：当某一维
    # 的观测方差恰好为 0 时，它是"这个成员通常错多大"的可用估计。一个维度上
    # 从未错过，并不等于该成员在那一维上的真实尺度是 0——用成员自己的整体尺度
    # 兜底，既没有引入常数，也避免了"一次零方差观测把信念永久锁死为 0"。
    pooled = _pooled_scale_squared(stats)
    for dim in sorted(residuals):
        count = stats.counts.get(dim, 0)
        if count < MIN_RESIDUAL_SAMPLES:
            continue
        residual = float(residuals[dim])
        if not math.isfinite(residual):
            raise DNHypothesisError("residuals must be finite")
        # s² = 残差平方均值（该假设自己的估计）。
        scale_sq = float(stats.sum_squares.get(dim, 0.0)) / float(count)
        if scale_sq == 0.0:
            scale_sq = pooled
        used += 1
        if scale_sq > 0.0:
            ratio = (residual * residual) / (nu * scale_sq)
            if ratio > 0.0:
                total -= (nu / 2.0 + float(count)) * math.log1p(ratio)
        elif residual == 0.0:
            # 该成员**所有**维度上都没有过误差，这一次也没有：贡献为 0。
            pass
        else:
            # 该成员在所有维度上都从未错过，这一次却错了：学生 t 在 s → 0 的极限
            # 给出零似然。这是式子自己的结论（当前证据下该观测不可能发生），不是
            # 外加的惩罚常数。
            total = -math.inf
            break
    if used == 0:
        return None
    return total / float(used)


def _pooled_scale_squared(stats: HypothesisResidualStats) -> float:
    """该成员**跨维**的残差平方均值（只用它自己的充分统计量）。"""
    total_count = sum(stats.counts.values())
    if total_count == 0:
        return 0.0
    return sum(stats.sum_squares.values()) / float(total_count)


def log_sum_exp(values: Mapping[str, float]) -> float:
    """数值稳定的 log Σ exp(v)（逐项不溢出），无任何常数。"""
    if not values:
        raise DNHypothesisError("log_sum_exp requires at least one term")
    numbers = [float(value) for value in values.values()]
    for number in numbers:
        if math.isnan(number):
            raise DNHypothesisError("log_sum_exp terms must not be NaN")
    top = max(numbers)
    if math.isinf(top):
        return top
    return top + math.log(sum(math.exp(number - top) for number in numbers))


def posterior_from_likelihoods(
    log_likelihoods: Mapping[str, float],
    priors: Mapping[str, float],
) -> Optional[Mapping[str, float]]:
    """``posterior_h ∝ prior_h · ℓ_h``（对数域归一化，不引入任何温度）。

    **先验必须是"每个成员都非零"的先验**（调用方传最大熵的等权先验，见
    `uniform_prior`）。为什么不能拿"上一次的后验"当先验：那会把这条链变成
    **不可逆**——某成员的 belief 一旦掉到 0，之后无论证据多好，``0 × ℓ = 0``，
    它永远出局。实测就落到过这个陷阱（文档 §5.3）。权威必须能**失去也能重新赢得**，
    因此每一步都用同一个等权先验，让 belief 完全由**当前证据**决定。

    返回 ``None`` 表示**证据无法区分**：所有成员的似然都是 0（``-inf`` 对数），
    此时没有诚实的后验可给，调用方必须如实判 UNRESOLVED。
    """
    if set(log_likelihoods) != set(priors):
        raise DNHypothesisError(
            "log_likelihoods and priors must cover the same hypothesis ids")
    terms: dict[str, float] = {}
    for hyp_id, value in log_likelihoods.items():
        prior = float(priors[hyp_id])
        if prior < 0.0:
            raise DNHypothesisError("priors must be non-negative")
        if prior == 0.0:
            # 零先验在数学上就是"排除该假设"。本轮**不允许**调用方用它来排除
            # 任何成员：可逆性要求每个成员都有非零先验份额。
            raise DNHypothesisError(
                "every hypothesis must keep non-zero prior mass so belief stays "
                "reversible; a zero prior would permanently exclude a member")
        terms[hyp_id] = math.log(prior) + float(value)
    if not terms:
        raise DNHypothesisError("no hypothesis has positive prior mass")
    finite = [value for value in terms.values() if value != -math.inf]
    if not finite:
        # 所有成员的似然都是零：证据无法区分它们（例如每个成员都在自己"从未
        # 错过的"维度上错了）。如实弃权，不得挑一个赢家。
        return None
    normalizer = log_sum_exp(terms)
    if not math.isfinite(normalizer):
        raise DNHypothesisError("posterior normalizer is not finite")
    posterior = {hyp_id: math.exp(value - normalizer)
                 for hyp_id, value in terms.items()}
    total = sum(posterior.values())
    if total <= 0.0 or not math.isfinite(total):
        raise DNHypothesisError("posterior has no finite mass")
    return MappingProxyType({hyp_id: value / total
                             for hyp_id, value in posterior.items()})


def uniform_prior(member_ids: Any) -> Mapping[str, float]:
    """等权先验（最大熵）：不特权化任何成员，因此证据变好就能重新赢回权威。

    这不是"给某个成员开后门"：它给**每一个**成员同样的份额，且不随历史后验变化，
    所以 belief 完全由证据决定。若某次结算的证据确实指向另一个成员，它就会升上去
    ——这正是"权威靠证据挣"必须有的可逆性。
    """
    ids = tuple(str(member_id) for member_id in member_ids)
    if not ids:
        raise DNHypothesisError("uniform prior needs at least one member")
    share = 1.0 / len(ids)
    return MappingProxyType({member_id: share for member_id in ids})


def dn_prediction_values(prediction: Any,
                         dimensions: Optional[Sequence[str]] = None,
                         ) -> Mapping[str, float]:
    """把 DN 输出向量命名成**观察维度**，使它与加性表在同一空间逐维可比。

    ``ComputeSubgraph.predict_with_action`` 的输出按输出节点通道序排列，宽度等于
    子图 ``output_dim``；生产形状下 ``output_dim == len(OBSERVATION_DIMENSIONS)``，
    命名是一对一的。宽度小于观察维数时（测试用的小子图），每个输出维按
    `dual_prediction` 的既有分桶规则 ``bucket = (index * width) // count`` 展开成它
    负责的那几个观察维——**同一个数值重复给同一桶内的观察维**，因为 DN 的一维输出
    正是这一桶的预测。展开后所有成员都预测同一套观察维度，误差口径才可比。

    **逐维顺序契约（T32 起显式化，必须遵守）**

    ``dimensions`` 必须与构造 DN 输入时用的序列**完全相同**，即
    `dual_prediction.dn_input_vector` 的 ``dimensions``（默认
    ``DN_INPUT_DIMENSIONS``）。原因是这里做的是"第 k 个输出通道 ↔ 第
    ``dimensions[k]`` 个观察维"的**位置**映射：换一个序列，就等于把第 k 维预测
    贴到了另一个维度名上。

    反例（既有缺陷，已修复）：传观察映射的**插入顺序**
    ``tuple(values)``。`encode_visual_observation` 的插入顺序在索引 7 起与规范维序
    不同（spatial 块在前、sig 块在后），于是 104/148 维拿到的是别的通道的预测。
    误差场与生长残差都是按位置（规范序）取用，因此同一个维度名在两处会得到不同的
    预测值。没有把握时**不要**传 ``dimensions``：``None`` 会走
    `dn_dimension_names` 的确定性命名。

    未给 ``dimensions`` 时沿用 `dn_dimension_names` 的既有命名（宽度等于观察维数
    时就是规范维度名，否则是确定性桶名）。
    """
    if isinstance(prediction, Mapping):
        items = [(str(dim), prediction[dim])
                 for dim in sorted(prediction, key=lambda key: str(key))]
    elif isinstance(prediction, (list, tuple)):
        items = [(str(index), value) for index, value in enumerate(prediction)]
    else:
        raise DNHypothesisError(
            "dn prediction must be a sequence or mapping of channel values")
    if not items:
        raise DNHypothesisError("dn prediction must contain at least one dimension")
    values = [float(value) for _, value in items]
    for value in values:
        if not math.isfinite(value):
            raise DNHypothesisError("dn prediction values must be finite")
    if dimensions is None:
        names = dn_dimension_names(len(items))
        if len(set(names)) != len(names):
            raise DNHypothesisError(
                "dn prediction dimension names are not unique for this width")
        return MappingProxyType(dict(zip(names, values)))
    names = tuple(str(name) for name in dimensions)
    if not names:
        raise DNHypothesisError("observation dimensions cannot be empty")
    width = len(items)
    count = len(names)
    if width > count:
        raise DNHypothesisError(
            "dn prediction has more channels than observation dimensions; the "
            "extra channels have no observed support and must not be fabricated")
    out: dict[str, float] = {}
    for index, name in enumerate(names):
        bucket = (index * width) // count
        out[name] = values[bucket]
    return MappingProxyType(out)


class DNHypothesisBinding:
    """把一个 DN 计算子图绑定成**假设集合的一个成员**。

    绑定的唯一作用是"让成员去问 DN 拓扑要预测"：预测来自
    ``ComputeSubgraph.predict_with_action``（观察 + 动作码），**参数留在 DN 里**，
    本类不持有任何权重、基、学习率或动作码表。动作码由
    ``ComputeSubgraph.encode_action`` 自己生成，本类只把**动作下标**翻译成子图动作域
    里的动作名（下标与名字的对应关系来自运行时自己的动作域，不是硬编码的方向名）。

    只读：本类不提交任何图变异，也不写任何账本。前向带一层"上一条转移"缓存，
    使同一次转移里"预测"与"竞争结算"两处前向只算一次（缓存键含图 revision，
    结构一变立刻失效，绝不返回过期预测）。

    **逐维顺序契约（T32）**：本类用 `dual_prediction.DN_INPUT_DIMENSIONS`（规范维序）
    构造 DN 输入，因此也**只用同一个序列**给输出命名——"第 k 个输出通道"就是
    "第 ``DN_INPUT_DIMENSIONS[k]`` 个观察维"。绝不按观察映射的插入顺序命名：那会
    让 104/148 维（spatial 块与 sig 块交换）贴上别的通道的预测，而误差场与生长
    残差仍按规范序取用，同一个维度名在两处得到不同的预测值。
    """

    def __init__(self, subgraph: Any, action_domain: tuple[str, ...], *,
                 dimensions: Optional[Sequence[str]] = None,
                 action_keys: Optional[Sequence[str]] = None,
                 action_intents: Optional[
                     Mapping[str, tuple[str, Mapping[str, Any]]]] = None) -> None:
        if subgraph is None:
            raise DNHypothesisError("dn hypothesis binding requires a compute subgraph")
        if not action_domain:
            raise DNHypothesisError("action domain cannot be empty")
        self._subgraph = subgraph
        self._action_domain = tuple(str(name) for name in action_domain)
        # 声明的参数级动作身份（`p:<64 hex>`）：给了它，DN 成员就按这些**键**建
        # `action_effect`，与创世成员同一批键（假设集硬校验"成员共享同一动作域"）。
        # 不给则按动作类型序号建键，旧路径逐位不变。
        self._action_keys = (None if action_keys is None
                             else tuple(str(key) for key in action_keys))
        # 声明的**身份键 → (动作类型, 完整参数)** 映射：给了它，本绑定就能把主体
        # 使用的动作身份翻回自己的动作码（这正是"参数级竞争"的入口）。缺项或空项
        # 一律按"没有映射"处理，绝不猜一个类型或参数。
        self._action_intents: dict[str, tuple[str, dict[str, Any]]] = {}
        if action_intents is not None:
            for key, intent in action_intents.items():
                if (not isinstance(key, str) or not isinstance(intent, (tuple, list))
                        or len(intent) != 2):
                    continue
                action_type, parameters = intent
                if not isinstance(action_type, str) or not action_type.strip():
                    continue
                if not isinstance(parameters, Mapping):
                    continue
                self._action_intents[str(key)] = (str(action_type),
                                                  dict(parameters))
        order = DN_INPUT_DIMENSIONS if dimensions is None \
            else tuple(str(name) for name in dimensions)
        if not order:
            raise DNHypothesisError("dn dimension order cannot be empty")
        if len(set(order)) != len(order):
            raise DNHypothesisError("dn dimension order names must be unique")
        # 构造 DN 输入与逐维命名**共用**这一个序列，因此两者不可能再错位。
        self._dimension_order = tuple(str(name) for name in order)
        self._cache: dict[tuple[Any, ...], Optional[Mapping[str, float]]] = {}

    @property
    def subgraph(self) -> Any:
        return self._subgraph

    @property
    def action_domain(self) -> tuple[str, ...]:
        return self._action_domain

    def declared_intent(self, action: Any) -> Optional[
            tuple[str, Mapping[str, Any]]]:
        """把主体给的动作引用解成本绑定自己的 (动作类型, 参数)（只读）。

        只在**声明映射里有这一项**时返回；否则返回 None，调用方按既有规则处理
        （整数下标走 `predict`，声明编码下无参数意图即弃权）。
        """
        if not isinstance(action, str):
            return None
        found = self._action_intents.get(action)
        return None if found is None else (found[0], found[1])

    @property
    def action_keys(self) -> Optional[tuple[str, ...]]:
        """声明的参数级动作身份键（``None`` = 按动作类型序号建键，旧行为）。"""
        return self._action_keys

    @property
    def dimension_order(self) -> tuple[str, ...]:
        """构造 DN 输入、并据此命名输出所使用的那一个规范维序（只读）。"""
        return self._dimension_order

    @property
    def parameter_sensitive(self) -> bool:
        """本绑定的动作前向是否**真的**消费参数（只读能力声明）。

        仅当子图声明显式参数编码合同时为真；内容哈希合同下动作码只由动作名生成，
        参数进不了码，因此这里如实为假——调用方据此把该成员标为 type-only，
        不得把"带参调用"谎称为参数敏感。
        """
        shape = getattr(self._subgraph, "shape", None)
        return getattr(shape, "action_encoding", None) == ACTION_ENCODING_DECLARED_SCHEMA

    def _graph_token(self) -> tuple[Any, Any]:
        """下一次前向将要读的那份图的身份 ``(graph_generation, revision)``。

        ``graph_generation`` 在每次 ``open()``/``adopt_graph()`` 替换图对象时递增，
        ``revision`` 在每次原地变异时递增。两者合用后，一个"同 revision 但换了图
        对象"的回退/换图不可能命中旧缓存；也不依赖可能被 GC 复用的对象 ``id``。
        """
        graph = getattr(self._subgraph, "graph", None)
        return (getattr(self._subgraph, "graph_generation", None),
                None if graph is None else getattr(graph, "revision", None))

    def _cache_result(self, key: tuple[Any, ...],
                      token: tuple[Any, Any], value: Any) -> None:
        """只在图身份仍然当前时缓存前向结果（含弃权 ``None``）。

        若前向期间发生了换图/回退/原地变异，键快照与真正被前向的图就不是同一份；
        此时**整表清空**而不是把一个"贴着旧身份"的预测写进缓存。返回给调用方的
        预测仍然是那一次真实前向的输出，只是不被错误地复用。
        """
        if self._graph_token() != token:
            self._cache.clear()
            return
        if len(self._cache) > 4:
            self._cache.clear()
        self._cache[key] = value

    @staticmethod
    def _mapping_dimension_names(
        values: Mapping[str, float],
    ) -> Optional[tuple[str, ...]]:
        """映射**自身**的键顺序（仅在子图没有 ``shape`` 时的兜底命名用）。

        有 ``shape`` 时（生产与全部真实子图）一律用 `dimension_order`：那时 DN 输入
        是由 `dn_input_vector` 按规范维序构造的，输出通道只与**规范维序**一一对应，
        与观察映射的插入顺序无关（见 `predict`）。
        """
        if not isinstance(values, Mapping) or not values:
            return None
        names = tuple(str(name) for name in values)
        if len(set(names)) != len(names):
            return None
        return names

    def predict(self, values: Mapping[str, float], action: int) -> Mapping[str, float]:
        """给出该动作下的 DN 预测（命名后的观察空间向量）。

        输入用 `dn_input_vector` 做**与读取路径同一条**确定性投影（原始观察 →
        子图输入宽度，缺维即拒绝，绝不以 0 冒充），并用**同一个** `dimension_order`
        给输出命名：第 k 个输出通道 ↔ 第 ``dimension_order[k]`` 个观察维。DN 弃权
        （动作通道到不了任何输出节点）时抛出 `DNHypothesisError`——调用方必须把该
        成员排除在本次竞争之外，**不得**用"当前值 + 0"之类的东西冒充 DN 的预测。

        主体按**声明的参数身份键**提问时（`p:<64hex>`，声明映射里有它），先翻回
        (动作类型, 完整参数) 再走 :meth:`predict_parameters`——这是参数级竞争的入口。
        """
        declared = self.declared_intent(action)
        if declared is not None:
            action_type, parameters = declared
            if action_type not in self._action_domain:
                raise DNHypothesisError(
                    f"declared action type {action_type!r} is outside the dn "
                    "hypothesis action domain")
            return self.predict_parameters(
                values, self._action_domain.index(action_type), action_type,
                parameters)
        if isinstance(action, bool) or not isinstance(action, int):
            raise DNHypothesisError("action must be an integer index")
        if action < 0 or action >= len(self._action_domain):
            raise DNHypothesisError(
                f"action index {action} is outside the dn hypothesis action domain")
        action_token = self._action_domain[action]
        shape = getattr(self._subgraph, "shape", None)
        if getattr(shape, "action_encoding", None) == ACTION_ENCODING_DECLARED_SCHEMA:
            # 显式参数编码下，一个**裸动作序号**不足以确定参数。本竞争成员只拿到
            # 序号（探针按动作下标结算），没有任何绑定参数，因此**如实弃权**：
            # 绝不凭空用动作名生成一条参数码来冒充"参数条件预测"。这是合同边界，
            # 不是缺陷；要让它参与参数级竞争，需要把参数意图一并带进探针合同。
            raise DNHypothesisError(
                "declared action parameter encoding cannot predict from a bare action "
                "ordinal: this competition member has no bound parameters for the "
                "probe action and abstains instead of fabricating a parameter code")
        width = None if shape is None else int(shape.input_dim)
        graph_token = self._graph_token()
        key = (action, graph_token, width,
               tuple(sorted((str(dim), float(value))
                            for dim, value in values.items())))
        if key in self._cache:
            cached = self._cache[key]
            if cached is None:
                raise DNHypothesisError(
                    "dn forward abstained for this observation and action")
            return cached
        inputs: Any = values
        names: Optional[tuple[str, ...]] = self._dimension_order
        if width is not None:
            inputs = dn_input_vector(values, width, dimensions=self._dimension_order)
        else:
            # 没有 shape 的子图（只可能是测试替身）：输入是映射本身，通道顺序由
            # 替身自己决定，因此这里如实沿用映射自身的键顺序命名。
            names = self._mapping_dimension_names(values)
        result = self._subgraph.predict_with_action(inputs, action_token)
        if result is None:
            self._cache_result(key, graph_token, None)
            raise DNHypothesisError(
                "dn forward abstained: the action channel reaches no output node")
        prediction = dn_prediction_values(result.prediction, names)
        self._cache_result(key, graph_token, prediction)
        return prediction

    def predict_parameters(self, values: Mapping[str, float], action: int | str,
                           action_type: str, parameters: Mapping[str, Any],
                           ) -> Mapping[str, float]:
        """给出该 **(动作类型, 完整参数)** 意图下的 DN 参数条件前向（只读）。

        与 :meth:`predict` 的唯一区别：这里**携带完整参数意图**，因此显式参数编码
        (``ACTION_ENCODING_DECLARED_SCHEMA``) 的子图能按声明布局真实条件化，而不是
        因为只拿到裸序号而弃权。合同要点：

        - **序号与类型必须逐位匹配**：``self._action_domain[action]`` 必须等于
          ``action_type``，否则抛 `DNHypothesisError`（调用方必须排除该成员并如实
          诊断，绝不改用一个"看起来像"的类型或代表值）。
        - **完整规范内容**：参数经 `encode_action_parameters` 按声明布局编码，
          数值保符号与大小、离散身份分开；缺参/未知/多余/类型不符由编码器抛
          `ActionParameterError`，**绝不**用空 default、数值哈希或 0 顶替。
        - **输出命名与输入构造共用同一个** ``dimension_order``（与 `predict` 相同），
          因此不会出现"第 k 通道贴到另一个观察维"的错位。
        - **content-hash 编码**下参数在合同上进不了动作码，因此如实**委托**给
          :meth:`predict`（既有真实前向）；本方法不伪造参数敏感性。
        - 纯读：不提交图变异、不写账本；缓存键含完整规范参数 JSON 与**当前图身份**
          （``graph_generation`` + ``revision``），观察、参数或图对象变化都即不同键。
        """
        declared = self.declared_intent(action)
        if declared is not None:
            # 主体按**声明的参数身份键**提问：翻回本绑定的动作下标，并与调用方给的
            # (类型, 参数) 逐项核对——不一致就拒绝转发，绝不挑一个"看起来像"的。
            declared_type, declared_parameters = declared
            if declared_type != action_type                     or dict(declared_parameters) != dict(parameters):
                raise DNHypothesisError(
                    "the declared identity does not match the supplied "
                    "(action_type, parameters); refusing to forward a mismatched "
                    "pair instead of picking one of them")
            if declared_type not in self._action_domain:
                raise DNHypothesisError(
                    f"declared action type {declared_type!r} is outside the dn "
                    "hypothesis action domain")
            action = self._action_domain.index(declared_type)
        if isinstance(action, bool) or not isinstance(action, int):
            raise DNHypothesisError("action must be an integer index")
        if action < 0 or action >= len(self._action_domain):
            raise DNHypothesisError(
                f"action index {action} is outside the dn hypothesis action domain")
        if not isinstance(action_type, str) or not action_type.strip():
            raise DNHypothesisError("action_type must be a non-empty string")
        declared = self.declared_intent(action)
        if declared is not None:
            declared_type, declared_parameters = declared
            if declared_type != action_type \
                    or dict(declared_parameters) != dict(parameters):
                raise DNHypothesisError(
                    "the declared identity does not match the supplied "
                    "(action_type, parameters); refusing to forward a mismatched "
                    "pair instead of picking one of them")
            if declared_type not in self._action_domain:
                raise DNHypothesisError(
                    f"declared action type {declared_type!r} is outside the dn "
                    "hypothesis action domain")
            action = self._action_domain.index(declared_type)
        if self._action_domain[action] != action_type:
            raise DNHypothesisError(
                f"action ordinal {action} maps to "
                f"{self._action_domain[action]!r} but action_type "
                f"{action_type!r} was supplied; refusing to forward a mismatched "
                "type instead of fabricating one")
        if not isinstance(parameters, Mapping):
            raise DNHypothesisError("parameters must be a mapping")
        shape = getattr(self._subgraph, "shape", None)
        if getattr(shape, "action_encoding", None) != ACTION_ENCODING_DECLARED_SCHEMA:
            # 内容哈希/旧合同：参数在合同上不进动作码，如实委托既有前向。
            return self.predict(values, action)
        # 缓存键：完整规范参数 JSON（不参与身份判定，只用于区分不同意图）。
        # 非规范参数（非字符串键/非有限数/非 JSON 值）**直接抛出**，绝不回退成
        # ``None`` 兜底——那会让非法参数与合法参数共享一个缓存身份。
        try:
            param_key = canonical_action_parameters_json(parameters)
        except (TypeError, ValueError) as exc:
            raise DNHypothesisError(
                "action parameters are not canonical (non-string key, non-finite "
                f"number or non-JSON value): {exc}") from exc
        width = None if shape is None else int(shape.input_dim)
        graph_token = self._graph_token()
        key = (action, graph_token, width, param_key,
               tuple(sorted((str(dim), float(value))
                            for dim, value in values.items())))
        if key in self._cache:
            cached = self._cache[key]
            if cached is None:
                raise DNHypothesisError(
                    "dn parameter forward abstained for this observation and intent")
            return cached
        inputs: Any = values
        names: Optional[tuple[str, ...]] = self._dimension_order
        if width is not None:
            inputs = dn_input_vector(values, width, dimensions=self._dimension_order)
        else:
            names = self._mapping_dimension_names(values)
        # 真实参数条件前向：缺参/未知/类型不符由编码器抛 ActionParameterError。
        result = self._subgraph.predict_with_parameters(inputs, action_type,
                                                        parameters)
        if result is None:
            self._cache_result(key, graph_token, None)
            raise DNHypothesisError(
                "dn parameter forward abstained: the action channel reaches no "
                "output node")
        prediction = dn_prediction_values(result.prediction, names)
        self._cache_result(key, graph_token, prediction)
        return prediction


# ---------------------------------------------------------------------------
# T31 / L1：候选动作评分链（**只评分、不派发**）
# ---------------------------------------------------------------------------
def member_residual_scale(stats: Any) -> Optional[float]:
    """一个成员**自己**的跨维 RMS 残差（原始观察单位），作为归一化尺度。

    只用该成员自己的充分统计量 ``Σr² / Σn``。它是"这个成员通常错多大"的如实估计，
    不是可学习参数；没有证据（或尺度恰好为 0）时返回 ``None``，调用方必须**跳过**
    该成员，绝不用任何常数顶替（失败闭合）。
    """
    if not isinstance(stats, HypothesisResidualStats):
        return None
    total = sum(stats.counts.values())
    if total <= 0:
        return None
    mean_square = sum(stats.sum_squares.values()) / float(total)
    if not math.isfinite(mean_square) or mean_square <= 0.0:
        return None
    return math.sqrt(mean_square)


def normalized_prediction_shift(
    prediction: Mapping[str, float],
    current: Mapping[str, float],
    scale: Optional[float],
) -> Optional[float]:
    """该成员对某个候选动作的**归一化预测偏移**（无量纲，∈ (−∞, 0]）。

    .. code-block:: text

        shift(a, h) = − mean_d | p_h(a)_d − x_d | / e_h

    - 分子是"这个动作会把观察推离当前状态多远"（观察原始单位），只来自该成员的预测；
    - 分母 ``e_h`` 是该成员**自己**的跨维 RMS 残差（见 `member_residual_scale`），
      因此不同成员在同一量纲上可比，且**没有任何常数**；
    - 返回负值：偏移越大分越低（这是评分**约定**，不是关于最优性的主张；
      L1 只关心"竞争结果是否改变候选动作评分"，不声称这条约定有实用性）。

    没有共同维度、预测含非有限值、或该成员没有可用尺度时返回 ``None``——
    调用方必须跳过该 (成员, 动作) 组合，绝不补 0 冒充预测。
    """
    if not isinstance(prediction, Mapping) or not isinstance(current, Mapping):
        return None
    if scale is None or not math.isfinite(float(scale)) or float(scale) <= 0.0:
        return None
    dims = [dim for dim in prediction if dim in current]
    if not dims:
        return None
    total = 0.0
    for dim in dims:
        predicted = float(prediction[dim])
        observed = float(current[dim])
        if not math.isfinite(predicted) or not math.isfinite(observed):
            return None
        total += abs(predicted - observed)
    return -(total / float(len(dims))) / float(scale)


def holdout_window_size(settled: int, fraction: float = HOLDOUT_FRACTION) -> int:
    """留出窗口大小 = 时间上最近的 ``ceil((1−fraction)·n)`` 条已结算转移（至少 1 条）。"""
    if isinstance(settled, bool) or not isinstance(settled, int) or settled < 0:
        raise DNHypothesisError("settled must be a non-negative integer")
    if settled == 0:
        return 0
    if not 0.0 < float(fraction) < 1.0:
        raise DNHypothesisError("holdout fraction must be strictly inside (0, 1)")
    return max(1, math.ceil((1.0 - float(fraction)) * settled))


def influence_weights(
    beliefs: Mapping[str, float],
    holdout_errors: Mapping[str, Optional[float]],
) -> Mapping[str, float]:
    """影响权 = 竞争后验 ``belief`` × 留出比例门槛（两者都由证据给出，无常数）。

    .. code-block:: text

        gate_h = min_m(holdout_error_m) / holdout_error_h      ∈ (0, 1]
        weight_h = belief_h × gate_h

    - ``gate_h`` 直接由**留出窗口**上每个成员自己的平均绝对残差给出：留出误差是
      最好成员 ``k`` 倍的成员，影响权就被压到 ``1/k``。因此留出证据**真的参与**
      权重门槛（不是旁注），且没有任何阈值常数；
    - 每个成员用**同一个**规则计算，DN 不享有任何先验优势；
    - 缺留出证据（或留出误差非正/非有限）的成员**没有影响权**（失败闭合），
      此时记录里如实写明原因，绝不用"1/k 的上限"之类的东西补一个权重；
    - 因为 ``gate ≤ 1``，``weight_h ≤ belief_h``：一个在留出上明显更差的成员，
      其影响权被证据压到接近 0——它**长期没有资格接管**是允许的、也是如实记录的。
    """
    members = [hid for hid, value in beliefs.items()
               if holdout_errors.get(hid) is not None
               and math.isfinite(float(holdout_errors[hid]))
               and float(holdout_errors[hid]) > 0.0]
    if not members:
        return MappingProxyType({})
    best = min(float(holdout_errors[hid]) for hid in members)
    if not math.isfinite(best) or best <= 0.0:
        return MappingProxyType({})
    return MappingProxyType({
        hid: float(beliefs[hid]) * (best / float(holdout_errors[hid]))
        for hid in members})


def paired_dn_weight_replay(
    *,
    candidates: Any,
    base_scores: Mapping[str, float],
    member_shifts: Mapping[str, Mapping[str, Optional[float]]],
    weights: Mapping[str, float],
    dn_member_id: Optional[str],
    dn_weight: float = 0.0,
) -> dict[str, Any]:
    """**配对重放**：除 DN 那一项的影响权外，其余输入逐位不变地重算一次动作选择。

    这是 L2-A 用的纯函数（也是探针与测试共用**唯一**一份规则）：条件 A 传
    ``dn_weight=0.0``（DN 关），条件 B 传证据算出来的实际影响权。函数只做算术，
    **不派发、不写任何东西**，也不做任何近似。

    .. code-block:: text

        contribution(h, a) = weight_h · shift(h, a)      （h = DN 时 weight 换成 dn_weight）
        final(a)           = base(a) + Σ_h contribution(h, a)
        without_dn(a)      = base(a) + Σ_{h≠DN} contribution(h, a)
        rank               = max by (−score, 候选动作在动作域里的下标)   ← 确定性 tie-break

    返回值里带 ``input_identity_digest``：它只由**与 DN 权重无关**的输入算出
    （候选动作顺序、基础分、每个成员逐动作的偏移、除 DN 外的权重、缺失证据标记）。
    于是"两次调用只有 DN 权重不同"可以被直接核对——摘要相同即输入相同，不需要相信
    调用方的说法。
    """
    order = tuple(str(name) for name in candidates)
    if not order:
        raise DNHypothesisError("candidate action domain cannot be empty")
    dn_key = None if dn_member_id is None else str(dn_member_id)
    rows: list[dict[str, Any]] = []
    for position, action in enumerate(order):
        base = float(base_scores[action])
        contributions: dict[str, float] = {}
        missing: list[str] = []
        for hid in sorted(member_shifts):
            shift = member_shifts[hid].get(action)
            if shift is None:
                missing.append(str(hid))
                continue
            weight = float(dn_weight) if str(hid) == dn_key \
                else float(weights.get(str(hid), 0.0))
            if weight == 0.0:
                continue
            contributions[str(hid)] = weight * float(shift)
        dn_contribution = float(contributions.get(str(dn_key), 0.0)) \
            if dn_key is not None else 0.0
        other = sum(value for hid, value in contributions.items() if hid != dn_key)
        rows.append({
            "candidate_action": action,
            "candidate_index": position,
            "base_score": base,
            "dn_contribution": dn_contribution,
            "other_member_contribution": other,
            "final_score_without_dn": base + other,
            "final_score_with_dn": base + other + dn_contribution,
            "member_contributions": dict(sorted(contributions.items())),
            "missing_evidence_members": missing,
        })
    scores_with = {row["candidate_action"]: row["final_score_with_dn"] for row in rows}
    scores_without = {row["candidate_action"]: row["final_score_without_dn"]
                      for row in rows}
    winner_with = _rank(scores_with, order)
    winner_without = _rank(scores_without, order)
    identity_payload = {
        "candidates": list(order),
        "base_scores": [float(base_scores[action]) for action in order],
        "member_shifts": {str(hid): [member_shifts[hid].get(action) for action in order]
                          for hid in sorted(member_shifts)},
        "other_weights": {str(hid): float(value) for hid, value in sorted(weights.items())
                          if str(hid) != dn_key},
        "dn_member_id": dn_key,
        "tie_break": "candidate action-domain index",
    }
    return {
        "dn_weight": (None if dn_key is None else float(dn_weight)),
        "dn_member_id": dn_key,
        "candidates": rows,
        "scores_with_dn": scores_with,
        "scores_without_dn": scores_without,
        "ranking_with_dn": winner_with,
        "ranking_without_dn": winner_without,
        "selected_action_with_dn": winner_with,
        "selected_action_without_dn": winner_without,
        "action_changed": winner_with != winner_without,
        "input_identity_digest": _canonical_digest(identity_payload),
    }


def _rank(candidates: Mapping[str, float], order: tuple[str, ...]) -> Optional[str]:
    """按 ``(−分数, 动作域下标)`` 取第一名；并列时用**动作域自己的顺序**。"""
    if not candidates:
        return None
    index = {name: position for position, name in enumerate(order)}
    return max(candidates, key=lambda name: (float(candidates[name]),
                                             -index.get(name, len(order))))


def _canonical_digest(value: Any) -> str:
    """一段结构的确定性摘要（只用于审计比对，不参与任何计算）。"""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _prediction_digests(
    predictions_by_member: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, str]:
    """每个成员**逐动作预测向量**的摘要（只读 replay 用来核对"预测是否被如实算出"）。"""
    out: dict[str, str] = {}
    for hid, per_action in predictions_by_member.items():
        payload = {
            str(action): [round(float(per_action[action][dim]), 12)
                          for dim in sorted(per_action[action])]
            for action in sorted(per_action)}
        out[str(hid)] = _canonical_digest(payload)
    return out


def candidate_action_scoring(
    *,
    observation_id: str,
    decision_frame_id: Optional[str],
    candidates: Any,
    base_scores: Mapping[str, float],
    base_score_kind: str,
    current_values: Mapping[str, float],
    predictions_by_member: Mapping[str, Mapping[str, Mapping[str, float]]],
    scales: Mapping[str, Optional[float]],
    weights: Mapping[str, float],
    chosen_hypothesis_id: Optional[str],
    dn_member_id: Optional[str],
    holdout_errors: Mapping[str, Optional[float]],
    holdout_window: int,
    beliefs: Mapping[str, float],
    diagnostics: Optional[Mapping[str, str]] = None,
    graph_revision: Optional[int] = None,
) -> dict[str, Any]:
    """为每个候选动作计算**基础分**与**含预测贡献的分**（纯函数，无副作用）。

    .. code-block:: text

        contribution(h, a) = weight_h · shift(h, a)
        final(a)           = base(a) + Σ_h contribution(h, a)
        without_dn(a)      = final(a) − contribution(DN, a)      （显式可分离）
        delta_by_dn(a)     = contribution(DN, a)

    预测贡献来自**所有参与竞争的成员**，权重就是 `influence_weights` 给出的证据权，
    因此**竞争胜出成员（``chosen_hypothesis_id``）的预测权重最大**（它的后验最高），
    而 DN 的那一项被**单独列出**，不与其它项混在一起。为什么不是"只取胜出成员"：
    那会让 DN 的贡献在它没赢的每一步都恒为 0，既无法审计"DN 影响了什么"，也无法
    让 DN 的影响随证据连续变化；按证据权加权则两者都成立，且胜出成员仍然主导。

    本函数**不做任何派发**：它只返回一个可写进既有事件的记录。
    """
    order = tuple(str(name) for name in candidates)
    if not order:
        raise DNHypothesisError("candidate action domain cannot be empty")
    if set(order) != set(base_scores):
        raise DNHypothesisError("base_scores must cover exactly the candidate actions")
    diagnostics = {} if diagnostics is None else dict(diagnostics)
    raw_by_member: dict[str, dict[str, Optional[float]]] = {}
    for hid in sorted(predictions_by_member):
        per_action = predictions_by_member[hid]
        raw_by_member[hid] = {
            action: (None if action not in per_action else normalized_prediction_shift(
                per_action[action], current_values, scales.get(hid)))
            for action in order}
    records: list[dict[str, Any]] = []
    contributions_by_action: dict[str, dict[str, float]] = {}
    for position, action in enumerate(order):
        base = float(base_scores[action])
        contributions: dict[str, float] = {}
        raws: dict[str, Optional[float]] = {}
        covered: set[str] = set()
        for hid, per_action in raw_by_member.items():
            raw = per_action.get(action)
            raws[hid] = raw
            prediction = predictions_by_member.get(hid, {}).get(action)
            if isinstance(prediction, Mapping):
                covered.update(dim for dim in prediction if dim in current_values)
            if raw is None:
                continue
            weight = float(weights.get(hid, 0.0))
            if weight == 0.0:
                continue
            contributions[hid] = weight * float(raw)
        contributions_by_action[action] = contributions
        dn_contribution = float(contributions.get(str(dn_member_id), 0.0)) \
            if dn_member_id is not None else 0.0
        final = base + sum(contributions.values())
        without_dn = final - dn_contribution
        records.append({
            "candidate_action": action,
            "candidate_index": position,
            "base_score": base,
            "base_score_kind": base_score_kind,
            "dn_score": dn_contribution,
            "final_action_score": final,
            "final_action_score_without_dn": without_dn,
            # 反事实差值**直接取 DN 的那一项**（而不是再做一次减法），因此它与
            # `dn_score` 逐位相等；`final − without_dn` 只在浮点意义下与之相同。
            "score_delta_caused_by_dn": dn_contribution,
            "member_contributions": dict(sorted(contributions.items())),
            "member_normalized_shift": {hid: raws[hid] for hid in sorted(raws)},
            "predicted_dimensions": len(covered),
        })
    finals = {item["candidate_action"]: item["final_action_score"] for item in records}
    without_dn_scores = {item["candidate_action"]:
                         item["final_action_score_without_dn"] for item in records}
    other_scores = {
        item["candidate_action"]: item["base_score"] + sum(
            value for hid, value in item["member_contributions"].items()
            if hid != str(dn_member_id))
        for item in records}
    rank_base = _rank(base_scores, order)
    rank_without_dn = _rank(other_scores, order)
    rank_with_dn = _rank(finals, order)
    dn_only_scores = {
        item["candidate_action"]: item["dn_score"] for item in records}
    rank_dn_only = (_rank(dn_only_scores, order)
                    if any(value != 0.0 for value in dn_only_scores.values())
                    else None)
    dn_weight = float(weights.get(str(dn_member_id), 0.0)) if dn_member_id else 0.0
    return {
        "schema": CANDIDATE_SCORING_SCHEMA,
        "observation_id": observation_id,
        "decision_frame_id": decision_frame_id,
        "base_score_kind": base_score_kind,
        "candidate_actions": list(order),
        "candidates": records,
        "beliefs": {hid: float(value) for hid, value in sorted(beliefs.items())},
        "competition_weights": {hid: float(value)
                                for hid, value in sorted(weights.items())},
        "holdout_errors": {hid: (None if value is None else float(value))
                           for hid, value in sorted(holdout_errors.items())},
        "holdout_window": int(holdout_window),
        # 归一化尺度（每个成员**自己**的跨维 RMS 残差）与 DN 图 revision 都记下来：
        # 只读 replay 才能用**同一条**规则从原始预测重新算一遍，而不是读回自己写下的数字。
        "member_scales": {hid: (None if value is None else float(value))
                          for hid, value in sorted(scales.items())},
        "graph_revision": graph_revision,
        # 只读 replay 的比对锚点：输入观察与每个成员的逐动作预测向量摘要。
        # 有了它们，"重算"可以证明预测被如实算出，而不是把记录里的数字读回来。
        "input_digest": _canonical_digest(
            {dim: round(float(current_values[dim]), 12)
             for dim in sorted(current_values)}),
        "prediction_digests": _prediction_digests(predictions_by_member),
        "chosen_hypothesis_id": chosen_hypothesis_id,
        "dn_member_id": dn_member_id,
        "dn_influence_weight": dn_weight,
        "rank_base": rank_base,
        "rank_without_dn": rank_without_dn,
        "rank_with_dn": rank_with_dn,
        "rank_dn_only": rank_dn_only,
        "ranking_changed_by_prediction": rank_without_dn != rank_base,
        "ranking_changed_by_dn": rank_with_dn != rank_without_dn,
        "ranking_differs_from_base_dn_only": (rank_dn_only is not None
                                              and rank_dn_only != rank_base),
        "diagnostics": diagnostics,
    }
