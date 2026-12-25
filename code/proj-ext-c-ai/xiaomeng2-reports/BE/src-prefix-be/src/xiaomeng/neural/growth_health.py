"""生长准入的**结构健康**轴（F2）：把"信息是否坍缩"变成一对可判定的度量。

**为什么需要它**

生产图已经退化，而现有的生长验收看不见这件事：

1. 观察只经 3 个标量进入前向；
2. ``51.7%`` 的隐藏节点被 clamp 到**恰好 0**；
3. ``138/148`` 个输出的基（``latent[0]``）恰好是 ``1.0``，``10`` 个大于 ``10``，
   而这 10 个承担了 **92.87%** 的后状态误差。

也就是说，图的"误差看起来在下降"完全可以由"把输出钉成常数"造成。
`growth.DNErrorDrivenGrowth.evaluate` 的验收只有**两个统计条件**
（``mean_improvement > standard_error`` 且 ``improved_fraction >= 2/3``），
**没有任何结构健康轴**，因此它无法拒绝这类候选。

本模块补的正是那条轴，且**只测量、不改图**：不提交变异、不写盘、不产生行为。

**度量口径（既定，不另发明）**

.. code-block:: text

    观察敏感度        = 跨一组真实观察（固定动作）预测向量两两差均值
    有效输出维数      = 逐维方差 > 1e-8 的输出通道数
    clamp 率          = 输出激活**恰好**为 0 或 1 的占比
    动作身份敏感度    = 同一观察下各动作预测的两两差均值
    交互比            = dispersion / mean_x|Δ(x)|，
                        Δ(x) = P(x,a) − P(x,b)，
                        dispersion = mean_x|Δ(x) − mean_x Δ(x)|

其中交互比越小，说明"动作"在预测里的作用越像**常数偏置**（与观察无关），
越大说明动作真的在调制观察相关的通路。

**前向口径**

度量必须走**生产实际运行的那条前向**，否则就会重演 T46 的缺陷（生长一直在优化
生产并不运行的那个前向）。本模块因此镜像
`ComputeSubgraph.predict_with_action` 的调用形状：

- 观察经 `growth.dn_forward_input` 投影成 DN 输入向量（**唯一权威投影**）；
- 输入向量与动作码拼接后，同时喂给动作输入节点与观察读出节点；
- 无动作通道的图走观察-only 前向（对应 `ComputeSubgraph.predict_multi`）；
- 输出读数模式由 ``readout`` 参数给出，**必须与生产 `shape.output_readout` 一致**：
  读数模式是调用参数而不是节点内容，写死成默认值就等于在测另一条前向。

前向**弃权**（返回 ``None``）时如实跳过并计数（``*_abstained``），
**绝不补 0 冒充**：无法测量时对应的度量是 ``None`` 而不是 ``0.0``。

**确定性**

对同一 ``(graph, evidence, width, action_domain)`` 逐位可复现：证据按
``(time_index, evidence_ref, action)`` 规范排序，全部算术都在固定顺序上进行，
不引入随机源、壁钟或数据统计量。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from xiaomeng.neural.action_parameters import ACTION_ENCODING_DECLARED_SCHEMA
from xiaomeng.neural.compute_subgraph import (
    ComputeSubgraphError,
    canonical_action_token,
    encode_action,
)
from xiaomeng.neural.graph import DigitalNeuronGraph
from xiaomeng.neural.growth import (
    DN_INPUT_DIMENSIONS,
    DNTransitionEvidence,
    dn_forward_input,
)
from xiaomeng.neural.inference import DN_OUTPUT_KIND
from xiaomeng.neural.multi_output import (
    DN_ACTION_INPUT_KIND,
    OUTPUT_READOUT_MODES,
    READOUT_AFFINE,
    READOUT_CLAMPED_BASIS,
    MultiOutputResult,
    forward_multi,
    observation_readout_nodes,
    reachable_nodes,
)

__all__ = [
    "CLAMP_HIGH",
    "CLAMP_LOW",
    "CONDITION_ACTION_IDENTITY_COLLAPSED",
    "CONDITION_AFTER_UNMEASURABLE",
    "CONDITION_CLAMP_RISE_WITHOUT_GAIN",
    "CONDITION_EFFECTIVE_DIM_BELOW_FLOOR",
    "CONDITION_SENSITIVITY_BELOW_FLOOR",
    "HEALTH_VARIANCE_FLOOR",
    "HealthMetricError",
    "HealthPolicy",
    "health_metrics",
    "paired_health_verdict",
]

# 有效输出维数的**既定**方差下限（不是可调超参数：它是"这一维到底动没动"的判据）。
HEALTH_VARIANCE_FLOOR = 1e-8
# clamp 的两个端点：`multi_output._clamp` 把输出激活限制在 [0, 1]，贴边即"这一维
# 对当前输入没有可分辨的响应"。
CLAMP_LOW = 0.0
CLAMP_HIGH = 1.0

# 硬拒条件的**稳定名字**。主控按这些字符串接线；顺序与文档中的四条一一对应。
CONDITION_SENSITIVITY_BELOW_FLOOR = "sensitivity_below_floor"
CONDITION_EFFECTIVE_DIM_BELOW_FLOOR = "effective_dim_below_floor"
CONDITION_CLAMP_RISE_WITHOUT_GAIN = "clamp_rise_without_error_gain"
CONDITION_ACTION_IDENTITY_COLLAPSED = "action_identity_collapsed"
# 第五条**不是**策略阈值，而是失败闭合（fail-closed）：候选提交后连度量都测不出来
# （前向全部弃权、或缺少比较所需的关键键）时，不得默认放行。
CONDITION_AFTER_UNMEASURABLE = "after_metrics_unmeasurable"

_CONDITION_ORDER = (
    CONDITION_SENSITIVITY_BELOW_FLOOR,
    CONDITION_EFFECTIVE_DIM_BELOW_FLOOR,
    CONDITION_CLAMP_RISE_WITHOUT_GAIN,
    CONDITION_ACTION_IDENTITY_COLLAPSED,
    CONDITION_AFTER_UNMEASURABLE,
)

# 前向钩子：默认就是 `multi_output.forward_multi`（生产 `predict_with_action`
# 调用的那一个）。签名必须与它一致，供读数模式变化时（例如输出端 clamp 被去掉
# 的 affine 读数）由接线方替换，使健康轴与生产保持同一条路径。
ForwardHook = Callable[..., "MultiOutputResult | None"]


class HealthMetricError(ValueError):
    """健康度量的输入或调用契约不成立：宁可拒绝，也不给出一个假的度量。"""


@dataclass(frozen=True)
class HealthPolicy:
    """结构健康门的阈值：**全部相对**，不得写成脱离尺度的全局常数。

    为什么必须相对：不同身体/尺度的工作区间不同。同一个"敏感度 0.03"在一个小形状
    里是健康的、在另一个形状里已经是坍缩；只有**提交前后**的比值才可比。
    """

    # 提交后 / 提交前的观察敏感度不得低于它。
    sensitivity_floor_ratio: float = 1.0
    # 提交后 / 提交前的有效输出维数不得低于它。
    effective_dim_floor_ratio: float = 1.0
    # clamp 率的**增量**上限。
    clamp_delta_ceiling: float = 0.05
    # 若误差确有改善，是否允许 clamp 率上升（仍然记录，仍然出现在返回值里）。
    allow_clamp_rise_with_gain: bool = True

    def __post_init__(self) -> None:
        for name in ("sensitivity_floor_ratio", "effective_dim_floor_ratio",
                     "clamp_delta_ceiling"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise HealthMetricError(f"{name} must be a finite number")
            if not math.isfinite(float(value)):
                raise HealthMetricError(f"{name} must be finite")
            object.__setattr__(self, name, float(value))
        for name in ("sensitivity_floor_ratio", "effective_dim_floor_ratio"):
            if getattr(self, name) < 0.0:
                raise HealthMetricError(f"{name} must not be negative")
        if not isinstance(self.allow_clamp_rise_with_gain, bool):
            raise HealthMetricError("allow_clamp_rise_with_gain must be a boolean")

    def as_dict(self) -> dict[str, Any]:
        return {
            "sensitivity_floor_ratio": self.sensitivity_floor_ratio,
            "effective_dim_floor_ratio": self.effective_dim_floor_ratio,
            "clamp_delta_ceiling": self.clamp_delta_ceiling,
            "allow_clamp_rise_with_gain": self.allow_clamp_rise_with_gain,
        }


# --- 纯算术（固定顺序，逐位确定） ---------------------------------------------
def _mean(values: Sequence[float]) -> float:
    return math.fsum(float(value) for value in values) / float(len(values))


def _variance(values: Sequence[float]) -> float:
    """总体方差（除以 n）。确定性，且与"这一维动没动"的判据口径一致。"""
    average = _mean(values)
    return math.fsum((float(value) - average) ** 2 for value in values) / float(len(values))


def _row_difference(left: Sequence[float], right: Sequence[float]) -> float:
    """两行预测的**逐维绝对差均值**（"向量两两差"的统一口径）。"""
    if len(left) != len(right):
        raise HealthMetricError("predictions must share the same width")
    return _mean([abs(float(a) - float(b)) for a, b in zip(left, right)])


def _pairwise_mean_difference(rows: Sequence[Sequence[float]]) -> float:
    """一组预测向量两两差均值：先对每一对取逐维绝对差均值，再对各对取均值。"""
    if len(rows) < 2:
        raise HealthMetricError("at least two predictions are required")
    totals = []
    for first in range(len(rows)):
        for second in range(first + 1, len(rows)):
            totals.append(_row_difference(rows[first], rows[second]))
    return _mean(totals)


def _resolve_action_channels(
    graph: DigitalNeuronGraph, width: int
) -> tuple[tuple[str, int], ...] | None:
    """按 **latent 内容**解析动作通道：``((node_id, 码坐标), ...)``。

    规则与 `ComputeSubgraph._action_channels` 一致（动作节点必须在
    ``[width, width + action_channels)`` 上是 one-hot、区域外恒 0，且坐标互不重复）：
    "哪个节点承载哪一维动作码"由节点内容决定，而不是它在列表里的位置。

    返回 ``()`` 表示图里**没有**动作通道；返回 ``None`` 表示动作通道存在但内容
    不满足契约——此时生产前向会 abstain，本模块也必须 abstain，而不是绕开它。
    （`_action_channels` 用 ``shape.hidden_width`` 作 latent 宽度；这里用节点自己的
    latent 长度，二者在形状契约成立时等价——`graph.latent_dim` 已经强制宽度一致。）
    """
    nodes = tuple(sorted(
        (node for node in graph.active_nodes
         if node.node_kind == DN_ACTION_INPUT_KIND),
        key=lambda node: (node.layer, node.node_id)))
    if not nodes:
        return ()
    count = len(nodes)
    offset = width
    resolved: list[tuple[str, int]] = []
    for node in nodes:
        latent = [float(value) for value in node.latent_state]
        selected = [index for index in range(offset, offset + count)
                    if index < len(latent) and latent[index] == 1.0]
        if len(selected) != 1:
            return None
        if any(value != 0.0 for index, value in enumerate(latent)
               if not offset <= index < offset + count):
            return None
        resolved.append((node.node_id, selected[0] - offset))
    if sorted(coordinate for _, coordinate in resolved) != list(range(count)):
        return None
    return tuple(resolved)


def _action_reaches_output(
    graph: DigitalNeuronGraph, channels: Sequence[tuple[str, int]]
) -> bool:
    """动作节点是否真的能沿前馈有效边到达某个输出节点（同
    `ComputeSubgraph._action_reaches_output`）。"""
    outputs = {node.node_id for node in graph.active_nodes
               if node.node_kind == DN_OUTPUT_KIND}
    if not outputs:
        return False
    reachable = reachable_nodes(graph, [node_id for node_id, _ in channels])
    return bool(reachable & outputs)


def _forward_once(
    *, graph: DigitalNeuronGraph, values: Sequence[float], token: str | None,
    pathway: str, channels: Sequence[tuple[str, int]],
    readouts: Sequence[Any], forward: ForwardHook, readout: str,
    codes: Mapping[str, Sequence[float]] | None = None,
) -> MultiOutputResult | None:
    """一次前向：镜像生产两条路径的调用形状；无法诚实预测时返回 ``None``。

    ``codes`` 提供**已经由同一版本化编码器算好**的动作码（声明参数编码模式）；
    为 ``None`` 时沿用修复前的内容哈希码（旧契约）。两条路径都只是把码拼到 DN
    输入后面，前向本身不变——因此"健康轴测的是生产那条前向"这一点不变。
    """
    if pathway == "broken":
        # 动作通道内容不满足契约 ⇒ `predict_with_action` 会 abstain，这里同样 abstain。
        return None
    if pathway == "none":
        # 无动作通道 ⇒ `predict_multi` 那条路径（不喂通道输入）。
        return forward(graph, values, readout=readout)
    assert token is not None
    if codes is None:
        code = encode_action(token, len(channels))
    else:
        bound = codes.get(token)
        if bound is None:
            raise HealthMetricError(
                f"declared parameter encoding has no bound code for action {token!r}")
        code = tuple(float(value) for value in bound)
        if len(code) != len(channels):
            raise HealthMetricError(
                f"bound action code for {token!r} has width {len(code)} but the graph "
                f"has {len(channels)} action channel(s)")
    full = list(values) + list(code)
    channel_inputs: dict[str, Sequence[float]] = {
        node_id: full for node_id, _ in channels}
    for node in readouts:
        channel_inputs.setdefault(node.node_id, full)
    return forward(graph, values, channel_inputs=channel_inputs, readout=readout)


def _canonical_actions(action_domain: Sequence[str]) -> tuple[str, ...]:
    if isinstance(action_domain, (str, bytes)):
        raise HealthMetricError("action_domain must be a sequence of actions, not a string")
    try:
        tokens = tuple(canonical_action_token(action) for action in action_domain)
    except ComputeSubgraphError as exc:
        raise HealthMetricError(f"action_domain is not a valid action domain: {exc}") from exc
    if len(set(tokens)) != len(tokens):
        raise HealthMetricError(
            "action_domain must not repeat an action: a repeated action contributes a "
            "zero difference to every pairwise mean and would silently dilute the "
            "action-identity metric")
    return tokens


def _variation_row(result: MultiOutputResult, readout: str) -> tuple[float, ...]:
    # Affine P(x)=b+pre(x): variation cancels b. Use the pre values from
    # the SAME production forward to avoid subtracting rounded b+pre values.
    # No pathway exemption: actual changes to pre remain measurable.
    if readout == READOUT_AFFINE:
        values = result.output_pre_activations
        if (tuple(node_id for node_id, _ in values) != result.output_node_ids
                or len(values) != len(result.prediction)):
            raise HealthMetricError('affine variation requires aligned pre-activations')
        row = tuple(float(value) for _, value in values)
    else:
        row = tuple(float(value) for value in result.prediction)
    if not all(math.isfinite(value) for value in row):
        raise HealthMetricError('variation values must be finite')
    return row


def health_metrics(
    graph: DigitalNeuronGraph,
    evidence: Sequence[DNTransitionEvidence],
    *,
    width: int,
    action_domain: Sequence[str],
    forward: ForwardHook | None = None,
    readout: str = READOUT_CLAMPED_BASIS,
    action_encoding: str = "dn-action-code-v1",
    action_codes: Mapping[str, Sequence[float]] | None = None,
    action_intents: Sequence[tuple[str, Sequence[float]]] | None = None,
    dimensions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """对一张图 + 一组真实证据算出**结构健康**指标（只读、确定性）。

    参数
        ``graph``：DN 图（只读 `active_nodes` / `active_edges`；不写回、不落盘）。
        ``evidence``：真实转移证据；``before`` 经 `growth.dn_forward_input` 投影成
            DN 输入向量（与生产前向**同一条**投影，见模块文档）。
        ``width``：DN 输入宽度（即 ``shape.input_dim``），`dn_forward_input` 用它分桶。
        ``action_domain``：要探测的动作集合（规范动作串）。顺序即契约：
            **固定动作取第 0 个**，交互比取第 0 个与第 1 个。
            图里没有动作通道时允许为空；有动作通道时必须非空（否则无从条件化，
            宁可拒绝也不猜一个动作）。
        ``forward``：前向钩子，默认 `multi_output.forward_multi`（生产
            `predict_with_action` 调用的那一个）。它在输出读数模式改变时可被替换，
            使健康轴始终与生产走同一条路径。
        ``readout``：输出读数模式，原样转给前向（默认 ``clamped-basis``，即修复前的
            契约）。**接线方必须把它设成与 `shape.output_readout` 相同的值**，否则
            健康轴测的就不是生产跑的那条前向（那正是 T46 的缺陷）。
            注意：在 ``affine`` 读数下输出端不再 clamp，``clamp_rate`` 因此恒为 0，
            硬拒条件 3 不再有咬合力——退化会改从敏感度/有效维数两条轴上暴露出来。
        ``action_encoding``：动作编码合同（默认修复前的内容哈希）。取
            ``dn-action-parameter-encoding-v1``（声明参数编码）时，必须同时给出
            ``action_codes``：**同一版本化编码器**（`encode_action_parameters`）
            对每个被探测动作、用真实参数意图算出的码。拿不到绑定码时本轴**明确
            不可测并保持拒绝**（``action_pathway='broken'``），绝不把动作名哈希进
            声明布局，也绝不崩溃——三条路都不会伪造通过。
        ``action_codes``：``{动作名: 码向量}``，仅在声明参数编码下使用；码宽必须
            等于图上的动作通道数。内容哈希合同下必须为 ``None``（旧路径逐位不变）。
        ``action_intents``：``[(意图标签, 码向量), ...]``，**按完整参数意图**绑定
            （``action_type + parameters`` 的规范文档为标签）。同一动作类型下的
            多个不同参数值因此各自成为一条被探测意图，`action_identity_sensitivity`
            可测——这正是"参数健康按完整意图而非类型首个码"的入口。仅在声明参数
            编码下允许；与 ``action_codes`` 互斥。绑定意图 < 2 时该轴如实不可测。
        ``dimensions``：这条观察通道**自己声明的**维序，原样转给
            `dn_forward_input`（缺省 = 内置视觉维序，既有路径逐位不变）。接线方
            必须传入与生产前向同一份维序：否则观察值多于内置维名时（例如文字窗口
            1024）这里会抛"观察值多于规范维名"，已提交的候选被回滚成
            "结构健康量不出来"——那不是检测出退化，而是**测错了通道**。

    返回（至少这些键）
        ``observation_sensitivity``、``effective_output_dimensions``、``clamp_rate``、
        ``action_identity_sensitivity``、``interaction_ratio``、``outputs_measured``。

    **弃权纪律**：前向返回 ``None`` 时如实跳过并计数（``observations_abstained`` /
    ``action_observations_abstained``），对应度量取 ``None``——**不用 0 冒充**。
    0 与"测不出来"是两件不同的事：前者是"信息确实没了"，后者是"根本没能算"。

    度量不可得的原因都列在 ``unmeasurable`` 里，连同计数一起供审计。
    """
    if not isinstance(graph, DigitalNeuronGraph):
        raise HealthMetricError("graph must be a DigitalNeuronGraph")
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise HealthMetricError("width must be a positive integer")
    # 缺省 = 内置视觉维序（既有路径逐位不变）；声明了观察编码的通道传入自己的
    # 维序，两条路径共用 `dn_forward_input` 这一份投影实现。
    dimension_names = (tuple(DN_INPUT_DIMENSIONS) if dimensions is None
                       else tuple(str(name) for name in dimensions))
    if not dimension_names or any(not name.strip() for name in dimension_names):
        raise HealthMetricError("observation dimension names must be non-empty")
    items: list[DNTransitionEvidence] = []
    for item in evidence:
        if not isinstance(item, DNTransitionEvidence):
            raise HealthMetricError("evidence items must be DNTransitionEvidence")
        items.append(item)
    # 规范顺序：同一批证据无论以什么顺序传入，度量都逐位相同。
    items.sort(key=lambda item: (item.time_index, item.evidence_ref, item.action))
    tokens = _canonical_actions(action_domain)
    if readout not in OUTPUT_READOUT_MODES:
        raise HealthMetricError(
            f"unknown output readout {readout!r}; expected one of {OUTPUT_READOUT_MODES}")
    hook: ForwardHook = forward_multi if forward is None else forward

    # `unmeasurable` 必须在任何分支之前就存在：否则"声明参数编码但没有绑定码"
    # 会在赋值之前被 append，抛 UnboundLocalError 而逃逸成另一条失败路径
    # （审计发现：declared-schema 下这会把动作通路标成 broken，使成对健康门
    # 永远拒绝，且原因不是"真的测不出"而是崩溃）。
    unmeasurable: list[str] = []
    declared_binding_missing: tuple[str, ...] = ()
    # 实际被探测的动作（顺序即契约）。内容哈希下就是完整动作域；声明参数编码下
    # 只包含**有真实参数绑定**的动作——不是放弃整个动作域，而是只探测能严谨测的
    # 那部分。若一个绑定都没有，才是真正的不可测（见下）。
    probe_tokens: tuple[str, ...] = tokens

    # 按**完整参数意图**绑定（C3）：每个不同意图一条码，标签是意图的规范文档。
    # 同一动作类型下的多个不同参数值因此各自可被探测。仅声明参数编码允许；
    # 与按动作名的 ``action_codes`` 互斥。意图 < 2 时身份轴如实不可测。
    intent_codes: tuple[tuple[str, Sequence[float]], ...] | None = None
    if action_intents is not None:
        if action_encoding != ACTION_ENCODING_DECLARED_SCHEMA:
            raise HealthMetricError(
                "action_intents require the declared parameter encoding "
                f"({ACTION_ENCODING_DECLARED_SCHEMA}); content-hash probes by action name")
        if action_codes is not None:
            raise HealthMetricError(
                "action_intents and action_codes are mutually exclusive; bind intents "
                "OR action names, never both")
        normalized: list[tuple[str, Sequence[float]]] = []
        seen_labels: set[str] = set()
        for entry in action_intents:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise HealthMetricError("action_intents entries must be (label, code)")
            label, raw_code = entry
            if not isinstance(label, str) or not label.strip():
                raise HealthMetricError("action intent labels must be non-empty strings")
            label = label.strip()
            if label in seen_labels:
                raise HealthMetricError(
                    "action intent labels must be unique: a repeated intent "
                    "contributes a zero difference and would dilute the metric")
            seen_labels.add(label)
            values: list[float] = []
            for item in raw_code:
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise HealthMetricError("action intent codes must be numeric")
                number = float(item)
                if not math.isfinite(number):
                    raise HealthMetricError("action intent codes must be finite")
                values.append(number)
            if not values:
                raise HealthMetricError("action intent codes must be non-empty")
            normalized.append((label, tuple(values)))
        intent_codes = tuple(normalized)
    effective_codes: Mapping[str, Sequence[float]] | None = action_codes
    if intent_codes is not None:
        effective_codes = {label: code for label, code in intent_codes}

    channels = _resolve_action_channels(graph, width)
    if channels is None:
        pathway = "broken"
        channels = ()
    elif channels:
        if not tokens:
            raise HealthMetricError(
                "action_domain must not be empty when the graph has action channels: "
                "an action-conditioned forward cannot be run without an action")
        if action_encoding == ACTION_ENCODING_DECLARED_SCHEMA:
            # 显式参数编码下，一个**动作名**不足以决定参数码：码必须来自
            # `encode_action_parameters`（声明布局 + 真实参数意图）。调用方要么
            # 传入按**完整意图**绑定的 `action_intents`，要么传入按动作名的
            # `action_codes`（都由**同一版本化编码器**从真实参数算出），要么本轴
            # **如实返回不可测并保持拒绝**——绝不把动作名哈希进声明布局、
            # 绝不空默认、也绝不崩溃。三条路都不会伪造通过。
            if intent_codes is not None:
                # 完整意图绑定：每个不同参数值都是一条被探测意图。
                probe_tokens = tuple(label for label, _ in intent_codes)
                declared_binding_missing = ()
                if not probe_tokens:
                    pathway = "broken"
                    unmeasurable.append(
                        "action_parameter_encoding_no_bound_intents (no real parameter "
                        "intent was available to bind; the parameter-conditioned "
                        "forward cannot be measured, so this axis abstains)")
                else:
                    pathway = "ok" if _action_reaches_output(graph, channels) else "broken"
            elif action_codes is None:
                pathway = "broken"
                unmeasurable.append(
                    "action_parameter_encoding_requires_bound_parameters (declared "
                    "parameter encoding was requested but no bound action codes were "
                    "supplied; hashing an action name into the declared layout would "
                    "measure a different forward, so this axis abstains)")
            else:
                declared_binding_missing = tuple(
                    token for token in tokens if token not in action_codes)
                probe_tokens = tuple(
                    token for token in tokens if token in action_codes)
                if not probe_tokens:
                    pathway = "broken"
                    unmeasurable.append(
                        "action_parameter_encoding_missing_bound_actions "
                        f"{list(declared_binding_missing)} (no real parameter intent "
                        "was available to bind any probed action; the parameter-"
                        "conditioned forward cannot be measured, so this axis abstains)")
                else:
                    pathway = "ok" if _action_reaches_output(graph, channels) else "broken"
                    if declared_binding_missing:
                        unmeasurable.append(
                            "action_parameter_encoding_unbound_actions "
                            f"{list(declared_binding_missing)} (no real parameter "
                            "intent for these actions; they are excluded from the "
                            "action-identity/interaction probe rather than hashed in)")
        else:
            pathway = "ok" if _action_reaches_output(graph, channels) else "broken"
    else:
        pathway = "none"
    readouts = observation_readout_nodes(graph) if pathway == "ok" else ()
    fixed_action = probe_tokens[0] if probe_tokens else None

    if pathway == "broken":
        if channels:
            unmeasurable.append(
                "action_pathway_broken (action channels do not satisfy the one-hot "
                "contract or cannot reach any output node; production abstains)")
        else:
            unmeasurable.append(
                "action_channels_broken (action nodes are present but do not satisfy "
                "the one-hot contract; production abstains)")

    # -- 观察扫描（固定动作） ---------------------------------------------------
    observation_rows: list[tuple[float, ...]] = []
    abstained = 0
    activation_missing = 0
    clamp_hits = 0
    clamp_slots = 0
    output_dims: int | None = None
    mismatch = 0
    for item in items:
        values = dn_forward_input(item, width, dimensions=dimension_names)
        result = _forward_once(
            graph=graph, values=values, token=fixed_action, pathway=pathway,
            channels=channels, readouts=readouts, forward=hook, readout=readout,
            codes=effective_codes)
        if result is None:
            abstained += 1
            continue
        row = _variation_row(result, readout)
        if output_dims is None:
            output_dims = len(row)
        elif len(row) != output_dims:
            # 同一张图的可达输出集合由拓扑决定，宽度本不该变；变了就如实跳过。
            mismatch += 1
            continue
        observation_rows.append(row)
        activations = dict(result.audit.node_activations)
        for node_id in result.output_node_ids:
            activation = activations.get(node_id)
            if activation is None:
                activation_missing += 1
                continue
            clamp_slots += 1
            if activation == CLAMP_LOW or activation == CLAMP_HIGH:
                clamp_hits += 1
    if mismatch:
        unmeasurable.append(
            f"prediction_width_changed ({mismatch} forward results had a width other "
            "than the first measurable one)")

    outputs_measured = len(observation_rows)
    observation_sensitivity: float | None = None
    if outputs_measured >= 2:
        observation_sensitivity = _pairwise_mean_difference(observation_rows)
    else:
        unmeasurable.append(
            f"observation_sensitivity ({outputs_measured} measurable prediction(s), "
            "need >= 2)")

    effective_output_dimensions: int | None = None
    if outputs_measured >= 2 and output_dims is not None:
        effective_output_dimensions = sum(
            1 for index in range(output_dims)
            if _variance([row[index] for row in observation_rows]) > HEALTH_VARIANCE_FLOOR)
    else:
        unmeasurable.append(
            f"effective_output_dimensions ({outputs_measured} measurable prediction(s), "
            "need >= 2)")

    clamp_rate: float | None = None
    if clamp_slots > 0:
        clamp_rate = clamp_hits / float(clamp_slots)
    else:
        unmeasurable.append("clamp_rate (no measurable output activation)")

    # -- 动作扫描（同一观察 × 每个动作） ----------------------------------------
    action_rows: list[dict[str, tuple[float, ...]]] = []
    action_abstained = 0
    if pathway == "ok" and len(probe_tokens) >= 2:
        for item in items:
            values = dn_forward_input(item, width, dimensions=dimension_names)
            per_action: dict[str, tuple[float, ...]] = {}
            complete = True
            for token in probe_tokens:
                result = _forward_once(
                    graph=graph, values=values, token=token, pathway=pathway,
                    channels=channels, readouts=readouts, forward=hook,
                    readout=readout, codes=action_codes)
                if result is None:
                    complete = False
                    break
                per_action[token] = _variation_row(result, readout)
            if not complete:
                action_abstained += 1
                continue
            widths = {len(row) for row in per_action.values()}
            if len(widths) != 1:
                action_abstained += 1
                continue
            action_rows.append(per_action)
    elif pathway != "ok":
        unmeasurable.append(
            "action_identity_sensitivity / interaction_ratio (action pathway unavailable)")
    else:
        unmeasurable.append(
            f"action_identity_sensitivity / interaction_ratio (only "
            f"{len(probe_tokens)} probed action(s) with a bound contract, need >= 2)")

    action_identity_sensitivity: float | None = None
    if action_rows:
        action_identity_sensitivity = _mean([
            _pairwise_mean_difference([per_action[token] for token in probe_tokens])
            for per_action in action_rows])

    interaction_ratio: float | None = None
    if action_rows:
        first, second = probe_tokens[0], probe_tokens[1]
        differences = [tuple(a - b for a, b in zip(per_action[first], per_action[second]))
                       for per_action in action_rows]
        width_difference = len(differences[0])
        mean_difference = [_mean([row[index] for row in differences])
                           for index in range(width_difference)]
        dispersion = _mean([
            _mean([abs(row[index] - mean_difference[index])
                   for index in range(width_difference)])
            for row in differences])
        denominator = _mean([
            _mean([abs(row[index]) for index in range(width_difference)])
            for row in differences])
        if denominator == 0.0:
            # 动作对预测**完全没有**影响时，比值是 0/0：如实说"不可判定"，
            # 而不是报 0（那会把它和"动作效果是常数偏置"混为一谈）。
            unmeasurable.append(
                "interaction_ratio (the two probed actions produce identical "
                "predictions on every observation: the ratio is 0/0)")
        else:
            interaction_ratio = dispersion / denominator

    return {
        # -- 约定键 -----------------------------------------------------------
        "observation_sensitivity": observation_sensitivity,
        "effective_output_dimensions": effective_output_dimensions,
        "clamp_rate": clamp_rate,
        "action_identity_sensitivity": action_identity_sensitivity,
        "interaction_ratio": interaction_ratio,
        "outputs_measured": outputs_measured,
        # -- 透明度与审计 -----------------------------------------------------
        "measurable": outputs_measured >= 2,
        "unmeasurable": list(unmeasurable),
        "output_dims": output_dims,
        "clamp_slots": clamp_slots,
        "clamp_hits": clamp_hits,
        "activation_missing": activation_missing,
        "evidence_count": len(items),
        "observations_abstained": abstained,
        "action_observations_measured": len(action_rows),
        "action_observations_abstained": action_abstained,
        "action_domain": list(tokens),
        "action_domain_probed": list(probe_tokens),
        "action_pathway": pathway,
        "action_encoding": action_encoding,
        "action_code_source": (
            "declared-parameter-encoder"
            if action_encoding == ACTION_ENCODING_DECLARED_SCHEMA
            and probe_tokens
            and (action_codes is not None or intent_codes is not None)
            else ("unbound-declared-abstain"
                  if action_encoding == ACTION_ENCODING_DECLARED_SCHEMA
                  else ("content-hash" if channels else "none"))),
        # 按完整意图绑定时的意图条数（None = 本调用未走意图路径）。
        "action_intents_bound": (None if intent_codes is None else len(intent_codes)),
        "action_codes_missing": list(declared_binding_missing),
        "readout": readout,
        "width": width,
        "graph_revision": graph.revision,
        "node_count": len(graph.active_nodes),
        "edge_count": len(graph.active_edges),
    }


# --- 成对判定 -----------------------------------------------------------------
def _metric(report: Mapping[str, Any], key: str) -> float | None:
    """从度量报告里取一个有限数值；``None`` 表示"没测到"，不是 0。"""
    if key not in report:
        raise HealthMetricError(f"health metrics report is missing {key!r}")
    value = report[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HealthMetricError(f"health metric {key!r} must be a finite number or None")
    number = float(value)
    if not math.isfinite(number):
        raise HealthMetricError(f"health metric {key!r} must be finite")
    return number


def _relative(after_value: float | None, before_value: float | None) -> tuple[float | None, str | None]:
    """相对比值 ``after / before`` + 不可判定时的原因。

    ``before == 0`` 时比值无定义：两边都是 0 → 按"没有变化"（1.0）处理；
    0 → 正数 → 只可能是**改善**，不可能跌破下限，因此返回 ``None`` 并说明原因
    （调用方据此判定"这一条没有触发"，而不是把它当成 0）。
    """
    if after_value is None or before_value is None:
        return None, "a side is unmeasurable"
    if before_value > 0.0:
        return after_value / before_value, None
    if after_value == 0.0:
        return 1.0, None
    return None, "before is zero and after is positive (any positive value is an improvement)"


def _fmt(value: float | None) -> str:
    return "None" if value is None else f"{value:.6f}"


def _error_improved(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool | None:
    """误差改善标记：由调用方通过 ``before`` / ``after`` 里的 ``error_improved`` 传入。

    读取顺序是 ``after`` 优先、其次 ``before``；**两者都缺省即视为"未知"**，
    未知不得被当作"有改善"来放行 clamp 上升（失败闭合）。
    """
    for report in (after, before):
        if "error_improved" in report:
            value = report["error_improved"]
            if value is None:
                return None
            if not isinstance(value, bool):
                raise HealthMetricError("error_improved must be a boolean or None")
            return value
    return None


def _verdict(
    *, policy: HealthPolicy, sensitivity_ratio: float | None,
    effective_dim_ratio: float | None, clamp_delta: float | None,
    action_identity_collapsed: bool, error_improved: bool | None,
    clamp_rise_excused: bool, conditions: dict[str, bool | None],
    hard_rejects: list[str], passed: bool | None, statement: str,
    evaluated: bool,
) -> dict[str, Any]:
    return {
        "sensitivity_ratio": sensitivity_ratio,
        "effective_dim_ratio": effective_dim_ratio,
        "clamp_delta": clamp_delta,
        "hard_rejects": hard_rejects,
        "passed": passed,
        "statement": statement,
        "conditions": conditions,
        "evaluated": evaluated,
        "error_improved": error_improved,
        "clamp_rise_excused": clamp_rise_excused,
        "action_identity_collapsed": action_identity_collapsed,
        "policy": policy.as_dict(),
    }


def _undecided(
    reason: str, *, policy: HealthPolicy, error_improved: bool | None = None
) -> dict[str, Any]:
    """未判定：既不放行也不拒绝，``passed`` 为 ``None`` 并附原因。"""
    return _verdict(
        policy=policy, sensitivity_ratio=None, effective_dim_ratio=None,
        clamp_delta=None, action_identity_collapsed=False,
        error_improved=error_improved, clamp_rise_excused=False,
        conditions={name: None for name in _CONDITION_ORDER},
        hard_rejects=[], passed=None,
        statement=f"paired-health-undecided: {reason}", evaluated=False)


def paired_health_verdict(
    before: Mapping[str, Any] | None,
    after: Mapping[str, Any] | None,
    *,
    policy: HealthPolicy | None = None,
) -> dict[str, Any]:
    """把"候选提交前"与"候选提交后"的 `health_metrics` 报告做**相对**比较。

    ``before`` / ``after`` 是 `health_metrics` 的返回值（可选带 ``error_improved``）。

    返回（至少这些键）
        ``sensitivity_ratio``、``effective_dim_ratio``、``clamp_delta``、
        ``hard_rejects``（触发的硬拒条件名列表）、``passed``、``statement``。
        另有 ``conditions``：**每条硬拒条件各自的布尔值**（未判定时为 ``None``）。

    硬拒条件（每条单独成项）
        1. ``sensitivity_below_floor``：
           ``sensitivity_ratio < policy.sensitivity_floor_ratio``；
        2. ``effective_dim_below_floor``：
           ``effective_dim_ratio < policy.effective_dim_floor_ratio``；
        3. ``clamp_rise_without_error_gain``：
           ``clamp_delta > policy.clamp_delta_ceiling`` 且**没有**对应的误差改善
           （``error_improved`` 缺省 ⇒ 未知 ⇒ 按**无改善**处理，不得据此放行）；
        4. ``action_identity_collapsed``：
           ``after.action_identity_sensitivity == 0`` 而 ``before`` 非零。
        另有第五条失败闭合项 ``after_metrics_unmeasurable``：提交后的度量根本测不出来
        （前向全部弃权或缺少关键键）时不得默认放行。

    **三条纪律**（写进实现，也写进接线契约）

    1. 这是**成对**判定（提交前后），**不得**只看候选后的绝对值——不同身体/尺度的
       工作区间不同，同一个绝对敏感度在小形状里健康、在大形状里已经是坍缩。
    2. **"敏感度必须上升"不是硬条件**：某些候选减噪会让总敏感度轻微下降，但在动作
       敏感维上改善；健康门保护的是"信息不坍缩"，不是"所有数都要变大"。因此下限是
       一个**比例下限**（默认 1.0 表示"不得低于提交前"），而不是"必须上升"。
    3. ``before`` 为 ``None``（没有前世代可比）时**如实返回** ``passed=None`` + 原因：
       既不默认放行，也不默认拒绝。
    """
    policy = HealthPolicy() if policy is None else policy
    if not isinstance(policy, HealthPolicy):
        raise TypeError("policy must be a HealthPolicy")
    for name, report in (("before", before), ("after", after)):
        if report is not None and not isinstance(report, Mapping):
            raise HealthMetricError(f"{name} must be a mapping or None")

    if before is None:
        return _undecided(
            "no previous generation to compare against (before is None); a paired "
            "health verdict cannot be formed, so the candidate is neither passed nor "
            "rejected by this axis", policy=policy)
    if after is None:
        return _undecided(
            "no candidate metrics to judge (after is None); failing closed rather than "
            "passing an unmeasured candidate", policy=policy)

    error_improved = _error_improved(before, after)

    keys = {
        "observation_sensitivity": (
            _metric(before, "observation_sensitivity"),
            _metric(after, "observation_sensitivity")),
        "effective_output_dimensions": (
            _metric(before, "effective_output_dimensions"),
            _metric(after, "effective_output_dimensions")),
        "clamp_rate": (_metric(before, "clamp_rate"), _metric(after, "clamp_rate")),
    }
    missing_before = [key for key, pair in keys.items() if pair[0] is None]
    missing_after = [key for key, pair in keys.items() if pair[1] is None]
    if missing_before:
        return _undecided(
            "before-generation metrics are unmeasurable for "
            f"{', '.join(sorted(missing_before))}; there is no basis for a paired "
            "comparison", policy=policy, error_improved=error_improved)

    sensitivity_ratio, sensitivity_note = _relative(
        keys["observation_sensitivity"][1], keys["observation_sensitivity"][0])
    effective_dim_ratio, effective_dim_note = _relative(
        keys["effective_output_dimensions"][1],
        keys["effective_output_dimensions"][0])
    # clamp 增量：任何一侧没测到就是"不知道增量"，而不是"增量是 0"。
    # （"没测到"由下面的 `after_metrics_unmeasurable` 失败闭合项负责，不在这里冒充。）
    clamp_delta = (None if keys["clamp_rate"][0] is None
                   or keys["clamp_rate"][1] is None
                   else keys["clamp_rate"][1] - keys["clamp_rate"][0])

    before_action = _metric(before, "action_identity_sensitivity") \
        if "action_identity_sensitivity" in before else None
    after_action = _metric(after, "action_identity_sensitivity") \
        if "action_identity_sensitivity" in after else None
    action_identity_collapsed = (
        after_action == 0.0 and before_action is not None and before_action != 0.0)

    clamp_rise = clamp_delta is not None and clamp_delta > policy.clamp_delta_ceiling
    clamp_rise_excused = bool(
        clamp_rise and policy.allow_clamp_rise_with_gain and error_improved is True)

    conditions: dict[str, bool | None] = {
        CONDITION_SENSITIVITY_BELOW_FLOOR: (
            None if sensitivity_ratio is None
            else sensitivity_ratio < policy.sensitivity_floor_ratio),
        CONDITION_EFFECTIVE_DIM_BELOW_FLOOR: (
            None if effective_dim_ratio is None
            else effective_dim_ratio < policy.effective_dim_floor_ratio),
        CONDITION_CLAMP_RISE_WITHOUT_GAIN: clamp_rise and not clamp_rise_excused,
        CONDITION_ACTION_IDENTITY_COLLAPSED: action_identity_collapsed,
        # 提交后的度量测不出来 ⇒ 不得默认放行（失败闭合，不是策略阈值）。
        CONDITION_AFTER_UNMEASURABLE: bool(missing_after),
    }
    hard_rejects = [name for name in _CONDITION_ORDER if conditions[name] is True]
    passed = not hard_rejects

    details: list[str] = []
    details.append(
        f"sensitivity_ratio={_fmt(sensitivity_ratio)} (floor "
        f"{_fmt(policy.sensitivity_floor_ratio)}"
        + (f"; {sensitivity_note}" if sensitivity_note else "") + ")")
    details.append(
        f"effective_dim_ratio={_fmt(effective_dim_ratio)} (floor "
        f"{_fmt(policy.effective_dim_floor_ratio)}"
        + (f"; {effective_dim_note}" if effective_dim_note else "") + ")")
    details.append(
        f"clamp_delta={_fmt(clamp_delta)} (ceiling "
        f"{_fmt(policy.clamp_delta_ceiling)}; error_improved="
        f"{'unknown' if error_improved is None else error_improved}; "
        f"clamp_rise_excused={clamp_rise_excused})")
    details.append(
        f"action_identity_sensitivity={_fmt(before_action)}->{_fmt(after_action)}")
    if missing_after:
        details.append(f"after-side unmeasurable: {', '.join(sorted(missing_after))}")
    head = "paired-health-passed" if passed else "paired-health-REJECTED"
    if not passed:
        head += " [" + ", ".join(hard_rejects) + "]"
    statement = f"{head}: " + "; ".join(details)

    return _verdict(
        policy=policy, sensitivity_ratio=sensitivity_ratio,
        effective_dim_ratio=effective_dim_ratio, clamp_delta=clamp_delta,
        action_identity_collapsed=action_identity_collapsed,
        error_improved=error_improved, clamp_rise_excused=clamp_rise_excused,
        conditions=conditions, hard_rejects=hard_rejects, passed=passed,
        statement=statement, evaluated=True)
