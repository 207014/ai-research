"""DN 原生的确定性前向计算（只读读取路径）。

实现 `docs/architecture/DN原生预测设计-20260909.md` 第三节的最小可行前向计算：
把已 VERIFIED 的拓扑（`DigitalNeuronGraph.active_nodes` / `active_edges`）当作
计算基质，由边的 `edge_kind` 承载权重，按层序确定性地传播激活，返回预测向量、
不确定度与完整审计记录。

与设计文档逐条对应：

1. **权重不新增 schema**：`edge_kind = "dn-weight:<定点十进制>"`，例如
   `"dn-weight:0.125"`。解析失败或缺失 → 权重 0（不参与计算）并写入审计诊断。
   权重变更只能通过 RETIRE 旧边 + CONNECT 新边完成，新边因内容寻址获得新的
   `edge_id`，因此必然经过图自身提交时的证据门；本模块不提供任何旁路。
2. **只读**：本模块只访问 `active_nodes` / `active_edges` 两个只读属性，不调用
   任何图变异 API，也不触碰图的私有状态。节点/边的 `activation`、`uncertainty`
   字段是内容寻址身份的一部分（`node_id = sha256(content)`），因此本次计算只用
   局部变量，不写回图（MVP 阶段）。
3. **确定性**：无随机源、无壁钟、无设备探测。层序按 `(layer, node_id)` 升序；
   同一目标节点的入边按 `(source_node, edge_id)` 升序累加，浮点加法顺序固定；
   输入为映射时按键名字典序取值。
4. **诚实 abstain**：缺少输入节点、缺少输出节点、或输出节点在拓扑上不可达时
   返回 None，绝不返回编造预测。

计算规则（设计文档留白处的最小补充，均已固定并有测试）：

- **输入节点**：`layer` 最小且 `node_kind == "dn-input"` 的 VERIFIED 节点中
  `node_id` 最小者；其 `latent_state` 前 `len(x)` 维承载本次观察 `x`（其余视为
  0），`activation = clamp(Σ_k x_k · latent_k, 0, 1)`，`uncertainty = 0`（输入是
  直接观测，不含传播不确定度；节点自身的 `uncertainty` 字段不参与本次计算）。
- **传播**：只使用 `source.layer < target.layer` 的 VERIFIED 边（前馈语义；
  同层边与回边不参与，并在审计中记为 skipped）。
  `pre_j = Σ_i w(i→j)·activation_i`，`activation_j = clamp(pre_j, 0, 1)`，
  `uncertainty_j = 1 - min(1, |pre_j - activation_j| + Σ_i|w_i|·u_i / Σ_i|w_i|)`。
- **输出节点**：`layer` 最大且 `node_kind == "dn-output"` 的 VERIFIED 节点中
  `node_id` 最小者；预测向量 `= activation_j · latent_j[:k]`（`k` 由 `output_dim`
  指定，默认取满宽）。设计文档原文只说"取 latent_state 前 k 维"；若不加
  `activation_j` 缩放，预测就与拓扑无关，无法满足文档第五节的验收条件 2
  （删除一条 dn-weight 边，预测随之改变），故按此缩放。
- **可达**：存在一条从输入节点到输出节点的、每步 `layer` 递增且权重可解析且
  非 0 的 VERIFIED 边路径；否则 abstain（返回 None）。

本模块只建立了 DN 的**读取路径**：它证明拓扑参与了预测计算，不代表 DN 已经是
学习核心，也不构成任何学习能力、连续性或 通用智能 声明。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence

from xiaomeng.neural.graph import DigitalNeuronGraph, NeuralEdge, NeuralNode


DN_INPUT_KIND = "dn-input"
DN_OUTPUT_KIND = "dn-output"
DN_WEIGHT_PREFIX = "dn-weight:"

# 权重必须是指定点十进制（不接受指数、nan、inf），并限制量级以避免浮点溢出。
_MAX_ABS_WEIGHT = 1.0e6
_FIXED_POINT = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")
# `parse_dn_weight` 的内容缓存（纯函数缓存：同字符串恒得同结果）。上限是内存
# 上限，不是学习容量；超限时整体清空，不引入任何淘汰策略之外的语义。
_WEIGHT_CACHE: dict[str, "DNWeight"] = {}
_WEIGHT_CACHE_LIMIT = 4096


class InferenceError(ValueError):
    """前向计算请求被拒绝：输入非法、维度不匹配或数值非有限。"""


@dataclass(frozen=True)
class DNWeight:
    """一条边承载的权重及其解析诊断。

    `diagnostic is None` 表示 `edge_kind` 成功解析为定点十进制；
    `value == 0.0` 表示该边对本次计算没有数值贡献（无论解析是否成功）。
    """

    value: float = 0.0
    diagnostic: str | None = None

    @property
    def parsed(self) -> bool:
        return self.diagnostic is None

    @property
    def contributes(self) -> bool:
        return self.diagnostic is None and self.value != 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"value": self.value, "diagnostic": self.diagnostic}


def format_dn_weight(value: float) -> str:
    """Serialize weights in the fixed-point language consumed by inference."""
    from decimal import Decimal
    number = float(value)
    if not math.isfinite(number):
        raise InferenceError("weight must be finite")
    result = DN_WEIGHT_PREFIX + format(Decimal(repr(number)), "f")
    parsed = parse_dn_weight(result)
    if not parsed.parsed or parsed.value != number:
        raise InferenceError("weight cannot round-trip through inference")
    return result


def parse_dn_weight(edge_kind: str) -> DNWeight:
    """把 `edge_kind` 解析为权重；任何非法形式都降级为 0 并给出诊断。

    本函数是**纯函数**（同一个 `edge_kind` 恒得同一个 `DNWeight`），因此带一个
    有界的按内容缓存：一次前向要为每条边解析权重，节点/边数上百时这一步会占掉
    相当一部分前向时间。缓存只按 `edge_kind` 字符串索引，不含任何图状态，
    图被替换/回退都不会产生陈旧结果（同样的字符串就是同样的权重）。
    """
    if isinstance(edge_kind, str):
        cached = _WEIGHT_CACHE.get(edge_kind)
        if cached is not None:
            return cached
    result = _parse_dn_weight_uncached(edge_kind)
    if isinstance(edge_kind, str):
        if len(_WEIGHT_CACHE) >= _WEIGHT_CACHE_LIMIT:
            _WEIGHT_CACHE.clear()
        _WEIGHT_CACHE[edge_kind] = result
    return result


def _parse_dn_weight_uncached(edge_kind: str) -> DNWeight:
    if not isinstance(edge_kind, str):
        return DNWeight(0.0, "edge_kind must be a string")
    if not edge_kind.startswith(DN_WEIGHT_PREFIX):
        return DNWeight(0.0, "missing dn-weight: prefix")
    payload = edge_kind[len(DN_WEIGHT_PREFIX):]
    if not payload:
        return DNWeight(0.0, "dn-weight payload is empty")
    if not _FIXED_POINT.match(payload):
        return DNWeight(0.0, "dn-weight payload is not fixed-point decimal")
    value = float(payload)
    if not math.isfinite(value):
        return DNWeight(0.0, "dn-weight payload is not finite")
    if abs(value) > _MAX_ABS_WEIGHT:
        return DNWeight(0.0, "dn-weight magnitude out of range")
    return DNWeight(value, None)


@dataclass(frozen=True)
class DNInferenceAudit:
    """一次前向计算的审计记录：用了哪些节点/边、各自激活值与跳过原因。"""

    input_node_id: str
    output_node_id: str
    output_dim: int
    node_activations: tuple[tuple[str, float], ...] = ()
    node_uncertainties: tuple[tuple[str, float], ...] = ()
    edges_used: tuple[tuple[str, float], ...] = ()
    edges_skipped: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        for name in ("input_node_id", "output_node_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise InferenceError(f"{name} must be a non-empty string")
        if isinstance(self.output_dim, bool) or not isinstance(self.output_dim, int) or self.output_dim < 1:
            raise InferenceError("output_dim must be a positive integer")
        activations = _named_unit_values(self.node_activations, "node_activations")
        uncertainties = _named_unit_values(self.node_uncertainties, "node_uncertainties")
        used = _named_finite_values(self.edges_used, "edges_used")
        skipped = []
        for edge_id, reason in self.edges_skipped:
            if not isinstance(edge_id, str) or not edge_id:
                raise InferenceError("edges_skipped ids must be non-empty strings")
            if not isinstance(reason, str) or not reason:
                raise InferenceError("edges_skipped reasons must be non-empty strings")
            skipped.append((edge_id, reason))
        object.__setattr__(self, "node_activations", activations)
        object.__setattr__(self, "node_uncertainties", uncertainties)
        object.__setattr__(self, "edges_used", used)
        object.__setattr__(self, "edges_skipped", tuple(skipped))

    @classmethod
    def _trusted(
        cls,
        *,
        input_node_id: str,
        output_node_id: str,
        output_dim: int,
        node_activations: tuple[tuple[str, float], ...],
        node_uncertainties: tuple[tuple[str, float], ...],
        edges_used: tuple[tuple[str, float], ...],
        edges_skipped: tuple[tuple[str, str], ...] = (),
    ) -> "DNInferenceAudit":
        """**内部**快速构造：调用方保证所有值已满足 ``__post_init__`` 的不变式。

        为什么允许存在：`forward_multi` 的节点激活来自 `_clamp`（已保证有限且落在
        ``[0, 1]``），边权来自 `parse_dn_weight`（已保证有限），因此每次前向都重新做
        一遍 ``isinstance`` / ``isfinite`` / 区间校验是**纯重复**工作，且在真实生产图
        上审计构造约占单次前向成本的四分之一（见 `scripts/bench_*` 与
        `docs/architecture/DN拓扑与权重解析有界缓存-合同与结果-20260913.md`）。

        这不是公开契约：它不校验，只接受模块内部刚刚自证过的值。公开
        ``DNInferenceAudit(...)`` 的完整校验与异常语义逐字不变；外部调用方无法通过
        公开入口得到未校验对象（方法名以下划线开头，且不进入 ``__all__``）。
        """
        audit = object.__new__(cls)
        object.__setattr__(audit, "input_node_id", input_node_id)
        object.__setattr__(audit, "output_node_id", output_node_id)
        object.__setattr__(audit, "output_dim", output_dim)
        object.__setattr__(audit, "node_activations", node_activations)
        object.__setattr__(audit, "node_uncertainties", node_uncertainties)
        object.__setattr__(audit, "edges_used", edges_used)
        object.__setattr__(audit, "edges_skipped", edges_skipped)
        return audit

    def activation_of(self, node_id: str) -> float | None:
        """返回本次计算中该节点的激活值；未参与计算则为 None。"""
        for candidate, value in self.node_activations:
            if candidate == node_id:
                return value
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_node_id": self.input_node_id,
            "output_node_id": self.output_node_id,
            "output_dim": self.output_dim,
            "node_activations": [list(item) for item in self.node_activations],
            "node_uncertainties": [list(item) for item in self.node_uncertainties],
            "edges_used": [list(item) for item in self.edges_used],
            "edges_skipped": [list(item) for item in self.edges_skipped],
        }


@dataclass(frozen=True)
class DNInferenceResult:
    """一次 DN 前向计算的冻结结果：预测向量 + 不确定度 + 审计记录。"""

    prediction: tuple[float, ...]
    uncertainty: float
    audit: DNInferenceAudit

    def __post_init__(self) -> None:
        if not isinstance(self.audit, DNInferenceAudit):
            raise InferenceError("audit must be a DNInferenceAudit")
        values = []
        for item in self.prediction:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                raise InferenceError("prediction must contain finite numbers")
            values.append(float(item))
        if isinstance(self.uncertainty, bool) or not isinstance(self.uncertainty, (int, float)):
            raise InferenceError("uncertainty must be numeric")
        uncertainty = float(self.uncertainty)
        if not math.isfinite(uncertainty) or not 0.0 <= uncertainty <= 1.0:
            raise InferenceError("uncertainty must be between 0 and 1")
        if len(values) != self.audit.output_dim:
            raise InferenceError("prediction width must equal audit.output_dim")
        object.__setattr__(self, "prediction", tuple(values))
        object.__setattr__(self, "uncertainty", uncertainty)

    def as_dict(self) -> dict[str, Any]:
        return {"prediction": list(self.prediction), "uncertainty": self.uncertainty,
                "audit": self.audit.as_dict()}


def _named_unit_values(values: Any, name: str) -> tuple[tuple[str, float], ...]:
    result = []
    for item in values:
        node_id, value = item
        if not isinstance(node_id, str) or not node_id:
            raise InferenceError(f"{name} ids must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InferenceError(f"{name} values must be numeric")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise InferenceError(f"{name} values must be between 0 and 1")
        result.append((node_id, number))
    return tuple(result)


def _named_finite_values(values: Any, name: str) -> tuple[tuple[str, float], ...]:
    result = []
    for item in values:
        edge_id, value = item
        if not isinstance(edge_id, str) or not edge_id:
            raise InferenceError(f"{name} ids must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InferenceError(f"{name} values must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise InferenceError(f"{name} values must be finite")
        result.append((edge_id, number))
    return tuple(result)


def _clamp(value: float) -> float:
    """把前激活值裁剪到节点字段要求的 [0, 1]。"""
    if not math.isfinite(value):
        raise InferenceError("pre-activation must be finite")
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _input_vector(inputs: Sequence[float | int] | Mapping[str, float | int]) -> tuple[float, ...]:
    """把观察输入规整为确定性顺序的有限浮点元组。"""
    if isinstance(inputs, Mapping):
        keys = list(inputs.keys())
        for key in keys:
            if not isinstance(key, str):
                raise InferenceError("input mapping keys must be strings")
        items = [inputs[key] for key in sorted(keys)]
    elif isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise InferenceError("inputs must be a sequence or mapping of numbers")
    else:
        items = list(inputs)
    values = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise InferenceError("inputs must contain only numbers")
        number = float(item)
        if not math.isfinite(number):
            raise InferenceError("inputs must be finite numbers")
        values.append(number)
    return tuple(values)


def _select_input_node(nodes: Sequence[NeuralNode]) -> NeuralNode | None:
    """layer 最小、node_id 最小的 VERIFIED 输入节点。"""
    candidates = [node for node in nodes if node.node_kind == DN_INPUT_KIND]
    if not candidates:
        return None
    return min(candidates, key=lambda node: (node.layer, node.node_id))


def _select_output_node(nodes: Sequence[NeuralNode]) -> NeuralNode | None:
    """layer 最大、同层 node_id 最小的 VERIFIED 输出节点。"""
    candidates = [node for node in nodes if node.node_kind == DN_OUTPUT_KIND]
    if not candidates:
        return None
    return min(candidates, key=lambda node: (-node.layer, node.node_id))


def forward(graph: DigitalNeuronGraph,
            inputs: Sequence[float | int] | Mapping[str, float | int], *,
            output_dim: int | None = None) -> DNInferenceResult | None:
    """对一次观察执行 DN 原生前向计算；无法诚实预测时返回 None。

    只读 `graph.active_nodes` / `graph.active_edges`（即只读 VERIFIED 拓扑），
    不写回图。返回冻结的 `DNInferenceResult`，或 None 表示 abstain。
    """
    if not isinstance(graph, DigitalNeuronGraph):
        raise InferenceError("graph must be a DigitalNeuronGraph")
    values = _input_vector(inputs)

    nodes = graph.active_nodes              # 只读：VERIFIED 节点
    active_edges = graph.active_edges       # 只读：两端均 VERIFIED 的 VERIFIED 边
    input_node = _select_input_node(nodes)
    if input_node is None:
        return None
    output_node = _select_output_node(nodes)
    if output_node is None:
        return None
    if len(values) > len(input_node.latent_state):
        raise InferenceError("input width exceeds input node latent width")

    width = len(output_node.latent_state)
    dimension = width if output_dim is None else output_dim
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1 or dimension > width:
        raise InferenceError("output_dim must be an integer within the output node latent width")

    ordered = sorted(nodes, key=lambda node: (node.layer, node.node_id))
    layers = {node.node_id: node.layer for node in nodes}
    weights = {edge.edge_id: parse_dn_weight(edge.edge_kind) for edge in active_edges}
    sorted_edges = sorted(active_edges, key=lambda edge: edge.edge_id)

    # 前馈边：权重可解析、非 0，且 source 层严格小于 target 层。
    forward_edges = [edge for edge in sorted_edges
                     if weights[edge.edge_id].contributes and layers[edge.source_node] < layers[edge.target_node]]

    # 拓扑可达性：从输入节点出发，沿前馈有效边扩散。
    reachable = {input_node.node_id}
    expanded = True
    while expanded:
        expanded = False
        for edge in forward_edges:
            if edge.source_node in reachable and edge.target_node not in reachable:
                reachable.add(edge.target_node)
                expanded = True
    if output_node.node_id not in reachable:
        return None

    incoming: dict[str, list[NeuralEdge]] = {}
    for edge in forward_edges:
        incoming.setdefault(edge.target_node, []).append(edge)
    for target in incoming:
        incoming[target].sort(key=lambda edge: (edge.source_node, edge.edge_id))

    activations: dict[str, float] = {}
    uncertainties: dict[str, float] = {}
    used: list[tuple[str, float]] = []
    for node in ordered:
        if node.node_id == input_node.node_id:
            pre = 0.0
            for index in range(len(values)):
                pre += values[index] * float(node.latent_state[index])
            activations[node.node_id] = _clamp(pre)
            uncertainties[node.node_id] = 0.0
            continue
        if node.node_id not in reachable:
            continue
        pre = 0.0
        weight_sum = 0.0
        weighted_uncertainty = 0.0
        for edge in incoming.get(node.node_id, ()):
            source = edge.source_node
            if source not in activations:
                continue
            weight = weights[edge.edge_id].value
            pre += weight * activations[source]
            weight_sum += abs(weight)
            weighted_uncertainty += abs(weight) * uncertainties[source]
            used.append((edge.edge_id, weight))
        activation = _clamp(pre)
        mean_uncertainty = weighted_uncertainty / weight_sum if weight_sum > 0.0 else 0.0
        activations[node.node_id] = activation
        uncertainties[node.node_id] = 1.0 - min(1.0, abs(pre - activation) + mean_uncertainty)

    used_ids = {edge_id for edge_id, _ in used}
    skipped: list[tuple[str, str]] = []
    for edge in sorted_edges:
        if edge.edge_id in used_ids:
            continue
        weight = weights[edge.edge_id]
        if not weight.parsed:
            reason = f"dn-weight unparsable: {weight.diagnostic}"
        elif weight.value == 0.0:
            reason = "dn-weight is zero"
        elif layers[edge.source_node] >= layers[edge.target_node]:
            reason = "non-forward edge"
        else:
            reason = "endpoint not activated"
        skipped.append((edge.edge_id, reason))

    output_activation = activations[output_node.node_id]
    prediction = tuple(output_activation * float(output_node.latent_state[index]) for index in range(dimension))
    audit = DNInferenceAudit(
        input_node_id=input_node.node_id,
        output_node_id=output_node.node_id,
        output_dim=dimension,
        node_activations=tuple((node.node_id, activations[node.node_id]) for node in ordered
                               if node.node_id in activations),
        node_uncertainties=tuple((node.node_id, uncertainties[node.node_id]) for node in ordered
                                 if node.node_id in uncertainties),
        edges_used=tuple(used),
        edges_skipped=tuple(skipped),
    )
    return DNInferenceResult(prediction=prediction,
                             uncertainty=uncertainties[output_node.node_id],
                             audit=audit)


# ---------------------------------------------------------------------------
# 调制边（准备件 D）：一种**声明式、默认关闭、不接线**的边类型。
#
# 为什么需要：实测全图只有 `dn-weight:` 一种边（`data/e1-widespace-1/neural/
# compute_graph.json`：2728/2728），而本模块对任何其它 `edge_kind` 一律
# "权重 0 + 诊断"（`_parse_dn_weight_uncached`）⇒ "调制落在读出侧"这类结构
# **无处可放、且被静默丢弃**。本段只把"口"准备好：让声明后的调制边**能被解析、
# 不被静默丢弃**，但**不接任何消费者**、**不改 `forward`**（未声明 ⇒ 逐位不变，
# 由构造保证）。
#
# 契约版本化 + 失败闭合：未知版本 / 未知边类型前缀 ⇒ 构造即拒绝；已声明前缀的边
# 一旦载荷非 finite / 越界 / 形状不对 ⇒ 抛 `ModulationEdgeError`，绝不降级为 0。
DN_MODULATION_PREFIX = "dn-modulate:"
MODULATION_EDGE_VERSION = "dn-modulation-edge-v1"
MODULATION_EDGE_SCHEMA = "dn-modulation-edge-report-v1"
DECLARED_MODULATION_PREFIXES: tuple[str, ...] = (DN_MODULATION_PREFIX,)
# 界的定义：载荷向量的**每个分量** `|m_k| <= MODULATION_BOUND`（有限）。
# 它只约束新边自身载荷，不进入任何既有判据、打分或阈值比较（不是新旋钮）。
MODULATION_BOUND = 1.0
_MODULATION_SEPARATOR = ","


class ModulationEdgeError(InferenceError):
    """调制边声明/载荷被拒绝：未知版本、未知类型、非 finite、越界或形状不对。"""


@dataclass(frozen=True)
class ModulationEdgeContract:
    """调制边的**声明**（默认不存在）。构造即校验，失败闭合。

    * `version` 必须是 `MODULATION_EDGE_VERSION`，否则拒绝（未知版本不静默回退）；
    * `prefixes` 必须是 `DECLARED_MODULATION_PREFIXES` 的**非空子集**，否则拒绝
      （未知边类型不被静默接受）。
    """

    version: str = MODULATION_EDGE_VERSION
    prefixes: tuple[str, ...] = DECLARED_MODULATION_PREFIXES

    def __post_init__(self) -> None:
        if self.version != MODULATION_EDGE_VERSION:
            raise ModulationEdgeError(
                f"unknown modulation edge contract version {self.version!r}; "
                f"expected {MODULATION_EDGE_VERSION!r}")
        if isinstance(self.prefixes, str):
            raise ModulationEdgeError("modulation prefixes must be a sequence of strings")
        try:
            items = tuple(self.prefixes)
        except TypeError:
            raise ModulationEdgeError("modulation prefixes must be a sequence of strings")
        if not items:
            raise ModulationEdgeError("modulation prefixes must be non-empty")
        normalized = []
        for prefix in items:
            if not isinstance(prefix, str) or not prefix:
                raise ModulationEdgeError("modulation prefixes must be non-empty strings")
            if prefix not in DECLARED_MODULATION_PREFIXES:
                raise ModulationEdgeError(
                    f"unknown modulation edge kind {prefix!r}; the declared kinds are "
                    f"{list(DECLARED_MODULATION_PREFIXES)}")
            normalized.append(prefix)
        if len(set(normalized)) != len(normalized):
            raise ModulationEdgeError("modulation prefixes must be distinct")
        object.__setattr__(self, "prefixes", tuple(normalized))


@dataclass(frozen=True)
class DNModulation:
    """一条已声明调制边的解析结果；`diagnostic is None` 表示解析成功且**有界**。"""

    value: tuple[float, ...] | None = None
    diagnostic: str | None = None

    @property
    def parsed(self) -> bool:
        return self.diagnostic is None and self.value is not None

    def as_dict(self) -> dict[str, Any]:
        return {"value": None if self.value is None else list(self.value),
                "diagnostic": self.diagnostic}


def _declared_modulation_prefix(edge_kind: Any, contract: ModulationEdgeContract) -> str | None:
    if not isinstance(edge_kind, str):
        return None
    for prefix in contract.prefixes:
        if edge_kind.startswith(prefix):
            return prefix
    return None


def parse_dn_modulation(edge_kind: str, contract: ModulationEdgeContract) -> DNModulation:
    """把**已声明**的调制边载荷解析为有界向量；任何非法形式给诊断（**纯函数**）。

    载荷语法：`<prefix>m0,m1,...`，每个 `m_k` 是定点十进制（复用 `_FIXED_POINT`）。
    只做**逐分量**的有界检查（有限 + `|m_k| <= MODULATION_BOUND`）；与目标节点宽度的
    **形状**核对需要图信息，由 `modulation_edge_report` 完成。
    """
    if not isinstance(contract, ModulationEdgeContract):
        raise ModulationEdgeError("contract must be a ModulationEdgeContract")
    if not isinstance(edge_kind, str):
        return DNModulation(None, "edge_kind must be a string")
    prefix = _declared_modulation_prefix(edge_kind, contract)
    if prefix is None:
        return DNModulation(None, "not a declared modulation edge kind")
    payload = edge_kind[len(prefix):]
    if not payload:
        return DNModulation(None, "modulation payload is empty")
    values: list[float] = []
    for component in payload.split(_MODULATION_SEPARATOR):
        if not _FIXED_POINT.match(component):
            return DNModulation(None, "modulation payload is not fixed-point decimal")
        number = float(component)
        if not math.isfinite(number):
            return DNModulation(None, "modulation payload is not finite")
        if abs(number) > MODULATION_BOUND:
            return DNModulation(None, "modulation magnitude out of range")
        values.append(number)
    return DNModulation(tuple(values), None)


@dataclass(frozen=True)
class ModulationEdgeRecord:
    """报告里的一条已声明调制边；保留原始 `edge_kind` 串（内容寻址身份不丢）。"""

    edge_id: str
    source_node: str
    target_node: str
    edge_kind: str
    kind_prefix: str
    value: tuple[float, ...]
    bound: float
    shape: int

    def as_dict(self) -> dict[str, Any]:
        return {"edge_id": self.edge_id, "source_node": self.source_node,
                "target_node": self.target_node, "edge_kind": self.edge_kind,
                "kind_prefix": self.kind_prefix, "value": list(self.value),
                "bound": self.bound, "shape": self.shape}


@dataclass(frozen=True)
class ModulationEdgeReport:
    """只读报告：本图**已声明前缀**的活动边，逐条已解析且有界（或抛错）。"""

    contract_version: str
    declared_prefixes: tuple[str, ...]
    edges: tuple[ModulationEdgeRecord, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"schema": MODULATION_EDGE_SCHEMA,
                "contract_version": self.contract_version,
                "declared_prefixes": list(self.declared_prefixes),
                "edge_count": len(self.edges),
                "edges": [record.as_dict() for record in self.edges]}


def modulation_edge_report(graph: DigitalNeuronGraph,
                           contract: ModulationEdgeContract) -> ModulationEdgeReport:
    """只读：扫描 `graph.active_edges`，把**已声明前缀**的边解析进报告。

    未被声明的边（含既有 `dn-weight:` 与其它 kind）**一律跳过**，行为与现状一致。
    已声明前缀的边一旦非法（非 finite / 越界 / 形状不对）⇒ 抛 `ModulationEdgeError`
    （失败闭合，不静默丢弃）。本函数**不写图、不参与任何计算**（无消费者）。
    """
    if not isinstance(graph, DigitalNeuronGraph):
        raise ModulationEdgeError("graph must be a DigitalNeuronGraph")
    if not isinstance(contract, ModulationEdgeContract):
        raise ModulationEdgeError("contract must be a ModulationEdgeContract")
    records: list[ModulationEdgeRecord] = []
    for edge in sorted(graph.active_edges, key=lambda item: item.edge_id):
        prefix = _declared_modulation_prefix(edge.edge_kind, contract)
        if prefix is None:
            continue
        parsed = parse_dn_modulation(edge.edge_kind, contract)
        if not parsed.parsed:
            raise ModulationEdgeError(
                f"declared modulation edge {edge.edge_id} is invalid: {parsed.diagnostic}")
        target = graph.node(edge.target_node)
        width = len(target.latent_state) if target is not None else 0
        if len(parsed.value) != width:
            raise ModulationEdgeError(
                f"declared modulation edge {edge.edge_id} has shape {len(parsed.value)} "
                f"but target node {edge.target_node} has latent width {width}")
        records.append(ModulationEdgeRecord(
            edge_id=edge.edge_id, source_node=edge.source_node,
            target_node=edge.target_node, edge_kind=edge.edge_kind,
            kind_prefix=prefix, value=parsed.value, bound=MODULATION_BOUND,
            shape=len(parsed.value)))
    return ModulationEdgeReport(contract_version=contract.version,
                                declared_prefixes=contract.prefixes,
                                edges=tuple(records))


__all__ = [
    "DN_INPUT_KIND",
    "DN_MODULATION_PREFIX",
    "DN_OUTPUT_KIND",
    "DN_WEIGHT_PREFIX",
    "DECLARED_MODULATION_PREFIXES",
    "DNInferenceAudit",
    "DNInferenceResult",
    "DNModulation",
    "DNWeight",
    "InferenceError",
    "MODULATION_BOUND",
    "MODULATION_EDGE_SCHEMA",
    "MODULATION_EDGE_VERSION",
    "ModulationEdgeContract",
    "ModulationEdgeError",
    "ModulationEdgeRecord",
    "ModulationEdgeReport",
    "forward",
    "modulation_edge_report",
    "parse_dn_modulation",
    "parse_dn_weight",
]
