"""DN 多输出聚合：把"单标量瓶颈"变成"多节点宽度"。

**问题**

`inference.forward` 只取**一个**输出节点（layer 最大、同层 node_id 最小），
而 `NeuralNode.activation` 是单个标量，因此预测必然退化为"一个标量 × 全 1
向量"，有效秩恒为 1（`DN前向信息瓶颈-单标量激活-20260909.md`）。

**本模块的解法（方案 1：多节点宽度）**

用**多个输出节点**，每个节点承载预测的一维：

```text
dn-output-0 → 预测[0] = activation(output_0) × latent(output_0)[0]
dn-output-1 → 预测[1] = activation(output_1) × latent(output_1)[0]
...
```

（这是默认读数 ``clamped-basis``。``affine`` 读数把它换成
``预测[c] = latent(output_c)[0] + pre(output_c)``，即不再 clamp 输出前激活——
见下方"输出读数模式"一节。）

按 `(layer, node_id)` 排序保证确定性。这不需要改动 `NeuralNode` schema，也不
放宽任何证据门；表达力随**节点数量**扩展，与"无限生长"的铁律一致。

**与既有前向的关系**

本模块**不修改** `inference.forward`。它复用其权重解析与激活语义，只把
"选一个输出节点"换成"聚合全部输出节点"。当图中只有一个输出节点时，结果
与 `forward` 一致（有测试固定这一点）。

**确定性输入通道（T9 新增，向后兼容）**

观察之外还需要**动作**一类输入才能表达"动作 → 后果"（见
`docs/architecture/T8双预测对比结果与动作条件化缺口-20260909.md`）。因此
`forward_multi` 增加可选参数 ``channel_inputs``：``{node_id: 输入向量}``，
这些节点的激活由外部给定向量**直接**决定（``clamp(Σ v_k · latent_k)``），
而不是由入边累加决定。默认 ``None`` 时行为与本参数不存在时**逐位相同**。

通道节点的类型是 ``DN_ACTION_INPUT_KIND``（``"dn-action-input"``）：它是输入类
节点，但既不是观察输入、也不是隐藏节点，因此 `inference.forward` 完全忽略它，
既有单节点前向路径不受影响。
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Sequence

from xiaomeng.neural.graph import DigitalNeuronGraph, NeuralEdge
from xiaomeng.neural.inference import (
    DN_INPUT_KIND,
    DN_OUTPUT_KIND,
    DNInferenceAudit,
    DNWeight,
    parse_dn_weight,
)
from xiaomeng.neural.topology_cache import GraphRevisionCache, TopologyCacheError

# 输入类节点：激活由外部提供的向量直接决定，而不是由入边累加决定。
DN_ACTION_INPUT_KIND = "dn-action-input"
CHANNEL_INPUT_KINDS = (DN_INPUT_KIND, DN_ACTION_INPUT_KIND)

# 输出通道身份标签前缀。输出节点在创建时把它写进 `evidence_refs`，于是"这个输出
# 节点承载预测的哪一维"是**节点内容**的一部分，而不是它在列表里的位置。
#
# 为什么必须这样：`forward_multi` 的预测向量按输出节点顺序逐维排列。若顺序只由
# `(layer, node_id)` 决定，那么任何新增/替换输出节点的结构生长都会改变顺序，
# 于是**所有维度的语义都会平移**——"把第 122 维预测得更准"就变成了"预测第 121 维"。
# 有了通道标签，排序键把同一通道的节点永远放在同一位置，替换前后维度语义不变。
OUTPUT_CHANNEL_TAG_PREFIX = "output-channel:"

# 观察读出标签前缀（T19）。带这个标签的**隐藏节点**把自己的激活建立在**原始输入向量**
# 之上，而不是入边激活之和上：``activation = clamp(Σ_k input_k · latent_k)``，与
# `dn-input` 输入节点同一式子。为什么需要它：观察输入节点的激活是"整个观察向量的
# 一个标量投影"，在生产的 148 维形状下被 clamp 饱和成常数 1.0，于是隐藏层看不到任何
# 观察变化。读出节点让**主体自己长出来的**隐藏结构可以直接读原始观察的任意一个方向，
# 而不需要改动输入节点或形状。
#
# 语义由**节点内容**决定（与 `output-channel:<j>` 同一机制）：标签写进节点的
# `evidence_refs`，因此"这个隐藏节点是读出节点"是它身份的一部分，重启后照旧可读。
OBSERVATION_READOUT_TAG_PREFIX = "observation-readout:"

# 输出读数模式（F1，T50）。模式的**唯一权威定义**在这里，因为它描述的是
# `forward_multi` 实际执行的那个式子；`compute_subgraph.SubgraphShape` 只从本模块
# 导入它作为形状字段的合法取值。两者必须是同一份常量，否则又会造出"形状说是 A、
# 前向算的是 B"的契约分裂（T32/T46 的病根）。
#
#   clamped-basis（修复前的契约）
#       activation_c = clamp(pre_c, 0, 1)
#       prediction_c = activation_c × latent_c[0]
#   affine（F1：去掉输出端的 clamp）
#       prediction_c = latent_c[0] + pre_c
#
# 为什么必须有 affine：`clamp` 把输出激活钉死在 [0, 1]，于是"想表达幅度 |目标| > 1"
# 只能靠"把 latent[0] 推到目标量级 + 把 pre 顶到 ≥ 1"。这在数学上必然形成饱和平台：
# 一旦 pre 越过膝点 1/|latent[0]|，输出就与输入无关了。实测（T38/T39）真实工作点在
# 膝点之外 18.4 倍，10 个输出被钉成常数并承担 92.87% 的后状态误差。
#
# affine 让输出**没有上界**，可以线性表达任意幅度；`latent[0]` 的角色从"增益"变成
# "偏置"，而既有的 `growth.basis_increment`（``Δlatent[0] = mean(r)``）恰好就是偏置的
# 最小二乘步。也就是说：读数换成 affine 之后，**既有生长规则在这个读数下是正确的**，
# 不需要引入任何新超参数、也不需要改生长代码。权重 `w` 仍是 `pre` 的增益，因此不存在
# "增益 × 偏置"的乘积失控。
#
# 两种模式都只能由**显式**形状字段选择，默认是修复前的那个（旧图、旧证据、旧测试
# 全部逐位不变）。绝不做"未知模式静默回退"：那正是契约不一致的温床。
READOUT_CLAMPED_BASIS = "clamped-basis"
READOUT_AFFINE = "affine"
OUTPUT_READOUT_MODES = (READOUT_CLAMPED_BASIS, READOUT_AFFINE)


def is_observation_readout(node) -> bool:
    """该节点是否声明为观察读出节点（只看它的内容，不看它在列表里的位置）。"""
    for ref in getattr(node, "evidence_refs", ()) or ():
        if isinstance(ref, str) and ref.startswith(OBSERVATION_READOUT_TAG_PREFIX):
            return True
    return False


def observation_readout_nodes(graph: DigitalNeuronGraph):
    """图中全部活动的读出节点（确定性排序）。"""
    return _compiled(graph).readout_nodes


def output_channel_index(node) -> int:
    """从输出节点的内容里取出它的通道下标；没有标签时返回一个确定的哨兵值。

    哨兵取 `-1`（排在所有带标签的节点之前），只用于"节点没有通道身份"的旧图；
    它仍然是一个确定性取值，不会引入随机性。
    """
    for ref in node.evidence_refs:
        if isinstance(ref, str) and ref.startswith(OUTPUT_CHANNEL_TAG_PREFIX):
            tail = ref[len(OUTPUT_CHANNEL_TAG_PREFIX):]
            if tail.isdigit():
                return int(tail)
    return -1


def output_sort_key(node) -> tuple[int, int, str]:
    """输出节点的确定性排序键：``(通道下标, layer, node_id)``。"""
    return (output_channel_index(node), node.layer, node.node_id)


class MultiOutputError(ValueError):
    """多输出前向的输入或拓扑不满足契约。"""


@dataclass(frozen=True)
class MultiOutputResult:
    """多输出聚合结果。

    ``output_pre_activations`` 只在 ``affine`` 读数下非空：它与
    ``prediction`` / ``output_node_ids`` **同序对齐**，给出每个可达输出节点被读成预测
    时实际使用的**未 clamp 前激活**。clamped-basis 下它是空的，因此旧结果对象与旧
    断言逐位不变。

    为什么需要它：`audit.node_activations` 是**传播**口径（单位区间，schema 强制
    ``0 ≤ a ≤ 1``），而 affine 的预测用的是未 clamp 的原值。两者不是同一个量，所以
    原值必须自己报出来，否则"预测用了什么"就只能靠复算——那正是审计与事实脱钩的
    起点。有了它，``prediction[i] == output_pre_activations[i][1] + latent[0]`` 可以
    直接从结果自证。
    """

    prediction: tuple[float, ...]
    output_node_ids: tuple[str, ...]
    audit: DNInferenceAudit
    output_pre_activations: tuple[tuple[str, float], ...] = ()


def _clamp(value: float) -> float:
    if not math.isfinite(value):
        raise MultiOutputError("pre-activation must be finite")
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else float(value))


def _values(inputs: Sequence[float] | Mapping[str, float]) -> tuple[float, ...]:
    if isinstance(inputs, Mapping):
        items = [inputs[key] for key in sorted(inputs)]
    else:
        items = list(inputs)
    out = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise MultiOutputError("inputs must be numbers")
        number = float(item)
        if not math.isfinite(number):
            raise MultiOutputError("inputs must be finite")
        out.append(number)
    return tuple(out)


def _channel_vectors(
    channel_inputs: Mapping[str, Sequence[float] | Mapping[str, float]] | None,
) -> dict[str, tuple[float, ...]]:
    """把通道输入规整为 ``{node_id: 有限浮点元组}``；None 表示没有通道输入。

    同一个序列对象在一次前向里被多个通道共用时（生产路径 `_conditioned_forward`
    就是把同一个 ``观察⊕动作码`` 向量交给每个动作/读出节点），只规整一次。判定用
    ``is`` 身份比较并在缓存里持有该对象引用，因此 id 复用不会误命中；结果与逐通道
    分别规整**逐位相同**（同一个不可变值），只是不重复做同一件纯函数工作。
    """
    if channel_inputs is None:
        return {}
    if not isinstance(channel_inputs, Mapping):
        raise MultiOutputError(
            "channel_inputs must be a mapping of node_id to input vector")
    out: dict[str, tuple[float, ...]] = {}
    by_identity: dict[int, tuple[object, tuple[float, ...]]] = {}
    for node_id, vector in channel_inputs.items():
        if not isinstance(node_id, str) or not node_id:
            raise MultiOutputError("channel input node ids must be non-empty strings")
        cached = by_identity.get(id(vector))
        if cached is not None and cached[0] is vector:
            out[node_id] = cached[1]
            continue
        values = _values(vector)
        by_identity[id(vector)] = (vector, values)
        out[node_id] = values
    return out


def _pre(vector: Sequence[float], latent: Sequence[float | int]) -> float:
    """``Σ_k vector_k · latent_k``（与 `inference.forward` 的输入节点同式同序）。"""
    width = min(len(vector), len(latent))
    return sum(vector[k] * float(latent[k]) for k in range(width))


def _topology(
    graph: DigitalNeuronGraph,
) -> tuple[dict[str, int], dict[str, DNWeight], tuple[NeuralEdge, ...]]:
    """只读解析拓扑：层序、每条边的权重、可用的前馈 VERIFIED 边（按 edge_id 升序）。

    前馈边 = 权重可解析且非 0、且 ``source.layer < target.layer`` 的 VERIFIED 边。

    实现改为读取**有界编译缓存**（`topology_cache.GraphRevisionCache`）：返回值是
    同一份编译结果的**可变副本**，因此既有的“调用方可以改这个 dict”语义不变，
    数值与顺序也与逐次重算**逐位相同**。
    """
    compiled = _compiled(graph)
    return dict(compiled.layers), dict(compiled.weights), compiled.forward_edges


@dataclass(frozen=True)
class _CompiledMultiTopology:
    """一张图在某个 revision 上的**只读编译拓扑**（`forward_multi` 的纯函数派生）。

    它只持有活动节点/边对象的引用与派生结构，不复制任何节点/边内容，因此内存
    增量有界且随图规模线性；条目本身由 `GraphRevisionCache` 以 FIFO 限量。
    """

    nodes: tuple
    edges: tuple
    sorted_edges: tuple
    ordered_nodes: tuple
    layers: Mapping[str, int]
    weights: Mapping[str, DNWeight]
    forward_edges: tuple
    incoming: Mapping[str, tuple]
    input_nodes: tuple
    default_outputs: tuple
    readout_nodes: tuple
    # 可达闭包 / 审计顺序 / 用边索引的有界 memo（键 = 种子节点 id 的 frozenset）。
    # 它是**纯函数派生**：同一拓扑 + 同一种子集恒得同一份结构。条目随编译条目一起
    # 被限量，不随前向次数增长。
    reachable_memo: "OrderedDict[frozenset[str], _ReachableView]" = field(
        default_factory=OrderedDict)

    def reachable_view(self, seeds) -> "_ReachableView":
        """取（或现算并缓存）给定种子集的可达派生视图；种子集相同即结果相同。"""
        key = frozenset(str(seed) for seed in seeds)
        memo = self.reachable_memo
        view = memo.get(key)
        if view is not None:
            return view
        view = _build_reachable_view(self, key)
        memo[key] = view
        while len(memo) > _REACHABLE_MEMO_LIMIT:
            memo.popitem(last=False)
        return view

    def reachable_info(self) -> dict[str, int]:
        """只读 memo 统计（容量/条目数）。"""
        return {"max_entries": _REACHABLE_MEMO_LIMIT,
                "entries": len(self.reachable_memo)}


@dataclass(frozen=True, slots=True)
class _ReachableView:
    """由（编译拓扑，种子集）唯一决定的可达派生结构。

    三个字段都是**种子集与活动拓扑的纯函数**，因此只要图身份+revision 未变、
    种子集相同，就可以在多次前向间复用：

    - ``reachable``：可达节点 frozenset（决定哪些节点参与激活）；
    - ``ordered_reachable``：按 ``(layer, node_id)`` 升序的可达节点元组，直接给出
      审计里 ``node_activations`` / ``node_uncertainties`` 的**顺序与成员**；
    - ``used_edges``：``(edge_id, weight.value)`` 元组，按 ``edge_id`` 升序、仅含两端
      均可达且权重非零且前馈的边，直接给出审计 ``edges_used``。

    这些结构只被读取，不被修改；复用它们不改变任何数值或顺序。
    """

    reachable: frozenset
    ordered_reachable: tuple
    used_edges: tuple


_REACHABLE_MEMO_LIMIT = 8


def _build_reachable_view(
    compiled: "_CompiledMultiTopology", seed_set: frozenset
) -> _ReachableView:
    """从编译拓扑与种子集现算一份可达视图（纯函数，与逐次重算逐位相同）。"""
    reachable = expand_reachable(compiled.forward_edges, tuple(seed_set))
    weights = compiled.weights
    layers = compiled.layers
    ordered_reachable = tuple(
        node for node in compiled.ordered_nodes if node.node_id in reachable)
    used_edges = tuple(
        (edge.edge_id, weights[edge.edge_id].value)
        for edge in compiled.sorted_edges
        if edge.target_node in reachable and edge.source_node in reachable
        and weights[edge.edge_id].contributes
        and layers[edge.source_node] < layers[edge.target_node])
    return _ReachableView(
        reachable=reachable,
        ordered_reachable=ordered_reachable,
        used_edges=used_edges,
    )


def _compile_multi_topology(graph: DigitalNeuronGraph) -> _CompiledMultiTopology:
    """把活动拓扑编译成 `forward_multi` 需要的全部只读派生结构。

    这是一个**纯函数**：输入是活动节点/边的有序元组，输出只依赖其内容。调用方
    （`GraphRevisionCache`）保证同一身份+版本只算一次，并在编译期间图被改写时
    丢弃结果重试。
    """
    if not isinstance(graph, DigitalNeuronGraph):
        raise MultiOutputError("graph must be a DigitalNeuronGraph")
    nodes = graph.active_nodes
    # 复用同一份 `nodes` 活动集推导活动边，避免 `graph.active_edges` 再算一遍
    # `active_nodes`（该属性在真实生产图上每次约 0.1 ms，且一被读取就再扫全部边）。
    # 结果与 `graph.active_edges` 逐项逐序相同：同一 VERIFIED 判据、同一内部字典序。
    active_ids = {node.node_id for node in nodes}
    active_edges = tuple(
        edge for edge in graph.edges
        if edge.lifecycle == "VERIFIED"
        and edge.source_node in active_ids and edge.target_node in active_ids)
    layers = {node.node_id: node.layer for node in nodes}
    weights = {edge.edge_id: parse_dn_weight(edge.edge_kind)
               for edge in active_edges}
    sorted_edges = tuple(sorted(active_edges, key=lambda edge: edge.edge_id))
    forward_edges = tuple(
        edge for edge in sorted_edges
        if weights[edge.edge_id].contributes
        and layers[edge.source_node] < layers[edge.target_node])
    incoming: dict[str, tuple] = {}
    for edge in forward_edges:
        bucket = incoming.get(edge.target_node)
        if bucket is None:
            incoming[edge.target_node] = [edge]
        else:
            bucket.append(edge)
    frozen_incoming = {
        target: tuple(sorted(bucket, key=lambda edge: (edge.source_node, edge.edge_id)))
        for target, bucket in incoming.items()}
    ordered_nodes = tuple(sorted(nodes, key=lambda node: (node.layer, node.node_id)))
    input_nodes = tuple(sorted(
        (node for node in nodes if node.node_kind == DN_INPUT_KIND),
        key=lambda node: (node.layer, node.node_id)))
    default_outputs = tuple(sorted(
        (node for node in nodes if node.node_kind == DN_OUTPUT_KIND),
        key=output_sort_key))
    readout_nodes = tuple(sorted(
        (node for node in nodes if is_observation_readout(node)),
        key=lambda node: (node.layer, node.node_id)))
    return _CompiledMultiTopology(
        nodes=nodes,
        edges=active_edges,
        sorted_edges=sorted_edges,
        ordered_nodes=ordered_nodes,
        layers=MappingProxyType(layers),
        weights=MappingProxyType(weights),
        forward_edges=forward_edges,
        incoming=MappingProxyType(frozen_incoming),
        input_nodes=input_nodes,
        default_outputs=default_outputs,
        readout_nodes=readout_nodes,
    )


# 有界编译拓扑缓存。容量是内存上限，不是学习容量；淘汰/清空只会让下一次前向
# 重算同一份纯函数结果，不改变任何数值或判定。
_TOPOLOGY_CACHE: GraphRevisionCache[_CompiledMultiTopology] = GraphRevisionCache(
    max_entries=16)


def _compiled(graph: DigitalNeuronGraph) -> _CompiledMultiTopology:
    """取这张图当前 revision 的编译拓扑（命中缓存或现算并缓存）。"""
    return _TOPOLOGY_CACHE.get_or_compile(graph, _compile_multi_topology)


def topology_cache_info() -> dict[str, int]:
    """只读缓存统计（容量/条目/命中/未命中/淘汰/不稳定重试）。"""
    return _TOPOLOGY_CACHE.info()


def clear_topology_cache() -> None:
    """清空编译拓扑缓存与统计；仅用于测试/基准，不影响任何图。"""
    _TOPOLOGY_CACHE.clear()


def expand_reachable(
    forward_edges: Sequence[NeuralEdge], seeds: Sequence[str]
) -> frozenset[str]:
    """从 ``seeds`` 沿前馈有效边做确定性闭包（结果含 seeds 本身）。"""
    reachable = {str(seed) for seed in seeds}
    expanded = True
    while expanded:
        expanded = False
        for edge in forward_edges:
            if edge.source_node in reachable and edge.target_node not in reachable:
                reachable.add(edge.target_node)
                expanded = True
    return frozenset(reachable)


def forward_topology(
    graph: DigitalNeuronGraph,
) -> tuple[dict[str, int], tuple[NeuralEdge, ...]]:
    """只读给出 ``({node_id: layer}, 前馈有效边)``；不写回图，不含任何变异。"""
    compiled = _compiled(graph)
    return dict(compiled.layers), compiled.forward_edges


def reachable_nodes(
    graph: DigitalNeuronGraph, seeds: Sequence[str]
) -> frozenset[str]:
    """从 ``seeds`` 出发沿前馈有效边可达的节点集合（只读、确定性）。

    调用方用它回答"这条通道是否真的能影响输出"——例如动作节点不可达输出时，
    动作条件化就是假的，必须 abstain 而不是给出一个与动作无关的预测。

    实现复用 `_CompiledMultiTopology` 的**有界可达 memo**（键 = 种子集）：同一张
    未变的图、同一组种子不再重跑同一份闭包；结果与逐次 `expand_reachable` 逐位相同，
    因为可达集是种子集与活动拓扑的纯函数。
    """
    return _compiled(graph).reachable_view(seeds).reachable


def reachable_cache_info(graph: DigitalNeuronGraph) -> dict[str, int]:
    """该图当前编译条目中可达 memo 的只读统计（容量/条目数），供测试与基准观测。"""
    return _compiled(graph).reachable_info()

def forward_multi(
    graph: DigitalNeuronGraph,
    inputs: Sequence[float] | Mapping[str, float],
    *,
    output_nodes: Sequence[str] | None = None,
    channel_inputs: Mapping[str, Sequence[float] | Mapping[str, float]] | None = None,
    readout: str = READOUT_CLAMPED_BASIS,
) -> MultiOutputResult | None:
    """聚合全部（或指定的）输出节点为多维预测；无法诚实预测时返回 None。

    只读 `active_nodes` / `active_edges`（即只读 VERIFIED 拓扑），不写回图。

    ``channel_inputs`` 给出确定性输入通道节点的激活来源（例如动作编码）；缺省
    ``None`` 时行为与本参数不存在时逐位相同。

    ``readout`` 选择**输出读数模式**（见模块顶部的模式定义）：

    - ``clamped-basis``（默认）：``prediction_c = clamp(pre_c, 0, 1) × latent_c[0]``，
      与修复前逐位相同；
    - ``affine``：``prediction_c = latent_c[0] + pre_c``（``pre_c`` 是**未 clamp** 的
      前激活），输出读数**不再有上界**，因此没有饱和平台。

    ``affine`` 只改**读数**，不改传播：节点的"激活"仍是单位区间量（`DNInferenceAudit`
    强制 ``0 ≤ a ≤ 1``），被 clamp 的前激活照旧沿边传播；换掉的只是"输出节点的前激活
    怎么变成预测"。affine 下用到的原值报在 ``result.output_pre_activations`` 里，因此
    ``prediction = 偏置 + 原值`` 可以直接自证。

    未知模式一律抛错，不做静默回退：形状说是 affine、前向按 clamped-basis 算，
    正是 T32/T46 那类契约分裂，绝不允许。
    """
    if not isinstance(graph, DigitalNeuronGraph):
        raise MultiOutputError("graph must be a DigitalNeuronGraph")
    if readout not in OUTPUT_READOUT_MODES:
        raise MultiOutputError(
            f"unknown output readout {readout!r}; expected one of {OUTPUT_READOUT_MODES}")
    values = _values(inputs)
    channels = _channel_vectors(channel_inputs)

    # 一次取得当前 revision 的**编译拓扑**（有界缓存；命中不重算，未命中现算并
    # 缓存）。所有派生结构都来自同一份编译，因此不会在同一前向里混用两个版本。
    compiled = _compiled(graph)
    nodes = compiled.nodes
    active_edges = compiled.edges
    input_nodes = compiled.input_nodes
    if not input_nodes:
        return None

    channel_nodes = []
    for node_id in sorted(channels):
        node = graph.node(node_id)
        if node is None:
            raise MultiOutputError(f"unknown channel input node: {node_id}")
        if node.lifecycle != "VERIFIED":
            raise MultiOutputError(f"channel input node is not VERIFIED: {node_id}")
        channel_nodes.append(node)

    # 观察读出节点（T19）：激活由**原始输入向量**直接决定，与输入节点同式。它们不是
    # 通道输入（调用方没有为它们提供向量），因此用 `inputs` 自己那一份。没有读出节点
    # 时这一组为空，前向与本参数不存在时逐位相同。
    readout_nodes = [node for node in compiled.readout_nodes
                     if node.node_id not in channels]

    if output_nodes is None:
        outputs = compiled.default_outputs
        if not outputs:
            return None
    else:
        outputs = []
        for node_id in output_nodes:
            node = graph.node(node_id)
            if node is None or node.node_kind != DN_OUTPUT_KIND:
                raise MultiOutputError(f"not a dn-output node: {node_id}")
            if node.lifecycle != "VERIFIED":
                raise MultiOutputError(f"output node is not VERIFIED: {node_id}")
            outputs.append(node)

    # 每个输入节点承载它自己那一部分输入：输入不被压缩成单个标量。
    # 输入节点之间是并列的感知通道，不做彼此归一化。
    ordered = compiled.ordered_nodes
    weights = compiled.weights

    # 可达派生视图（可达集 / 审计节点顺序 / 用边索引）按“活动拓扑 + 种子集”在
    # 有界 memo 里复用：同一张未变的图、同一组种子（生产里就是固定的输入/动作/
    # 读出节点）不再每次重跑同一份闭包与索引。种子集不同则各自一份，互不串用。
    view = compiled.reachable_view(
        [n.node_id for n in input_nodes] + [n.node_id for n in channel_nodes]
        + [n.node_id for n in readout_nodes])
    reachable = view.reachable

    reachable_outputs = [n for n in outputs if n.node_id in reachable]
    if not reachable_outputs:
        return None

    incoming = compiled.incoming

    activations: dict[str, float] = {}
    # 前激活原值。多存一个 dict 不改变任何数值，也不改变累加顺序（浮点结果逐位不变）。
    #
    # 为什么必须单独存：DN 的"激活"是**单位区间**语义量（`DNInferenceAudit` 在构造时
    # 强制 ``0 ≤ activation ≤ 1``，见 `inference._named_unit_values`），它是**传播**的
    # 口径，不该被读数模式改写。affine 改的是"输出节点怎么被读成预测"，不是"激活能取
    # 多大的值"。因此传播层与审计层完全不变，只有预测公式换用未 clamp 的前激活。
    pre_activations: dict[str, float] = {}
    for node in input_nodes:
        pre_activations[node.node_id] = _pre(values, node.latent_state)
        activations[node.node_id] = _clamp(pre_activations[node.node_id])
    for node in channel_nodes:
        pre_activations[node.node_id] = _pre(
            channels[node.node_id], node.latent_state)
        activations[node.node_id] = _clamp(pre_activations[node.node_id])
    for node in readout_nodes:
        pre_activations[node.node_id] = _pre(values, node.latent_state)
        activations[node.node_id] = _clamp(pre_activations[node.node_id])
    for node in ordered:
        if node.node_id in activations:
            continue
        if node.node_id not in reachable:
            continue
        pre = 0.0
        for edge in incoming.get(node.node_id, ()):
            source = edge.source_node
            if source not in activations:
                continue
            pre += weights[edge.edge_id].value * activations[source]
        pre_activations[node.node_id] = pre
        activations[node.node_id] = _clamp(pre)

    prediction: list[float] = []
    readout_pres: list[tuple[str, float]] = []
    # 用边索引是（活动拓扑，种子集）的纯函数，直接从可达视图取；顺序仍是
    # `edge_id` 升序，值是同一批已解析的浮点权重，与逐次重扫 `sorted_edges` 逐位相同。
    used_edges = view.used_edges
    for node in reachable_outputs:
        basis = float(node.latent_state[0]) if node.latent_state else 0.0
        if readout == READOUT_AFFINE:
            # prediction = 偏置 + 未 clamp 的前激活：没有上界，因此没有饱和平台。
            # 这一步不经过 `activations[...]`（那仍是被 clamp 的传播激活），而是直接用
            # `pre_activations`，并把用到的原值报在结果里（见 `output_pre_activations`），
            # 这样"预测用了什么"完全可从结果自证，不存在审计/预测漂移。
            pre = pre_activations.get(node.node_id, 0.0)
            readout_pres.append((node.node_id, pre))
            prediction.append(pre + basis)
        else:
            prediction.append(activations[node.node_id] * basis)

    # 审计：顺序/成员来自缓存的 `ordered_reachable`，边表来自缓存的 `used_edges`；
    # 只有激活/不确定度是每次新算的值。用内部 `_trusted` 构造跳过对**已由 `_clamp`
    # 与 `parse_dn_weight` 自证过**的值的重复校验，输出与逐次校验构造逐位相同。
    audit = DNInferenceAudit._trusted(
        input_node_id=input_nodes[0].node_id,
        output_node_id=reachable_outputs[0].node_id,
        output_dim=len(reachable_outputs),
        node_activations=tuple(
            (n.node_id, activations[n.node_id]) for n in view.ordered_reachable),
        node_uncertainties=tuple(
            (n.node_id, 0.0) for n in view.ordered_reachable),
        edges_used=used_edges,
        edges_skipped=(),
    )
    return MultiOutputResult(
        prediction=tuple(prediction),
        output_node_ids=tuple(n.node_id for n in reachable_outputs),
        audit=audit,
        output_pre_activations=tuple(readout_pres),
    )


__all__ = [
    "CHANNEL_INPUT_KINDS",
    "DN_ACTION_INPUT_KIND",
    "MultiOutputError",
    "MultiOutputResult",
    "OBSERVATION_READOUT_TAG_PREFIX",
    "OUTPUT_CHANNEL_TAG_PREFIX",
    "OUTPUT_READOUT_MODES",
    "READOUT_AFFINE",
    "READOUT_CLAMPED_BASIS",
    "TopologyCacheError",
    "clear_topology_cache",
    "expand_reachable",
    "forward_multi",
    "forward_topology",
    "is_observation_readout",
    "observation_readout_nodes",
    "output_channel_index",
    "output_sort_key",
    "reachable_cache_info",
    "reachable_nodes",
    "topology_cache_info",
]
