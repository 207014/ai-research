"""DN 计算子图：让数字神经拓扑承担预测计算。

**背景与动机**

实测确认：运行时 DN 图只有 `hypothesis` 镜像节点、零条边、`latent_dim=2128`
（行动效果表的扁平化），因此无法执行任何前向计算。项目铁律要求"数字神经
是核心"且"无限生长"，所以必须先建立**可计算**的 DN 子结构，才谈得上让生长
改变行为。

**设计要点**

1. **独立图实例。** 计算子图使用自己的 `DigitalNeuronGraph`，持久化到
   `<data_root>/neural/compute_graph.json`。理由：假设镜像图的 `latent_dim`
   由行动效果表决定（2128），而计算图需要自己的宽度；同一图内宽度必须一致
   （`graph.py:477`），强行合并会浪费且语义混乱。两者都是 DN，都走同一套
   证据门与内容寻址规则。

2. **权重经 `edge_kind` 承载。** `dn-weight:<w>`，不新增字段，不破坏边的内容
   寻址身份（改权重 = RETIRE 旧边 + CONNECT 新边，必然经过证据门）。

3. **生长必经证据门。** 所有节点与边的创建都通过 `commit_mutation`，携带
   ≥2 个独立 `evidence_refs` 与三组非空证据（support/counterexamples/
   holdout_markers）。

4. **纯计算，无副作用。** 本模块只读取图并调用 `forward` / `forward_multi`；
   它不写主体状态、不产生行为、不参与动作选择。生长由调用方显式发起。

**动作条件化（T9 新增）**

`docs/architecture/T8双预测对比结果与动作条件化缺口-20260909.md` 已核实：T8 的
双预测对比**不公平**——DN 前向的关系标识是 `dn-forward:observation-only`，它
**看不到动作**，而加性表是 `predict(values, action)`。预测的本质是"给定状态
**和动作**预测下一状态"，因此 DN 必须先有一条独立的动作输入通道。

本模块给出的通道（**不新增 schema、不放宽证据门、不替换任何既有预测路径**）：

- 动作作为**独立的一组输入节点**进入计算图：`node_kind =
  "dn-action-input"`（`multi_output.DN_ACTION_INPUT_KIND`），与观察输入节点
  并列在同一层；`inference.forward` 只认 `dn-input`，因此既有单节点前向路径
  完全不受影响；
- 动作编码**确定性、内容寻址**：`encode_action` 只用动作的**规范串**做
  sha256（`dn-action-code-v1|<token>|<通道号>`），取首字节 `/255` 落在 [0,1]；
  同一动作恒得同一码，不同动作恒得不同码（逐通道独立摘要）。无随机源、
  无壁钟、无设备探测、无数据统计量，也不针对任何具体动作或环境；
- 每个动作节点的 `latent_state` 是动作码区域上的确定性 one-hot（第 c 个节点
  取第 c 维），所以"哪个节点承载哪一维动作码"由图内容（内容寻址的节点身份）
  决定，不由外部约定；
- 观察节点在动作码区域上的权重恒为 0、动作节点在观察区域上的权重恒为 0，
  两类通道互不串扰；
- 动作节点**不可达任何输出节点**时，动作条件化是假的，`predict_with_action`
  **如实 abstain**（返回 None），绝不返回一个与动作无关的预测。

**多输入/多输出（T9 新增）**

`SubgraphShape` 增加 `input_channels / hidden_channels / output_channels /
action_channels`，默认值使旧形状**逐位不变**（`is_legacy` 走 `_build_legacy`）。
多通道形状用 `multi_output.forward_multi` 聚合多个输出节点，从而打破单标量
瓶颈；隐藏层权重是**确定性有符号结构权重**（只由层序与下标决定）并按目标
节点归一化到 ``Σ|w| = 1``，使前激活落在 [-1,1]：正值段被 clamp 保留、负值段
被 clamp 到 0，"哪些节点对给定输入是开着的"随输入变化，有效秩因此从 1 抬升
（实测见 `tests/unit/neural/test_dn_action_conditioning.py`）。输出层一对一
连接，避免全连接把各输出维压成同一个输入的加权平均。

**诚实边界**

- 本模块不修改 `inference.py` / `dual_prediction.py` / `core_bridge.py` /
  `adaptive_core.py`，`AdaptiveCore` 行为不变；DN 仍是"第二预测源"。
- 动作码是内容寻址的，但**不保持相似性**（动作 1 与 2 的码并不相近）。因此它
  只保证"动作进入了计算"，**不保证** DN 已经表达出"动作 → 后果"的规律；后者
  需要证据门下的权重生长，本模块不做、也不宣称。
- 不宣称 DN 已具备足够表达力、不宣称它优于既有预测器、不宣称任何学习结论。
- **创世代价随边数近似平方增长**（每条边都走 `commit_mutation`，每次都会重新
  校验整图）：实测 133 观察通道 + 8 隐藏 + 8 输出 + 4 动作通道约 10.5 秒、
  1056 条边；把隐藏/输出通道加到 32 则约 94 秒、4231 条边。创世只发生一次并
  持久化，之后每次前向约 10 毫秒量级，但通道数应按实际需要取，不宜盲目放大。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from xiaomeng.core.action_identity import canonical_action_document
from xiaomeng.neural.graph import DigitalNeuronGraph
from xiaomeng.neural.action_parameters import (
    ACTION_ENCODING_CONTENT_HASH,
    ACTION_ENCODING_DECLARED_SCHEMA,
    ACTION_ENCODING_MODES,
    ActionParameterError,
    ActionParameterSchema,
    encode_action_parameters,
)
from xiaomeng.neural.inference import format_dn_weight
from xiaomeng.neural.inference import (
    DN_INPUT_KIND,
    DN_OUTPUT_KIND,
    DNInferenceAudit,
    DNInferenceResult,
    ModulationEdgeContract,
    ModulationEdgeReport,
    forward,
    modulation_edge_report,
)
from xiaomeng.neural.multi_output import (
    DN_ACTION_INPUT_KIND,
    MultiOutputResult,
    OBSERVATION_READOUT_TAG_PREFIX,
    OUTPUT_CHANNEL_TAG_PREFIX,
    OUTPUT_READOUT_MODES,
    READOUT_AFFINE,
    READOUT_CLAMPED_BASIS,
    forward_multi,
    is_observation_readout,
    observation_readout_nodes,
    reachable_nodes,
)

HIDDEN_KIND = "dn-hidden"
COMPUTE_GRAPH_NAME = "compute_graph.json"
SCHEMA_TAG = "dn-compute-subgraph-v1"

# 动作码的编码身份：只由动作的规范串决定，所有动作共用同一条规则。
ACTION_CODE_SCHEMA = "dn-action-code-v1"

# 前向契约记录（F1）。读数模式（``output_readout``）**不在图文件里**：图只持久化
# 节点、边与 latent，不持久化形状。于是"用 affine 建的图"和"用 clamped-basis 打开
# 的图"在磁盘上无法区分，一个配错的命令行选项就能让主体按另一套式子前向，而所有
# 审计都看不出来——这正是 T32/T46 那类契约漂移。
#
# 因此每次 `save()` 都在图旁边写一份**契约记录**，`open()` 读它并在不一致时拒绝打开
# （失败闭合）。历史根没有这份记录，而它们全部诞生在 affine 出现之前，所以缺记录
# 一律按修复前的 `clamped-basis` 解释：想要 affine 就必须新建数据根，绝不允许在旧图
# 上"切换"契约。
FORWARD_CONTRACT_NAME = "forward_contract.json"
FORWARD_CONTRACT_SCHEMA = "dn-forward-contract-v1"
# 观察编码合同**按环境**记录（本项之前的根只有单值 ``observation_encoding``，见
# `_verify_forward_contract`）：映射 ``environment_id -> 编码身份``。同一个主体根
# 上的每个环境各有自己的观察单位，打开时只核对本次 run 所属环境的条目；不同环境
# 用不同编码允许，同一环境换单位失败闭合。
OBSERVATION_ENCODINGS_ITEM = "observation_encodings"
# 观察-only 前向的关系标识（与 `dual_prediction.DN_RELATION_ID` 同字面）。
OBSERVATION_ONLY_RELATION_ID = "dn-forward:observation-only"
# 动作条件化前向的关系标识前缀；T8 的对比可用它区分两类前向。
ACTION_RELATION_PREFIX = "dn-forward:action-conditioned:"


class ComputeSubgraphError(ValueError):
    """计算子图的配置或生长请求不合法。"""


def canonical_action_token(action: int | str) -> str:
    """把动作规整为**规范串**：内容寻址的唯一输入。

    非负整数动作取十进制串；字符串动作取去空白后的原文。布尔值被拒绝
    （``True`` 不是动作 1），空串、负数、其他类型一律拒绝。
    """
    if isinstance(action, bool):
        raise ComputeSubgraphError("action must be an integer or a non-empty string")
    if isinstance(action, int):
        if action < 0:
            raise ComputeSubgraphError("integer action must be non-negative")
        return str(action)
    if isinstance(action, str):
        token = action.strip()
        if not token:
            raise ComputeSubgraphError("string action must be non-empty")
        return token
    raise ComputeSubgraphError("action must be an integer or a non-empty string")


def encode_action(action: int | str, width: int) -> tuple[float, ...]:
    """把动作编码为 ``width`` 维确定性、内容寻址的码，取值落在 [0, 1]。

    规则（固定、可复现，对所有动作一视同仁）：

    .. code-block:: text

        token   = canonical_action_token(action)
        code[c] = sha256("dn-action-code-v1|<token>|<c>").digest()[0] / 255.0

    第 c 维只依赖"动作规范串 + 通道号"，因此同一动作恒得同一码、不同动作
    逐维独立取值（不同动作得到不同通道值的概率为 1 - 2^-8 每维）。
    **无随机源、无壁钟、无设备依赖、无数据统计量**；sha256 是内容摘要，
    不是随机数生成器。
    """
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ComputeSubgraphError("action code width must be a positive integer")
    token = canonical_action_token(action)
    payload = f"{ACTION_CODE_SCHEMA}|{token}"
    return tuple(
        hashlib.sha256(f"{payload}|{index}".encode("utf-8")).digest()[0] / 255.0
        for index in range(width))


def action_relation_id(action: int | str) -> str:
    """动作条件化前向的关系标识（只读；供 T8 的对比标注关系）。"""
    return ACTION_RELATION_PREFIX + canonical_action_token(action)


def _parameter_relation_token(action_type: str, parameters: Mapping[str, Any]) -> str:
    """参数级动作的关系标识串：完整规范 ``(action_type, parameters)`` 文档。

    复用 `core.action_identity.canonical_action_document`（统一身份合同），因此
    同一意图恒得同一标识、不同参数必得不同标识；它**不是**数值编码，只是关系
    身份。缺参/非法参数在这里被身份合同拒绝。
    """
    try:
        return canonical_action_document(action_type, parameters)
    except (TypeError, ValueError) as exc:
        raise ActionParameterError(
            f"action parameters are not a canonical identity: {exc}")


@dataclass(frozen=True)
class ActionConditionedResult:
    """一次动作条件化前向的冻结结果：预测 + 用过的动作码 + 审计。"""

    prediction: tuple[float, ...]
    action_token: str
    action_code: tuple[float, ...]
    relation_id: str
    action_node_ids: tuple[str, ...]
    output_node_ids: tuple[str, ...]
    audit: DNInferenceAudit

    def __post_init__(self) -> None:
        if not isinstance(self.audit, DNInferenceAudit):
            raise ComputeSubgraphError("audit must be a DNInferenceAudit")
        values = []
        for item in self.prediction:
            if isinstance(item, bool) or not isinstance(item, (int, float)) \
                    or not math.isfinite(float(item)):
                raise ComputeSubgraphError("prediction must contain finite numbers")
            values.append(float(item))
        if not values:
            raise ComputeSubgraphError("prediction must contain at least one dimension")
        if len(values) != self.audit.output_dim:
            raise ComputeSubgraphError("prediction width must equal audit.output_dim")
        token = canonical_action_token(self.action_token)
        code = []
        for item in self.action_code:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ComputeSubgraphError("action_code must be numeric")
            number = float(item)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise ComputeSubgraphError("action_code must be within [0, 1]")
            code.append(number)
        if not code:
            raise ComputeSubgraphError("action_code must contain at least one channel")
        if self.relation_id != ACTION_RELATION_PREFIX + token:
            raise ComputeSubgraphError(
                "relation_id must be the action-conditioned relation for this token")
        node_ids = []
        for item in self.action_node_ids:
            if not isinstance(item, str) or not item:
                raise ComputeSubgraphError("action_node_ids must be non-empty strings")
            node_ids.append(item)
        if len(node_ids) != len(code):
            raise ComputeSubgraphError(
                "action_node_ids width must equal the action code width")
        outputs = []
        for item in self.output_node_ids:
            if not isinstance(item, str) or not item:
                raise ComputeSubgraphError("output_node_ids must be non-empty strings")
            outputs.append(item)
        if len(outputs) != len(values):
            raise ComputeSubgraphError(
                "output_node_ids width must equal the prediction width")
        for name, value in (("prediction", tuple(values)), ("action_token", token),
                            ("action_code", tuple(code)),
                            ("relation_id", self.relation_id),
                            ("action_node_ids", tuple(node_ids)),
                            ("output_node_ids", tuple(outputs))):
            object.__setattr__(self, name, value)

    def as_dict(self) -> dict[str, Any]:
        return {"prediction": list(self.prediction), "action_token": self.action_token,
                "action_code": list(self.action_code), "relation_id": self.relation_id,
                "action_node_ids": list(self.action_node_ids),
                "output_node_ids": list(self.output_node_ids),
                "audit": self.audit.as_dict()}


@dataclass(frozen=True)
class SubgraphShape:
    """计算子图的形状描述。

    前四个字段是修复前就有的形状；后四个是 T9 新增的通道数，默认值使旧形状
    （单输入 / 单隐藏 / 单输出 / 无动作通道）**逐位不变**。

    - ``input_channels``：观察输入节点个数（每个承载一部分观察维度）；
    - ``hidden_channels``：每个隐藏层的隐藏节点个数；
    - ``output_channels``：输出节点个数（每个承载预测的一维）；
    - ``action_channels``：动作输入节点个数，也是动作码的维数；``0`` 表示
      没有动作通道，此时 `predict_with_action` 如实 abstain。
    - ``output_readout``：输出读数模式，取值只能在 `OUTPUT_READOUT_MODES` 里；
      默认是修复前的 ``clamped-basis``（输出被 clamp），``affine`` 去掉输出端
      clamp。模式的权威定义与公式在 `multi_output` 模块顶部。
    - ``action_encoding``：动作码的编码合同，取值只能在
      `ACTION_ENCODING_MODES` 里。默认是修复前的 ``dn-action-code-v1`` 内容
      哈希码（只读兼容）；``dn-action-parameter-encoding-v1`` 是本轮新增的
      **显式参数编码**合同，它必须配 ``action_schema``，并且**必须落在新数据
      根**——旧根没有这份契约记录，打开即拒绝（失败闭合，绝不静默切换）。
    - ``action_schema``：参数编码布局。内容哈希模式下必须为 ``None``；参数
      编码模式下必须非空且 ``action_channels == action_schema.width``。
    """

    input_dim: int
    hidden_width: int
    hidden_layers: int
    output_dim: int
    input_channels: int = 1
    hidden_channels: int = 1
    output_channels: int = 1
    action_channels: int = 0
    # 输出读数模式（F1）。默认值与修复前**逐位不变**；``READOUT_AFFINE`` 是
    # 去掉输出端 clamp 的新契约，必须显式开启并配新图与新数据根。
    output_readout: str = READOUT_CLAMPED_BASIS
    # 动作码编码合同（本轮）。默认是修复前的内容哈希码，逐位不变。
    action_encoding: str = ACTION_ENCODING_CONTENT_HASH
    # 参数编码布局：只在 ``action_encoding`` 为声明模式时非空。
    action_schema: ActionParameterSchema | None = None

    def __post_init__(self) -> None:
        for name in ("input_dim", "hidden_width", "hidden_layers", "output_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ComputeSubgraphError(f"{name} must be a positive integer")
        if self.hidden_layers < 1:
            raise ComputeSubgraphError("at least one hidden layer is required")
        if self.hidden_width < self.input_dim:
            # 输入节点的 latent 要承载 input_dim 个缩放权重，因此宽度必须够。
            raise ComputeSubgraphError(
                "hidden_width must be at least input_dim so the input node can "
                "carry one scaling weight per input")
        if self.hidden_width < self.output_dim:
            raise ComputeSubgraphError(
                "hidden_width must be at least output_dim so the output node can "
                "carry one prediction basis per output")
        for name in ("input_channels", "hidden_channels", "output_channels"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ComputeSubgraphError(f"{name} must be a positive integer")
        if isinstance(self.action_channels, bool) \
                or not isinstance(self.action_channels, int) or self.action_channels < 0:
            raise ComputeSubgraphError("action_channels must be a non-negative integer")
        if self.input_channels > self.input_dim:
            raise ComputeSubgraphError(
                "input_channels must not exceed input_dim: a channel without any "
                "observed dimension would carry nothing")
        if self.input_dim + self.action_channels > self.hidden_width:
            # 动作码占据 latent 的第 [input_dim, input_dim+action_channels) 段，
            # 节点 latent 宽度是 hidden_width，因此必须放得下。
            raise ComputeSubgraphError(
                "hidden_width must be at least input_dim + action_channels so each "
                "node latent can carry both the observation and the action code")
        if self.output_channels > self.hidden_channels:
            # 输出层是一对一连接：每个输出节点需要自己的末层隐藏节点。
            raise ComputeSubgraphError(
                "output_channels must not exceed hidden_channels so every output "
                "node has its own hidden source")
        if self.output_readout not in OUTPUT_READOUT_MODES:
            # 未知读数模式一律拒绝：绝不用"默认回退"把一张用新契约建的图，
            # 悄悄按旧契约前向（那正是 T32/T46 那类契约不一致的温床）。
            raise ComputeSubgraphError(
                f"unknown output_readout {self.output_readout!r}; expected one of "
                f"{OUTPUT_READOUT_MODES}")
        # 动作编码合同：未知模式拒绝；两种模式对 schema 的要求**互斥且强制**，
        # 绝不允许"声明了参数编码却没有布局"或"内容哈希模式却塞进布局"。
        if self.action_encoding not in ACTION_ENCODING_MODES:
            raise ComputeSubgraphError(
                f"unknown action_encoding {self.action_encoding!r}; expected one of "
                f"{ACTION_ENCODING_MODES}")
        if self.action_encoding == ACTION_ENCODING_DECLARED_SCHEMA:
            if not isinstance(self.action_schema, ActionParameterSchema):
                raise ComputeSubgraphError(
                    "declared action parameter encoding requires an "
                    "ActionParameterSchema; an absent layout must fail closed, not "
                    "fall back to the content-hash contract")
            if self.action_channels != self.action_schema.width:
                raise ComputeSubgraphError(
                    "action_channels must equal the declared parameter layout width "
                    f"({self.action_schema.width}), got {self.action_channels}")
        elif self.action_schema is not None:
            raise ComputeSubgraphError(
                "content-hash action encoding must not carry an action_schema; the "
                "two action contracts are mutually exclusive")

    @property
    def is_legacy(self) -> bool:
        """是否修复前的单输入/单输出/无动作通道形状（含读数契约）。

        读数模式也是契约的一部分：``affine`` 形状即便通道数与修复前相同，也**不是**
        旧形状，必须走 `_build_channels`（并且它只能由 `predict_multi` /
        `predict_with_action` 前向，见 `ComputeSubgraph.predict`）。
        """
        return (self.input_channels == 1 and self.hidden_channels == 1
                and self.output_channels == 1 and self.action_channels == 0
                and self.output_readout == READOUT_CLAMPED_BASIS
                and self.action_encoding == ACTION_ENCODING_CONTENT_HASH
                and self.action_schema is None)

    def to_dict(self) -> dict[str, object]:
        return {
            "input_dim": self.input_dim,
            "hidden_width": self.hidden_width,
            "hidden_layers": self.hidden_layers,
            "output_dim": self.output_dim,
            "input_channels": self.input_channels,
            "hidden_channels": self.hidden_channels,
            "output_channels": self.output_channels,
            "action_channels": self.action_channels,
            "output_readout": self.output_readout,
            "action_encoding": self.action_encoding,
            "action_schema_digest": (None if self.action_schema is None
                                     else self.action_schema.digest()),
        }


def _checked_observation_encoding_identity(
    identity: Mapping[str, Any] | None,
) -> dict[str, str] | None:
    """冻结一份观察编码合同身份（纯数据；非法即失败闭合，绝不猜测）。"""
    if identity is None:
        return None
    if not isinstance(identity, Mapping):
        raise ComputeSubgraphError(
            "observation encoding identity must be a mapping or None")
    required = ("encoding_id", "schema", "declaration_digest")
    missing = [key for key in required if key not in identity]
    if missing:
        raise ComputeSubgraphError(
            f"observation encoding identity is missing {missing}; a partial "
            "identity cannot be compared and is refused")
    frozen: dict[str, str] = {}
    for key in required:
        value = identity[key]
        if not isinstance(value, str) or not value.strip():
            raise ComputeSubgraphError(
                f"observation encoding identity {key!r} must be a non-empty string")
        frozen[key] = value
    return frozen


def _checked_observation_encodings_record(
    value: object, *, where: str,
) -> dict[str, dict[str, str] | None]:
    """核对契约记录里的**按环境**观察编码映射；任何非法形状失败闭合。

    读到 ``None`` 条目时按"该环境未声明观察编码"（内置视觉编码）解释；本模块自己
    **不写**这种空条目——条目缺失就是同一件事，且这样既有视觉根可以逐字节不变。
    """
    if not isinstance(value, Mapping):
        raise ComputeSubgraphError(
            f"forward contract at {where} records "
            f"{OBSERVATION_ENCODINGS_ITEM!r} as {type(value).__name__}, not a "
            "mapping; a per-environment observation encoding contract cannot be "
            "read and is refused")
    entries: dict[str, dict[str, str] | None] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ComputeSubgraphError(
                f"forward contract at {where} has an "
                f"{OBSERVATION_ENCODINGS_ITEM!r} entry whose environment id is "
                f"not a non-empty string ({key!r}); the entry cannot be "
                "attributed to an environment and is refused")
        try:
            entries[key] = _checked_observation_encoding_identity(item)
        except ComputeSubgraphError as exc:
            raise ComputeSubgraphError(
                f"forward contract at {where} records an invalid observation "
                f"encoding for environment {key!r}: {exc}") from exc
    return entries


def compute_graph_path(data_root: str | os.PathLike[str]) -> Path:
    """计算子图的持久化路径（主体级，与环境无关）。"""
    return Path(data_root) / "neural" / COMPUTE_GRAPH_NAME


def forward_contract_path(data_root: str | os.PathLike[str]) -> Path:
    """前向契约记录的持久化路径。

    与 `compute_graph_path` 用**同一个根参数口径**（同一个参数传给它和
    `compute_graph_path`，得到的两个文件必然同目录），因此调用方不需要记住第二种
    约定。`ComputeSubgraph` 内部用的是"图文件旁边"这个等价的定义。
    """
    return Path(data_root) / "neural" / FORWARD_CONTRACT_NAME


def action_conditioned_forward(
    subgraph: "ComputeSubgraph",
    inputs: Sequence[float] | Mapping[str, float],
    action: int | str,
) -> ActionConditionedResult | None:
    """只读入口：在计算子图上做一次动作条件化前向。

    供 T8 的双预测对比将来传入动作使用：**不修改 `dual_prediction.py`**，也不
    修改任何图或主体状态。无动作通道、动作通道不完整或动作不可达输出时返回
    ``None``（如实 abstain，绝不编造）。
    """
    if not isinstance(subgraph, ComputeSubgraph):
        raise TypeError("subgraph must be a ComputeSubgraph")
    return subgraph.predict_with_action(inputs, action)


class ComputeSubgraph:
    """在独立 DN 图上建立并维护可计算的前向结构。"""

    def __init__(
        self,
        *,
        subject_id: str,
        shape: SubgraphShape,
        path: str | os.PathLike[str] | None = None,
        environment_id: str | None = None,
        observation_encoding: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(shape, SubgraphShape):
            raise TypeError("shape must be a SubgraphShape")
        if not isinstance(subject_id, str) or not subject_id.strip():
            raise ValueError("subject_id must be a non-empty string")
        if environment_id is not None and (
                not isinstance(environment_id, str) or not environment_id.strip()):
            raise ValueError("environment_id must be a non-empty string or None")
        self.subject_id = subject_id.strip()
        # 本子图（图/前向）服务的**环境身份**：观察编码合同按它归属（见
        # `_verify_forward_contract`）。``None`` = 没有环境身份的内部预览子图
        # （不落盘、不参与任何记录），生产路径始终带上描述符声明的 environment_id。
        self.environment_id = (None if environment_id is None
                               else environment_id.strip())
        self.shape = shape
        self.path = None if path is None else Path(path)
        # 本图输入**所在的观察合同**（纯数据身份：encoding_id / schema / 摘要；见
        # `runtime.observation_encoding.declaration_identity`）。``None`` = 该身体
        # 未声明观察编码（既有视觉编码，逐位不变）。
        #
        # 它写进前向契约记录（**按 environment_id**），并在打开既有根时逐字核对
        # **本次 run 所属环境**的条目：一张按旧编码长出来的图，绝不能被同环境的新
        # 编码前向——观察单位换了，"预测/误差/生长权重"就全部换了一套量纲，混用会
        # 把两种单位洗成一个不可审计的结果。不同环境各自的观察单位互不干扰（一个
        # 主体跨多个环境的前提）。
        self._observation_encoding = _checked_observation_encoding_identity(
            observation_encoding)
        if self._observation_encoding is not None and self.environment_id is None:
            raise ComputeSubgraphError(
                "a declared observation encoding must name the environment it "
                "belongs to; an unattributed encoding contract cannot be recorded "
                "per environment and is refused")
        # 本次打开发现"该环境首次在本根上声明"时待追加的条目（`_verify_forward_
        # contract` 只读地算出它，落盘由 `_validate_forward_contract` /
        # `_write_forward_contract` 在核对通过后执行）。
        self._pending_observation_encodings_entry: tuple[str, dict[str, str]] | None = None
        # 本实例**建立**（而非读到）的观察编码条目属于哪个环境：创世写入或首次声明
        # 追加时置位，运行报告据此把来源标成"本次声明"而不是"既有记录"。
        self._observation_encoding_established_this_run: str | None = None
        self._graph: DigitalNeuronGraph | None = None

        # Monotonic identity of the *graph object currently bound* to this
        # subgraph.  It increments on every `open()`/`adopt_graph()` assignment,
        # so a reader cache keyed by it can never mistake a replacement graph
        # that happens to share the same `revision` (or a GC-reused object id)
        # for the graph it previously read.  It is a pure read-only token; it
        # confers no authority and is not persisted.
        self._graph_generation = 0

    # -- 生命周期 -------------------------------------------------------------
    @property
    def graph(self) -> DigitalNeuronGraph:
        if self._graph is None:
            raise ComputeSubgraphError("compute subgraph is not open")
        return self._graph

    @property
    def graph_generation(self) -> int:
        """只读的**当前图身份**令牌（每次 open/adopt 替换图对象即递增）。

        它解决的是"同一 ``revision`` 下更换了图对象"的缓存陈旧问题：revision 相同
        但对象不同（回退/换图）时，任何以它为键的缓存都会因令牌变化而失效。对象
        ``id`` 可能在 GC 后被复用，因此**不能**只用 id；本令牌单调递增，不复用。
        """
        return self._graph_generation

    @property
    def opened(self) -> bool:
        return self._graph is not None

    def open(self, *, evidence_refs: Sequence[str]) -> DigitalNeuronGraph:
        """打开（恢复或新建）计算子图；新建时建立完整前向结构。

        恢复路径只验证并载入既有图，不重复建立结构；因此创世只发生一次。恢复前先
        读**前向契约记录**：磁盘上的图必须与本次形状声明的读数模式一致，否则拒绝
        打开（失败闭合）——绝不允许一张按旧契约长出来的图被新契约前向。
        """
        if self._graph is not None:
            return self._graph
        if self.path is not None and self.path.exists():
            self._validate_forward_contract()
            graph = DigitalNeuronGraph.restore(self.path)
            self._validate_shape(graph)
            self._graph = graph
            self._graph_generation += 1
            return graph
        graph = DigitalNeuronGraph(
            subject_id=self.subject_id, latent_dim=self.shape.hidden_width)
        self._graph = graph
        self._graph_generation += 1
        try:
            self._build(evidence_refs=evidence_refs)
        except BaseException:
            # 半初始化的图绝不能留下：否则后续 open() 会直接返回这个残图，
            # 绕过证据检查，形成一条无证据的创世路径。
            self._graph = None
            self._graph_generation += 1
            raise
        self.save()
        return graph

    def save(self) -> Path | None:
        """原子写图，并在图旁写/核对**前向契约记录**。

        契约记录只在天生缺失或内容未变时写入；已有记录与本次形状不一致时**抛错**，
        绝不覆盖——一份记录说 affine 的图被 clamped-basis 的形状覆盖写，等于把契约
        漂移永久洗白。
        """
        if self.path is None:
            return None
        self.graph.save(self.path)
        self._write_forward_contract()
        return self.path

    @property
    def forward_contract_path(self) -> Path | None:
        """契约记录路径：**图文件旁边**（与 `compute_graph_path` 的口径一致）。"""
        return None if self.path is None else self.path.parent / FORWARD_CONTRACT_NAME

    def _forward_contract(self) -> dict[str, object]:
        """本次形状声明的前向契约。

        ``readout`` 是**读数契约本体**，``action_encoding`` /
        ``action_schema_digest`` 是**动作编码契约本体**（写盘与比较都只看这三项）；
        ``shape_at_write`` 只是首次写下这份记录时的形状快照，供审计阅读，**不参与
        比较**——通道数是结构生长可以合法改变的（多观察入口），而读数模式与动作
        编码布局不是。
        """
        record = {
            "schema": FORWARD_CONTRACT_SCHEMA,
            "readout": self.shape.output_readout,
            "action_encoding": self.shape.action_encoding,
            "action_schema_digest": (None if self.shape.action_schema is None
                                     else self.shape.action_schema.digest()),
            "action_schema": (None if self.shape.action_schema is None
                              else self.shape.action_schema.to_dict()),
            "shape_core": self._shape_core(),
            "shape_at_write": self.shape.to_dict(),
        }
        if self._observation_encoding is not None:
            # 只在身体**声明**了观察编码时写下这一项，且**按环境**记录：既有视觉根
            # （未声明）的记录因此逐字节不变，历史记录不被改写；同一根上另一个环境
            # 的条目由 `_append_pending_observation_encodings_entry` 追加，绝不覆盖。
            record[OBSERVATION_ENCODINGS_ITEM] = {
                self.environment_id: dict(self._observation_encoding)}
        return record

    def _shape_core(self) -> dict[str, int]:
        """参数编码合同必须**固定**的形状核心（不是仅供审计的快照）。

        ``input_dim`` / ``hidden_width`` / ``output_dim`` / ``action_channels``
        共同决定"动作码从第几位开始、有多长"。只比对 digest 是不够的：同宽的
        另一套 layout、或偏移一位的输入投影，都可能得到不同语义却相同的宽度。
        """
        return {
            "input_dim": self.shape.input_dim,
            "hidden_width": self.shape.hidden_width,
            "output_dim": self.shape.output_dim,
            "action_channels": self.shape.action_channels,
        }

    def _recorded_action_contract(
        self, record: Mapping[str, object] | None
    ) -> tuple[object, object]:
        """从记录里读动作编码契约；缺失/损坏一律按修复前的旧合同解释。

        历史根没有这两项（它们诞生在参数编码之前），因此缺记录时按
        ``content-hash`` + ``无 schema`` 解释——想用参数编码就必须新建数据根，
        绝不允许在旧根上"切换"动作编码合同。
        """
        if record is None:
            return (ACTION_ENCODING_CONTENT_HASH, None)
        encoding = record.get("action_encoding", ACTION_ENCODING_CONTENT_HASH)
        digest = record.get("action_schema_digest")
        return (encoding, digest)

    def _write_forward_contract(self) -> None:
        """首次写入契约记录；已存在时只核对既有条目，不一致就抛错。"""
        path = self.forward_contract_path
        if path is None:
            return
        if path.exists():
            existing = self._read_forward_contract(path)
            if existing is None:
                raise ComputeSubgraphError(
                    f"forward contract at {path} is unreadable or has an unknown "
                    "schema; refusing to overwrite it with a claim I cannot check")
            self._verify_forward_contract(existing, where=str(path))
            self._append_pending_observation_encodings_entry()
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        # 原子写：临时文件 + os.replace，与图的落盘同一纪律（不存在半截记录）。
        temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
        temporary.write_text(
            json.dumps(self._forward_contract(), ensure_ascii=False,
                       indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
        if self._observation_encoding is not None:
            # 这份记录里的观察编码条目是**本次运行建立的**（创世时的首次声明）。
            self._observation_encoding_established_this_run = self.environment_id

    def _append_pending_observation_encodings_entry(self) -> None:
        """把"该环境首次在这个根上声明"的观察编码条目**追加**进契约记录。

        只追加、**绝不改写任何既有键/条目**（临时文件 + os.replace，与图的落盘同一
        纪律）。只有 `_verify_forward_contract` 核对通过后才会留下待追加条目；记录
        缺失/不可读时不动盘（恢复路径不写盘的既有纪律保持）。
        """
        pending = self._pending_observation_encodings_entry
        if pending is None:
            return
        self._pending_observation_encodings_entry = None
        path = self.forward_contract_path
        if path is None or not path.exists():
            return
        existing = self._read_forward_contract(path)
        if existing is None:
            raise ComputeSubgraphError(
                f"forward contract at {path} became unreadable while appending the "
                "observation encoding entry; nothing was written")
        environment, identity = pending
        entries = _checked_observation_encodings_record(
            existing.get(OBSERVATION_ENCODINGS_ITEM) or {}, where=str(path))
        if environment in entries:
            return
        entries[environment] = dict(identity)
        record = dict(existing)
        record[OBSERVATION_ENCODINGS_ITEM] = entries
        temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
        temporary.write_text(
            json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
        self._observation_encoding_established_this_run = environment

    def _verify_forward_contract(
        self, record: Mapping[str, object], *, where: str,
        allow_first_declaration: bool = True,
    ) -> None:
        """核对一份记录与本次形状是否同一合同；不一致一律失败闭合。

        观察编码合同**按环境**归属：只核对本次 run 所属环境的条目；该环境还没有
        条目（或记录还是旧形式）时见 `_verify_recorded_observation_encodings` 的
        分派。``allow_first_declaration`` 只对"记录里没有任何观察编码项"的旧语义
        分支生效（记录文件缺失/不可读时为 False）。
        """
        if record.get("readout") != self.shape.output_readout:
            raise ComputeSubgraphError(
                f"forward contract at {where} records readout "
                f"{record.get('readout')!r} but this subgraph declares "
                f"{self.shape.output_readout!r}; refusing to overwrite the record "
                "of how this graph was built")
        recorded_encoding, recorded_digest = self._recorded_action_contract(record)
        if recorded_encoding != self.shape.action_encoding:
            raise ComputeSubgraphError(
                f"forward contract at {where} records action encoding "
                f"{recorded_encoding!r} but this subgraph declares "
                f"{self.shape.action_encoding!r}; an action-code contract and the "
                "graph it was grown under are one contract — open it with the "
                "recorded encoding, or create a new data root for the new contract")
        declared_digest = (None if self.shape.action_schema is None
                           else self.shape.action_schema.digest())
        if recorded_digest != declared_digest:
            raise ComputeSubgraphError(
                f"forward contract at {where} records action parameter layout "
                f"{recorded_digest!r} but this subgraph declares {declared_digest!r}; "
                "a different layout/encoding version is a different graph contract "
                "and must not reuse this root in place")
        self._verify_recorded_observation_encodings(
            record, where=where,
            allow_first_declaration=allow_first_declaration)
        if self.shape.action_encoding == ACTION_ENCODING_DECLARED_SCHEMA:
            # 声明参数编码必须**逐项固定**：完整的 schema/layout（含动作域有序名单）
            # 与形状核心。只在 digest 上相等不够——同宽的另一套 layout 也是不同合同。
            recorded_schema = record.get("action_schema")
            if recorded_schema != self.shape.action_schema.to_dict():
                raise ComputeSubgraphError(
                    f"forward contract at {where} records a different action "
                    "parameter schema/layout (including the ordered action domain) "
                    "than this subgraph declares; refusing to open")
            recorded_core = record.get("shape_core")
            if recorded_core != self._shape_core():
                raise ComputeSubgraphError(
                    f"forward contract at {where} records shape core "
                    f"{recorded_core!r} but this subgraph declares "
                    f"{self._shape_core()!r}; the number of action channels or the "
                    "observation width differs, so the action code offset would "
                    "differ; refusing to open")

    def _verify_recorded_observation_encodings(
        self, record: Mapping[str, object], *, where: str,
        allow_first_declaration: bool,
    ) -> None:
        """核对记录里的观察编码合同（按环境）；非法/不一致一律失败闭合。

        分派规则（全部失败闭合，绝不猜测）：

        - **按环境形式**（``observation_encodings`` 映射）：只核对本次 run 所属
          环境的条目——已有条目必须与本次声明逐字相等（同一环境不得换观察单位）；
          该环境还没有条目=它在**本根上的首次声明**，由本次声明建立它的合同（在
          核对通过后追加记录）。未声明观察编码的环境不写空条目：缺失即内置视觉
          编码（既有语义），其身份也可从该环境自己的 boot 声明读出。**不同环境
          各自的编码互不干扰**（一个主体跨多个环境的前提）。
        - **记录里没有观察编码项**（现代记录、纯视觉根）：等价于"按环境映射还是
          空的"——视觉身体（未声明）两侧都为 None，逐位不变；某个环境的首次声明
          允许并记录（前提是记录文件真的存在，见 ``allow_first_declaration``）。
        - **旧单值形式**（只有 ``observation_encoding``）：按既有语义处理——记录
          属于整个根，本次声明必须与它逐字相等。单值无法归属到某个环境，因此
          **不放行**任何首次声明（别的环境也不行）：想用按环境的合同，就必须在带
          按环境记录的数据根上首次声明。
        - 记录缺失/不可读（``allow_first_declaration=False``）：按修复前契约解释，
          声明了观察编码的身体一律失败闭合（恢复路径也不得写盘）。
        - 两种形式同时存在：两个真相来源，不挑一个用，直接拒绝。
        """
        recorded_encodings = record.get(OBSERVATION_ENCODINGS_ITEM)
        recorded_single = record.get("observation_encoding")
        if recorded_encodings is not None:
            if recorded_single is not None:
                raise ComputeSubgraphError(
                    f"forward contract at {where} carries both the legacy "
                    "single-value observation_encoding and the per-environment "
                    "observation_encodings; the two forms can disagree and neither "
                    "is preferred, so the record is refused")
            entries = _checked_observation_encodings_record(
                recorded_encodings, where=where)
        elif recorded_single is not None:
            # 旧单值记录：逐字相等才放行（既有语义，逐位不变；不迁移、不改写）。
            if recorded_single != self._observation_encoding:
                raise ComputeSubgraphError(
                    f"forward contract at {where} records observation encoding "
                    f"{recorded_single!r} but this run declares "
                    f"{self._observation_encoding!r}; the encoding contract that "
                    "produced this graph's observations belongs to the root — open "
                    "it with the recorded contract or create a new data root for the "
                    "new contract. A legacy single-value record cannot be attributed "
                    "to one environment, so it is never reopened under a first "
                    "declared encoding")
            return
        else:
            # 记录里没有观察编码身份：现代视觉根（按环境映射为空）——某环境的首次
            # 声明可达；记录缺失/不可读的历史根（`allow_first_declaration=False`）
            # 仍按修复前契约解释，声明编码一律拒绝。
            if not allow_first_declaration and self._observation_encoding is not None:
                raise ComputeSubgraphError(
                    f"forward contract at {where} records observation encoding "
                    f"None but this run declares {self._observation_encoding!r}; a "
                    "root whose contract record predates (or lost) this item records "
                    "no identity and is therefore never reopened under a declared "
                    "encoding contract. Create a new data root for the declared "
                    "encoding contract")
            entries = {}
        environment = self.environment_id
        if environment is None:
            # 没有环境身份的内部子图不参与任何声明（声明的编码在构造时已被要求
            # 归属到环境，见 `__init__`）：没有任何条目需要核对。
            return
        if environment in entries:
            recorded = entries[environment]
            if recorded != self._observation_encoding:
                raise ComputeSubgraphError(
                    f"forward contract at {where} records observation encoding "
                    f"{recorded!r} for environment {environment!r} but this run "
                    f"declares {self._observation_encoding!r}; one environment's "
                    "observations cannot switch units on one root — open it with the "
                    "recorded contract or create a new data root for the new contract")
            return
        if self._observation_encoding is not None:
            # 该环境首次在这个根上声明：本次声明即它的合同，核对通过后如实追加
            # （不改写任何既有条目）。
            self._pending_observation_encodings_entry = (
                environment, dict(self._observation_encoding))


    @staticmethod
    def _read_forward_contract(path: Path) -> dict[str, object] | None:
        """读契约记录；文件损坏或 schema 不符时返回 None（由调用方按"未知"处理）。"""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("schema") != FORWARD_CONTRACT_SCHEMA:
            return None
        return data

    def _validate_forward_contract(self) -> None:
        """恢复前核对读数与动作编码契约；不一致一律失败闭合。

        记录的两种"未知"情形都在这里被处理成**安全的默认值**而不是放行：

        - 记录缺失（本机制启用前建的历史根）：这些图全部诞生在 ``affine`` 与参数
          编码出现之前，因此按修复前的 ``clamped-basis`` + ``content-hash`` 解释。
          想用新读数或参数编码就必须新建数据根，**也不写盘**。
        - 记录损坏或 schema 不符：同上，按修复前契约解释，绝不当成"随便什么模式
          都行"。

        观察编码合同按环境核对（见 `_verify_recorded_observation_encodings`）；
        核对通过后，如果本次声明是**该环境在本根上的首次声明**，就把它追加进记录
        （只追加，不改写任何既有条目）。这一步在形状校验之前发生：记录的是"该环境
        在这个根上用哪个观察单位"这一身份事实，不声称图一定可用（图可用性由通道
        数与 latent 宽度校验另行失败闭合）。

        诚实边界：这份记录记的是"本机制首次写下的契约"，不是"创世契约"——磁盘上
        根本没有创世契约的痕迹（图文件不持久化形状）。它足以挡住"用另一个读数/
        动作编码去前向一张按此契约长出来的图"这件事，但不声称能重建历史。
        """
        path = self.forward_contract_path
        if path is None or not path.exists():
            record: Mapping[str, object] = {
                "readout": READOUT_CLAMPED_BASIS,
                "action_encoding": ACTION_ENCODING_CONTENT_HASH,
                "action_schema_digest": None,
                # 本项诞生之前的根没有观察编码身份：显式按"未记录"解释，因此任何
                # **声明了**观察编码的身体都不能在它上面打开（失败闭合，见
                # `_verify_forward_contract`）；恢复路径不写盘。
                "observation_encoding": None,
            }
            where = "the absent forward contract record (pre-fix root)"
            allow_first_declaration = False
        else:
            parsed = self._read_forward_contract(path)
            if parsed is None:
                record = {
                    "readout": READOUT_CLAMPED_BASIS,
                    "action_encoding": ACTION_ENCODING_CONTENT_HASH,
                    "action_schema_digest": None,
                    "observation_encoding": None,
                }
                where = f"the unreadable forward contract record at {path}"
                allow_first_declaration = False
            else:
                record = parsed
                where = str(path)
                allow_first_declaration = True
        self._verify_forward_contract(
            record, where=where,
            allow_first_declaration=allow_first_declaration)
        self._append_pending_observation_encodings_entry()

    def observation_encoding_report(self) -> dict[str, object]:
        """本根上**每个环境的观察编码身份与来源**（只读；可直接进运行摘要/boot）。

        - ``entries``：一个环境一条 ``{environment_id, identity, encoding_id,
          source}``。``source`` 为 ``"recorded-contract"``（打开本根时读到的既有
          条目）或 ``"this-run-declaration"``（本次运行建立/声明的编码；该环境
          尚无条目时，即它在本根上的首个声明）。``identity is None`` = 该环境未
          声明观察编码（内置视觉编码，既有语义）。
        - ``record_form``：``"per-environment"``（按环境记录）/
          ``"legacy-single"``（旧单值记录，无法归属到环境）/
          ``"none-recorded"``（记录里没有观察编码项：纯视觉根）/
          ``"unreadable"`` / ``"absent"``。
        - ``recorded_legacy_identity``：旧单值记录里的身份（没有则 None）。

        本方法只读磁盘、不写任何东西；读不出记录时按"未知"如实报告，绝不猜测。
        """
        path = self.forward_contract_path
        parsed: Mapping[str, object] | None = None
        if path is not None and path.exists():
            parsed = self._read_forward_contract(path)
        recorded: dict[str, dict[str, str] | None] = {}
        legacy: dict[str, str] | None = None
        if path is None or not path.exists():
            form = "absent"
        elif parsed is None:
            form = "unreadable"
        else:
            raw_entries = parsed.get(OBSERVATION_ENCODINGS_ITEM)
            legacy = _checked_observation_encoding_identity(
                parsed.get("observation_encoding"))
            if raw_entries is not None:
                try:
                    recorded = _checked_observation_encodings_record(
                        raw_entries, where=str(path))
                except ComputeSubgraphError:
                    recorded = {}
                    form = "unreadable"
                else:
                    form = "per-environment"
            else:
                form = "legacy-single" if legacy is not None else "none-recorded"
        environment = self.environment_id
        # 单值记录（无法归属到环境）在**本次声明与它逐字一致**时，才算本次环境的
        # 既成事实；来源仍标"既有记录"，而不是"本次声明建立"。
        if (form == "legacy-single" and legacy is not None
                and legacy == self._observation_encoding
                and environment is not None):
            recorded = {environment: legacy}
        established = self._observation_encoding_established_this_run
        entries: list[dict[str, object]] = [
            {
                "environment_id": entry_environment,
                "identity": identity,
                "encoding_id": (None if identity is None
                                else identity["encoding_id"]),
                "source": ("this-run-declaration"
                           if entry_environment == established
                           else "recorded-contract"),
            }
            for entry_environment, identity in sorted(recorded.items())
        ]
        if environment is not None and environment not in recorded:
            declared = self._observation_encoding
            entries.append({
                "environment_id": environment,
                "identity": declared,
                "encoding_id": (None if declared is None
                                else declared["encoding_id"]),
                "source": "this-run-declaration",
            })
        return {
            "environment_id": environment,
            "declared_identity": self._observation_encoding,
            "declared_source": (
                "declared-observation-encoding"
                if self._observation_encoding is not None
                else "builtin-visual-encoding"),
            "record_form": form,
            "recorded_legacy_identity": legacy,
            "entries": entries,
        }

    def adopt_graph(self, graph: DigitalNeuronGraph) -> None:
        """用另一份图实例替换当前图（只用于**回退到已验证世代**）。

        调用方必须传入由 `DigitalNeuronGraph.from_snapshot` 重建、且已通过
        `_validate_shape` 的图；本方法只做形状校验与替换，**不**写入磁盘
        （落盘由调用方 `save()`，那是原子写）。这是一条结构回退入口，
        不是生长入口：它不提交任何变异，也不放宽任何证据门。
        """
        if not isinstance(graph, DigitalNeuronGraph):
            raise TypeError("graph must be a DigitalNeuronGraph")
        self._validate_shape(graph)
        self._graph = graph
        # 换图（含回退到同 revision 的另一份快照）是新的图身份：任何以图身份为键的
        # 只读缓存必须失效，绝不返回上一份图的预测。
        self._graph_generation += 1

    # -- 计算 -----------------------------------------------------------------
    def predict(self, inputs: Sequence[float] | Mapping[str, float]) -> DNInferenceResult | None:
        """对一次观察执行 DN 前向计算；无诚实预测时返回 None。

        这是**修复前的单节点路径**，行为逐位不变：它只吃观察、不吃动作
        （关系标识 `dn-forward:observation-only`）。多输入/多输出的子图请用
        `predict_multi`，带动作的子图请用 `predict_with_action`。

        它实现的是 ``clamped-basis`` 读数（`inference.forward` 里的
        ``激活 × latent``）。``affine`` 形状**拒绝**走这条路，而不是悄悄按旧式子
        算一个数——想用 affine 请用 `predict_multi` / `predict_with_action`，它们
        对单通道形状同样可用。
        """
        if not self.opened:
            raise ComputeSubgraphError("compute subgraph is not open")
        if self.shape.input_channels != 1 or self.shape.output_channels != 1:
            raise ComputeSubgraphError(
                "predict() is the single-input/single-output path; a multi-channel "
                "subgraph must use predict_multi() or predict_with_action()")
        if self.shape.output_readout != READOUT_CLAMPED_BASIS:
            raise ComputeSubgraphError(
                f"predict() implements the {READOUT_CLAMPED_BASIS!r} readout only; "
                f"this subgraph declares {self.shape.output_readout!r} — use "
                "predict_multi() or predict_with_action() instead of silently "
                "forwarding under a different contract")
        values = self._observation_values(inputs)
        return forward(self.graph, values, output_dim=self.shape.output_dim)

    def modulation_report(self, contract: ModulationEdgeContract) -> ModulationEdgeReport:
        """只读：把本子图里**已声明**的调制边解析进报告（准备件，无消费者）。

        这是"调制落在读出侧"的**口**：未声明前缀的边一律跳过（含既有 `dn-weight:`），
        声明前缀的边必须**有界**（逐分量 `|m| <= MODULATION_BOUND`）且**形状**等于目标
        节点 latent 宽度，否则失败闭合抛 `ModulationEdgeError`。

        本方法**不参与任何计算**：`predict`/`predict_multi`/`forward` 一行未改，
        因此不调用本方法时（默认）逐位不变。
        """
        if not self.opened:
            raise ComputeSubgraphError("compute subgraph is not open")
        return modulation_edge_report(self.graph, contract)

    def predict_multi(
        self, inputs: Sequence[float] | Mapping[str, float]
    ) -> MultiOutputResult | None:
        """不带动作的多输出前向：每个输出节点贡献预测的一维。

        动作通道**不参与**本调用（动作节点未被喂码，因此不贡献激活）。要判断
        动作是否真的进入了计算，用 `predict_with_action`。
        """
        if not self.opened:
            raise ComputeSubgraphError("compute subgraph is not open")
        values = self._observation_values(inputs)
        return forward_multi(
            self.graph, values, readout=self.shape.output_readout)

    def predict_with_action(
        self,
        inputs: Sequence[float] | Mapping[str, float],
        action: int | str,
    ) -> ActionConditionedResult | None:
        """带动作的多输出前向：观察 + 动作码 → 下一状态预测。

        **只适用于内容哈希动作编码**（修复前的契约）。若本形状声明的是显式参数
        编码（``dn-action-parameter-encoding-v1``），一个裸动作名/序号**不足以**
        确定参数，因此本方法**拒绝**（抛错），而不是悄悄回退到内容哈希码伪造一个
        "同一输入"——请改用 `predict_with_parameters` 并提供完整参数。

        返回 ``None``（如实 abstain）的条件，全部是"动作条件化无法诚实成立"：

        1. 子图没有动作通道（``action_channels == 0``）；
        2. 图里的动作节点数量与形状不符，或节点 latent 不是动作码区域上的
           one-hot（图被改坏了）；
        3. 动作节点在拓扑上**不可达任何输出节点**（此时动作不可能影响预测，
           给出预测就等于谎称已条件化）；
        4. 多输出前向本身 abstain（没有可达输出节点）。

        预测的维数等于可达输出节点数。输出只有一维时，不同动作可能被既有
        clamp 归到同一个标量——这不代表动作没进入计算（审计里动作节点的激活
        仍随动作不同），而是这一维不足以区分它们；要区分请用多输出形状。
        """
        if not self.opened:
            raise ComputeSubgraphError("compute subgraph is not open")
        if self.shape.action_encoding != ACTION_ENCODING_CONTENT_HASH:
            raise ComputeSubgraphError(
                f"this subgraph declares action encoding "
                f"{self.shape.action_encoding!r}; a bare action token cannot "
                "determine action parameters — use predict_with_parameters() "
                "instead of silently forwarding under the content-hash contract")
        if self.shape.action_channels < 1:
            return None
        token = canonical_action_token(action)
        code = encode_action(token, self.shape.action_channels)
        return self._conditioned_forward(
            inputs, code=code, token=token,
            relation_id=ACTION_RELATION_PREFIX + token)

    def predict_with_parameters(
        self,
        inputs: Sequence[float] | Mapping[str, float],
        action_type: str,
        parameters: Mapping[str, Any],
    ) -> ActionConditionedResult | None:
        """带**参数**的多输出前向（声明参数编码合同）。

        动作码由 :func:`action_parameters.encode_action_parameters` 按声明布局
        确定性生成：数值参数保留符号与大小差异，离散身份分开，缺参/未知/多余参数
        直接抛 :class:`ActionParameterError`（明确拒绝，绝不用空 default 伪造）。

        返回 ``None`` 与 `predict_with_action` 同义（动作条件化无法诚实成立）；
        参数合同违规**不**降级为 None，而是抛错，让调用方如实记录拒绝。
        """
        if not self.opened:
            raise ComputeSubgraphError("compute subgraph is not open")
        if self.shape.action_encoding != ACTION_ENCODING_DECLARED_SCHEMA:
            raise ComputeSubgraphError(
                "predict_with_parameters() requires the declared action parameter "
                f"encoding; this subgraph declares {self.shape.action_encoding!r}")
        schema = self.shape.action_schema
        if not isinstance(schema, ActionParameterSchema):
            raise ComputeSubgraphError("declared encoding without a schema")
        if self.shape.action_channels < 1:
            return None
        code = encode_action_parameters(schema, action_type, parameters)
        token = _parameter_relation_token(action_type, parameters)
        return self._conditioned_forward(
            inputs, code=code, token=token,
            relation_id=ACTION_RELATION_PREFIX + token)

    def _conditioned_forward(
        self,
        inputs: Sequence[float] | Mapping[str, float],
        *,
        code: Sequence[float],
        token: str,
        relation_id: str,
    ) -> ActionConditionedResult | None:
        """观察 + 已算好的动作码 → 预测（共享前向；编码来源由调用方负责）。"""
        if self.shape.action_channels < 1:
            return None
        values = self._observation_values(inputs)
        channels = self._action_channels()
        if channels is None:
            return None
        if len(code) != len(channels):
            raise ComputeSubgraphError(
                "action code width must equal the action channel count")
        if not self._action_reaches_output(channels):
            return None
        # 动作节点与观察节点读**同一个拼接输入向量** `观察 ⊕ 动作码`：观察节点的
        # latent 在动作码区域恒为 0、动作节点的 latent 是动作码区域上的 one-hot，
        # 因此两类通道各取所需、互不串扰（"哪个节点看哪一段"由节点内容决定）。
        #
        # 观察读出节点（T19）读**同一个拼接向量**：这样主体长出来的读出结构既能读
        # 原始观察的任意方向，也能读动作码（动作码就在向量的尾部）。没有读出节点时
        # 这一组为空，前向与本改动之前逐位相同。
        full = list(values) + [float(value) for value in code]
        channel_inputs = {node_id: full for node_id, _ in channels}
        for node in observation_readout_nodes(self.graph):
            channel_inputs.setdefault(node.node_id, full)
        result = forward_multi(
            self.graph, values, channel_inputs=channel_inputs,
            readout=self.shape.output_readout)
        if result is None:
            return None
        return ActionConditionedResult(
            prediction=result.prediction, action_token=token, action_code=tuple(code),
            relation_id=relation_id,
            action_node_ids=tuple(node_id for node_id, _ in channels),
            output_node_ids=result.output_node_ids, audit=result.audit)

    # -- 生长 -----------------------------------------------------------------
    def grow_connection(
        self,
        *,
        source_node: str,
        target_node: str,
        weight: float,
        evidence_refs: Sequence[str],
        support: Sequence[object],
        counterexamples: Sequence[object],
        holdout_markers: Sequence[object],
    ) -> str:
        """新增一条带权连接（真实结构生长），必须携带完整证据。

        改权重不是"原地修改"：边是内容寻址的，新权重产生新的边身份，旧边
        由调用方显式 RETIRE。因此每一次权重变化都留下独立、可审计的结构记录。
        """
        if not self.opened:
            raise ComputeSubgraphError("compute subgraph is not open")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ComputeSubgraphError("weight must be a finite number")
        if not math.isfinite(float(weight)) or float(weight) == 0.0:
            raise ComputeSubgraphError("weight must be finite and non-zero")
        mutation = self.graph.propose_mutation(
            "CONNECT",
            payload={
                "source_node": source_node,
                "target_node": target_node,
                "edge_kind": format_dn_weight(float(weight)),
                "scope": SCHEMA_TAG,
            },
            evidence_refs=tuple(evidence_refs),
            support=tuple(support),
            counterexamples=tuple(counterexamples),
            holdout_markers=tuple(holdout_markers),
            # 携带完整证据的生长直接进入 VERIFIED：它就是被证据支持的结构。
            # 无证据的请求在 commit_mutation 的证据校验处被拒绝。
            lifecycle="VERIFIED",
        )
        self.graph.commit_mutation(mutation)
        return self.graph.edges[-1].edge_id

    def add_feed_forward_edge(
        self,
        *,
        observation_node: str,
        output_node: str,
        weight: float,
        evidence_refs: Sequence[str],
        support: Sequence[object],
        counterexamples: Sequence[object],
        holdout_markers: Sequence[str],
    ) -> str:
        """新增一条"观察输入节点 → 输出节点"的直连边，并返回它的 edge_id。

        权重经 `edge_kind="dn-weight:<w>"` 承载（与既有前向解析同一格式），且必须
        携带完整证据（≥2 独立引用 + 三组非空证据），否则图的证据门直接拒绝。
        本方法**不**决定权重，也不解释权重从哪来：权重由调用方按自己的可复现规则
        给出（T14 的误差驱动生长用 support 残差的一元最小二乘解）。
        """
        if not self.opened:
            raise ComputeSubgraphError("compute subgraph is not open")
        value = float(weight)
        if not math.isfinite(value) or value == 0.0:
            raise ComputeSubgraphError("weight must be finite and non-zero")
        graph = self.graph
        if graph.node(observation_node) is None or graph.node(output_node) is None:
            raise ComputeSubgraphError("edge endpoints must exist in the compute graph")
        mutation = graph.propose_mutation(
            "CONNECT",
            payload={
                "source_node": observation_node,
                "target_node": output_node,
                "edge_kind": format_dn_weight(value),
                "scope": SCHEMA_TAG,
            },
            evidence_refs=tuple(evidence_refs), support=tuple(support),
            counterexamples=tuple(counterexamples),
            holdout_markers=tuple(holdout_markers), lifecycle="VERIFIED")
        graph.commit_mutation(mutation)
        return graph.edges[-1].edge_id

    def commit_residual_correction(
        self,
        *,
        observation_node: str,
        output_node: str,
        weight: float,
        output_basis: float,
        replaces_edge_id: str | None,
        evidence_refs: Sequence[str],
        support: Sequence[object],
        counterexamples: Sequence[object],
        holdout_markers: Sequence[str],
    ) -> dict[str, str]:
        """**原子**提交一次"残差修正"结构生长：输出节点基 + 一条直连边。

        为什么需要它。当前前向是 ``prediction_j = activation(output_j) · latent_j[0]``，
        而 ``activation`` 被 clamp 到 [0, 1]。因此**只**加一条边最多只能把该维预测
        移动 ≤ 1 个观察单位（原始观察可达数百），这不足以表达主体的系统性偏差。
        真正需要长出来的是两件事：

        1. 一条 `观察输入节点 → 输出节点` 的**有符号权重边**（决定"看哪个方向"）；
        2. 输出节点的**预测基** `latent[0]`（决定"预测的幅度"）。

        两者必须一起变，否则结构长不成一个可用的预测。本方法把两件事放进**一次
        原子提交**：要么都成，要么都不成，失败时用快照重建图并落盘。

        为什么可以替换输出节点。边是内容寻址的（改 latent 必然产生新的 node_id），
        而 `DigitalNeuronGraph` 的 RETIRE 只作用于**节点**（会连带退休该节点的全部
        VERIFIED 边）。输出节点**不出边**（前馈语义要求
        ``source.layer < target.layer``），所以"退休旧输出节点 + 新建同层同结构的
        输出节点 + 原样重建其余入边"在数学上等价于"替换该节点的那一条直连边与预测
        基"，且不影响其它输出维：

        - 退休它只退休它自己的入边，这些入边在提交内被**逐条原样重建**（除被替换的
          那一条），因此没有别的结构被静默删掉；
        - 它不出边，所以没有任何下游节点会受影响；
        - 新节点同层、同 latent 形状，输出节点排序键 ``(layer, node_id)`` 不变，
          因此预测向量的第 j 维仍然对应同一个语义位置。

        ``replaces_edge_id`` 非空时表示该 (观察输入, 输出) 之间已有直连边：那条边会
        随旧输出节点一起被退休（= RETIRE 旧边），然后由新边（CONNECT 新权重）取代。
        """
        if not self.opened:
            raise ComputeSubgraphError("compute subgraph is not open")
        value = float(weight)
        if not math.isfinite(value) or value == 0.0:
            raise ComputeSubgraphError("weight must be finite and non-zero")
        basis = float(output_basis)
        if not math.isfinite(basis) or (
                basis == 0.0 and self.shape.output_readout != READOUT_AFFINE):
            # ⚠️ T68：`basis != 0` 的推理只对 `clamped-basis` 成立
            # （`prediction = clamp(pre,0,1) × basis`，基为 0 ⇒ 该维预测恒为 0）。
            # `affine` 下 `prediction = basis + pre`：基为 0 时那条直连边**照旧改变预测**，
            # 结构可用；而生长在 affine 下按"边管方向、基管幅度"取**互补**增量
            # （见 `growth._basis_increment`），`Δbasis` 本来就接近 0。
            raise ComputeSubgraphError("output_basis must be finite and non-zero")
        graph = self.graph
        target = graph.node(output_node)
        source = graph.node(observation_node)
        if target is None or source is None:
            raise ComputeSubgraphError("edge endpoints must exist in the compute graph")
        if target.node_kind != DN_OUTPUT_KIND:
            raise ComputeSubgraphError(
                "residual correction requires a dn-output target node")
        incoming = sorted(
            (edge for edge in graph.active_edges if edge.target_node == output_node),
            key=lambda edge: (edge.source_node, edge.edge_id))
        outgoing = [edge for edge in graph.active_edges
                    if edge.source_node == output_node]
        if outgoing:
            # 退休会连带退休全部相邻边；输出节点若出边，退休它就等于删掉别处的
            # 计算，那不是"替换一条边"。此时如实拒绝，绝不制造半成品。
            raise ComputeSubgraphError(
                "residual correction requires an output node with no outgoing edge "
                f"(got {len(outgoing)} out)")
        if replaces_edge_id is not None:
            old_edge = graph.edge(replaces_edge_id)
            if old_edge is None or old_edge.source_node != observation_node \
                    or old_edge.target_node != output_node:
                raise ComputeSubgraphError(
                    "replaces_edge_id must identify the direct edge from the "
                    "observation node to the output node")
        # 退休旧输出节点会连带退休它的全部入边；除被替换的那条之外，其余入边必须
        # 原样重建，否则"替换一条边"就变成了"删掉别的结构"。
        keep = [edge for edge in incoming if edge.edge_id != replaces_edge_id]
        latent = [0.0] * self.shape.hidden_width
        latent[0] = basis
        # 通道身份必须**随节点内容一起继承**：输出节点在预测向量里的位置由
        # `multi_output.output_sort_key`（通道下标 → layer → node_id）决定，因此
        # 把旧节点的通道标签原样写进新节点的 `evidence_refs`，替换前后"第 j 维"
        # 仍然指同一个语义位置。没有标签的旧图则原样不写（保持逐位兼容）。
        channel_tag = next(
            (ref for ref in target.evidence_refs
             if isinstance(ref, str) and ref.startswith(OUTPUT_CHANNEL_TAG_PREFIX)),
            None)
        new_refs = [str(evidence_refs[0]) if evidence_refs else SCHEMA_TAG,
                    f"output-basis:{basis!r}"]
        if channel_tag is not None:
            new_refs.append(channel_tag)
        common = dict(
            evidence_refs=tuple(evidence_refs), support=tuple(support),
            counterexamples=tuple(counterexamples),
            holdout_markers=tuple(holdout_markers), lifecycle="VERIFIED")
        snapshot = graph.snapshot()
        try:
            graph.commit_mutation(graph.propose_mutation(
                "RETIRE", payload={"node_id": output_node}, **common))
            graph.commit_mutation(graph.propose_mutation(
                "CREATE",
                payload={"node": {
                    "node_kind": DN_OUTPUT_KIND,
                    "latent_state": latent,
                    "scope": SCHEMA_TAG,
                    "layer": target.layer,
                    "evidence_refs": tuple(new_refs),
                }},
                **common))
            new_node = graph.nodes[-1].node_id
            for edge in keep:
                graph.commit_mutation(graph.propose_mutation(
                    "CONNECT",
                    payload={
                        "source_node": edge.source_node,
                        "target_node": new_node,
                        "edge_kind": edge.edge_kind,
                        "scope": edge.scope,
                    },
                    **common))
            graph.commit_mutation(graph.propose_mutation(
                "CONNECT",
                payload={
                    "source_node": observation_node,
                    "target_node": new_node,
                    "edge_kind": format_dn_weight(value),
                    "scope": SCHEMA_TAG,
                },
                **common))
        except BaseException:
            self.adopt_graph(DigitalNeuronGraph.from_snapshot(snapshot))
            self.save()
            raise
        return {"node_id": new_node, "edge_id": graph.edges[-1].edge_id}

    def commit_output_basis_correction(
        self,
        *,
        output_node: str,
        output_basis: float,
        evidence_refs: Sequence[str],
        support: Sequence[object],
        counterexamples: Sequence[object],
        holdout_markers: Sequence[str],
    ) -> dict[str, str | None]:
        """Replace one output node while changing only its affine intercept.

        In affine readout mode ``latent_state[0]`` is the output intercept.  A
        constant residual therefore has a causal correction that must not add a
        second observation edge: changing an edge would also change input
        sensitivity and make the health gate judge a different hypothesis.
        The operation retires the old output node and recreates every incoming
        edge byte-for-byte, preserving the channel identity and topology.
        """
        if not self.opened:
            raise ComputeSubgraphError("compute subgraph is not open")
        if self.shape.output_readout != READOUT_AFFINE:
            raise ComputeSubgraphError(
                "basis-only correction requires affine output readout")
        basis = float(output_basis)
        if not math.isfinite(basis):
            raise ComputeSubgraphError("output_basis must be finite")
        graph = self.graph
        target = graph.node(output_node)
        if target is None or target.node_kind != DN_OUTPUT_KIND:
            raise ComputeSubgraphError("basis-only correction requires a dn-output target node")
        if [edge for edge in graph.active_edges if edge.source_node == output_node]:
            raise ComputeSubgraphError("basis-only correction requires an output node with no outgoing edge")
        incoming = sorted(
            (edge for edge in graph.active_edges if edge.target_node == output_node),
            key=lambda edge: (edge.source_node, edge.edge_id))
        channel_tag = next(
            (ref for ref in target.evidence_refs
             if isinstance(ref, str) and ref.startswith(OUTPUT_CHANNEL_TAG_PREFIX)),
            None)
        refs = [str(evidence_refs[0]) if evidence_refs else SCHEMA_TAG,
                f"output-basis:{basis!r}"]
        if channel_tag is not None:
            refs.append(channel_tag)
        # Preserve every existing output latent component and replace only the
        # affine intercept.  Clearing the remaining components would silently
        # alter a future/alternate readout's contribution.
        latent = [float(value) for value in target.latent_state]
        if len(latent) != self.shape.hidden_width:
            raise ComputeSubgraphError("output latent width must equal hidden_width")
        latent[0] = basis
        common = dict(
            evidence_refs=tuple(evidence_refs), support=tuple(support),
            counterexamples=tuple(counterexamples),
            holdout_markers=tuple(holdout_markers), lifecycle="VERIFIED")
        snapshot = graph.snapshot()
        try:
            graph.commit_mutation(graph.propose_mutation(
                "RETIRE", payload={"node_id": output_node}, **common))
            graph.commit_mutation(graph.propose_mutation(
                "CREATE", payload={"node": {
                    "node_kind": DN_OUTPUT_KIND, "latent_state": latent,
                    "scope": SCHEMA_TAG, "layer": target.layer,
                    "evidence_refs": tuple(refs),
                }}, **common))
            new_node = graph.nodes[-1].node_id
            for edge in incoming:
                graph.commit_mutation(graph.propose_mutation(
                    "CONNECT", payload={
                        "source_node": edge.source_node,
                        "target_node": new_node,
                        "edge_kind": edge.edge_kind,
                        "scope": edge.scope,
                    }, **common))
        except BaseException:
            self.adopt_graph(DigitalNeuronGraph.from_snapshot(snapshot))
            self.save()
            raise
        return {"node_id": new_node, "edge_id": None}

    def commit_hidden_readout_pathway(
        self,
        *,
        output_node: str,
        readout_latent: Sequence[float],
        bias_weight: float,
        readout_weight: float,
        output_basis: float,
        evidence_refs: Sequence[str],
        support: Sequence[object],
        counterexamples: Sequence[object],
        holdout_markers: Sequence[str],
        observation_node: str | None = None,
        extra_readout_features: Sequence[tuple[Sequence[float], float]] = (),
        preserve_readout_features: Sequence[tuple[str, float]] = (),
        max_readout_features: int = 1,
    ) -> dict[str, str]:
        """**原子**提交一次"隐藏读出通路"生长（T19）。

        ``observation_node`` 指定承载 `bias_weight` 边的观察输入节点。省略 / `None`
        时保持旧行为（取排序最前的观察节点，单观察通道生产逐位不变）。调用方
        （`growth._commit_hidden`）必须显式传入**候选拟合时实际使用**的那个节点，
        否则"拟合用的观测激活"与"提交后前向里的偏置源"会不是同一个节点
        （多观察通道下已实测到 support 误差对不上：声称 12.31、真实 14.29）。

        提交后的结构（只影响这一个输出维）：

        .. code-block:: text

            观察输入节点 ──(bias_weight)──┐
                                          ├──▶ 新输出节点（latent[0] = output_basis）
            新隐藏读出节点 ──(readout_weight)──┘

        为什么需要一个**隐藏读出节点**：生产形状下观察输入节点的激活是"整个观察向量的
        一个标量投影"，被 clamp 饱和成常数 1.0，隐藏层因此看不到任何观察变化；输出节点
        的预测只能靠输出基承担一个常数。读出节点把**原始输入向量**（观察 ⊕ 动作码）
        直接读进一个隐藏节点（见 `multi_output.is_observation_readout`），于是主体的
        隐藏层第一次真正随观察变化。它由调用方给出 `readout_latent`——本方法不决定
        权重从哪来，只保证证据门与原子性。

        为什么替换输出节点：边是内容寻址的，而 `DigitalNeuronGraph` 的 RETIRE 只作用
        于节点（会连带退休其全部入边）。输出节点**不出边**（前馈语义），因此"退休旧
        输出节点 + 新建同层同 latent 形状的输出节点 + 按新通路重建入边"在数学上等价
        于"替换该输出节点的入边与预测基"，且不影响其它输出维；通道标签
        （`output-channel:<j>`）随内容继承，替换前后"第 j 维"语义不变。

        为什么旧入边不重建：旧入边里那条"观察输入节点 → 输出节点"的边在饱和的观察
        激活下是一个**常数**（它的贡献被新基吸收）；其余入边（旧的隐藏源）要么被读出
        通路取代，要么由证据在留出门上判定——本方法**不**替证据做决定，旧入边被退休
        这一事实如实写进返回的 `retired_edge_ids`，调用方必须记录它。

        `bias_weight` 是操作点偏移：读出节点的激活落在 [0, 1]，要让它的变化落在
        clamp 的**可响应区间**（而不是贴边饱和），必须有一个偏移把操作点放到激活范围
        的中点。这个偏移由**观察输入节点**那条边承担（观察节点的激活在饱和时为 1.0，
        该边即贡献常数 `bias_weight`）。若该激活不是常数，这条边就贡献一个随输入变化
        的项——结构如实如此，由留出门判定。

        **⚠️ T71 更正（读上面的 ASCII 图，不要读这句话的动机）**：那条偏置边落在
        **输出节点**上（`observation → new_output`），因此它**无法**移动读出节点的
        操作点——读出节点的激活只由它自己的 `latent` 与拼接输入向量决定，前向里没有
        偏置项。上一句"把操作点放到中点"在乘法读数下是**通过 `output_latent[0]`（尺度）
        与读出边的组合**实现的，偏置边实际只是给输出加一个（近似）常数。
        `affine` 下生长因此把 `bias_weight` 取 0（常数已由输出基承担），本方法此时
        **不建这条边**。

        **M1（R2，结构侧）：一个输出维允许同时持有 ≥2 个可学读出特征。** 修复前
        本方法退休该输出节点的**全部**入边，于是"一个输出维永远只有 1 条可学读出边"
        （真机 rev 3688 的入度分布 `{1: 504, 2: 17}` 就是这条规则的直接后果）。两个
        新参数把"累积"变成**声明式**的：

        * ``extra_readout_features``：本次要**同时**新建的附加读出特征，每项是
          ``(latent, weight)``。它们各自建一个新隐藏读出节点 + 一条到新输出节点的边，
          与第一条读出边走**同一套**证据门/原子提交/回滚；前向里输出节点的前激活是
          `Σ_e w_e·activation[e]`（`multi_output.py:578-585`），因此 K 条读出边恰好
          给出 `pred = basis + Σ_k γ_k·clamp(u_k·x)`。
        * ``preserve_readout_features``：``(readout_node_id, weight)`` 的有序序列，
          表示**保留**该输出维已有的读出特征（源节点不退休、边按新权重重建到新输出
          节点上）。这就是"在原有特征之上再加一条"而不是"替换掉原来那条"。
        * ``max_readout_features``：本维允许持有的读出特征数**声明上界**（默认 1 =
          修复前的"恰好一条"）。越界一律拒绝，绝不静默丢掉特征。

        **默认（两个参数都为空、上界 1）⇒ 逐位等同修复前**：退休集合、节点/边的创建
        顺序、返回载荷与旧路径**一字不差**（新增键只在声明了特征时才出现）。开启后
        图语义变了（输出入度 ≥3）⇒ 必须新数据根，不允许旧根静默切换。
        """
        if not self.opened:
            raise ComputeSubgraphError("compute subgraph is not open")
        extra_features = tuple(
            (tuple(float(value) for value in latent), float(weight))
            for latent, weight in extra_readout_features)
        preserved_features = tuple(
            (str(node_id), float(weight))
            for node_id, weight in preserve_readout_features)
        if isinstance(max_readout_features, bool) \
                or not isinstance(max_readout_features, int) \
                or max_readout_features < 1:
            raise ComputeSubgraphError(
                "max_readout_features must be a positive integer")
        if len(preserved_features) + 1 + len(extra_features) > max_readout_features:
            raise ComputeSubgraphError(
                "the declared readout feature count "
                f"({len(preserved_features)} preserved + 1 new + "
                f"{len(extra_features)} extra) exceeds max_readout_features "
                f"({max_readout_features}); a dim may only hold as many learnable "
                "readout features as it declares")
        basis = float(output_basis)
        if not math.isfinite(basis) or (
                basis == 0.0 and self.shape.output_readout != READOUT_AFFINE):
            # ⚠️ T71：与 `commit_residual_correction` 同一条理由 —— "基为 0 ⇒ 该维恒为 0"
            # 是 `clamped-basis`（`prediction = clamp(pre,0,1) × basis`）的代数；
            # `affine`（`prediction = basis + pre`）下基为 0 时读出边仍在改变预测，
            # 而 affine 的最小平方式一体 `β = t̄ − γ·ā` 本来就可能是 0。
            raise ComputeSubgraphError("output_basis must be finite and non-zero")
        readout = float(readout_weight)
        if not math.isfinite(readout) or readout == 0.0:
            raise ComputeSubgraphError("readout_weight must be finite and non-zero")
        bias = float(bias_weight)
        if not math.isfinite(bias):
            raise ComputeSubgraphError("bias_weight must be finite")
        latent = [float(value) for value in readout_latent]
        if len(latent) != self.shape.hidden_width:
            raise ComputeSubgraphError("readout latent width must equal hidden_width")
        if not any(value != 0.0 for value in latent):
            raise ComputeSubgraphError("readout latent must not be identically zero")
        if any(not math.isfinite(value) for value in latent):
            raise ComputeSubgraphError("readout latent must be finite")
        graph = self.graph
        target = graph.node(output_node)
        if target is None:
            raise ComputeSubgraphError("output node must exist in the compute graph")
        if target.node_kind != DN_OUTPUT_KIND:
            raise ComputeSubgraphError("hidden pathway requires a dn-output target node")
        if [edge for edge in graph.active_edges if edge.source_node == output_node]:
            raise ComputeSubgraphError(
                "hidden pathway requires an output node with no outgoing edge")
        for node_id, weight in preserved_features:
            source = graph.node(node_id)
            if source is None or source.lifecycle != "VERIFIED" \
                    or source.node_kind != HIDDEN_KIND:
                raise ComputeSubgraphError(
                    "a preserved readout feature must identify a VERIFIED hidden "
                    f"node; refusing to preserve {node_id!r}")
            if not any(isinstance(ref, str)
                       and ref.startswith(OBSERVATION_READOUT_TAG_PREFIX)
                       for ref in source.evidence_refs):
                raise ComputeSubgraphError(
                    "a preserved readout feature must be an observation-readout "
                    f"node; refusing to preserve {node_id!r}")
            outgoing = [edge for edge in graph.active_edges
                        if edge.source_node == node_id]
            if any(edge.target_node != output_node for edge in outgoing):
                raise ComputeSubgraphError(
                    "a preserved readout feature must feed only the output dim it "
                    f"is preserved on; refusing to preserve {node_id!r}")
            if not math.isfinite(weight) or weight == 0.0:
                raise ComputeSubgraphError(
                    "a preserved readout feature needs a finite non-zero weight")
        for extra_latent, weight in extra_features:
            # ⚠️ 循环变量**不能**叫 `latent`：下面那条读出通路的 `latent` 是同一个名字，
            # 遮蔽会把"第一条特征的形状"悄悄换成"最后一条附加特征的形状"（实测过）。
            if len(extra_latent) != self.shape.hidden_width:
                raise ComputeSubgraphError(
                    "extra readout latent width must equal hidden_width")
            if not any(value != 0.0 for value in extra_latent):
                raise ComputeSubgraphError(
                    "an extra readout latent must not be identically zero")
            if any(not math.isfinite(value) for value in extra_latent):
                raise ComputeSubgraphError("extra readout latent must be finite")
            if not math.isfinite(weight) or weight == 0.0:
                raise ComputeSubgraphError(
                    "an extra readout feature needs a finite non-zero weight")
        if observation_node is None:
            observation = self._observation_node()
        else:
            observation = graph.node(str(observation_node))
            if observation is None or observation.lifecycle != "VERIFIED" \
                    or observation.node_kind != DN_INPUT_KIND:
                raise ComputeSubgraphError(
                    "observation_node must identify a VERIFIED dn-input node; "
                    "refusing to silently substitute a different observation node")
        if observation is None:
            raise ComputeSubgraphError(
                "hidden pathway requires an observation input node to carry the "
                "operating-point offset")
        channel_tag = next(
            (ref for ref in target.evidence_refs
             if isinstance(ref, str) and ref.startswith(OUTPUT_CHANNEL_TAG_PREFIX)),
            None)
        # 读出节点的内容身份：latent 摘要 + 标签，使同层同内容的兄弟节点不会撞 id。
        digest = hashlib.sha256(
            ",".join(f"{value!r}" for value in latent).encode("utf-8")).hexdigest()[:16]
        readout_refs = [str(evidence_refs[0]) if evidence_refs else SCHEMA_TAG,
                        f"{OBSERVATION_READOUT_TAG_PREFIX}{digest}"]
        output_latent = [0.0] * self.shape.hidden_width
        output_latent[0] = basis
        output_refs = [str(evidence_refs[0]) if evidence_refs else SCHEMA_TAG,
                       f"output-basis:{basis!r}"]
        if channel_tag is not None:
            output_refs.append(channel_tag)
        retired = sorted(edge.edge_id for edge in graph.active_edges
                         if edge.target_node == output_node)
        common = dict(
            evidence_refs=tuple(evidence_refs), support=tuple(support),
            counterexamples=tuple(counterexamples),
            holdout_markers=tuple(holdout_markers), lifecycle="VERIFIED")
        snapshot = graph.snapshot()
        try:
            graph.commit_mutation(graph.propose_mutation(
                "CREATE",
                payload={"node": {
                    "node_kind": HIDDEN_KIND,
                    "latent_state": latent,
                    "scope": SCHEMA_TAG,
                    "layer": 1,
                    "evidence_refs": tuple(readout_refs),
                }},
                **common))
            readout_node = graph.nodes[-1].node_id
            graph.commit_mutation(graph.propose_mutation(
                "RETIRE", payload={"node_id": output_node}, **common))
            graph.commit_mutation(graph.propose_mutation(
                "CREATE",
                payload={"node": {
                    "node_kind": DN_OUTPUT_KIND,
                    "latent_state": output_latent,
                    "scope": SCHEMA_TAG,
                    "layer": target.layer,
                    "evidence_refs": tuple(output_refs),
                }},
                **common))
            new_output = graph.nodes[-1].node_id
            graph.commit_mutation(graph.propose_mutation(
                "CONNECT",
                payload={
                    "source_node": readout_node,
                    "target_node": new_output,
                    "edge_kind": format_dn_weight(readout),
                    "scope": SCHEMA_TAG,
                },
                **common))
            readout_edge = graph.edges[-1].edge_id
            if bias != 0.0:
                # ⚠️ T71：`bias_weight = 0` 时**不建这条边**（不建一条权重为 0 的死边）。
                # `affine` 下生长给出 0：`bias_weight·a_i` 是常数，而输出基已经是常数，
                # 两者在同一个轴上（见 `growth._affine_hidden_candidate`）。
                graph.commit_mutation(graph.propose_mutation(
                    "CONNECT",
                    payload={
                        "source_node": observation.node_id,
                        "target_node": new_output,
                        "edge_kind": format_dn_weight(bias),
                        "scope": SCHEMA_TAG,
                    },
                    **common))
            extra_readout_nodes: list[str] = []
            extra_readout_edges: list[str] = []
            for latent_extra, weight_extra in extra_features:
                extra_digest = hashlib.sha256(
                    ",".join(f"{value!r}" for value in latent_extra)
                    .encode("utf-8")).hexdigest()[:16]
                graph.commit_mutation(graph.propose_mutation(
                    "CREATE",
                    payload={"node": {
                        "node_kind": HIDDEN_KIND,
                        "latent_state": list(latent_extra),
                        "scope": SCHEMA_TAG,
                        "layer": 1,
                        "evidence_refs": tuple(
                            [str(evidence_refs[0]) if evidence_refs else SCHEMA_TAG,
                             f"{OBSERVATION_READOUT_TAG_PREFIX}{extra_digest}"]),
                    }},
                    **common))
                extra_node = graph.nodes[-1].node_id
                graph.commit_mutation(graph.propose_mutation(
                    "CONNECT",
                    payload={
                        "source_node": extra_node,
                        "target_node": new_output,
                        "edge_kind": format_dn_weight(weight_extra),
                        "scope": SCHEMA_TAG,
                    },
                    **common))
                extra_readout_nodes.append(extra_node)
                extra_readout_edges.append(graph.edges[-1].edge_id)
            preserved_edges: list[str] = []
            for node_id, weight in preserved_features:
                # 保留原有读出特征：源隐藏读出节点**不退休**，只把它的边按新权重
                # 重建到新输出节点上（输出节点是内容寻址的，退休它必然带走旧边；
                # "保留"因此是"把同一条特征重新接上"，前向语义与权重逐位可复算）。
                graph.commit_mutation(graph.propose_mutation(
                    "CONNECT",
                    payload={
                        "source_node": node_id,
                        "target_node": new_output,
                        "edge_kind": format_dn_weight(weight),
                        "scope": SCHEMA_TAG,
                    },
                    **common))
                preserved_edges.append(graph.edges[-1].edge_id)
        except BaseException:
            self.adopt_graph(DigitalNeuronGraph.from_snapshot(snapshot))
            self.save()
            raise
        result = {"node_id": new_output, "edge_id": readout_edge,
                  "readout_node_id": readout_node,
                  "retired_edge_ids": tuple(retired)}
        if extra_readout_nodes or preserved_edges:
            # 只有**声明**了多特征读出时才出现的键：默认路径的返回载荷逐字节不变。
            result.update({
                "extra_readout_node_ids": tuple(extra_readout_nodes),
                "extra_readout_edge_ids": tuple(extra_readout_edges),
                "preserved_readout_node_ids": tuple(
                    node_id for node_id, _weight in preserved_features),
                "preserved_edge_ids": tuple(preserved_edges),
                "readout_feature_count": (
                    len(preserved_edges) + 1 + len(extra_readout_nodes)),
            })
        return result

    # -- 内部 -----------------------------------------------------------------
    def _observation_node(self):
        """第一个（按 layer, node_id 排序）观察输入节点；没有则 None。"""
        nodes = sorted((node for node in self.graph.active_nodes
                        if node.node_kind == DN_INPUT_KIND),
                       key=lambda node: (node.layer, node.node_id))
        return None if not nodes else nodes[0]

    def _observation_values(
        self, inputs: Sequence[float] | Mapping[str, float]
    ) -> list[float]:
        """把观察输入规整为列表并校验宽度（与修复前 predict 的规则一致）。"""
        values = list(inputs.values()) if isinstance(inputs, Mapping) else list(inputs)
        if len(values) != self.shape.input_dim:
            raise ComputeSubgraphError(
                f"expected {self.shape.input_dim} inputs, got {len(values)}")
        return values

    def _action_channels(self) -> tuple[tuple[str, int], ...] | None:
        """按 **latent 内容**解析动作通道：``((node_id, 码坐标), ...)``。

        动作节点必须是动作码区域上的 one-hot（区域外恒 0）：这样"哪个节点承载
        哪一维动作码"由图的内容寻址身份决定。图被改坏（数量不符、不是 one-hot）
        时返回 ``None``，调用方据此 abstain，而不是猜测。
        """
        if self.shape.action_channels < 1:
            return None
        nodes = sorted(
            (node for node in self.graph.active_nodes
             if node.node_kind == DN_ACTION_INPUT_KIND),
            key=lambda node: (node.layer, node.node_id))
        if len(nodes) != self.shape.action_channels:
            return None
        offset = self.shape.input_dim
        resolved: list[tuple[str, int]] = []
        for node in nodes:
            latent = [float(value) for value in node.latent_state]
            if len(latent) != self.shape.hidden_width:
                return None
            selected = [index for index in range(offset, offset + self.shape.action_channels)
                        if latent[index] == 1.0]
            if len(selected) != 1:
                return None
            if any(value != 0.0 for index, value in enumerate(latent)
                   if not offset <= index < offset + self.shape.action_channels):
                return None
            resolved.append((node.node_id, selected[0] - offset))
        if sorted(coordinate for _, coordinate in resolved) \
                != list(range(self.shape.action_channels)):
            return None
        return tuple(resolved)

    def _action_reaches_output(
        self, channels: Sequence[tuple[str, int]]
    ) -> bool:
        """动作节点是否真的能沿前馈有效边到达某个输出节点。"""
        outputs = {node.node_id for node in self.graph.active_nodes
                   if node.node_kind == DN_OUTPUT_KIND}
        if not outputs:
            return False
        reachable = reachable_nodes(
            self.graph, [node_id for node_id, _ in channels])
        return bool(reachable & outputs)

    def _evidence(
        self, node_kind: str, layer: int, evidence_refs: Sequence[str]
    ) -> dict[str, object]:
        refs = tuple(str(ref) for ref in evidence_refs)
        if len(refs) < 2 or len(set(refs)) != len(refs):
            raise ComputeSubgraphError(
                "at least two independent evidence_refs are required")
        return dict(
            evidence_refs=refs,
            support=(f"layer:{layer}",),
            counterexamples=(f"kind:{node_kind}:absent",),
            holdout_markers=(SCHEMA_TAG,),
            lifecycle="VERIFIED",
        )

    def _create_node(
        self, kind: str, layer: int, evidence_refs: Sequence[str],
        *, latent: Sequence[float] | None = None, tag: str | None = None,
    ) -> str:
        """创建一个 VERIFIED 节点并返回其内容寻址的 node_id。

        节点身份是 ``sha256(内容)``，因此**同层同内容的兄弟节点会撞 id**
        （`graph.py` 拒绝重复节点）。`tag` 给出确定性的逐节点身份标签（只由
        层序与下标决定），使同一层里的多个节点各自拥有独立的内容身份；它同时
        也是该节点在结构里的角色说明，便于审计。
        """
        if latent is None:
            latent = [1.0] * self.shape.hidden_width
        values = [float(value) for value in latent]
        if len(values) != self.shape.hidden_width:
            raise ComputeSubgraphError("node latent width must equal hidden_width")
        refs = [str(ref) for ref in evidence_refs][:2]
        if tag is not None:
            refs = refs[:1] + [str(tag)]
        mutation = self.graph.propose_mutation(
            "CREATE",
            payload={
                "node": {
                    "node_kind": kind,
                    "latent_state": values,
                    "scope": SCHEMA_TAG,
                    "layer": layer,
                    "evidence_refs": refs,
                }
            },
            **self._evidence(kind, layer, evidence_refs),
        )
        self.graph.commit_mutation(mutation)
        return self.graph.nodes[-1].node_id

    def _connect(self, source: str, target: str, weight: float,
                 evidence_refs: Sequence[str]) -> str:
        mutation = self.graph.propose_mutation(
            "CONNECT",
            payload={
                "source_node": source,
                "target_node": target,
                "edge_kind": format_dn_weight(float(weight)),
                "scope": SCHEMA_TAG,
            },
            **self._evidence("edge", 0, evidence_refs),
        )
        self.graph.commit_mutation(mutation)
        return self.graph.edges[-1].edge_id

    # -- 创世 -----------------------------------------------------------------
    def _build(self, *, evidence_refs: Sequence[str]) -> None:
        """建立前向结构（创世，只做一次）。

        旧形状（单输入/单输出/无动作通道）走 `_build_legacy`，其节点、边与
        权重与修复前**逐位相同**，因此既有预测数值不变。
        """
        if self.shape.is_legacy:
            self._build_legacy(evidence_refs=evidence_refs)
        else:
            self._build_channels(evidence_refs=evidence_refs)

    def _build_legacy(self, *, evidence_refs: Sequence[str]) -> None:
        """建立 input → hidden×N → output 的前向结构（修复前的创世，逐位不变）。

        输入节点的 latent 承载**缩放权重**而非全 1：前激活是
        ``Σ x_k · latent_k``，若 latent 全为 1，则输入和超过 1 时激活立即
        饱和（`clamp` 到 1），不同的世界状态会被映射成同一个预测。因此
        每个输入的缩放取 ``1/input_dim``，使前激活落在输入的平均值上，
        在观察值通常位于 [0,1] 时不会饱和。

        输出节点的 latent 是**预测基**（预测 = 输出激活 × latent），保持 1.0
        使预测幅度可被后续生长调整。
        """
        width = self.shape.hidden_width
        scale = 1.0 / float(self.shape.input_dim)
        nodes: list[list[str]] = []
        input_latent = [scale] * self.shape.input_dim + [0.0] * (width - self.shape.input_dim)
        nodes.append([self._create_node(
            DN_INPUT_KIND, 0, evidence_refs, latent=input_latent)])
        for layer in range(1, self.shape.hidden_layers + 1):
            nodes.append([self._create_node(HIDDEN_KIND, layer, evidence_refs)])
        nodes.append([self._create_node(
            DN_OUTPUT_KIND, self.shape.hidden_layers + 1, evidence_refs)])

        # 相邻层全连接，初始权重取确定性的中性值（不使用随机数）。
        for layer in range(len(nodes) - 1):
            for source in nodes[layer]:
                for target in nodes[layer + 1]:
                    self._connect(source, target, 1.0, evidence_refs)

    def _build_channels(self, *, evidence_refs: Sequence[str]) -> None:
        """建立多输入/多输出/带动作通道的前向结构（T9 新增路径）。

        - 层 0：观察输入节点 + 动作输入节点（并列的确定性输入通道）；
        - 层 1..N：每层 `hidden_channels` 个隐藏节点；
        - 层 N+1：`output_channels` 个输出节点，每个承载预测的一维；
        - 隐藏层全连接，权重是确定性**有符号**结构权重并按目标节点归一化到
          ``Σ|w| = 1``（见 `_structural_weight`）：前激活落在 [-1,1]，正段被
          clamp 保留、负段被 clamp 到 0，于是"哪些节点对当前输入是开着的"
          随输入变化——既有 clamp 就是这里唯一的非线性；
        - 输出层一对一连接：每个输出节点由它自己那个末层隐藏节点驱动，因此
          各输出维的响应模式互不相同。
        """
        shape = self.shape
        layers: list[list[str]] = [[
            self._create_node(DN_INPUT_KIND, 0, evidence_refs,
                              latent=self._observation_latent(channel),
                              tag=f"observation-channel:{channel}")
            for channel in range(shape.input_channels)]]
        layers[0].extend(
            self._create_node(DN_ACTION_INPUT_KIND, 0, evidence_refs,
                              latent=self._action_latent(channel),
                              tag=f"action-channel:{channel}")
            for channel in range(shape.action_channels))
        for layer in range(1, shape.hidden_layers + 1):
            layers.append([
                self._create_node(HIDDEN_KIND, layer, evidence_refs,
                                  tag=f"hidden:{layer}:{index}")
                for index in range(shape.hidden_channels)])
        layers.append([
            self._create_node(DN_OUTPUT_KIND, shape.hidden_layers + 1, evidence_refs,
                              latent=self._output_latent(),
                              tag=f"output-channel:{index}")
            for index in range(shape.output_channels)])

        for layer in range(len(layers) - 1):
            if layer == shape.hidden_layers:
                # 输出层一对一：每个输出节点由**它自己**那个末层隐藏节点驱动，
                # 因此各输出维的响应模式互不相同（全连接会让所有输出变成同一
                # 输入的加权平均，有效秩塌回 1）。
                self._connect_one_to_one(layers[layer], layers[layer + 1],
                                         evidence_refs=evidence_refs)
            else:
                self._connect_group(layers[layer], layers[layer + 1],
                                    layer=layer, evidence_refs=evidence_refs)

    def _observation_latent(self, channel: int) -> list[float]:
        """观察通道 c 的 latent：只在自己那一组观察维度上取均值。

        第 k 个观察维度归入通道 ``k % input_channels``，权重取该组的
        ``1/组大小``，因此激活是组内观察的均值（观察值在 [0,1] 时不会饱和）。
        动作码区域与更高位恒为 0：观察通道**看不到动作**。
        """
        shape = self.shape
        indices = [index for index in range(shape.input_dim)
                   if index % shape.input_channels == channel]
        latent = [0.0] * shape.hidden_width
        if not indices:
            return latent
        weight = 1.0 / float(len(indices))
        for index in indices:
            latent[index] = weight
        return latent

    def _action_latent(self, channel: int) -> list[float]:
        """动作通道 c 的 latent：动作码区域第 c 维的 one-hot。

        动作节点**看不到观察**（观察区域恒 0），观察节点**看不到动作**，两类
        通道互不串扰；"哪个节点承载哪一维动作码"由该节点的内容寻址身份决定。
        """
        latent = [0.0] * self.shape.hidden_width
        latent[self.shape.input_dim + channel] = 1.0
        return latent

    def _output_latent(self) -> list[float]:
        """输出节点的 latent[0]：取**当前读数的中性初值**。

        `latent[0]` 的含义随读数模式改变（见 `multi_output` 顶部的模式定义）：

        - ``clamped-basis``：``prediction = clamp(pre, 0, 1) × latent[0]`` ⇒ 它是**增益**，
          中性值是 **1.0**（预测就等于被 clamp 的前激活）；
        - ``affine``：``prediction = latent[0] + pre`` ⇒ 它是**偏置**，中性值是 **0.0**。

        为什么这必须跟着读数走（T53 实测出来的）：创世时输出节点的前激活
        ``pre ∈ [0, 1]``（它由自己那个末层隐藏节点以权重 1.0 驱动，而隐藏激活被 clamp 到
        [0,1]）。因此 **``latent[0] = 0`` 的 affine 创世与 ``latent[0] = 1`` 的
        clamped-basis 创世给出逐位相同的预测**（``1 × pre = 0 + pre``，且此区间内 clamp 是恒等）。
        反过来，若 affine 沿用 1.0，创世就把**每一个**通道的预测整体抬到 ``[1, 2]``：
        对 138 个量级约 0.13 的小维是 +1 的系统性偏差，对 10 个量级约 86 的大维仍是严重低估
        —— 而生长每接受一个候选只修**一个**通道。实测后果（T53，`data/t50-f1-affine`
        用旧的 1.0 初值）：``E`` 从 0.877805 涨到 **5.733753**、`E/E_no_change` 从 3.34× 涨到
        **22.28×**。取中性初值之后，换读数**不再改变起点**，F1 就变成纯粹的"拆掉上界"。

        这不是"从数据里学初值"（那会绕过创世是结构先验的纪律），而是"初值必须是该读数的
        中性元"——它只由契约决定，不含任何数据统计量。
        """
        neutral = 0.0 if self.shape.output_readout == READOUT_AFFINE else 1.0
        return [neutral] + [0.0] * (self.shape.hidden_width - 1)

    def _connect_group(
        self, sources: Sequence[str], targets: Sequence[str], *,
        layer: int, evidence_refs: Sequence[str],
    ) -> None:
        """相邻层全连接，权重为按目标节点归一化（``Σ|w| = 1``）的结构权重。

        归一化让每个目标节点的前激活落在 ``[-1, 1]``：正值段被 clamp 保留、
        负值段被 clamp 到 0。于是"哪些节点对当前输入是开着的"随输入变化——
        既有的 clamp 就是这里唯一的非线性，也是有效秩从 1 抬升的来源。
        """
        for target_index, target in enumerate(targets):
            raw = [self._structural_weight(layer, source_index, target_index)
                   for source_index in range(len(sources))]
            total = sum(abs(value) for value in raw)
            if total == 0.0:
                raise ComputeSubgraphError("structural weights must not all be zero")
            for source_index, source in enumerate(sources):
                weight = round(raw[source_index] / total, 6)
                if weight == 0.0:
                    # 权重为 0 的边不参与计算，也不进入图（不制造无用结构）。
                    continue
                self._connect(source, target, weight, evidence_refs)

    def _connect_one_to_one(
        self, sources: Sequence[str], targets: Sequence[str], *,
        evidence_refs: Sequence[str],
    ) -> None:
        """输出层一对一连接：第 k 个输出节点只由第 k 个末层隐藏节点驱动。

        权重取 1.0，因此前激活就是隐藏激活本身，落在 [0,1] 内不会饱和；
        形状校验保证 ``output_channels <= hidden_channels``，每个输出节点都有
        自己的隐藏源。多出的隐藏节点暂时不参与前向，是留给后续生长的结构位。
        """
        for index, target in enumerate(targets):
            if index >= len(sources):
                raise ComputeSubgraphError(
                    "output_channels must not exceed the last hidden layer width")
            self._connect(sources[index], target, 1.0, evidence_refs)

    @staticmethod
    def _structural_weight(layer: int, source_index: int, target_index: int) -> float:
        """确定性**有符号**结构权重：只由层序与下标决定，落在 [-11, 11]。

        无随机源、无壁钟、无设备探测、无数据统计量，也不针对任何具体输入、
        维数或环境。取模余数减去中点使符号在目标节点之间交替，从而让不同的
        目标节点对同一输入做出**方向相反**的响应；若权重全为正，每个节点都
        只是同一输入的加权平均，有效秩必然塌到 1（实测 1.006）。
        """
        mix = (layer * 97 + source_index * 31 + target_index * 17
               + (source_index + 1) * (target_index + 3) * 7) % 23
        return float(mix) - 11.0

    def _validate_shape(self, graph: DigitalNeuronGraph) -> None:
        """校验**活动**拓扑的通道数与配置一致。

        只统计 VERIFIED（活动）节点：RETIRED 节点已经退出前向计算（`active_nodes`
        不含它们），把它们算进通道数会让"替换一个输出节点"被误判成"多了一个输出
        通道"。这个校验要回答的问题是"当前能算的图是不是这个形状"，而不是"历史上
        造过多少个节点"。
        """
        if graph.latent_dim is not None and graph.latent_dim != self.shape.hidden_width:
            raise ComputeSubgraphError(
                f"restored compute graph latent width {graph.latent_dim} does not "
                f"match the configured {self.shape.hidden_width}")
        active = [node for node in graph.nodes if node.lifecycle == "VERIFIED"]
        inputs = [n for n in active if n.node_kind == DN_INPUT_KIND]
        actions = [n for n in active if n.node_kind == DN_ACTION_INPUT_KIND]
        outputs = [n for n in active if n.node_kind == DN_OUTPUT_KIND]
        actual = (len(inputs), len(actions), len(outputs))
        expected = (self.shape.input_channels, self.shape.action_channels,
                    self.shape.output_channels)
        if actual != expected:
            raise ComputeSubgraphError(
                "restored compute graph (input, action, output) channel counts "
                f"{actual} do not match the configured {expected}")


__all__ = [
    "ACTION_CODE_SCHEMA",
    "ACTION_RELATION_PREFIX",
    "COMPUTE_GRAPH_NAME",
    "FORWARD_CONTRACT_NAME",
    "FORWARD_CONTRACT_SCHEMA",
    "OBSERVATION_ENCODINGS_ITEM",
    "OBSERVATION_ONLY_RELATION_ID",
    "OBSERVATION_READOUT_TAG_PREFIX",
    "OUTPUT_READOUT_MODES",
    "READOUT_AFFINE",
    "READOUT_CLAMPED_BASIS",
    "ActionConditionedResult",
    "ComputeSubgraph",
    "ComputeSubgraphError",
    "HIDDEN_KIND",
    "SCHEMA_TAG",
    "SubgraphShape",
    "action_conditioned_forward",
    "action_relation_id",
    "canonical_action_token",
    "compute_graph_path",
    "encode_action",
    "forward_contract_path",
    "is_observation_readout",
]
