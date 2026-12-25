"""Bridge real environment transitions into the one persistent AdaptiveCore.

双预测对比（`DN接入预测路径-现状与分步方案-20260909.md` 第 2 步）

本桥可选地接入一个 DN 计算子图，使**同一次真实转移**同时产出两种预测：

- `AdaptiveCore` 的加性表预测：既有路径，行为完全不变，**仍是假设权威**；
- DN 计算子图的前向预测：**新增的对比源**，只观测、不替换、不参与动作选择。

**动作条件化（T13）**

预测的本质是"给定状态**和动作**预测下一状态"。因此当接入的子图有动作通道时，
本桥走 `ComputeSubgraph.predict_with_action`（观察 + 动作码），动作码由
`ComputeSubgraph.encode_action` 自己生成——本桥不维护任何动作码表，也不把动作名
硬编码成编码。旧形状子图（无动作通道）回落到只读观察的 `predict`，并被如实标注
为 `dn-observation-only`，绝不冒充动作条件化。

**读取路径可追踪（T13）**

`CoreTransitionResult.dn_read_path` 记录这条预测由哪条路径产生：
`dn-action-conditioned` / `dn-observation-only` / `dn-abstain` /
`dn-unavailable` / `dn-not-attached`。弃权与不可用都带诊断字符串，因此"DN 没有
给出预测"是一个被记录的事实，而不是静默的 None。

DN 侧的全部工作发生在 `process` 的最后一步，且只读已算好的 before/after 观察
帧；任何 DN 侧异常（子图未打开、维度不匹配、前向 abstain）都被如实记录到
`CoreTransitionResult.dn_error.diagnostic`，绝不影响既有核心链、P1 账本、
episode 与验证语义。

**ACTION 层事实与验证结论是两个概念（本桥的硬边界）**

归因里 ACTION 层的 `action_confirmed` 以前被绑成 ``verification_status == "VERIFIED"``。
这在真机上把两个不同概念混成了一个：

- **动作是否真的被执行** —— 器官回执 / 派发成功，这是 ACTION 层应有的证据；
- **后果是否被独立验证** —— VERIFIED / FAILED / INCONCLUSIVE，这是 episode 的
  学习信用语义，另有其用。

后果（真机 24/24 实测）：动作被真实派发、画面没有变化时验证只能是 INCONCLUSIVE，
于是 `action_confirmed=False` 恒成立，ACTION 层永远被"支持"，归因只能是 ACTION 或
UNRESOLVED，"预测会有变化、实际没有变化"永远进不了以 PREDICTION 为前提的学习路径。

因此 `process` 现在要求调用方**显式**给出 `action_executed`（严格 bool，语义就是
"这次动作真的被派发执行了"），ACTION 层 flag 只吃这个事实；`verification_status`
继续被接收（episode 组装 / 验证事件 / 调用方自己的语义都用它），但**不再**参与
任何归因判定。调用方拿不到该事实时必须**失败闭合**：要么如实传 `False`
（"未证实已执行"）并把原因写进自己的事件，要么——只有当它是明确的历史/诊断 replay
路径、手里根本没有本进程的派发回执时——显式声明 `historical_action_fact=True`，
此时按文档化的旧语义（`verification_status == "VERIFIED"`）取值。缺参、非严格 bool、
两个来源同时给出，都在**任何核心写入之前**被拒绝。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

from xiaomeng.environments.screen_contracts import FramePacket
from xiaomeng.learning.adaptive_core import (
    AdaptiveCore,
    AttributionCase,
    ErrorField,
    ObservationFrame,
    ObservationQuality,
    SourceScope,
)
from xiaomeng.learning.hypothesis_competition import (
    DN_HYPOTHESIS_ID,
    DN_HYPOTHESIS_RELATION_KIND,
    DNHypothesisBinding,
)
from xiaomeng.modalities.vision.observation_encoding import (
    DEFAULT_ANALYSIS_SIDE,
    encode_visual_observation,
)
from xiaomeng.neural.compute_subgraph import ComputeSubgraph
from xiaomeng.neural.action_parameters import ACTION_ENCODING_DECLARED_SCHEMA
from xiaomeng.neural.dual_prediction import (
    DN_INPUT_DIMENSIONS,
    DNErrorField,
    DN_RELATION_ID,
    dn_abstain_field,
    dn_error_field,
    dn_input_vector,
    dn_scale_comparison,
)
from xiaomeng.runtime.observation_encoding import (
    ObservationEncoder,
    payload_view_from_frame,
    validate_encoded_observation,
)

# DN 读取路径的身份标签：每一次预测都必须能被归到其中一条路径。
# - ACTION_CONDITIONED：DN 用"观察 + 动作码"前向算出预测（生产主链的目标路径）；
# - OBSERVATION_ONLY：DN 只用观察前向（旧形状子图，无动作通道）；
# - ABSTAIN：DN 被接入但如实弃权（不编造预测）；
# - UNAVAILABLE：DN 侧出错（未打开、维度不符等），已降级并如实记录；
# - NOT_ATTACHED：没有接入 DN 计算子图，加性表是唯一预测源。
DN_PATH_ACTION_CONDITIONED = "dn-action-conditioned"
DN_PATH_OBSERVATION_ONLY = "dn-observation-only"
DN_PATH_ABSTAIN = "dn-abstain"
DN_PATH_UNAVAILABLE = "dn-unavailable"
DN_PATH_NOT_ATTACHED = "dn-not-attached"
# 上游没有可比较的转移（例如没有可用的动作后观察）时，既有核心链与 DN 都没有
# 被结算——这必须被记录为"未咨询"，而不是伪装成 DN 弃权或 DN 预测。
DN_PATH_NOT_CONSULTED = "dn-not-consulted"
DN_READ_PATHS = (DN_PATH_ACTION_CONDITIONED, DN_PATH_OBSERVATION_ONLY,
                 DN_PATH_ABSTAIN, DN_PATH_UNAVAILABLE, DN_PATH_NOT_ATTACHED,
                 DN_PATH_NOT_CONSULTED)
_ABSTAINING_PATHS = (DN_PATH_ABSTAIN, DN_PATH_UNAVAILABLE, DN_PATH_NOT_ATTACHED,
                     DN_PATH_NOT_CONSULTED)

# 独立验证结论的封闭域。ACTION 层归因不再读它（见模块 docstring），它仍然是一个
# 被声明的输入：域外的值说明调用方弄错了语义，必须被拒绝而不是被静默忽略。
VERIFICATION_STATUSES = ("VERIFIED", "FAILED", "INCONCLUSIVE")

# §X 只读 span 的相位名：**桥内部**两处前向（DN 对比前向 / 假设竞争探针前向）在
# `forward_lock`（生产侧 = `_dn_graph_lock`，与后台生长线程、检查点线程共用）上的
# **加锁等待**与**持锁时长**。为什么必须有这两条：§R 把闭环节奏的账压到
# `settle.process_transition` 内部还剩 **1400.7 ms/周期**未归因（占 settle 72%），
# 而同相位后台生长 `growth.graph_lock_hold = 1871.0 ms/周期`——"闭环节奏撞上后台
# 生长持图锁"是一个形状假设，桥里那两次取锁**今天一个样本都没有**，无法定性。
# 只读：observer 缺省为 None 时**连时钟都不读**，互斥语义与真锁逐位相同。
CORE_BRIDGE_FORWARD_LOCK_WAIT = "core_bridge.forward_lock_wait"
CORE_BRIDGE_FORWARD_LOCK_HOLD = "core_bridge.forward_lock_hold"


def _note_lock_span(observer: Callable[[str, float], Any] | None, name: str,
                    started: float | None) -> None:
    """§X 只读 span：把一段 `perf_counter` 差值交给宿主计时器（**绝不抛**）。

    `observer is None`（缺省：单元测试桩、回放探针、恢复重建）时调用方连
    `perf_counter` 都不读（`started is None`），这里直接返回 ⇒ 缺省路径逐位不变。
    回调抛异常被吞掉：观测绝不允许改变被观测的转移结算。
    """
    if observer is None or started is None:
        return
    try:
        observer(name, time.perf_counter() - started)
    except Exception:  # noqa: BLE001 - 观测本身绝不改变任何行为
        return


@dataclass(frozen=True)
class DNReadPath:
    """一次转移的 DN 读取路径记录（可追踪，供既有事件/账本引用）。

    它只记录"这条预测是怎么来的"，不携带任何 DN 预测数值，也不构成第二套账本：
    调用方把它写进**既有**事件负载即可。
    """

    prediction_id: str
    path: str
    diagnostic: str | None = None
    relation_id: str | None = None
    action_token: str | None = None
    output_node_ids: tuple[str, ...] = ()
    action_node_ids: tuple[str, ...] = ()
    graph_revision: int | None = None
    # 本次转移的"观察量级 vs DN 输出量级"事实（`dual_prediction.dn_scale_comparison`）：
    # 可比与否因此是**记录在案的**事实，而不是事后反推。未计算时为 None。
    scale_comparison: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.prediction_id, str) or not self.prediction_id.strip():
            raise ValueError("prediction_id must be a non-empty string")
        if self.path not in DN_READ_PATHS:
            raise ValueError(f"unsupported dn read path: {self.path}")
        if self.path in _ABSTAINING_PATHS:
            # 弃权/不可用必须带原因：静默的 None 不是可审计的弃权。
            if not isinstance(self.diagnostic, str) or not self.diagnostic.strip():
                raise ValueError("an abstaining dn read path requires a diagnostic")
        for name in ("relation_id", "action_token"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string or None")
        if self.graph_revision is not None:
            if isinstance(self.graph_revision, bool) or not isinstance(self.graph_revision, int):
                raise ValueError("graph_revision must be an integer or None")
        for name in ("output_node_ids", "action_node_ids"):
            values = tuple(getattr(self, name))
            if any(not isinstance(item, str) or not item for item in values):
                raise ValueError(f"{name} must contain non-empty strings")
            object.__setattr__(self, name, values)
        if self.scale_comparison is not None:
            if not isinstance(self.scale_comparison, Mapping):
                raise ValueError("scale_comparison must be a mapping or None")
            frozen: dict[str, Any] = {}
            for key, value in self.scale_comparison.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("scale_comparison keys must be non-empty strings")
                if value is None or isinstance(value, (str, bool)):
                    frozen[key] = value
                elif isinstance(value, int):
                    frozen[key] = int(value)
                elif isinstance(value, float):
                    if not math.isfinite(value):
                        raise ValueError("scale_comparison values must be finite")
                    frozen[key] = value
                elif isinstance(value, (list, tuple)):
                    frozen[key] = tuple(value)
                else:
                    raise ValueError(
                        "scale_comparison values must be scalars or sequences, "
                        f"got {type(value).__name__}")
            object.__setattr__(self, "scale_comparison",
                               MappingProxyType(frozen))

    @property
    def dn_computed(self) -> bool:
        """这条预测是否真的由 DN 计算得出（而不是弃权/未接入）。"""
        return self.path in (DN_PATH_ACTION_CONDITIONED, DN_PATH_OBSERVATION_ONLY)

    def as_record(self) -> dict[str, object]:
        """紧凑的审计记录：只留路径身份与计数，不把上百个节点 id 写进账本。"""
        return {
            "prediction_id": self.prediction_id,
            "path": self.path,
            "diagnostic": self.diagnostic,
            "relation_id": self.relation_id,
            "action_token": self.action_token,
            "output_dims": len(self.output_node_ids),
            "action_channels": len(self.action_node_ids),
            "graph_revision": self.graph_revision,
            "dn_computed": self.dn_computed,
            # 这条预测两侧的量级事实（可比性一眼可诊断）；没算时为 None。
            "scale_comparison": (None if self.scale_comparison is None
                                 else dict(self.scale_comparison)),
        }


@dataclass(frozen=True)
class CoreCompetitionRecord:
    """一次真实转移上的假设竞争结算记录（T16，可追踪、可审计）。

    它只记录"这一次竞争是怎么结算的"：每个成员**自己**的残差（平均绝对残差）、
    似然、样本数，后验与 belief 的变化，以及**本次预测由哪个成员给出**。
    它不构成第二套账本：调用方把它写进**既有**事件负载即可。
    """

    probe_id: str
    prediction_id: str
    status: str
    action: int
    chosen_member_id: str | None
    prediction_source: str
    posterior_beliefs: dict[str, float]
    belief_changes: dict[str, float]
    member_stats: dict[str, dict[str, Any]]
    prior_beliefs: dict[str, float] = field(default_factory=dict)
    unresolved_reason: str | None = None
    diagnostics: dict[str, str] = field(default_factory=dict)

    def as_record(self) -> dict[str, object]:
        """紧凑审计记录：不含任何可学习参数，只有证据与结论。"""
        return {
            "probe_id": self.probe_id,
            "prediction_id": self.prediction_id,
            "status": self.status,
            "action": self.action,
            "chosen_member_id": self.chosen_member_id,
            "prediction_source": self.prediction_source,
            "prior_beliefs": dict(self.prior_beliefs),
            "posterior_beliefs": dict(self.posterior_beliefs),
            "belief_changes": dict(self.belief_changes),
            "member_stats": {hid: dict(item)
                             for hid, item in self.member_stats.items()},
            "unresolved_reason": self.unresolved_reason,
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(frozen=True)
class CoreTransitionResult:
    """The core-side evidence generated for one real transition.

    ``dn_prediction`` / ``dn_error`` 是**新增字段并带默认值**：未接入 DN 计算
    子图时它们恒为 None，既有字段与既有语义逐位不变。
    ``dn_read_path`` 记录这条预测由哪条路径产生（DN 计算 / DN 弃权 / 既有路径），
    同样带默认值 None，不影响既有构造方式。
    ``competition`` 记录这一次转移的假设竞争结算（T16）；未结算时为 None。
    """

    prediction_id: str
    before: ObservationFrame
    after: ObservationFrame
    error: ErrorField
    attribution: AttributionCase
    # -- 双预测对比（可选观测源；None 表示未接入） ------------------------------
    dn_prediction: tuple[float, ...] | None = None
    dn_error: DNErrorField | None = None
    dn_read_path: DNReadPath | None = None
    # -- 假设竞争结算（T16；None 表示本次未结算） --------------------------------
    competition: CoreCompetitionRecord | None = None


def dn_not_consulted_path(prediction_id: str, *, diagnostic: str) -> DNReadPath:
    """上游没有可比较转移时的读取路径记录（未咨询，不是弃权也不是预测）。"""
    return DNReadPath(prediction_id=prediction_id, path=DN_PATH_NOT_CONSULTED,
                      diagnostic=diagnostic)


class AdaptiveCoreTransitionBridge:
    """Feed observed/action/verified transitions through one subject core.

    The bridge contains no policy or synthetic state. It only encodes the two
    captured frames, issues the core prediction, and aligns the real after
    frame. Context switching is explicit and guarded by ``AdaptiveCore``;
    ledger/event references remain attached to both observations.
    """

    def __init__(self, core: AdaptiveCore, *, stream_id: str = "snake-production",
                 environment_id: str = "desktop",
                 action_domain: tuple[str, ...] | None = None,
                 dn_subgraph: ComputeSubgraph | None = None,
                 forward_lock: Any | None = None,
                 observation_encoder: ObservationEncoder | None = None,
                 observation_encoding: Any | None = None,
                 observation_dimensions: tuple[str, ...] | None = None,
                 action_keys: tuple[str, ...] | None = None,
                 action_intents: Mapping[str, Any] | None = None,
                 phase_observer: Callable[[str, float], Any] | None = None) -> None:
        if not isinstance(core, AdaptiveCore):
            raise TypeError("core must be an AdaptiveCore")
        if not stream_id.strip() or not environment_id.strip():
            raise ValueError("stream_id and environment_id cannot be empty")
        self.core = core
        self.stream_id = stream_id
        self.environment_id = environment_id
        domain = action_domain or ("up", "down", "left", "right")
        if not domain or any(not isinstance(item, str) or not item.strip() for item in domain):
            raise ValueError("action_domain must contain non-empty action names")
        if len(set(domain)) != len(domain):
            raise ValueError("action_domain cannot contain duplicate action names")
        self.action_domain = tuple(domain)
        # 声明的参数级动作身份键（缺省 None = 按动作类型序号，行为逐位不变）。
        # 它同时决定：DN 成员的 `action_effect` 键、`predict` 的动作引用，因此
        # "假设集成员共享同一动作域"这条硬校验在这里天然成立。
        if action_keys is not None:
            keys = tuple(str(key) for key in action_keys)
            if not keys or len(set(keys)) != len(keys):
                raise ValueError("action_keys must be non-empty and unique")
            for key in keys:
                if not (key.startswith("p:") and len(key) == 66
                        and all(char in "0123456789abcdef" for char in key[2:])):
                    raise ValueError(
                        "action_keys must be canonical declared parameter "
                        "identities 'p:<64 lowercase hex>'")
        self._declared_action_keys = action_keys
        # 声明的身份 → (动作类型, 参数)：绑定用它把主体的动作身份翻回自己的动作码。
        self._declared_action_intents = (None if action_intents is None
                                         else dict(action_intents))
        # 声明式观察编码（缺省 = 内置视觉编码，行为逐位不变）。编码器由环境适配器
        # 登记、按描述符声明解析后注入；`observation_encoding` 是它自己的声明，
        # 用于逐项校验编码器输出（缺维/多维/越界一律拒绝）。
        if observation_encoder is not None and not callable(observation_encoder):
            raise TypeError("observation_encoder must be callable or None")
        self.observation_encoder: ObservationEncoder | None = observation_encoder
        self.observation_encoding = observation_encoding
        names = (tuple(observation_dimensions)
                 if observation_dimensions is not None
                 else tuple(DN_INPUT_DIMENSIONS))
        if not names or any(not isinstance(name, str) or not name.strip()
                            for name in names):
            raise ValueError("observation_dimensions must contain non-empty names")
        if len(set(names)) != len(names):
            raise ValueError("observation_dimensions cannot contain duplicates")
        if observation_encoding is not None and names != tuple(
                observation_encoding.dimension_names):
            raise ValueError(
                "observation_dimensions must equal the declared encoding dimension "
                "names element by element")
        self.observation_dimensions = names
        # 读取互斥（可选）：当有后台线程会**提交结构变异**时（T14 误差驱动生长），
        # 一次前向必须与它互斥，否则可能读到"节点集已换、边集未换"的中间状态。
        # 未提供时行为与之前逐位相同（单线程场景）。
        self.forward_lock = forward_lock
        # §X 只读分相计时（缺省 None ⇒ 一行新语义都不带）：把上面那把锁上的
        # "等锁/持锁"时长报给宿主。它**不参与**任何判定，也不改变互斥/超时行为。
        if phase_observer is not None and not callable(phase_observer):
            raise TypeError("phase_observer must be callable or None")
        self._phase_observer = phase_observer
        self.dn_subgraph: ComputeSubgraph | None = None
        # DN 作为假设成员的成员 id（未登记时为 None）。
        self.dn_hypothesis_id: str | None = None
        self.attach_dn_subgraph(dn_subgraph)

    def attach_dn_subgraph(self, subgraph: ComputeSubgraph | None) -> None:
        """接入或摘除 DN 对比源。

        该调用只改变"是否记录 DN 预测"，不触碰核心、不改变动作域、不写账本。
        传 None 即回到未接入状态（行为与接入前逐位相同）。
        """
        if subgraph is not None and not isinstance(subgraph, ComputeSubgraph):
            raise TypeError("dn_subgraph must be a ComputeSubgraph or None")
        self.dn_subgraph = subgraph

    def process(
        self,
        before_frame: FramePacket,
        after_frame: FramePacket,
        *,
        action: str,
        prediction_id: str,
        before_event_ref: str,
        before_event_sha256: str,
        after_event_ref: str,
        after_event_sha256: str,
        verification_status: str,
        action_executed: bool | None = None,
        historical_action_fact: bool = False,
        action_type: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        action_key: str | None = None,
    ) -> CoreTransitionResult:
        """Settle one real transition into the subject core.

        ``action_executed`` is the **explicit ACTION-layer fact**: "this action
        was really dispatched and accepted by the organ".  It is the only value
        that may support or exclude the ACTION attribution layer.  It must be a
        strict ``bool``; ``None`` (the caller cannot prove execution, e.g. no
        organ receipt) fails closed with ``ValueError`` before any core write —
        callers without such a fact must pass ``False`` and record why, or
        honour ``historical_action_fact`` below.

        ``historical_action_fact=True`` is the **only** documented exception and
        exists for historical/diagnostic replay paths (a replay of an
        already-settled episode reads archived before/after frames in a process
        that never dispatched anything, so it holds no receipt).  In that mode
        ``action_executed`` must stay ``None`` and the historical, pre-fix
        semantics are kept **verbatim** (``verification_status == "VERIFIED"``
        is used as the ACTION-layer fact).  It is an explicit, auditable
        declaration, never a default: omitting the fact without it raises.

        ``verification_status`` is still received and validated against
        :data:`VERIFICATION_STATUSES` (the independent consequence verdict that
        episode assembly and verification events own), but it is **never** used
        as the ACTION-layer flag.
        """
        action_fact = self._action_layer_fact(
            verification_status=verification_status,
            action_executed=action_executed,
            historical_action_fact=historical_action_fact)
        if not isinstance(before_frame, FramePacket) or not isinstance(after_frame, FramePacket):
            raise TypeError("bridge frames must be FramePacket instances")
        action_name = getattr(action, "value", action)
        if not isinstance(action_name, str) or action_name not in self.action_domain:
            raise ValueError("action is outside the attached action domain")
        if not prediction_id.strip():
            raise ValueError("prediction_id cannot be empty")
        # 核心动作引用：**声明的参数级身份**（`p:<64 位小写十六进制>`）优先，否则
        # 退回动作类型序号（旧路径逐位不变）。单动作类型、多参数值的环境里，序号
        # 无法区分"这次发的是哪个符号"，修正也就没有可打的目标。
        core_action_ref: int | str = self.action_domain.index(action_name)
        if action_key is not None:
            if not (isinstance(action_key, str) and action_key.startswith("p:")
                    and len(action_key) == 66
                    and all(char in "0123456789abcdef" for char in action_key[2:])):
                raise ValueError(
                    "action_key must be a canonical declared parameter identity "
                    "'p:<64 lowercase hex>'")
            core_action_ref = action_key
        bound_action_type = (str(action_type) if isinstance(action_type, str)
                             and action_type.strip() else action_name)
        bound_parameters = dict(parameters) if isinstance(parameters, Mapping) else {}
        before = self._observation(before_frame, before_event_ref, before_event_sha256)
        current = self.core.read_state()
        # The previous transition's after frame is already the current state;
        # never submit that same captured frame twice.
        current_source = None
        if current is not None and current.stream_id == self.stream_id \
                and current.environment_id == self.environment_id:
            current_source = next(
                (frame for frame in self.core.read_frame()
                 if frame.stream_id == self.stream_id
                 and frame.environment_id == self.environment_id
                 and frame.time_index == current.time_index),
                None,
            )
        if current is not None and current.stream_id == self.stream_id \
                and current.environment_id == self.environment_id \
                and current_source is not None \
                and current_source.frame_id.endswith(f":{before_frame.frame_id}"):
            existing = current_source
            before = ObservationFrame(
                frame_id=existing.frame_id, stream_id=before.stream_id,
                time_index=current.time_index, environment_id=before.environment_id,
                values=current.values, quality=before.quality, source_scope=before.source_scope,
                ledger_event_ref=before.ledger_event_ref,
                ledger_event_sha256=before.ledger_event_sha256)
        else:
            self.core.observe_context(before)
        core_prediction_id = f"{self.stream_id}:{prediction_id}"
        self.core.predict(
            core_action_ref, frame_id=before.frame_id,
            # DN 成员的动作码来自**完整意图**（类型+参数）；只给动作键它无法生成码，
            # 只能弃权（实测：身份键启用后 member report 变空）。
            action_type=bound_action_type, parameters=bound_parameters,
            prediction_id=core_prediction_id,
            ledger_event_ref=before_event_ref,
            ledger_event_sha256=before_event_sha256,
        )
        after = self._observation(after_frame, after_event_ref, after_event_sha256)
        self.core.observe_context(after)
        error = self.core.compute_error(core_prediction_id, after)
        disagreement = any(
            cell.alignment.value == "ALIGNED" and abs(float(cell.absolute_residual or 0.0)) > 1e-9
            for cell in error.cells
        )
        attribution = self.core.attribute(
            core_prediction_id,
            error,
            {
                "observation_quality": ObservationQuality.COMPLETE.value,
                "representation_consistent": True,
                "prediction_disagreement": disagreement,
                # ACTION 层只吃"动作真的被执行"这一个事实；验证结论另有其用，
                # 绝不在这里冒充 Action 层的证据（见模块 docstring）。
                "action_confirmed": action_fact,
                "evidence_refs": (after_event_ref,),
            },
        )
        # DN 对比源在既有链全部结束之后才计算：未接入时两个字段恒为 None。
        dn_prediction, dn_error, dn_path = self._dn_comparison(
            before, after, core_prediction_id, action_name,
            bound_action_type, bound_parameters)
        # 假设竞争：用**这一次真实转移的真实对齐观测**结算一次竞争（T16）。
        # 放在 DN 对比之后，因为它要读 DN 成员的前向（同一次转移只算一次）。
        competition = self._competition(
            core_prediction_id, action_name, core_action_ref,
            after, after_event_ref, after_event_sha256,
            # 空映射不是"意图"：声明参数编码下把它当意图传下去，DN 会因缺参弃权。
            action_type=(bound_action_type if bound_parameters else None),
            parameters=(bound_parameters or None))
        return CoreTransitionResult(
            prediction_id=core_prediction_id,
            before=before,
            after=after,
            error=error,
            attribution=attribution,
            dn_prediction=dn_prediction,
            dn_error=dn_error,
            dn_read_path=dn_path,
            competition=competition,
        )

    @staticmethod
    def _action_layer_fact(
        *,
        verification_status: str,
        action_executed: bool | None,
        historical_action_fact: bool,
    ) -> bool:
        """Resolve the ACTION-layer fact, fail closed (see :meth:`process`).

        The value returned here is the only thing that reaches
        ``AdaptiveCore.attribute`` as ``action_confirmed``.  Three rules, in
        order, and nothing else:

        1. ``historical_action_fact`` must be a strict bool.  When it is
           ``True`` the caller declares itself a historical/diagnostic replay
           with no dispatch receipt available; the historical pre-fix semantics
           are kept **verbatim** and ``action_executed`` must stay unset;
        2. otherwise ``action_executed`` is required and must be a strict bool.
           A missing (``None``) or non-bool value fails closed instead of
           silently re-using the verification status;
        3. ``verification_status`` is validated against its closed domain in
           every case (it stays a received, audited input), but it never
           decides the ACTION layer.
        """
        if historical_action_fact is not True and historical_action_fact is not False:
            raise TypeError("historical_action_fact must be a strict bool")
        status = (verification_status.strip().upper()
                  if isinstance(verification_status, str) else None)
        if status not in VERIFICATION_STATUSES:
            raise ValueError(
                "verification_status must be one of "
                f"{list(VERIFICATION_STATUSES)}; got {verification_status!r}. The "
                "verification verdict is a separate fact from the ACTION-layer "
                "dispatch fact and must be stated honestly.")
        if historical_action_fact:
            if action_executed is not None:
                raise ValueError(
                    "historical_action_fact=True declares a historical/diagnostic "
                    "replay that holds no dispatch receipt; action_executed must "
                    "stay unset rather than be combined with it")
            # 文档化的历史/诊断路径：保留修复前的语义（验证结论当 ACTION 事实）。
            return status == "VERIFIED"
        if action_executed is None:
            raise ValueError(
                "action_executed is required: the ACTION attribution layer must be "
                "settled from the real dispatch fact (organ receipt / dispatch "
                "acceptance), not from the verification status. Pass False and record "
                "why when a path cannot obtain a receipt; only an explicit "
                "historical/diagnostic replay may pass historical_action_fact=True.")
        if action_executed is not True and action_executed is not False:
            raise TypeError(
                "action_executed must be a strict bool (the dispatch fact); "
                f"got {action_executed!r}")
        return action_executed

    # -- DN as a hypothesis member (T16) --------------------------------------------
    def attach_dn_hypothesis(self, subgraph: ComputeSubgraph | None) -> str | None:
        """把计算子图登记为假设集合的**一个成员**并返回它的成员 id。

        预测由 `ComputeSubgraph.predict_with_action` 给出（参数留在 DN 里，不复制到
        假设对象），belief 由 `AdaptiveCore.settle_probe` 的同一条似然规则更新。
        传 None 即把该成员摘除，回到"只有加性表成员"的状态。
        """
        if subgraph is None:
            try:
                self.core.detach_dn_hypothesis(DN_HYPOTHESIS_ID)
            except Exception:  # noqa: BLE001 - 未登记过就无需摘除
                return None
            self.dn_hypothesis_id = None
            return None
        binding = DNHypothesisBinding(
            subgraph, self.action_domain, dimensions=self.observation_dimensions,
            action_keys=self._declared_action_keys,
            action_intents=self._declared_action_intents)
        try:
            self.core.detach_dn_hypothesis(DN_HYPOTHESIS_ID)
        except Exception:  # noqa: BLE001 - 首次登记时该成员还不存在
            pass
        self.core.attach_dn_hypothesis(binding, hypothesis_id=DN_HYPOTHESIS_ID)
        self.dn_hypothesis_id = DN_HYPOTHESIS_ID
        return DN_HYPOTHESIS_ID

    # 假设竞争默认开启；置 False 只用于离线代价对照（不改变任何判定语义）。
    competition_enabled = True

    def _competition(self, prediction_id: str, action_name: str,
                     action_index: int | str,
                     after: ObservationFrame, after_event_ref: str,
                     after_event_sha256: str, *,
                     action_type: str | None = None,
                     parameters: Mapping[str, Any] | None = None,
                     ) -> CoreCompetitionRecord | None:
        """用真实对齐观测结算一次竞争；任何异常都如实降级为 None。

        为什么用**真实动作**而不是"区分度最大的动作"：只有真实动作的观测是主体
        真的经历过的后果，竞争才是被真实证据结算的，而不是被计划结算的。探针
        仍然要过 `propose_probe` 的区分度校验（成员预测相同则如实拒绝）。
        """
        if not self.competition_enabled:
            return None
        try:
            if self.core.read_hypotheses() is None:
                return None
            # 与生长线程互斥：DN 成员的预测来自拓扑前向，若生长线程正在换图，
            # 一次前向可能读到"节点集已换、边集未换"的中间状态。
            if self.forward_lock is None:
                plan = self.core.propose_probe(
                    prediction_id, action=action_index,
                    action_type=action_type, parameters=parameters)
                settled = self.core.settle_probe(
                    plan.probe_id, after, after_event_ref, after_event_sha256)
            else:
                # §X 只读 span：这次取锁等了多久、持有多久（互斥语义逐位相同）。
                _wait_started = (time.perf_counter() if self._phase_observer
                                 else None)
                with self.forward_lock:
                    _note_lock_span(self._phase_observer,
                                    CORE_BRIDGE_FORWARD_LOCK_WAIT, _wait_started)
                    _hold_started = (time.perf_counter() if self._phase_observer
                                     else None)
                    plan = self.core.propose_probe(
                        prediction_id, action=action_index,
                        action_type=action_type, parameters=parameters)
                    settled = self.core.settle_probe(
                        plan.probe_id, after, after_event_ref, after_event_sha256)
                    _note_lock_span(self._phase_observer,
                                    CORE_BRIDGE_FORWARD_LOCK_HOLD, _hold_started)
        except Exception:  # noqa: BLE001 - 竞争失败绝不影响既有链
            return None
        hypotheses = self.core.read_hypotheses()
        beliefs = dict(hypotheses.beliefs) if hypotheses is not None else {}
        member_stats: dict[str, dict[str, Any]] = {}
        samples = settled.residual_samples or {}
        likelihoods = settled.likelihoods or {}
        for hyp_id in settled.hypothesis_ids:
            predicted = settled.predicted_outcomes_by_hypothesis.get(hyp_id) or {}
            dims = [dim for dim in predicted if dim in after.values]
            residuals = [abs(float(after.values[dim]) - float(predicted[dim]))
                         for dim in dims]
            member_stats[hyp_id] = {
                "mean_absolute_residual": (None if not residuals
                                           else sum(residuals) / len(residuals)),
                "residual_dimensions": len(residuals),
                "total_absolute_residual": (None if not residuals
                                            else sum(residuals)),
                "residual_samples": samples.get(hyp_id),
                "log_likelihood": likelihoods.get(hyp_id),
                "belief": beliefs.get(hyp_id),
                "prior_belief": settled.prior_beliefs.get(hyp_id),
                "relation_kind": (
                    None if hypotheses is None or hypotheses.member(hyp_id) is None
                    else hypotheses.member(hyp_id).relation_kind),
            }
        changes = {
            hyp_id: (beliefs.get(hyp_id, 0.0)
                     - float(settled.prior_beliefs.get(hyp_id, 0.0)))
            for hyp_id in settled.hypothesis_ids}
        record = self.core.read_prediction(prediction_id)
        chosen = None if record is None else record.chosen_hypothesis_id
        if chosen is None:
            source = "none"
        elif chosen == DN_HYPOTHESIS_ID:
            source = "dn-compute-subgraph"
        elif chosen in member_stats and member_stats[chosen].get("relation_kind") == \
                DN_HYPOTHESIS_RELATION_KIND:
            source = "dn-compute-subgraph"
        else:
            source = "additive-table"
        diagnostics = {"action_token": action_name}
        subgraph = self.dn_subgraph
        if (subgraph is not None
                and getattr(subgraph.shape, "action_encoding", None)
                == ACTION_ENCODING_DECLARED_SCHEMA
                and parameters is None):
            # 只有在**没有**绑定参数时，显式参数编码下的 DN 成员才真的弃权。
            # 带上了完整意图就把预测交给参数条件前向，因此不再写这条诊断——
            # 否则会说出与事实不符的话（"没有绑定参数"）。
            # 探针/候选评分按**动作序号**结算，序号上没有绑定参数；显式参数编码下
            # DN 成员因此如实弃权。这里把原因写进竞争记录，明确声明本次竞争**没有**
            # 完成参数级预测，绝不把候选评分冒充成参数级后果预测。
            diagnostics["dn_parameter_conditioning"] = (
                "probes/candidate scoring are action-ordinal only with no bound "
                "parameters; the DN member abstained instead of fabricating a "
                "parameter code, so this competition round makes no parameter-level "
                "DN prediction claim")
        return CoreCompetitionRecord(
            probe_id=settled.probe_id,
            prediction_id=prediction_id,
            status=settled.status.value,
            action=action_index,
            chosen_member_id=chosen,
            prediction_source=source,
            prior_beliefs=dict(settled.prior_beliefs),
            posterior_beliefs=beliefs,
            belief_changes=changes,
            member_stats=member_stats,
            unresolved_reason=settled.unresolved_reason,
            diagnostics=diagnostics,
        )

    def _dn_comparison(
        self,
        before: ObservationFrame,
        after: ObservationFrame,
        prediction_id: str,
        action_name: str,
        action_type: str,
        parameters: Mapping[str, Any],
    ) -> tuple[tuple[float, ...] | None, DNErrorField | None, DNReadPath]:
        """为同一次转移产出 DN 侧预测与误差（只读、不写任何状态）。

        位置刻意放在 `process` 的最末尾：所有既有核心调用（observe_context /
        predict / compute_error / attribute）都已结束，DN 侧既不可能插入也不可能
        打断它们，因此"既有路径逐位不变"是结构性的，而不是靠小心翼翼维持的。

        读取路径（`DNReadPath`）是**动作条件化优先**的：

        1. 子图有动作通道（``action_channels >= 1``）→ 动作条件化前向。编码合同
           由子图自己声明：内容哈希合同用 `predict_with_action`；**显式参数编码**
           合同用 `predict_with_parameters`（观察 + 完整参数意图），绝不用动作名
           回退成内容哈希；
        2. 子图是旧形状（无动作通道）→ 回落到只读观察的 `predict`，并如实标注
           路径为 ``dn-observation-only``（绝不冒充动作条件化）；
        3. 未接入 → ``dn-not-attached``；弃权 → ``dn-abstain``；异常 → 
           ``dn-unavailable``，三者都带诊断字符串。
        """
        if self.dn_subgraph is None:
            return None, None, DNReadPath(
                prediction_id=prediction_id, path=DN_PATH_NOT_ATTACHED,
                diagnostic=("dn-not-attached: no compute subgraph is attached to this "
                            "bridge; the AdaptiveCore additive table remains the only "
                            "prediction source"),
            )
        if self.forward_lock is None:
            return self._dn_forward(before, after, prediction_id, action_name,
                                    action_type, parameters)
        # §X 只读 span：DN 前向这次取图锁等了多久、持有多久（互斥语义逐位相同）。
        _wait_started = time.perf_counter() if self._phase_observer else None
        with self.forward_lock:
            _note_lock_span(self._phase_observer,
                            CORE_BRIDGE_FORWARD_LOCK_WAIT, _wait_started)
            _hold_started = time.perf_counter() if self._phase_observer else None
            result = self._dn_forward(before, after, prediction_id, action_name,
                                      action_type, parameters)
            _note_lock_span(self._phase_observer,
                            CORE_BRIDGE_FORWARD_LOCK_HOLD, _hold_started)
            return result

    def _dn_forward(
        self,
        before: ObservationFrame,
        after: ObservationFrame,
        prediction_id: str,
        action_name: str,
        action_type: str,
        parameters: Mapping[str, Any],
    ) -> tuple[tuple[float, ...] | None, DNErrorField | None, DNReadPath]:
        try:
            inputs = dn_input_vector(
                before.values, self.dn_subgraph.shape.input_dim,
                dimensions=self.observation_dimensions)
            if self.dn_subgraph.shape.action_channels >= 1:
                if self.dn_subgraph.shape.action_encoding == \
                        ACTION_ENCODING_DECLARED_SCHEMA:
                    result = self.dn_subgraph.predict_with_parameters(
                        inputs, action_type, parameters)
                else:
                    result = self.dn_subgraph.predict_with_action(inputs, action_name)
                if result is None:
                    return None, dn_abstain_field(
                        prediction_id=prediction_id,
                        diagnostic=("dn-abstain: action-conditioned forward returned no "
                                    "honest prediction for this observation (action "
                                    f"channel cannot reach any output node): "
                                    f"action={action_name!r}"),
                    ), DNReadPath(
                        prediction_id=prediction_id, path=DN_PATH_ABSTAIN,
                        diagnostic=("dn-abstain: action-conditioned forward returned no "
                                    "honest prediction for this observation"),
                        action_token=action_name,
                        graph_revision=self.dn_subgraph.graph.revision,
                    )
                field = dn_error_field(
                    prediction_id=prediction_id,
                    prediction=result.prediction,
                    observed_values=after.values,
                    time_index=after.time_index,
                    environment_id=after.environment_id,
                    relation_id=result.relation_id,
                    # 误差场必须按**这条通道自己声明的**维序对齐（声明了观察编码
                    # 的身体其观察不是 148 个视觉维名；用缺省值会直接判成
                    # "observation is missing 148 canonical dimensions"）。
                    dimensions=self.observation_dimensions,
                )
                return tuple(result.prediction), field, DNReadPath(
                    prediction_id=prediction_id, path=DN_PATH_ACTION_CONDITIONED,
                    relation_id=result.relation_id, action_token=result.action_token,
                    output_node_ids=result.output_node_ids,
                    action_node_ids=result.action_node_ids,
                    graph_revision=self.dn_subgraph.graph.revision,
                    scale_comparison=dn_scale_comparison(field),
                )
            # 旧形状子图（无动作通道）：只读观察前向，如实标注为观察-only。
            legacy = self.dn_subgraph.predict(inputs)
            if legacy is None:
                return None, dn_abstain_field(
                    prediction_id=prediction_id,
                    diagnostic=("dn-abstain: compute subgraph returned no honest "
                                "prediction for this observation"),
                ), DNReadPath(
                    prediction_id=prediction_id, path=DN_PATH_ABSTAIN,
                    diagnostic=("dn-abstain: compute subgraph returned no honest "
                                "prediction for this observation"),
                    relation_id=DN_RELATION_ID,
                    graph_revision=self.dn_subgraph.graph.revision,
                )
            field = dn_error_field(
                prediction_id=prediction_id,
                prediction=legacy.prediction,
                observed_values=after.values,
                time_index=after.time_index,
                environment_id=after.environment_id,
                dimensions=self.observation_dimensions,
            )
            return tuple(legacy.prediction), field, DNReadPath(
                prediction_id=prediction_id, path=DN_PATH_OBSERVATION_ONLY,
                relation_id=DN_RELATION_ID,
                output_node_ids=(legacy.audit.output_node_id,),
                graph_revision=self.dn_subgraph.graph.revision,
                scale_comparison=dn_scale_comparison(field),
            )
        except Exception as exc:  # noqa: BLE001 - 对比源绝不允许影响既有链
            # 任何 DN 侧失败都必须降级为"如实记录的不可用"，而不是把异常抛给
            # 主体。这里刻意不静默：原因写进 diagnostic，审计可见。
            diagnostic = f"dn-unavailable: {type(exc).__name__}: {exc}"
            return None, dn_abstain_field(
                prediction_id=prediction_id, diagnostic=diagnostic,
            ), DNReadPath(
                prediction_id=prediction_id, path=DN_PATH_UNAVAILABLE,
                diagnostic=diagnostic, action_token=action_name,
            )

    def parameter_conditioned_preview(
        self, frame: FramePacket, action_type: str, parameters: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Pre-dispatch **parameter-conditioned** DN forward on a real before frame.

        Read-only audit of the same forward the subject will later use to predict
        this action's consequence.  It runs *before* any input is dispatched, so
        "the prediction was parameter-conditioned before the action" is a real
        fact rather than a post-hoc reconstruction.  It never raises: an
        unattached subgraph, the content-hash contract, a parameter-contract
        rejection, or a forward abstention is reported with a status and reason.
        """
        if self.dn_subgraph is None:
            return {"status": "not-attached",
                    "diagnostic": "no compute subgraph is attached"}
        shape = self.dn_subgraph.shape
        if shape.action_encoding != ACTION_ENCODING_DECLARED_SCHEMA:
            return {"status": "content-hash-contract",
                    "diagnostic": ("the attached subgraph uses the content-hash "
                                   "action code, not the declared parameter encoding")}
        try:
            values = self.encode_observation_payload(frame)
            inputs = dn_input_vector(
                values, shape.input_dim, dimensions=self.observation_dimensions)
            result = self.dn_subgraph.predict_with_parameters(
                inputs, action_type, parameters)
        except Exception as exc:  # noqa: BLE001 - a preview never affects dispatch
            return {"status": "rejected",
                    "diagnostic": f"{type(exc).__name__}: {exc}"}
        if result is None:
            return {"status": "abstained",
                    "diagnostic": "parameter-conditioned forward reached no output"}
        payload = json.dumps([float(v) for v in result.prediction],
                             separators=(",", ":"), allow_nan=False)
        return {"status": "computed",
                "relation_id": result.relation_id,
                "action_token": result.action_token,
                "prediction_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
                "output_dims": len(result.prediction)}

    def encode_observation_payload(self, frame: FramePacket) -> Mapping[str, float]:
        """把一帧**真实载荷**编码成观察向量（声明式通道，缺省 = 内置视觉编码）。

        声明了其它观察编码的身体，其载荷按**它自己的**编码器编码，并按声明逐项
        校验；未声明时逐位沿用内置视觉编码（既有环境行为不变）。任何失败都抛错，
        调用方（生产主链）失败闭合——绝不用另一条通道的编码顶替。
        """
        if self.observation_encoder is None:
            return encode_visual_observation(
                frame.pixels,
                color_order=frame.color_order,
                max_side=DEFAULT_ANALYSIS_SIDE,
            )
        values = self.observation_encoder(payload_view_from_frame(frame))
        return validate_encoded_observation(self.observation_encoding, values)

    def _observation(self, frame: FramePacket, event_ref: str, event_sha256: str) -> ObservationFrame:
        values = self.encode_observation_payload(frame)
        time_index = self.core.next_time_index(self.stream_id, self.environment_id)
        return ObservationFrame(
            frame_id=f"{self.stream_id}:t{time_index}:{frame.frame_id}",
            stream_id=self.stream_id,
            time_index=time_index,
            environment_id=self.environment_id,
            values=values,
            quality=ObservationQuality.COMPLETE,
            source_scope=SourceScope.EXTERNAL,
            ledger_event_ref=event_ref,
            ledger_event_sha256=event_sha256,
        )


__all__ = ["AdaptiveCoreTransitionBridge", "CoreCompetitionRecord",
           "CoreTransitionResult", "DNReadPath",
           "DN_PATH_ACTION_CONDITIONED", "DN_PATH_OBSERVATION_ONLY",
           "DN_PATH_ABSTAIN", "DN_PATH_UNAVAILABLE", "DN_PATH_NOT_ATTACHED",
           "DN_PATH_NOT_CONSULTED", "DN_READ_PATHS", "dn_not_consulted_path",
           "VERIFICATION_STATUSES"]
