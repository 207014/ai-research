"""通用数字身体边界（主体层）。

**目标架构（T23 / G5）**

```text
具体环境 → 环境适配器 → 通用数字身体 → 主体核心 / DN → 通用学习与结构生长
                 ↑                                             │
                 └─────────────────────────────────────────────┘
```

本模块是"通用数字身体"这一层的唯一契约。它回答一个具体问题：
**主体核心允许知道关于环境的哪些东西？**

| 允许（本模块声明） | 禁止（必须留在适配器里） |
|---|---|
| 规范动作串 + `action_domain` | 环境的方向枚举、动作别名表 |
| 观察帧与由它导出的固定维数值向量 + 质量/作用域元数据 | 环境原生状态（引擎对象、棋盘、分数） |
| 一次转移的规范记录（动作、后果、是否终止） | 环境规则、碰撞语义、分数含义 |
| **独立验证结果**（谁验的、结论、理由） | 验证规则本身（"撞墙"怎么判） |
| 器官声明（id/种类/权限域/能力） | 器官如何捕获窗口、如何发送按键 |
| 主体身份命名空间（账本/流/权限域） | 环境如何推进时间 |
| **续局能力声明**（`ContinuationCapability`：动作类型 / 模式 / 期望效果 / 可逆性 / 权限级别） | 续局时环境到底重开、等待、还是退出，以及怎么执行 |
| **观察来源声明**（`observation_source`：physical / synthetic / unknown） | ——（纯声明，不携带环境规则） |

**没有**任何字段携带环境规则，因此主体核心无法"看到 X 就做 Y"。

**失败闭合**：`validate_environment_body` 只做结构校验，不调用任何方法；缺方法
或形状不对一律抛错，绝不静默降级。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

from xiaomeng.core.action_gate import PermissionLevel, RiskLevel
from xiaomeng.core.environment_adapter import ActionIntent, TransitionEvidence
from xiaomeng.core.target_identity import (
    TARGET_IDENTITY_FACT_KEYS,
    TargetIdentityResolution,
    resolve_declared_target_identity,
)
from xiaomeng.environments.screen_contracts import FramePacket, FrameSequence
from xiaomeng.runtime.observation_encoding import (
    ObservationEncodingDeclaration,
    ObservationEncodingError,
)
from xiaomeng.runtime.perception import FrameObserverFactory

__all__ = [
    "CONTINUATION_EXPECTED_EFFECTS",
    "CONTINUATION_MODES",
    "OBSERVATION_SOURCES",
    "BodyDescriptor",
    "BodyTransition",
    "ContinuationCapability",
    "EnvironmentBody",
    "OrganSpec",
    "VerificationOutcome",
    "declared_target_scope",
    "descriptor_target_identity",
    "validate_body_descriptor",
    "validate_environment_body",
]

# 终局之后环境可以给出的续局模式（协议级词汇，与任何具体环境无关）。
CONTINUATION_MODES: tuple[str, ...] = ("wait", "reopen", "restart", "exit")
# 身体对"我的观察是不是合成的"的声明取值。这是**来源证据**的词汇表，不是调用方
# 可以随手改写的标签：
#   * ``physical``  —— 观察来自真实物理表面（真实屏幕/显示采集）；
#   * ``external``  —— 观察来自真实**外部**来源，但它不是物理表面（例如只读打开
#     的真实外部文本流）。它同样是"非仿真"的真实来源，与 ``physical`` 在验收里
#     同级（非合成即可通过）；它**不**声称任何物理表面采集，因此绝不冒充
#     physical，也不放宽任何沙箱禁令；
#   * ``synthetic`` —— 沙箱/夹具/模拟产生的观察（只能是工程回归证据）；
#   * ``unknown``（默认）—— 未声明；未知永远不被当作真实来源。
OBSERVATION_SOURCES: tuple[str, ...] = ("physical", "external", "synthetic", "unknown")
# 环境对"这次续局会不会改变世界"的声明（可以声明为 unknown）。
CONTINUATION_EXPECTED_EFFECTS: tuple[str, ...] = (
    "world_changed", "world_unchanged", "unknown")


@dataclass(frozen=True)
class ContinuationCapability:
    """环境对"终局之后如何续局"的**能力声明**（纯数据，不含规则）。

    续局不是主体侧的开关，也不是一条旁路：它是**一条普通的主体动作**
    （`ActionIntent`），其 action_type、mode、expected_effect、目标、可逆性与
    权限级别全部由环境在这里声明；主体只按声明构造意图，并走与输入动作**完全
    同一条**授权链（器官权限检查 → `ActionGate` → 器官派发 → 环境执行 →
    重新观察 → 独立验证）。因此：

    - 环境声明 `mode="wait"`（可见身体）与声明 `mode="reopen"`（无头夹具）
      走的是同一条主体动作链，差别只在**环境自己的答案**；
    - 描述符**没有**声明这个能力时，主体不执行任何续局动作（失败闭合）。
    """

    action_type: str
    mode: str
    expected_effect: str
    reversible: bool
    permission_level: str
    risk_level: str
    actuator_organ_id: str
    permission_scope: str
    modes: tuple[str, ...] = CONTINUATION_MODES
    target_id: str = "current_body"
    verifier_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("action_type", "mode", "expected_effect", "actuator_organ_id",
                     "permission_scope", "target_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"continuation {name} must be a non-empty string")
        if not isinstance(self.reversible, bool):
            raise TypeError("continuation reversible must be a bool")
        if not isinstance(self.modes, tuple) or not self.modes:
            raise TypeError("continuation modes must be a non-empty tuple")
        if any(not isinstance(item, str) or not item.strip() for item in self.modes):
            raise ValueError("continuation modes must contain non-empty strings")
        if len(set(self.modes)) != len(self.modes):
            raise ValueError("continuation modes cannot contain duplicates")
        if self.mode not in self.modes:
            raise ValueError(
                f"continuation mode {self.mode!r} is not in declared modes {self.modes!r}")
        if any(item not in CONTINUATION_MODES for item in self.modes):
            raise ValueError(
                f"continuation modes must be drawn from {CONTINUATION_MODES!r}")
        if self.expected_effect not in CONTINUATION_EXPECTED_EFFECTS:
            raise ValueError(
                "continuation expected_effect must be one of "
                f"{CONTINUATION_EXPECTED_EFFECTS!r}")
        if self.permission_level not in tuple(item.value for item in PermissionLevel):
            raise ValueError("continuation permission_level must be P0/P1/P2/P3")
        if self.risk_level not in tuple(item.value for item in RiskLevel):
            raise ValueError("continuation risk_level must be LOW/MEDIUM/HIGH/CRITICAL")
        if self.verifier_id is not None and (
                not isinstance(self.verifier_id, str) or not self.verifier_id.strip()):
            raise ValueError("continuation verifier_id must be a non-empty string or None")

    @property
    def expected_effect_payload(self) -> dict[str, Any]:
        """装进 `ActionIntent.expected_effect` / `ActionSpec.expected_effect`。"""
        return {"world_changed": {
            "world_changed": True,
            "world_unchanged": False,
            "unknown": "unknown",
        }[self.expected_effect]}


@dataclass(frozen=True)
class OrganSpec:
    """适配器声明的一个器官（感觉/动作器官由环境侧提供）。"""

    organ_id: str
    kind: str
    modality: str
    permission_scope: str
    capabilities: tuple[str, ...] = ()
    parameter_schema: Mapping[str, Any] = field(default_factory=dict)
    target_scope: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("organ_id", "kind", "modality", "permission_scope"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"organ {name} must be a non-empty string")
        if not isinstance(self.capabilities, tuple) or any(
                not isinstance(item, str) or not item for item in self.capabilities):
            raise TypeError("organ capabilities must be a tuple of non-empty strings")
        if not isinstance(self.parameter_schema, Mapping) or not isinstance(self.target_scope, Mapping):
            raise TypeError("organ parameter_schema and target_scope must be mappings")
        object.__setattr__(self, "parameter_schema", MappingProxyType(dict(self.parameter_schema)))
        object.__setattr__(self, "target_scope", MappingProxyType(dict(self.target_scope)))


@dataclass(frozen=True)
class BodyTransition:
    """一次环境推进的**规范**记录：主体只认识这些字段。

    ``action`` 是主体请求的规范动作（``None`` 表示环境自行推进，主体没有请求
    动作）；``effective_action`` 是环境实际生效的规范动作，必须属于
    ``action_domain``——"没有请求动作时算哪个动作"由适配器决定，主体不猜。

    ``observation_floor`` 是身体在派发时刻**已经读到**的观察游标（一种
    :class:`FrameSequence`；没有则 ``None``）。身体自己的因果规则要求"动作后
    证据严格晚于派发游标"时，它必须把这个游标交出来，主体侧的等待才会以同一个
    下界判定"动作后观察"，而不是拿一个更旧的缓存前帧当门槛（那会让真实成立的
    证据被自己的等待窗口挡掉）。它是**观察**事实，不携带任何环境规则。

    ``native`` 是适配器私有的原始载荷（例如它自己的转移对象）：主体**从不解析
    它**，只在需要交还给适配器自己的记录器时原样传回。
    """

    transition_id: str
    action: str | None
    effective_action: str
    reward: float = 0.0
    terminal: bool = False
    terminal_reason: str | None = None
    reason: str = ""
    frame_ids: tuple[str, ...] = ()
    action_lifecycle_id: str | None = None
    native: Any = None
    observation_floor: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.transition_id, str) or not self.transition_id.strip():
            raise ValueError("transition_id must be a non-empty string")
        if self.action is not None and (
                not isinstance(self.action, str) or not self.action.strip()):
            raise ValueError("transition action must be a non-empty string or None")
        if not isinstance(self.effective_action, str) or not self.effective_action.strip():
            raise ValueError("effective_action must be a non-empty string")
        if isinstance(self.reward, bool) or not isinstance(self.reward, (int, float)):
            raise TypeError("transition reward must be numeric")
        if not isinstance(self.terminal, bool):
            raise TypeError("transition terminal must be bool")
        if self.terminal_reason is not None and not isinstance(self.terminal_reason, str):
            raise TypeError("terminal_reason must be a string or None")
        if not isinstance(self.reason, str):
            raise TypeError("transition reason must be a string")
        if not isinstance(self.frame_ids, tuple) or any(
                not isinstance(item, str) or not item for item in self.frame_ids):
            raise TypeError("frame_ids must be a tuple of non-empty strings")
        if self.action_lifecycle_id is not None and (
                not isinstance(self.action_lifecycle_id, str)
                or not self.action_lifecycle_id.strip()):
            raise ValueError("action_lifecycle_id must be a non-empty string or None")
        if self.observation_floor is not None \
                and not isinstance(self.observation_floor, FrameSequence):
            raise TypeError(
                "observation_floor must be a FrameSequence or None; a bare number "
                "would be an incomparable stream position")


@dataclass(frozen=True)
class VerificationOutcome:
    """独立验证的结论（**结果**，不是规则）。

    主体只接收这个结论并如实记录；判定"撞墙""得分""越界"的规则全部在
    适配器/环境侧。
    """

    status: str
    reason: str
    reward: float
    before_hash: str
    after_hash: str

    def __post_init__(self) -> None:
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("verification status must be a non-empty string")
        if not isinstance(self.reason, str):
            raise TypeError("verification reason must be a string")
        if isinstance(self.reward, bool) or not isinstance(self.reward, (int, float)):
            raise TypeError("verification reward must be numeric")
        for name in ("before_hash", "after_hash"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"verification {name} must be a string")

    def to_transition_evidence(self, *, before: FramePacket, after: FramePacket,
                               action: str, terminal: bool = False,
                               terminal_reason: str | None = None,
                               evidence_refs: tuple[str, ...] = (),
                               metadata: Mapping[str, Any] | None = None) -> TransitionEvidence:
        """把结论装进通用证据对象（供既有 episode 链使用）。"""
        return TransitionEvidence(
            before=before, after=after, action=action,
            verification_status=self.status, reason=self.reason,
            reward=float(self.reward), terminal=terminal,
            terminal_reason=terminal_reason, evidence_refs=evidence_refs,
            metadata={} if metadata is None else dict(metadata),
        )


@dataclass(frozen=True)
class BodyDescriptor:
    """一个环境身体对外声明的**全部**信息（纯数据，无规则）。

    主体核心只读这个描述符来装配自己：动作域、器官、身份命名空间、观察器实现、
    时间尺度。描述符里没有环境规则，因此换环境只是换描述符。
    """

    environment_id: str
    environment_version: str
    action_domain: tuple[str, ...]
    stream_id: str
    permission_scope: str
    ledger_namespace: str
    title: str
    verifier_id: str
    action_key_prefix: str
    input_action_type: str
    input_action_types: tuple[str, ...]
    input_device_id: str
    vision_organ_id: str
    input_organ_id: str
    organ_specs: tuple[OrganSpec, ...]
    motion_period_seconds: float
    poll_interval_seconds: float
    active_action_statuses: frozenset[str] = frozenset({"PENDING", "HELD", "CHANGED"})
    frame_observer_factory: FrameObserverFactory | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # 环境对"终局之后如何续局"的能力声明。`None` 表示**没有声明**：主体不会
    # 执行任何续局动作（失败闭合，并如实记录）。声明之后续局是一条普通动作，
    # 走 `ActionGate` 与器官派发的同一条链。
    continuation: ContinuationCapability | None = None
    # 身体对自己观察来源的声明：`physical` = 观察来自真实物理表面（真实屏幕
    # 采集）；`external` = 观察来自真实外部来源但**不是**物理表面（例如只读的
    # 真实外部文本流）；`synthetic` = 沙箱/模拟/夹具产生的观察；`unknown` =
    # 未声明。这是**身体自己的声明**，不是调用方可以随手改写的证据：取值由
    # `__post_init__` 严格校验，默认 `unknown`（未知绝不能被当作真实来源）。
    # 验收器接受非合成来源（`physical`/`external`）而拒绝 `synthetic`/`unknown`；
    # 沙箱数据根只能做工程回归，不能作为能力证据。
    observation_source: str = "unknown"
    # 观察通道的**声明式编码**（见 `runtime/observation_encoding.py`）。`None`
    # 表示"沿用内置视觉编码"（既有环境，行为逐位不变）。显式声明时，主体核心
    # 只按声明取用登记在案的编码器，并按声明的维度序命名、按声明的范围校验；
    # 声明取不到实现即失败闭合，绝不静默换用另一条感觉通道的编码。
    observation_encoding: ObservationEncodingDeclaration | None = None

    def __post_init__(self) -> None:
        for name in ("environment_id", "environment_version", "stream_id",
                     "permission_scope", "ledger_namespace", "title", "verifier_id",
                     "action_key_prefix", "input_action_type", "input_device_id",
                     "vision_organ_id", "input_organ_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"descriptor {name} must be a non-empty string")
        if not isinstance(self.action_domain, tuple) or not self.action_domain:
            raise TypeError("action_domain must be a non-empty tuple")
        if any(not isinstance(item, str) or not item.strip() for item in self.action_domain):
            raise ValueError("action_domain must contain non-empty strings")
        if len(set(self.action_domain)) != len(self.action_domain):
            raise ValueError("action_domain cannot contain duplicates")
        if not isinstance(self.input_action_types, tuple) or not self.input_action_types:
            raise TypeError("input_action_types must be a non-empty tuple")
        if any(not isinstance(item, str) or not item.strip()
               for item in self.input_action_types):
            raise ValueError("input_action_types must contain non-empty strings")
        if self.input_action_type not in self.input_action_types:
            raise ValueError("input_action_type must be listed in input_action_types")
        if not isinstance(self.organ_specs, tuple) or not self.organ_specs:
            raise TypeError("organ_specs must be a non-empty tuple of OrganSpec")
        if any(not isinstance(spec, OrganSpec) for spec in self.organ_specs):
            raise TypeError("organ_specs must contain OrganSpec instances")
        organ_ids = [spec.organ_id for spec in self.organ_specs]
        if len(set(organ_ids)) != len(organ_ids):
            raise ValueError("organ_specs cannot repeat an organ id")
        for required in (self.vision_organ_id, self.input_organ_id):
            if required not in organ_ids:
                raise ValueError(f"declared organ {required!r} is not in organ_specs")
        for name in ("motion_period_seconds", "poll_interval_seconds"):
            value = float(getattr(self, name))
            if not value > 0.0:
                raise ValueError(f"descriptor {name} must be positive")
            object.__setattr__(self, name, value)
        if not isinstance(self.active_action_statuses, frozenset) \
                or not self.active_action_statuses:
            raise TypeError("active_action_statuses must be a non-empty frozenset")
        if any(not isinstance(item, str) or not item
               for item in self.active_action_statuses):
            raise TypeError("active_action_statuses must contain non-empty strings")
        if self.frame_observer_factory is not None and not callable(self.frame_observer_factory):
            raise TypeError("frame_observer_factory must be callable or None")
        if self.continuation is not None:
            if not isinstance(self.continuation, ContinuationCapability):
                raise TypeError("descriptor continuation must be a ContinuationCapability or None")
            if self.continuation.actuator_organ_id not in organ_ids:
                raise ValueError(
                    "descriptor continuation actuator organ "
                    f"{self.continuation.actuator_organ_id!r} is not in organ_specs")
        if not isinstance(self.observation_source, str):
            raise TypeError("descriptor observation_source must be a string")
        if self.observation_source not in OBSERVATION_SOURCES:
            raise ValueError(
                "descriptor observation_source must be one of "
                f"{OBSERVATION_SOURCES!r}, got {self.observation_source!r}")
        if self.observation_encoding is not None and not isinstance(
                self.observation_encoding, ObservationEncodingDeclaration):
            raise TypeError(
                "descriptor observation_encoding must be an "
                "ObservationEncodingDeclaration or None (a bare mapping/string "
                "would describe a different sense's encoding)")
        if self.observation_encoding is not None and not self.observation_encoding.width:
            raise ObservationEncodingError(
                "declared observation encoding must have at least one dimension")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("descriptor metadata must be a mapping")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def organ(self, organ_id: str) -> OrganSpec:
        for spec in self.organ_specs:
            if spec.organ_id == organ_id:
                return spec
        raise KeyError(organ_id)


def declared_target_scope(descriptor: BodyDescriptor) -> Mapping[str, Any]:
    """The body's **declared** target facts (one reading order, no guessing).

    The input organ's ``target_scope`` wins because that is the same fact the
    real-machine authorization matching reads; the vision organ's scope is the
    equivalent declaration on the sensing side, and the descriptor metadata is
    the explicit fallback some adapters publish.  Only the declared target fact
    keys matter -- labels (a window title) and unrelated entries (an action
    safety policy) are ignored.

    A descriptor that declares nothing (or cannot be read at all) yields no
    facts: the caller then reports an *undeclared* target with a stable reason.
    Fail-closed, never a fabricated identity.
    """
    organ = getattr(descriptor, "organ", None)
    candidates = (
        getattr(descriptor, "input_organ_id", None),
        getattr(descriptor, "vision_organ_id", None),
    )
    for organ_id in candidates:
        if not isinstance(organ_id, str) or not callable(organ):
            continue
        try:
            spec = organ(organ_id)
        except Exception:  # noqa: BLE001 - a missing declaration is not an identity
            continue
        scope = getattr(spec, "target_scope", None)
        if isinstance(scope, Mapping) and scope.get("capture_scope"):
            return scope
    metadata = getattr(descriptor, "metadata", None)
    fallback = metadata.get("target_scope") if isinstance(metadata, Mapping) else None
    return fallback if isinstance(fallback, Mapping) else {}


def descriptor_target_identity(
    descriptor: BodyDescriptor,
) -> TargetIdentityResolution:
    """The declared target identity of one body (see ``core.target_identity``)."""
    return resolve_declared_target_identity({
        key: declared_target_scope(descriptor).get(key)
        for key in TARGET_IDENTITY_FACT_KEYS})


@runtime_checkable
class EnvironmentBody(Protocol):
    """通用数字身体：主体核心与具体环境之间的**唯一**运行接口。

    实现方（环境适配器）可以知道窗口捕获、按键注入、环境规则；实现方之外
    任何人只能调用下列方法，且只能看到 `BodyTransition` / `TransitionEvidence`
    这类通用记录。

    **终局续局（T30）**：描述符声明了 `ContinuationCapability` 时，主体在终局
    之后提出的续局意图也走 `dispatch_intent`——它是**一条普通动作**，不是旁路。
    身体在自己的 `dispatch_intent` 里按 `intent.parameters["mode"]` 执行
    （继续 / 重开 / 等待 / 退出），并可选地实现 `verify_continuation(...)` 给出
    **独立验证结论**（`VerificationOutcome`）；不实现时主体如实记为
    `INCONCLUSIVE`，绝不替环境判定。
    """

    title: str
    action_domain: tuple[str, ...]
    action_lifecycle: Any

    def start(self) -> None: ...

    def close(self) -> None: ...

    def capture(self) -> FramePacket: ...

    def dispatch_intent(self, intent: ActionIntent, *, action_id: str) -> bool: ...

    def continue_episode(self) -> bool: ...

    def poll_transition(self, mono_ns: int) -> BodyTransition | None: ...

    def abandon_in_flight(self, reason: str) -> bool: ...
    """释放一条**已被接受、但后果未被观察到**的 in-flight 意图。

    语义边界（不许含糊）：这条动作**真的发生过了**——产出已经按自己的方式持久化
    （文字通道是 append-only 汇聚处里那条符号，屏幕通道是已经注入的输入）。本方法
    **绝不撤销**那个事实，它解除的只是"还在飞"的记账。调用方（主体）在等待窗口内
    没等到转移时已经把这次动作如实记成 ``outcome=UNKNOWN``、无 episode、无学习
    学分；留着这条意图不释放只会让身体永远拒绝下一次派发。

    返回 ``True`` 表示确实释放了一条在飞的意图，``False`` 表示当时没有在飞的意图。
    实现方不得借本方法撤销/回滚已经发生的动作，也不得据此编造任何判定。
    """

    def verify_transition(self, transition: BodyTransition, *,
                          before: FramePacket, after: FramePacket) -> TransitionEvidence: ...

    def canonical_action(self, action: Any) -> str | None: ...

    def reset_action_lifecycle(self) -> Any: ...

    def new_controller(self, policy: Callable[..., Any], *, shadow: bool) -> Any: ...


# ``abandon_in_flight`` 是**必需**接口，不是可选项：主体在等待窗口内没等到转移时
# 只能如实记 ``outcome=UNKNOWN``，而那条已被接受的 in-flight 意图如果没有释放路径，
# 身体就会永远认为"有一个动作在飞"，之后每一次派发都被拒——真机
# ``data/text-pilot-4`` 就是这样在一个 24 秒处的一次超时之后，把剩下的 565 个循环
# 全部空转掉的。缺了它，主体必然锁死，因此挂载时就失败闭合，而不是运行时才发现。
_BODY_REQUIRED_METHODS = (
    "start", "close", "capture", "dispatch_intent", "continue_episode",
    "poll_transition", "abandon_in_flight", "verify_transition", "canonical_action",
    "reset_action_lifecycle", "new_controller",
)


def validate_body_descriptor(descriptor: object) -> BodyDescriptor:
    """校验描述符形状（不做任何环境判断）。"""
    if not isinstance(descriptor, BodyDescriptor):
        raise TypeError("environment descriptor must be a BodyDescriptor")
    return descriptor


def validate_environment_body(body: object, descriptor: BodyDescriptor | None = None) -> None:
    """校验身体的结构契约；**只检查形状，不调用任何方法**。

    缺少任何一个运行接口都失败闭合：主体不会在运行中才发现边界不完整。
    """
    if body is None:
        raise TypeError("environment body cannot be None")
    for method_name in _BODY_REQUIRED_METHODS:
        method = getattr(body, method_name, None)
        if not callable(method):
            raise TypeError(f"body.{method_name} must be callable")
    domain = getattr(body, "action_domain", None)
    if not isinstance(domain, tuple) or not domain:
        raise TypeError("body.action_domain must be a non-empty tuple")
    if any(not isinstance(item, str) or not item.strip() for item in domain):
        raise ValueError("body.action_domain must contain non-empty strings")
    if len(set(domain)) != len(domain):
        raise ValueError("body.action_domain cannot contain duplicates")
    title = getattr(body, "title", None)
    if not isinstance(title, str) or not title.strip():
        raise ValueError("body.title must be a non-empty string")
    if descriptor is not None:
        validate_body_descriptor(descriptor)
        if tuple(domain) != tuple(descriptor.action_domain):
            raise ValueError(
                "body.action_domain must equal descriptor.action_domain "
                f"({tuple(domain)!r} != {tuple(descriptor.action_domain)!r})")
