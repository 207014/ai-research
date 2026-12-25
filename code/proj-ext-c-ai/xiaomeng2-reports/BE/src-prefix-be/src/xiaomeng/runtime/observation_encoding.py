"""声明式观察编码通道（主体层，通用）。

**为什么需要这个模块**

在 2026-09-17 之前，主体核心把"一帧观察"硬编码成**一种**编码：BGRA 像素经
`encode_visual_observation` 变成固定的 148 维视觉向量（见 T13/T32/T42 系列）。
这使"观察通道"实际上只有一条（屏幕），而铁律要求**感觉是热插拔的器官**：
一条新的感觉通道（例如原始文字符号流）必须能以**声明**的方式接进同一条生产
闭环，而主体核心不认识它的任何内容。

本模块只做三件事，全部是纯数据 + 一个登记点：

1. **声明**（`ObservationEncodingDeclaration`）：一条观察通道自己声明"我从哪种
   原始载荷、按什么确定性规则、得到哪些固定维度的数值、取值范围是多少、怎么
   从原始载荷复算"。声明里**没有任何词表、规则或语义**——只有编码参数。
2. **载荷视图**（`ObservationPayloadView`）：把"真实采集到的原始载荷"（一帧的
   原始数组 + 它声明的载荷种类）交给编码器。载荷是**原始符号**，不是被主体
   解析过的结果。
3. **编码器登记**（`register_observation_encoder` / `resolve_observation_encoder`）：
   编码器实现由**环境适配器**在导入时登记，主体层只按声明里的 id 取用。
   声明的 id 取不到实现时**失败闭合**（抛错），绝不静默回退到另一条通道的编码
   ——那会把一个通道的观察伪装成另一个通道的。

**失败闭合清单**

- 描述符声明的编码 id 未登记：`resolve_observation_encoder` 抛
  `ObservationEncodingError`，调用方必须拒绝启动；
- 载荷种类与声明不符：拒绝；
- 编码器返回的映射缺少/多出/重复声明维度，或值非有限、超出声明范围：拒绝；
- 维度名重复或为空、范围非法、参数不可冻结：声明构造即抛错。

**与既有视觉通道的关系**

`BodyDescriptor.observation_encoding is None` 表示"沿用内置视觉编码"——这正是
屏幕与全部既有环境的行为，逐位不变。只有显式声明了另一条编码的身体才走本模块。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

__all__ = [
    "OBSERVATION_ENCODING_SCHEMA",
    "ObservationEncodingDeclaration",
    "ObservationEncodingError",
    "ObservationPayloadView",
    "ObservationEncoder",
    "declaration_identity",
    "declared_observation_dimensions",
    "observation_encoder_ids",
    "observation_world_payload",
    "payload_view_from_frame",
    "register_observation_encoder",
    "reset_observation_encoders",
    "resolve_observation_encoder",
    "validate_encoded_observation",
]

# 声明本身的 schema 标签（写进描述符与运行摘要；变化即新合同）。
OBSERVATION_ENCODING_SCHEMA = "xiaomeng.observation-encoding-declaration/v1"


class ObservationEncodingError(ValueError):
    """一条声明式观察编码无法诚实工作：拒绝，绝不替调用方猜。"""


def _non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ObservationEncodingError(f"{name} must be a non-empty string")
    return value


def _freeze_parameters(parameters: Mapping[str, Any]) -> Mapping[str, Any]:
    """冻结声明参数（只允许 JSON 标量/标量序列，保证可复算、可持久化）。"""
    if not isinstance(parameters, Mapping):
        raise ObservationEncodingError("encoding parameters must be a mapping")

    def scalar(item: Any) -> Any:
        if item is None or isinstance(item, (str, bool)):
            return item
        if isinstance(item, int):
            return int(item)
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ObservationEncodingError(
                    "encoding parameters must be finite numbers")
            return float(item)
        raise ObservationEncodingError(
            f"encoding parameter values must be scalars, got {type(item).__name__}")

    frozen: dict[str, Any] = {}
    for key, value in parameters.items():
        name = _non_empty_str(key, "encoding parameter name")
        if isinstance(value, (list, tuple)):
            frozen[name] = tuple(scalar(item) for item in value)
        else:
            frozen[name] = scalar(value)
    return MappingProxyType(frozen)


@dataclass(frozen=True)
class ObservationEncodingDeclaration:
    """一条观察通道对"原始载荷 → 数值向量"的**声明**（纯数据，无规则）。

    字段含义（全部是编码事实，不是环境语义）：

    - ``encoding_id``：登记键。同一 id 只有一个实现（冲突即失败）；
    - ``schema``：本通道编码合同的版本标签；
    - ``unit``：观察序列的**原始单位**（例如 ``unicode_code_point``）。主体核心
      只知道"载荷由这个单位组成"，不知道任何一个单位是什么意思；
    - ``dimension_names``：编码后的**固定**维度名与它们的**规范顺序**。DN 的
      逐维命名、误差对齐、竞争残差全部用它（一条通道一个序）；
    - ``value_range``：每个值的闭区间界限 ``(low, high)``，编码器越界即失败；
    - ``parameters``：编码的可复算参数（窗口长度、归一化尺度、载荷布局等）；
    - ``payload_kind``：该通道采集到的原始载荷种类（例如
      ``unicode-code-points-utf32le``）。与帧载荷不符即拒绝；
    - ``recompute``：**人可读、机器可复算**的编码规则陈述（例如
      ``"value[k] = code_point[k] / code_point_scale"``）。它必须能由原始载荷
      独立重算，禁止任何"因为认识某个符号"而写死的映射。
    - ``world_rows``：**声明的**"载荷前多少行是所观察的外部世界"（逐行载荷才有
      意义；``None`` = 整份载荷就是世界，这正是全部既有通道的行为）。一条通道把
      自观察通道附在载荷尾部（例如"我刚产出了什么 + 这次的判定"）时，必须显式
      声明这一点：否则"世界变化了多少"这类既有判据会把主体自己的产出当成世界
      的变化。它**只**声明载荷布局的划分，不携带任何环境语义。
    """

    encoding_id: str
    schema: str
    unit: str
    dimension_names: tuple[str, ...]
    value_range: tuple[float, float]
    parameters: Mapping[str, Any]
    payload_kind: str
    recompute: str
    world_rows: int | None = None

    def __post_init__(self) -> None:
        for name in ("encoding_id", "schema", "unit", "payload_kind", "recompute"):
            _non_empty_str(getattr(self, name), f"encoding {name}")
        if self.world_rows is not None:
            if isinstance(self.world_rows, bool) \
                    or not isinstance(self.world_rows, int) or self.world_rows < 1:
                raise ObservationEncodingError(
                    "world_rows must be a positive integer or None (None = the "
                    "whole payload is the observed world)")
        names = tuple(self.dimension_names)
        if not names:
            raise ObservationEncodingError("dimension_names cannot be empty")
        for name in names:
            _non_empty_str(name, "observation dimension name")
        if len(set(names)) != len(names):
            raise ObservationEncodingError(
                "observation dimension names must be unique")
        if not isinstance(self.value_range, tuple) or len(self.value_range) != 2:
            raise ObservationEncodingError(
                "value_range must be a (low, high) tuple")
        low, high = float(self.value_range[0]), float(self.value_range[1])
        if not (math.isfinite(low) and math.isfinite(high)) or not low <= high:
            raise ObservationEncodingError(
                "value_range must be finite and ordered (low <= high)")
        object.__setattr__(self, "dimension_names", names)
        object.__setattr__(self, "value_range", (low, high))
        object.__setattr__(self, "parameters", _freeze_parameters(self.parameters))

    @property
    def width(self) -> int:
        return len(self.dimension_names)

    def as_record(self) -> dict[str, Any]:
        """只读运行摘要视图（写进描述符记录与事件；不参与任何判定）。

        ``world_rows`` **只在被声明时**出现：未声明（``None``）的合同与改动前
        逐字节相同，因此旧根上已持久化的声明摘要继续逐位成立（旧契约逐位不变）。
        """
        record = {
            "schema": self.schema,
            "declaration_schema": OBSERVATION_ENCODING_SCHEMA,
            "encoding_id": self.encoding_id,
            "unit": self.unit,
            "dimension_count": self.width,
            "dimension_names": list(self.dimension_names),
            "value_range": list(self.value_range),
            "parameters": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in self.parameters.items()},
            "payload_kind": self.payload_kind,
            "recompute": self.recompute,
        }
        if self.world_rows is not None:
            record["world_rows"] = int(self.world_rows)
        return record


@dataclass(frozen=True)
class ObservationPayloadView:
    """一帧**原始载荷**的只读视图（编码器的唯一输入）。

    载荷是采集到的原始数组（例如一帧 BGRA 像素、一段 UTF-32LE 码位字节）。
    ``payload_label`` 是采集侧自己的载荷标签（例如 ``"BGRA"`` 或
    ``"UTF-32LE"``），逐字来自帧，绝不重写。编码器**只能**读这些字段，
    不允许从环境状态里补充信息。
    """

    payload: Any
    payload_kind: str
    payload_label: str
    frame_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _non_empty_str(self.payload_kind, "payload_kind")
        if not isinstance(self.payload_label, str):
            raise ObservationEncodingError("payload_label must be a string")
        _non_empty_str(self.frame_id, "payload frame_id")
        if not isinstance(self.metadata, Mapping):
            raise ObservationEncodingError("payload metadata must be a mapping")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


def declaration_identity(
    declaration: ObservationEncodingDeclaration,
) -> dict[str, str]:
    """一条观察编码声明的**合同身份**（纯数据摘要，可写进"属于图/根"的记录）。

    身份 = ``encoding_id`` + ``schema`` + 整条声明记录（参数、维序、范围、复算
    规则、载荷种类）的 sha256。任何一个字段变化都是**另一个合同**：换了编码参数
    或维序之后再去前向一张按旧合同长出来的图，等于把两种单位混在一起——那正是
    "旧根不得混用"要挡住的事。摘要里不含时间、环境或任何数据统计量。
    """
    if not isinstance(declaration, ObservationEncodingDeclaration):
        raise ObservationEncodingError(
            "declaration_identity requires an ObservationEncodingDeclaration")
    record = declaration.as_record()
    payload = json.dumps(record, ensure_ascii=True, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    return {
        "encoding_id": declaration.encoding_id,
        "schema": declaration.schema,
        "declaration_digest": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }


ObservationEncoder = Callable[[ObservationPayloadView], Mapping[str, float]]

_ENCODERS: dict[str, ObservationEncoder] = {}


def register_observation_encoder(encoding_id: str, encoder: ObservationEncoder) -> None:
    """登记一条观察通道的编码器实现（适配器导入时调用；幂等，冲突即失败）。"""
    identifier = _non_empty_str(encoding_id, "encoding id")
    if not callable(encoder):
        raise ObservationEncodingError("observation encoder must be callable")
    existing = _ENCODERS.get(identifier)
    if existing is not None and existing is not encoder:
        raise ObservationEncodingError(
            f"observation encoder {identifier!r} is already registered by a "
            "different implementation")
    _ENCODERS[identifier] = encoder


def observation_encoder_ids() -> tuple[str, ...]:
    return tuple(sorted(_ENCODERS))


def reset_observation_encoders() -> None:
    """仅供测试隔离使用：清空登记表（生产路径从不调用）。"""
    _ENCODERS.clear()


def resolve_observation_encoder(encoding_id: str) -> ObservationEncoder:
    """按声明取编码器实现；未登记即失败闭合（绝不回退到别的通道）。"""
    identifier = _non_empty_str(encoding_id, "encoding id")
    encoder = _ENCODERS.get(identifier)
    if encoder is None:
        raise ObservationEncodingError(
            f"no observation encoder is registered for {identifier!r}; "
            f"available: {list(observation_encoder_ids())}. The declared encoding "
            "cannot be silently replaced by another sense's encoding")
    return encoder


def validate_encoded_observation(
    declaration: ObservationEncodingDeclaration,
    values: Mapping[str, float],
) -> Mapping[str, float]:
    """校验编码器输出与声明逐项一致；任何不一致都失败闭合。

    规则：维度集合必须与声明**完全相同**（缺一维即拒绝——缺维会被核心当成
    MISSING 单元、污染整条误差场；多一维即拒绝——那是不在声明里的观察），
    每个值必须有限且落在声明的 value_range 内。
    """
    if not isinstance(declaration, ObservationEncodingDeclaration):
        raise ObservationEncodingError("declaration must be an ObservationEncodingDeclaration")
    if not isinstance(values, Mapping):
        raise ObservationEncodingError("encoded observation must be a mapping")
    expected = set(declaration.dimension_names)
    got = {str(name) for name in values}
    missing = sorted(expected - got)
    extra = sorted(got - expected)
    if missing or extra:
        raise ObservationEncodingError(
            f"encoded observation does not match the declared dimensions "
            f"(missing={missing}, extra={extra})")
    low, high = declaration.value_range
    cleaned: dict[str, float] = {}
    for name in declaration.dimension_names:
        raw = values[name]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ObservationEncodingError(
                f"observation value {name!r} must be numeric")
        number = float(raw)
        if not math.isfinite(number):
            raise ObservationEncodingError(
                f"observation value {name!r} must be finite")
        if number < low or number > high:
            raise ObservationEncodingError(
                f"observation value {name!r}={number!r} is outside the declared "
                f"range [{low}, {high}]")
        cleaned[name] = number
    return MappingProxyType(cleaned)


def payload_view_from_frame(frame: Any) -> ObservationPayloadView:
    """把一帧真实采集载荷折算成编码器视图（逐字取帧自己的声明，不重写）。"""
    payload = getattr(frame, "pixels", None)
    if payload is None:
        raise ObservationEncodingError("frame carries no observation payload")
    return ObservationPayloadView(
        payload=payload,
        payload_kind=str(getattr(frame, "payload_kind", "bgra-image")),
        payload_label=str(getattr(frame, "color_order", "")),
        frame_id=str(getattr(frame, "frame_id", "")),
        metadata={},
    )


def observation_world_payload(
    payload: Any, *, world_rows: int | None = None,
) -> Any:
    """一帧原始载荷里**所观察的外部世界**那一部分（唯一实现）。

    ``world_rows`` 逐字取自该通道的声明
    （``ObservationEncodingDeclaration.world_rows``）；规则（缺省逐位不变）：

    - ``world_rows is None``（无声明 = 内置视觉编码，或声明了"整份都是世界"）：
      整份载荷就是世界——这正是全部既有通道的行为；
    - ``world_rows = N``：载荷前 ``N`` 行是世界，其余行是这条通道自己声明的
      自观察通道。载荷形状不符（不是二维逐行载荷、或行数少于声明的世界行数）时
      **失败闭合**：绝不用一个近似切片冒充"世界"。

    这是"世界变化了多少"这类既有判据的**唯一**取数入口：主体层的
    `_changed_fraction` 与文字观察器共用它，绝不各自实现一份切片规则。
    """
    import numpy as np  # 本模块的其余部分是纯数据；只有这里需要数组视图

    array = np.asarray(payload)
    if world_rows is None:
        return array
    if isinstance(world_rows, bool) or not isinstance(world_rows, int) \
            or world_rows < 1:
        raise ObservationEncodingError(
            "world_rows must be a positive integer or None")
    rows = int(world_rows)
    if array.ndim != 2 or array.shape[0] < rows:
        raise ObservationEncodingError(
            f"declared world_rows={rows} does not fit payload shape "
            f"{array.shape}; the observed world cannot be sliced out of this "
            "payload and is refused instead of approximated")
    return array[:rows]


def declared_observation_dimensions(descriptor: Any) -> tuple[str, ...]:
    """一个身体**声明**的观察维度序；未声明时返回内置视觉维序。

    这是主体层唯一的"这条通道的观察维序是什么"来源：声明优先，缺省即内置
    视觉编码（既有环境行为逐位不变）。
    """
    declaration = getattr(descriptor, "observation_encoding", None)
    if isinstance(declaration, ObservationEncodingDeclaration):
        return declaration.dimension_names
    from xiaomeng.modalities.vision.observation_encoding import OBSERVATION_DIMENSIONS

    return tuple(OBSERVATION_DIMENSIONS)
