# -*- coding: utf-8 -*-
"""显式 action 参数编码合同（版本化）。

**为什么需要它**

旧的动作条件化前向（``compute_subgraph.encode_action``）把动作**规范串**整体
做 sha256，得到一条内容寻址但不保相似性的码。于是：

- 同一动作类型下 ``dx=1`` 与 ``dx=2`` 得到两条**毫不相关**的码，参数的符号与
  大小差异在进入 DN 之前就被摘要抹掉了；
- 一个参数化动作的**具体参数**从未以“可比较的数值”进入计算图，"参数级后果
  学习"在输入层就不成立。

本模块给出**一个显式、版本化、由声明 schema 决定的布局**，把参数编码成
[0, 1] 上的确定性坐标向量：

- **数值参数（int/float）保持符号与大小差异**：单一单调坐标
  ``0.5 + 0.5 * (v / (1 + |v|))``。它严格单调、值域在 (0, 1) 内，
  因此 ``v`` 越大坐标越大、负值坐标 < 0.5、正值 > 0.5、零取 0.5；不同数值
  得到不同坐标（无哈希、无随机、无壁钟、无设备状态、无数据统计量）。
- **离散身份分开**：enum 参数按**声明顺序**展开成 one-hot；动作类型本身也占一个
  one-hot 块。两个离散身份共享通道的情况被彻底消除。
- **结构由声明 schema 稳定布局**：动作域顺序 + 每个动作声明的参数（及顺序）
  唯一决定整条码的长度与每个参数占的通道。布局变化 = 新 schema = 新图合同。
- **不 hash 数值**：数值走单调坐标；只有无界字符串/按键这类**离散身份**使用
  内容寻址坐标（并如实标注它不保相似性）。
- **可选的声明式身份坐标**（``identity``）：一个 ``int`` 参数可以在自己的块后面
  **追加**一条"这个值在声明的取值域里排第几"的坐标（``(序号+1)/(域宽+1)``，
  域外取声明的域外值）。它与观察侧的符号身份通道是**同一份实现**
  （`core/declared_identity.py`），值域就是该参数**自己声明的**取值域（单一来源：
  不另抄一份符号表）。它只在声明时多占一个通道；不声明时布局、digest 与事件
  逐字节不变。

**缺参必须拒绝，不得空 default**

``encode_action_parameters`` 对缺失必需参数、未知动作类型、多余参数、非字符串
键、非有限数值、类型不符（例如 ``int`` 形参收到布尔/小数）一律抛
:class:`ActionParameterError`。绝不以 0 顶替缺失参数伪造一个"同一输入"。

**诚实边界**

- 本模块不解释任何参数的语义，不预设"参数影响什么"，也不含任何环境/任务/游戏
  规则：它只把**body 自己声明的**参数空间映射成稳定的确定性坐标。
- 字符串内容寻址不保相似性，也不宣称无碰撞；离散身份的分开是结构性的，
  字符串之间的相似度不是本合同的语义。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from xiaomeng.core.action_identity import canonical_parameters
from xiaomeng.core.declared_identity import (
    DECLARED_IDENTITY_COORDINATE_NAME,
    DECLARED_IDENTITY_DOMAIN_SOURCE,
    DECLARED_IDENTITY_FORMULA_EXPRESSION,
    DECLARED_IDENTITY_FORMULA_ID,
    DECLARED_IDENTITY_MISSING_RULE,
    DeclaredIdentityError,
    declared_identity_value,
    require_declared_identity_formula,
)

__all__ = [
    "ACTION_ENCODING_CONTENT_HASH",
    "ACTION_ENCODING_DECLARED_SCHEMA",
    "ACTION_ENCODING_MODES",
    "DECLARED_IDENTITY_COORDINATE_NAME",
    "DECLARED_IDENTITY_FORMULA_ID",
    "PARAMETER_ENCODING_SCHEMA",
    "STRING_CHANNEL_WIDTH",
    "ActionParameterError",
    "ActionParameterSchema",
    "DeclaredIdentityCoordinate",
    "ParameterSpec",
    "declared_identity_coordinates",
    "encode_action_parameters",
    "numeric_coordinate",
]

# 版本化身份。写进前向契约记录与关系标识；不同版本/布局不得在旧图原地混用。
PARAMETER_ENCODING_SCHEMA = "dn-action-parameter-encoding-v1"

# 编码模式（SubgraphShape.action_encoding 的合法取值）：
# - content-hash：修复前的 `encode_action` 内容哈希码（旧根/旧形状，只读兼容）；
# - declared-schema：本模块的声明布局编码（新契约，必须配新数据根/新图）。
ACTION_ENCODING_CONTENT_HASH = "dn-action-code-v1"
ACTION_ENCODING_DECLARED_SCHEMA = PARAMETER_ENCODING_SCHEMA
ACTION_ENCODING_MODES = (ACTION_ENCODING_CONTENT_HASH, ACTION_ENCODING_DECLARED_SCHEMA)

# key/string 这类无界离散身份被编码成的固定通道数（声明宽度，不是数值哈希）。
STRING_CHANNEL_WIDTH = 8

_KINDS = ("int", "float", "enum", "key", "string")
_NUMERIC_KINDS = ("int", "float")
_DISCRETE_KINDS = ("enum", "key", "string")

class ActionParameterError(ValueError):
    """参数编码合同不满足：拒绝，绝不用空 default 伪造同一输入。"""


def numeric_coordinate(value: int | float) -> float:
    """一个有限数值的单调有符号坐标，值域 (0, 1)。

    ``v -> 0.5 + 0.5 * v/(1+|v|)``：严格单调（因此不同数值一般得到不同坐标），
    负值 < 0.5、零 = 0.5、正值 > 0.5。不含任何数据统计量、随机源或设备状态。

    **精度界限（如实声明，不夸大）**：映射是数学上严格单调的，但结果落在 IEEE-754
    双精度上。当 ``|v|`` 很大时 ``|v|/(1+|v|)`` 与 1 的差小于机器精度（约
    2.2e-16），相邻的大数值（以及大数值与小数值）都可能落在**同一个浮点坐标**上
    ——坐标是**单调不降**而非对所有实数为单射，也不是与 ``|v|`` 成比例的线性距离。
    常见量级（本项目的坐标/位移/滚轮在 |v| ≤ 1e6 量级）分辨力远高于 1e-12。若调用方
    需要精确区分极大数值，应先按声明的离散化约定把数值归约到有界域，而不是依赖本
    坐标的浮点尾数。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ActionParameterError("numeric parameter must be int or float")
    number = float(value)
    if not math.isfinite(number):
        raise ActionParameterError("numeric parameter must be finite")
    squashed = number / (1.0 + abs(number))
    return 0.5 + 0.5 * squashed


@dataclass(frozen=True)
class DeclaredIdentityCoordinate:
    """一个参数上**声明**的身份坐标（名字 + 公式 + 声明域 + 域外取值）。

    它的公式与观察侧的符号身份通道是**同一份实现**
    （`core/declared_identity.py` 的 ``declared_identity_value``）；声明域就是该
    参数**自己声明的**取值域（单一来源：符号表不在这里再抄一份）。域外取值必须
    与任何域内取值可区分（见共用实现的校验），否则拒绝。

    "缺失时是什么"在记录里写成 ``missing_rule`` 的**声明文本**（不是数值，也不是
    这里的字段）：缺参一律拒绝，绝不用空 default 顶替；某个动作没有声明这个参数时，
    它的整块坐标保持 0.0（结构上不适用，不是"缺失默认值"）。
    """

    coordinate: str
    formula: str
    domain: tuple[int, ...]
    outside_value: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.coordinate, str) or not self.coordinate.strip():
            raise ActionParameterError(
                "an identity coordinate must declare a non-empty name")
        try:
            require_declared_identity_formula(self.formula)
        except DeclaredIdentityError as exc:
            raise ActionParameterError(str(exc)) from exc
        domain = tuple(self.domain)
        # 复用共用实现自己的域/域外取值校验：一份"域为空""元素不是整数""域外取值
        # 与域内撞在一起"的声明在这里就失败闭合，而不是等到编码时给出不可读的坐标。
        try:
            declared_identity_value(
                0, domain=domain, outside_value=self.outside_value)
        except DeclaredIdentityError as exc:
            raise ActionParameterError(
                f"declared identity coordinate is not usable: {exc}") from exc
        object.__setattr__(self, "coordinate", self.coordinate.strip())
        object.__setattr__(self, "domain", domain)
        object.__setattr__(self, "outside_value", float(self.outside_value))

    @property
    def width(self) -> int:
        return 1

    def value(self, value: int) -> float:
        """这个参数值的身份坐标（调用**唯一**实现，绝不在这里重写公式）。"""
        return declared_identity_value(
            value, domain=self.domain, outside_value=self.outside_value)

    def to_dict(self) -> dict[str, Any]:
        """声明记录（写进描述符/前向契约/boot/轨迹；纯数据、可复算）。"""
        return {
            "coordinate": self.coordinate,
            "formula": self.formula,
            "formula_expression": DECLARED_IDENTITY_FORMULA_EXPRESSION,
            "domain": [int(item) for item in self.domain],
            "outside_value": float(self.outside_value),
            "missing_rule": DECLARED_IDENTITY_MISSING_RULE,
        }

    def identity(self) -> tuple[str, str, tuple[int, ...], float]:
        return (self.coordinate, self.formula, self.domain, self.outside_value)


# 声明里允许出现的键（未知键失败闭合：一份没被读懂的声明不许静默通过）。
# ``formula_expression`` / ``domain_source`` / ``missing_rule`` 是**声明文本**：
# 它们在声明里出现时必须与共用实现自己的声明常量逐字相同（一份与实现不符的声明
# 文本一律拒绝），也可以不出现（记录路径由解析器补上等价字段）。
_IDENTITY_DECLARATION_KEYS = frozenset({
    "coordinate", "formula", "formula_expression", "domain", "domain_source",
    "outside_value", "missing_rule"})


@dataclass(frozen=True)
class ParameterSpec:
    """一个参数的声明：名字 + 种类（enum 还带声明 choices）+ 可选的声明式身份坐标。

    ``identity_coordinate`` 不为 ``None`` 时，这个参数的块**多一个通道**：该值的
    声明身份坐标（见 :class:`DeclaredIdentityCoordinate`）。它的声明域必须与该
    参数声明的取值域是**同一份**（声明里给了 ``domain`` 时必须逐值相等，否则拒绝
    ——那会造出"动作域一套、身份域另一套"）。
    """

    name: str
    kind: str
    choices: tuple[str, ...] = ()
    identity_coordinate: DeclaredIdentityCoordinate | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ActionParameterError("parameter name must be a non-empty string")
        if self.kind not in _KINDS:
            raise ActionParameterError(
                f"unsupported parameter kind {self.kind!r}; expected one of {_KINDS}")
        choices = tuple(self.choices)
        if self.kind == "enum":
            if not choices:
                raise ActionParameterError(
                    f"enum parameter {self.name!r} must declare non-empty choices")
            if any(not isinstance(item, str) or not item for item in choices):
                raise ActionParameterError("enum choices must be non-empty strings")
            if len(set(choices)) != len(choices):
                raise ActionParameterError("enum choices cannot contain duplicates")
        elif choices:
            raise ActionParameterError(
                f"only enum parameters may declare choices; {self.name!r} is "
                f"{self.kind!r}")
        if self.identity_coordinate is not None:
            if not isinstance(self.identity_coordinate, DeclaredIdentityCoordinate):
                raise ActionParameterError(
                    "identity_coordinate must be a DeclaredIdentityCoordinate")
            # 身份域就是**这个参数自己声明的取值域**：只有声明了非空整数取值域的
            # int 参数才谈得上"在域里排第几"。enum 已经用 one-hot 分开、key/string
            # 是无界身份，都没有这条坐标，声明了也一律拒绝（不猜它的语义）。
            if self.kind != "int":
                raise ActionParameterError(
                    f"parameter {self.name!r} declares an identity coordinate but is "
                    f"{self.kind!r}; the declared identity coordinate is only "
                    "defined for an int parameter with a declared value domain")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "choices", choices)

    @property
    def width(self) -> int:
        base = (1 if self.kind in _NUMERIC_KINDS
                else len(self.choices) if self.kind == "enum"
                else STRING_CHANNEL_WIDTH)
        if self.identity_coordinate is not None:
            base += self.identity_coordinate.width
        return base

    def to_dict(self) -> dict[str, Any]:
        """声明记录。**没有声明身份坐标时与改动前逐字节相同**（只有 kind/choices）。"""
        record: dict[str, Any] = {"kind": self.kind, "choices": list(self.choices)}
        if self.identity_coordinate is not None:
            # 声明的取值域（身份域就是它）与坐标声明一起记下来：digest 因此把
            # "身份域是什么"钉死，复算的人不必再去读 body 的配置。
            record["values"] = [int(item) for item in self.identity_coordinate.domain]
            record["identity"] = self.identity_coordinate.to_dict()
        return record

    def identity(self) -> tuple[str, str, tuple[str, ...], tuple | None]:
        coordinate = (None if self.identity_coordinate is None
                      else self.identity_coordinate.identity())
        return (self.name, self.kind, self.choices, coordinate)


@dataclass(frozen=True)
class ActionParameterSchema:
    """一个动作域的参数编码布局（动作顺序 + 每个动作声明的参数顺序）。

    布局：

    .. code-block:: text

        [ 动作类型 one-hot : |domain| ][ 全局参数块 0 ][ 全局参数块 1 ] ...

    ``全局参数块`` 按参数名**首次声明**的顺序排列；同名参数在所有动作里必须
    声明一致（同 kind/choices），否则拒绝（否则同名参数会落到不同布局）。
    某个动作没有声明的参数块在该动作的码里保持 0：那是"结构上不适用"，
    不是"缺失默认值"——本动作**声明了**的参数一个都不能缺。
    """

    action_order: tuple[str, ...]
    layouts: Mapping[str, tuple[ParameterSpec, ...]]
    parameter_order: tuple[str, ...]
    parameter_specs: Mapping[str, ParameterSpec]

    def __post_init__(self) -> None:
        action_order = tuple(self.action_order)
        if not action_order:
            raise ActionParameterError("action domain cannot be empty")
        if any(not isinstance(name, str) or not name.strip() for name in action_order):
            raise ActionParameterError("action names must be non-empty strings")
        if len(set(action_order)) != len(action_order):
            raise ActionParameterError("action domain cannot contain duplicates")
        layouts: dict[str, tuple[ParameterSpec, ...]] = {}
        for name in action_order:
            raw = self.layouts.get(name)
            if raw is None:
                raise ActionParameterError(
                    f"action {name!r} has no declared parameter layout")
            specs = tuple(raw)
            if any(not isinstance(spec, ParameterSpec) for spec in specs):
                raise ActionParameterError("layouts must contain ParameterSpec objects")
            if len({spec.name for spec in specs}) != len(specs):
                raise ActionParameterError(
                    f"action {name!r} declares a parameter twice")
            layouts[name] = specs
        global_order: list[str] = []
        global_specs: dict[str, ParameterSpec] = {}
        for name in action_order:
            for spec in layouts[name]:
                if spec.name in global_specs:
                    if global_specs[spec.name].identity() != spec.identity():
                        raise ActionParameterError(
                            f"parameter {spec.name!r} is declared with conflicting "
                            "kinds across actions; one parameter must have one layout")
                    continue
                global_specs[spec.name] = spec
                global_order.append(spec.name)
        for name in self.parameter_order:
            if name not in global_specs:
                raise ActionParameterError(
                    f"parameter_order names undeclared parameter {name!r}")
        if tuple(self.parameter_order) != tuple(global_order):
            raise ActionParameterError(
                "parameter_order must be the first-declaration order of the layout")
        object.__setattr__(self, "action_order", action_order)
        object.__setattr__(self, "layouts", MappingProxyType(layouts))
        object.__setattr__(self, "parameter_order", tuple(global_order))
        object.__setattr__(self, "parameter_specs", MappingProxyType(global_specs))

    # -- 布局 ---------------------------------------------------------------
    @property
    def type_width(self) -> int:
        return len(self.action_order)

    @property
    def parameter_blocks(self) -> tuple[tuple[str, int], ...]:
        """``((参数名, 起始坐标), ...)``（确定性；供审计与测试复算）。"""
        blocks: list[tuple[str, int]] = []
        cursor = self.type_width
        for name in self.parameter_order:
            blocks.append((name, cursor))
            cursor += self.parameter_specs[name].width
        return tuple(blocks)

    @property
    def width(self) -> int:
        return self.type_width + sum(
            self.parameter_specs[name].width for name in self.parameter_order)

    def layout_for(self, action_type: str) -> tuple[ParameterSpec, ...]:
        specs = self.layouts.get(action_type)
        if specs is None:
            raise ActionParameterError(
                f"action type {action_type!r} is outside the declared domain "
                f"{self.action_order!r}")
        return specs

    def type_index(self, action_type: str) -> int:
        self.layout_for(action_type)
        return self.action_order.index(action_type)

    # -- 身份 ---------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PARAMETER_ENCODING_SCHEMA,
            "action_order": list(self.action_order),
            "layouts": {
                name: {spec.name: spec.to_dict() for spec in self.layouts[name]}
                for name in self.action_order
            },
        }

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    # -- 构造 ---------------------------------------------------------------
    @classmethod
    def from_declaration(
        cls,
        action_order: Sequence[str],
        declaration: Mapping[str, Any],
    ) -> "ActionParameterSchema":
        """从 body 声明的参数 schema 构建布局。

        ``declaration`` 形如 ``{action_type: {param_name: spec}}``，其中 ``spec``
        可以是种类字符串（``"int"/"float"/"key"/"string"/"enum"``）或映射
        ``{"kind": ..., "choices": [...]}``（与屏幕 body 的 ``_parameter_schema``
        同构）。任何动作缺少声明都拒绝——绝不为缺声明补一个空布局。
        """
        if not isinstance(declaration, Mapping):
            raise ActionParameterError("parameter declaration must be a mapping")
        names = tuple(action_order)
        if not names:
            raise ActionParameterError("action domain cannot be empty")
        layouts: dict[str, tuple[ParameterSpec, ...]] = {}
        for name in names:
            if not isinstance(name, str) or not name.strip():
                raise ActionParameterError("action names must be non-empty strings")
            raw = declaration.get(name)
            if raw is None:
                raise ActionParameterError(
                    f"action {name!r} has no declared parameter schema; refusing "
                    "to encode with an empty default layout")
            if not isinstance(raw, Mapping):
                raise ActionParameterError(
                    f"parameter schema for {name!r} must be a mapping")
            specs: list[ParameterSpec] = []
            for param_name, spec in raw.items():
                specs.append(_coerce_spec(str(param_name), spec, action=name))
            layouts[name] = tuple(specs)
        # 参数顺序取"首次声明"顺序。
        order: list[str] = []
        seen: set[str] = set()
        for name in names:
            for spec in layouts[name]:
                if spec.name not in seen:
                    seen.add(spec.name)
                    order.append(spec.name)
        return cls(action_order=names, layouts=layouts,
                   parameter_order=tuple(order),
                   parameter_specs={spec.name: spec
                                    for name in names for spec in layouts[name]})

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ActionParameterSchema":
        """从 ``to_dict`` 输出恢复布局（前向契约记录用）。"""
        if not isinstance(payload, Mapping) \
                or payload.get("schema") != PARAMETER_ENCODING_SCHEMA:
            raise ActionParameterError("unknown action parameter schema payload")
        order = tuple(str(name) for name in payload.get("action_order", ()))
        raw_layouts = payload.get("layouts", {})
        if not isinstance(raw_layouts, Mapping):
            raise ActionParameterError("layouts must be a mapping")
        declaration: dict[str, dict[str, Any]] = {}
        for name in order:
            spec_map = raw_layouts.get(name)
            if not isinstance(spec_map, Mapping):
                raise ActionParameterError(
                    f"action {name!r} has no declared layout in the record")
            declaration[name] = {str(key): _spec_from_dict(value)
                                 for key, value in spec_map.items()}
        return cls.from_declaration(order, declaration)


def _coerce_spec(param_name: str, spec: Any, *, action: str) -> ParameterSpec:
    if not isinstance(param_name, str) or not param_name.strip():
        raise ActionParameterError("parameter names must be non-empty strings")
    if isinstance(spec, str):
        return ParameterSpec(name=param_name.strip(), kind=spec)
    if isinstance(spec, Mapping):
        kind = spec.get("kind")
        choices = spec.get("choices", ())
        if not isinstance(kind, str):
            raise ActionParameterError(
                f"parameter {param_name!r} of {action!r} must declare a kind")
        if not isinstance(choices, (list, tuple)):
            raise ActionParameterError("enum choices must be a sequence")
        coordinate = _coerce_identity_coordinate(
            param_name, spec, action=action, kind=kind)
        return ParameterSpec(name=param_name.strip(), kind=kind,
                             choices=tuple(str(choice) for choice in choices),
                             identity_coordinate=coordinate)
    raise ActionParameterError(
        f"parameter {param_name!r} of {action!r} has an unsupported declaration")


def _coerce_identity_coordinate(
    param_name: str, spec: Mapping[str, Any], *, action: str, kind: str,
) -> DeclaredIdentityCoordinate | None:
    """解析（并逐条校验）一个参数上声明的身份坐标；没声明时返回 ``None``。

    规则（任何一条不符都失败闭合，绝不猜）：

    - 只允许 ``int`` 参数声明这条坐标（``enum`` 已经用 one-hot 分开，``key``/
      ``string`` 是无界身份，它们都没有"在声明域里排第几"这回事）；
    - **必须**同时声明非空的整数取值域 ``values``：身份域就是它（单一来源，
      这里不另抄一份符号表）；声明里再给一个 ``domain`` 时必须与 ``values``
      **逐值相等**——"动作域一套、身份域另一套"的声明一律拒绝；
    - ``formula`` 必须是已声明的公式 id（未知 id 不回退到另一条公式）；
    - ``outside_value`` 必须与任何域内取值可区分（域内取值全在 (0,1) 内）；
    - 未知键一律拒绝（一份没被读懂的声明不许静默通过）。
    """
    raw = spec.get("identity")
    if raw is None:
        if "identity" in spec:
            raise ActionParameterError(
                f"parameter {param_name!r} of {action!r} carries an explicit null "
                "identity declaration; an explicitly declared-but-empty coordinate "
                "is refused instead of being read as 'no coordinate'")
        return None
    if not isinstance(raw, Mapping):
        raise ActionParameterError(
            f"parameter {param_name!r} of {action!r} has a non-mapping identity "
            "declaration")
    unknown = set(str(key) for key in raw) - _IDENTITY_DECLARATION_KEYS
    if unknown:
        raise ActionParameterError(
            f"parameter {param_name!r} of {action!r} declares undeclared identity "
            f"field(s) {sorted(unknown)}; declared fields are "
            f"{sorted(_IDENTITY_DECLARATION_KEYS)}")
    if kind != "int":
        raise ActionParameterError(
            f"parameter {param_name!r} of {action!r} is {kind!r} and cannot carry "
            "a declared identity coordinate; only an int parameter with a declared "
            "value domain has one")
    values = spec.get("values")
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)) \
            or not values:
        raise ActionParameterError(
            f"parameter {param_name!r} of {action!r} declares an identity "
            "coordinate without a non-empty declared value domain ('values'): the "
            "identity domain IS that declared domain, and no second symbol table "
            "is invented here")
    declared_domain = tuple(values)
    explicit = raw.get("domain")
    if explicit is not None:
        if isinstance(explicit, (str, bytes)) or not isinstance(
                explicit, (list, tuple)):
            raise ActionParameterError(
                f"parameter {param_name!r} of {action!r}: the declared identity "
                "domain must be a sequence of integer values")
        if tuple(explicit) != declared_domain:
            raise ActionParameterError(
                f"parameter {param_name!r} of {action!r} declares identity domain "
                f"{list(explicit)} but its action value domain is "
                f"{list(declared_domain)}; one parameter cannot have two domains")
    for key, declared_text in (
            ("formula_expression", DECLARED_IDENTITY_FORMULA_EXPRESSION),
            ("domain_source", DECLARED_IDENTITY_DOMAIN_SOURCE),
            ("missing_rule", DECLARED_IDENTITY_MISSING_RULE)):
        written = raw.get(key)
        if written is not None and written != declared_text:
            raise ActionParameterError(
                f"parameter {param_name!r} of {action!r} declares {key} "
                f"{written!r}, which is not this build's declared "
                f"{declared_text!r}; a declaration text that does not match the "
                "shared implementation is refused")
    coordinate = raw.get("coordinate", DECLARED_IDENTITY_COORDINATE_NAME)
    formula = raw.get("formula", DECLARED_IDENTITY_FORMULA_ID)
    outside = raw.get("outside_value", 0.0)
    try:
        return DeclaredIdentityCoordinate(
            coordinate=coordinate, formula=formula, domain=declared_domain,
            outside_value=outside)
    except DeclaredIdentityError as exc:  # pragma: no cover - 已在上面逐条拦下
        raise ActionParameterError(
            f"parameter {param_name!r} of {action!r} declares an unusable identity "
            f"coordinate: {exc}") from exc


def _spec_from_dict(value: Any) -> dict[str, Any]:
    """把**记录**里的参数声明规范回声明形式（``to_dict`` 的逆）。

    记录里的 ``values``/``identity``（含公式文字表达与缺失规则）是**派生**字段：
    这里只取回声明形式需要的三项（``values``、``coordinate``、``formula``、
    ``domain``、``outside_value``），未知/缺失一律拒绝。
    """
    if not isinstance(value, Mapping):
        raise ActionParameterError("recorded parameter spec must be a mapping")
    kind = value.get("kind")
    choices = value.get("choices", ())
    if not isinstance(kind, str):
        raise ActionParameterError("recorded parameter spec must declare a kind")
    if not isinstance(choices, (list, tuple)):
        raise ActionParameterError("recorded enum choices must be a sequence")
    record: dict[str, Any] = {"kind": kind,
                              "choices": tuple(str(choice) for choice in choices)}
    recorded_identity = value.get("identity")
    if recorded_identity is None:
        return record
    if not isinstance(recorded_identity, Mapping):
        raise ActionParameterError(
            "a recorded identity coordinate must be a mapping")
    values = value.get("values")
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ActionParameterError(
            "a recorded identity coordinate must carry its declared value domain "
            "('values')")
    domain = recorded_identity.get("domain")
    if isinstance(domain, (str, bytes)) or not isinstance(domain, (list, tuple)):
        raise ActionParameterError(
            "a recorded identity coordinate must carry its resolved domain")
    record["values"] = tuple(values)
    record["identity"] = {
        "coordinate": recorded_identity.get("coordinate"),
        "formula": recorded_identity.get("formula"),
        "domain": tuple(domain),
        "outside_value": recorded_identity.get("outside_value", 0.0),
    }
    return record


def _string_channels(token: str, action_type: str, param_name: str) -> tuple[float, ...]:
    """无界离散身份（key/string）的确定性内容寻址坐标。

    **不**是数值编码：字符串是离散身份，这里按内容摘要逐通道取值，因此不同
    身份得到不同坐标；相似字符串**不**保相似性（如实标注，不宣称）。
    """
    payload = f"{PARAMETER_ENCODING_SCHEMA}|{action_type}|{param_name}|{token}"
    return tuple(
        hashlib.sha256(f"{payload}|{index}".encode("utf-8")).digest()[0] / 255.0
        for index in range(STRING_CHANNEL_WIDTH))


def _block_value(spec: ParameterSpec, value: Any, action_type: str) -> tuple[float, ...]:
    if spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ActionParameterError(
                f"parameter {spec.name!r} of {action_type!r} must be an integer")
        block = [numeric_coordinate(value)]
        if spec.identity_coordinate is not None:
            # 声明的身份坐标**追加**在这个参数自己的块后面（旧的数值坐标位置不变）：
            # 它由共用实现算出，域外取值是声明值（绝不猜一个最近的符号）。
            block.append(spec.identity_coordinate.value(value))
        return tuple(block)
    if spec.kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ActionParameterError(
                f"parameter {spec.name!r} of {action_type!r} must be numeric")
        return (numeric_coordinate(float(value)),)
    if spec.kind == "enum":
        if not isinstance(value, str):
            raise ActionParameterError(
                f"enum parameter {spec.name!r} of {action_type!r} must be a string")
        if value not in spec.choices:
            raise ActionParameterError(
                f"enum parameter {spec.name!r} of {action_type!r} has undeclared "
                f"value {value!r}; declared choices are {spec.choices!r}")
        block = [0.0] * len(spec.choices)
        block[spec.choices.index(value)] = 1.0
        return tuple(block)
    # key / string：非空离散身份，按内容寻址。
    if not isinstance(value, str) or not value.strip():
        raise ActionParameterError(
            f"parameter {spec.name!r} of {action_type!r} must be a non-empty string")
    return _string_channels(value.strip(), action_type, spec.name)


def encode_action_parameters(
    schema: ActionParameterSchema,
    action_type: str,
    parameters: Mapping[str, Any],
) -> tuple[float, ...]:
    """把一个 ``(动作类型, 参数)`` 意图编码成声明布局上的确定性坐标向量。

    拒绝（绝不空 default）：未知动作类型、缺失任一**本动作声明的**参数、
    传入本动作未声明的参数、非字符串键、非有限数值、类型不符。

    本动作**没有**声明的参数块保持 0.0：那是结构上不适用，不是缺失默认。
    """
    if not isinstance(schema, ActionParameterSchema):
        raise ActionParameterError("schema must be an ActionParameterSchema")
    if not isinstance(action_type, str) or not action_type.strip():
        raise ActionParameterError("action_type must be a non-empty string")
    action = action_type.strip()
    specs = schema.layout_for(action)
    # 复用 core 的统一规范参数：拒绝非字符串键与非有限数值。
    try:
        frozen = canonical_parameters(parameters)
    except (TypeError, ValueError) as exc:
        raise ActionParameterError(f"action parameters are not canonical: {exc}")
    declared = {spec.name for spec in specs}
    extra = set(frozen) - declared
    if extra:
        raise ActionParameterError(
            f"undeclared parameters for {action!r}: {sorted(str(name) for name in extra)}")
    missing = [spec.name for spec in specs if spec.name not in frozen]
    if missing:
        raise ActionParameterError(
            f"action {action!r} is missing required parameters: {missing}; refusing "
            "to substitute an empty default")
    blocks = dict(schema.parameter_blocks)
    code = [0.0] * schema.width
    code[schema.type_index(action)] = 1.0
    for spec in specs:
        value = _block_value(spec, frozen[spec.name], action)
        start = blocks[spec.name]
        for offset, coordinate in enumerate(value):
            code[start + offset] = coordinate
    return tuple(code)


def declared_identity_coordinates(
    schema: ActionParameterSchema | None,
) -> tuple[dict[str, Any], ...]:
    """这份布局里**声明**的身份坐标（描述符 / boot / 轨迹共用的那一份记录）。

    没声明任何坐标时返回空元组——调用方据此决定"这个键要不要出现"，因此不声明
    新坐标的运行（旧布局）在描述符、boot 与轨迹里一个字节都不多。记录是纯数据：
    动作类型 + 参数名 + 块内偏移 + 坐标声明（名字/公式/域/域外取值/缺失规则）。
    """
    if schema is None:
        return ()
    records: list[dict[str, Any]] = []
    blocks = dict(schema.parameter_blocks)
    for action_type in schema.action_order:
        for spec in schema.layout_for(action_type):
            coordinate = spec.identity_coordinate
            if coordinate is None:
                continue
            records.append({
                "action_type": action_type,
                "parameter": spec.name,
                # 坐标在这个参数块里的偏移（数值坐标恒在 0，身份坐标紧随其后）。
                "block_offset": int(blocks[spec.name]),
                "coordinate_offset": 1,
                **coordinate.to_dict(),
            })
    return tuple(records)

