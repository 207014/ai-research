# -*- coding: utf-8 -*-
"""声明的**身份坐标**公式：唯一实现，观察侧与动作侧共用。

**为什么需要它**

"这个符号在**声明的**小域里排第几"这条公式此前只存在于文字观察编码合同
（``text-code-point-squashed-symbol-identity-v1``）里。动作参数编码要声明同一条
坐标（"我这次要发的符号，身份是几"）时，如果两侧各写一份实现，它们会在**值域、
边界与域外取值**上慢慢分叉——同一个名字两套语义，正是本项目反复吃亏的那种温床。
因此这条公式只有**一处**实现：本模块。观察侧（`environments/text/encoding.py`）
与动作侧（`neural/action_parameters.py`）都调用它。

.. code-block:: text

    identity(v) = (index_in_declared_domain(v) + 1) / (len(declared_domain) + 1)
    identity(v) = outside_value            if v is not in the declared domain

**性质（如实声明）**

- 纯函数：没有随机源、没有壁钟、没有数据统计量、没有设备状态；
- 域宽 ``n`` 时域内取值恰好是 ``1/(n+1) … n/(n+1)``，相邻符号相隔 ``1/(n+1)``；
  它**保序**（域内序号越大值越大），因此它是一档"身份分辨率"；
- 域外取值由调用方声明，且**必须**与任何域内取值可区分（构造时校验），否则
  拒绝——一份"域外和域内撞在一起"的声明会让"在不在域里"这件事不可读；
- 本模块**不认识任何具体符号集**：声明域由调用方给出，这里只做"在不在、排第几"。
  它不含任何"因为认识某个符号"的语义。

**这不是答案计算**

它只把"在不在一个声明的小域里、在的话排第几"写成一个数。哪个符号是对的、该发
什么，这里一个字都没有。
"""
from __future__ import annotations

import math
from typing import Any, Sequence

__all__ = [
    "DECLARED_IDENTITY_COORDINATE_NAME",
    "DECLARED_IDENTITY_DOMAIN_SOURCE",
    "DECLARED_IDENTITY_FORMULA_EXPRESSION",
    "DECLARED_IDENTITY_FORMULA_ID",
    "DECLARED_IDENTITY_FORMULA_IDS",
    "DECLARED_IDENTITY_MISSING_RULE",
    "DeclaredIdentityError",
    "declared_identity_value",
    "require_declared_identity_formula",
]

# 公式 id（声明的一部分；未知 id 一律失败闭合，绝不回退到另一条公式）。
DECLARED_IDENTITY_FORMULA_ID = "declared-symbol-identity-v1"
DECLARED_IDENTITY_FORMULA_IDS: tuple[str, ...] = (DECLARED_IDENTITY_FORMULA_ID,)
# 公式的**文字表达**（写进两侧的声明，可复算、可对照；不是第二份实现）。
DECLARED_IDENTITY_FORMULA_EXPRESSION = (
    "(index_in_declared_symbol_domain + 1) / (len(declared_symbol_domain) + 1)")
# 这条坐标的声明名字（观察侧与动作侧用同一个名字称呼同一条坐标）。
DECLARED_IDENTITY_COORDINATE_NAME = "declared_symbol_identity"
# 值域从哪来：**调用方自己声明的**取值域（本项目里动作参数声明的 `values` 与
# 观察侧声明的产出符号域读的是同一份常量）。这里不另抄一份符号表。
DECLARED_IDENTITY_DOMAIN_SOURCE = (
    "the parameter's own declared value domain ('values')")
# "缺失时是什么"：缺参一律拒绝，绝不用空 default 顶替；某个动作没有声明这个
# 参数时，它的整块坐标保持 0.0（结构上不适用，不是"缺失默认值"）。
DECLARED_IDENTITY_MISSING_RULE = (
    "a missing parameter is refused (never substituted with an empty default); a "
    "parameter block that an action does not declare stays 0.0 because it is "
    "structurally not applicable")


class DeclaredIdentityError(ValueError):
    """身份坐标的声明不成立：拒绝，绝不猜一个能跑起来的取值。"""


def require_declared_identity_formula(formula: Any) -> str:
    """公式 id 的取值闭集（未知 id 失败闭合，绝不静默换一条公式）。"""
    if not isinstance(formula, str) or formula not in DECLARED_IDENTITY_FORMULA_IDS:
        raise DeclaredIdentityError(
            f"unknown declared identity formula {formula!r}; the declared "
            f"formulas are {list(DECLARED_IDENTITY_FORMULA_IDS)}")
    return formula


def _checked_domain(domain: Any) -> tuple[int, ...]:
    """声明的身份域：非空、元素是整数（布尔不算）、无重复。"""
    if isinstance(domain, (str, bytes)) or not isinstance(domain, Sequence):
        raise DeclaredIdentityError(
            "the declared identity domain must be a non-empty sequence of "
            "integer values")
    values: list[int] = []
    for item in domain:
        if isinstance(item, bool) or not isinstance(item, int):
            raise DeclaredIdentityError(
                "every declared identity domain value must be an integer "
                "(a bool is not an integer here)")
        values.append(int(item))
    if not values:
        raise DeclaredIdentityError(
            "the declared identity domain must not be empty: an empty domain "
            "would make every value 'outside' and the coordinate meaningless")
    if len(set(values)) != len(values):
        raise DeclaredIdentityError(
            "the declared identity domain cannot repeat a value: the ordinal of "
            "a value would be ambiguous")
    return tuple(values)


def _checked_outside_value(value: Any) -> float:
    """域外取值：有限，且**必须**落在域内取值的开区间之外。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DeclaredIdentityError("outside_value must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise DeclaredIdentityError("outside_value must be finite")
    if 0.0 < number < 1.0:
        # 域内取值全部落在 (0, 1) 的开区间里（1/(n+1) … n/(n+1)），域外取值若也
        # 落在这里，"这个值在不在声明域里"就不可读了。
        raise DeclaredIdentityError(
            "outside_value must not lie inside (0, 1): every in-domain identity "
            "value lies there, so an in-range outside value would make 'is this "
            "value in the declared domain' unreadable")
    return number


def declared_identity_value(
    value: Any, *, domain: Sequence[int], outside_value: float,
) -> float:
    """声明的身份坐标（**唯一**实现）：域内 ``(序号+1)/(域宽+1)``，域外 ``outside_value``。

    域内序号是**声明域里的位置**（0 起），因此这条坐标保序；域宽 ``n`` 时取值是
    ``1/(n+1) … n/(n+1)``。未知/域外的值得到声明的域外取值——绝不"猜一个最近的
    符号"，也绝不返回域内取值。
    """
    values = _checked_domain(domain)
    outside = _checked_outside_value(outside_value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise DeclaredIdentityError(
            "an identity value must be an integer (a declared domain value)")
    try:
        ordinal = values.index(int(value))
    except ValueError:
        return outside
    return (ordinal + 1) / float(len(values) + 1)
