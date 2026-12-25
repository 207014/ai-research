"""C1 的可学习表示：在线训练的循环主体（取代查表读出）。

设计约束（与项目既有契约一致）：
- 只吃原始比特（8 位窗口 + 当前动作），**不含任何手写统计量**；
- 每个 tick 在线更新一次（truncated BPTT，1 步），不批量重训；
- 全部参数用 float.hex() 存进 state，可进 checkpoint；
- 确定性：初值由 splitmix64 派生，不依赖随机数发生器状态。

对照不是"新造的消融"：项目历史里已有查表版在同一个流上的成绩
（receipts/lesson2_final.json 与 docs/统一推导-一次闭环.md 第 3 节），
本模块直接与那些历史数字比。
"""

from __future__ import annotations

import math

from ..t1.world import u64

HIDDEN = 16
INPUT = 9  # 8 位窗口 + 当前动作


def _h(value: float) -> str:
    return float(value).hex()


def _f(text: str) -> float:
    return float.fromhex(text)


def _u01(*parts: int) -> float:
    return (u64(*parts) >> 11) / float(1 << 53)


def default_state(seed: int, hidden: int = HIDDEN) -> dict:
    scale = 1.0 / math.sqrt(INPUT + hidden)
    return {
        "seed": int(seed),
        "hidden": int(hidden),
        "t": 0,
        "Wx": [[_h((_u01(seed, 1, j, k) - 0.5) * 2 * scale) for k in range(INPUT)]
               for j in range(hidden)],
        "Wh": [[_h((_u01(seed, 2, j, k) - 0.5) * 2 * scale) for k in range(hidden)]
               for j in range(hidden)],
        "b": [_h(0.0) for _ in range(hidden)],
        "v": [_h((_u01(seed, 3, j) - 0.5) * 2 * scale) for j in range(hidden)],
        "c": _h(0.0),
        "h": [_h(0.0) for _ in range(hidden)],
    }


def _sigmoid(x: float) -> float:
    if x < -60.0:
        return 0.0
    if x > 60.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def features(x9: int, hidden: int = HIDDEN) -> list[float]:
    return [1.0 if (x9 >> (INPUT - 1 - j)) & 1 else 0.0 for j in range(INPUT)]


def predict(state: dict, x9: int) -> float:
    xs = features(x9)
    hprev = [_f(v) for v in state["h"]]
    total = _f(state["c"])
    for j in range(state["hidden"]):
        z = _f(state["b"][j])
        wx = state["Wx"][j]
        for k in range(INPUT):
            z += _f(wx[k]) * xs[k]
        wh = state["Wh"][j]
        for m in range(state["hidden"]):
            z += _f(wh[m]) * hprev[m]
        total += _f(state["v"][j]) * math.tanh(z)
    return _sigmoid(total)


def learn(state: dict, x9: int, y: int, lr: float = 0.05) -> float:
    """在线一步：前向 → 反传一步 → 更新，返回损失。"""
    xs = features(x9)
    hidden = state["hidden"]
    hprev = [_f(v) for v in state["h"]]
    z = [0.0] * hidden
    a = [0.0] * hidden
    for j in range(hidden):
        total = _f(state["b"][j])
        wx = state["Wx"][j]
        for k in range(INPUT):
            total += _f(wx[k]) * xs[k]
        wh = state["Wh"][j]
        for m in range(hidden):
            total += _f(wh[m]) * hprev[m]
        z[j] = total
        a[j] = math.tanh(total)
    out = _f(state["c"])
    for j in range(hidden):
        out += _f(state["v"][j]) * a[j]
    p = _sigmoid(out)
    loss = -math.log(p if y else 1.0 - p) if 0.0 < p < 1.0 else 40.0

    d_out = p - float(y)
    c = _f(state["c"]) - lr * d_out
    state["c"] = _h(c)
    v = [_f(value) for value in state["v"]]
    d_a = [d_out * v[j] * (1.0 - a[j] * a[j]) for j in range(hidden)]
    new_v = [v[j] - lr * d_out * a[j] for j in range(hidden)]
    state["v"] = [_h(value) for value in new_v]
    for j in range(hidden):
        b = _f(state["b"][j]) - lr * d_a[j]
        state["b"][j] = _h(b)
        wx = [_f(value) for value in state["Wx"][j]]
        new_wx = [wx[k] - lr * d_a[j] * xs[k] for k in range(INPUT)]
        state["Wx"][j] = [_h(value) for value in new_wx]
        wh = [_f(value) for value in state["Wh"][j]]
        new_wh = [wh[m] - lr * d_a[j] * hprev[m] for m in range(hidden)]
        state["Wh"][j] = [_h(value) for value in new_wh]
    state["h"] = [_h(a[j]) for j in range(hidden)]
    state["t"] = int(state["t"]) + 1
    return loss
