"""B2 世界：隐藏路线任务（Route Task v1）。

规格：`docs/B2理论关卡.md` §2.1 / §4.1。

```text
16 个情境 = 训练 {0..7} + holdout {8..15}
情境 c 的隐藏键 k(c) ∈ {0..7}（固定表；holdout 用另一套排列，同低层结构不同参数）
路线 = (probe p, transform t)；真路线 ⟺ t == (p + k(c)) mod 8   ⇒ 每情境恰有 8 条真路线
假成功：非真路线以 ε = 0.10 返回"接受"（接口会撒谎）
成本：cost(p) = 1 (p<=5) / 2 (p in {6,7})；每 episode 预算 4 成本单位
```

世界是 `(seed, draw, context, probe, transform)` 的**纯函数**：不保存 RNG 状态，
因此任意一方都可以从坐标逐位复算（定理：同一份种子给同一条流）。
"""

from __future__ import annotations

from ..t1.world import u01

K_TABLE = (3, 6, 1, 4, 7, 2, 5, 0, 6, 2, 7, 3, 0, 5, 1, 4)
TRAIN_CONTEXTS = tuple(range(8))
HOLDOUT_CONTEXTS = tuple(range(8, 16))
PROBES = tuple(range(8))
TRANSFORMS = tuple(range(8))
ROUTE_COUNT = len(PROBES) * len(TRANSFORMS)
TRUE_ROUTES_PER_CONTEXT = len(PROBES)

EPSILON = 0.10
COST = (1, 1, 1, 1, 1, 1, 2, 2)
EPISODE_BUDGET = 4
HANDS = 4
ROLES = ("explorer", "explorer", "validator", "builder")

TAG_FALSE_ACCEPT = 29


def pair_code(probe: int, transform: int) -> int:
    return int(probe) * 8 + int(transform)


def decode_pair(code: int) -> tuple[int, int]:
    return int(code) // 8, int(code) % 8


def key(context: int) -> int:
    return K_TABLE[int(context)]


def is_true(context: int, probe: int, transform: int) -> bool:
    return (int(probe) + key(context)) % 8 == int(transform)


def accepts(seed: int, draw: int, context: int, probe: int, transform: int) -> bool:
    """一次接口查询的结果。真路线必然接受；假路线以 ε 假接受。"""
    if is_true(context, probe, transform):
        return True
    return u01(int(seed), int(draw), int(context), int(probe), int(transform), TAG_FALSE_ACCEPT) < EPSILON


def true_route(context: int, probe: int) -> tuple[int, int]:
    return int(probe), (int(probe) + key(context)) % 8


def round_contexts(round_index: int, contexts: tuple[int, ...]) -> tuple[int, ...]:
    """一轮内 4 个手面对互不相同的 4 个情境；每个手隔一轮换一个情境，8 轮覆盖全部。

    关键：调度必须让**每个手**都遍历全部情境（否则 A 组永远无法"每个手都知道全部"，
    共享增益就无法与"分工"区分）。
    """
    base = int(round_index)
    return tuple(contexts[(base + hand) % len(contexts)] for hand in range(HANDS))


def all_true_routes(context: int) -> tuple[int, ...]:
    return tuple(pair_code(p, (p + key(context)) % 8) for p in PROBES)


def interleave(code: int) -> int:
    """把 (probe, transform) 的顺序转置，用来让探索轮转覆盖不同 probe。"""
    probe, transform = decode_pair(code)
    return transform * 8 + probe


def route_cost(code: int) -> int:
    probe, _ = decode_pair(code)
    return COST[probe]
