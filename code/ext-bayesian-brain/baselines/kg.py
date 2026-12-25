"""Baseline: Knowledge Gradient — 选 VOI_1 最大的动作"""
from __future__ import annotations

from worlds.small_pomdp import SmallPOMDP, KAPPA, P_C


class KG:
    def __init__(self, world: SmallPOMDP):
        self.world = world

    def act(self, belief: float) -> int:
        """belief: P(θ=0)。返回最优动作。

        KG 规则：选 VOI_1 最大的动作。
        VOI_1(a) = E[S(b')] - S(b) 对计算动作
        VOI_1(a) = 0 对外部动作
        """
        # 外部动作
        q0 = belief * 1.0
        q1 = (1 - belief) * 1.0
        best_external = 0 if q0 > q1 else 1

        # 计算动作的 VOI_1
        p_o0 = belief * P_C + (1 - belief) * (1 - P_C)
        p_o1 = 1 - p_o0
        b_o0 = belief * P_C / max(p_o0, 1e-12)
        b_o1 = belief * (1 - P_C) / max(p_o1, 1e-12)
        s_b = max(q0, q1)
        s_o0 = max(b_o0, 1 - b_o0)
        s_o1 = max(b_o1, 1 - b_o1)
        voi1_compute = p_o0 * s_o0 + p_o1 * s_o1 - s_b - KAPPA

        if voi1_compute > 0:
            return 2  # 表示计算动作
        return best_external


# ---- 数值测试 ----
if __name__ == "__main__":
    world = SmallPOMDP(n_grid=21)
    kg = KG(world)
    # 当 belief=0.5，VOI_1 > 0，应该选计算
    assert kg.act(0.5) == 2
    # 当 belief=0.0 或 1.0，VOI_1 = 0，应该选外部动作
    assert kg.act(0.0) in [0, 1]
    assert kg.act(1.0) in [0, 1]
    print("kg.py 数值测试通过。")
