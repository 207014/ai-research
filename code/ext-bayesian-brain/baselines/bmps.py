"""Baseline: BMPS — 学习权重 w: VOC = w1*VOI1 + w2*VPI + w3*VPI_sub - w4*cost"""
from __future__ import annotations

import numpy as np

from worlds.small_pomdp import SmallPOMDP, KAPPA, P_C


class BMPS:
    def __init__(self, world: SmallPOMDP):
        self.world = world
        # 初始权重（来自论文的默认值）
        self.w = np.array([1.0, 0.5, 0.3, 1.0])

    def act(self, belief: float) -> int:
        """belief: P(θ=0)。返回最优动作。"""
        # 计算 VOI_1, VPI, VPI_sub, cost
        q0 = belief * 1.0
        q1 = (1 - belief) * 1.0
        s_b = max(q0, q1)

        p_o0 = belief * P_C + (1 - belief) * (1 - P_C)
        p_o1 = 1 - p_o0
        b_o0 = belief * P_C / max(p_o0, 1e-12)
        b_o1 = belief * (1 - P_C) / max(p_o1, 1e-12)
        s_o0 = max(b_o0, 1 - b_o0)
        s_o1 = max(b_o1, 1 - b_o1)

        voi1 = p_o0 * s_o0 + p_o1 * s_o1 - s_b
        vpi = 1.0 - s_b  # 完美信息价值上界
        vpi_sub = voi1    # 简化：子集 VPI 用一步 VOI 代替
        cost = KAPPA

        voc = self.w[0]*voi1 + self.w[1]*vpi + self.w[2]*vpi_sub - self.w[3]*cost
        if voc > 0:
            return 2  # 计算
        return 0 if q0 > q1 else 1


# ---- 数值测试 ----
if __name__ == "__main__":
    world = SmallPOMDP(n_grid=21)
    bmps = BMPS(world)
    # 初始权重下，belief=0.5 应该选计算
    assert bmps.act(0.5) == 2
    print("bmps.py 数值测试通过。")
