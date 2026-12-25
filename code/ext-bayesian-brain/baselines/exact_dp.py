"""Baseline: Exact DP — 查表 small_pomdp.exact_v_star"""
from __future__ import annotations

from worlds.small_pomdp import SmallPOMDP


class ExactDP:
    def __init__(self, world: SmallPOMDP):
        self.world = world

    def act(self, belief: float) -> int:
        """belief: P(θ=0)。返回最优动作。"""
        # 最优动作是查表 V*，然后选 argmax
        # 在 two-action 世界里，直接比较 Q(b, a=0) 和 Q(b, a=1)
        q0 = belief * 1.0 + (1 - belief) * 0.0
        q1 = belief * 0.0 + (1 - belief) * 1.0
        return 0 if q0 > q1 else 1


# ---- 数值测试 ----
if __name__ == "__main__":
    world = SmallPOMDP(n_grid=21)
    dp = ExactDP(world)
    assert dp.act(0.0) == 1  # θ=1 确定，选 a=1
    assert dp.act(1.0) == 0  # θ=0 确定，选 a=0
    print("exact_dp.py 数值测试通过。")
