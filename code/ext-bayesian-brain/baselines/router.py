"""Baseline: 普通 Router — 神经网络直接输出动作分数"""
from __future__ import annotations

import numpy as np

from worlds.small_pomdp import SmallPOMDP


class Router:
    def __init__(self, world: SmallPOMDP):
        self.world = world
        # 随机初始化的线性层：score = w * belief + b
        self.w = np.random.randn(3)  # 3 个动作
        self.b = np.random.randn(3)

    def act(self, belief: float) -> int:
        """belief: P(θ=0)。返回最优动作。"""
        x = np.array([belief, 1 - belief, belief * (1 - belief)])
        scores = self.w * x + self.b
        return int(np.argmax(scores))


# ---- 数值测试 ----
if __name__ == "__main__":
    world = SmallPOMDP(n_grid=21)
    router = Router(world)
    # Router 是随机的，只检查输出在合法范围
    assert router.act(0.5) in [0, 1, 2]
    print("router.py 数值测试通过。")
