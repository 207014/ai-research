"""三类局部化学场：资源、标记（信号）、损伤。

只有场方程，没有任何"细胞"概念。所有场的演化都是局部的：
沉积、扩散、衰减、再生。
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .config import Config


class Fields:
    """资源场 resource、标记场 marker、(静态) 损伤场 damage。"""

    def __init__(self, cfg: Config, rng: np.random.Generator):
        G = cfg.grid
        self.G = G
        self.C = cfg.markers

        # 资源目标场：平滑斑块。资源可以再生，但总量有限（有注入、有耗尽）。
        noise = rng.standard_normal((G, G))
        noise = gaussian_filter(noise, sigma=G / 32.0, mode="wrap")
        scale = float(np.abs(noise).max()) + 1e-12
        target = cfg.resource_base * (1.0 + cfg.resource_patch * noise / scale)
        self.target = np.clip(target, 0.05, None)
        # 初始资源量只是初始条件：默认等于目标场（满），可调低以避免"史前资源库"造成的大起大落。
        self.resource = self.target * cfg.init_resource_frac

        # 标记场：粒子分泌化学信号，扩散 + 衰减，形成有特征长度的浓度核。
        self.marker = np.zeros((self.C, G, G), dtype=np.float64)

        # 损伤场：静态的空间不均匀环境压力（例如氧化压力），只作用于暴露表面。
        d = rng.standard_normal((G, G))
        d = gaussian_filter(d, sigma=G / 16.0, mode="wrap")
        d -= d.min()
        d = d / (d.max() + 1e-12)
        self.damage = np.clip(cfg.damage_base * (1.0 + cfg.damage_patch * (2.0 * d - 1.0)), 0.0, None)

        # 预分配梯度缓冲：grad[0] = 资源梯度，grad[1..C] = 各标记场梯度
        # 所有化学场对粒子都是"可感知的局部浓度"，这是唯一的感知通道。
        self.grad = np.zeros((self.C + 1, 2, G, G), dtype=np.float64)

    # ---------- 场方程 ----------

    def diffuse_markers(self, k: float, decay: float) -> None:
        """四邻域平均扩散 + 一阶衰减。特征长度 L ~ sqrt(D/lambda)。"""
        M = self.marker
        nb = 0.25 * (
            np.roll(M, 1, axis=1)
            + np.roll(M, -1, axis=1)
            + np.roll(M, 1, axis=2)
            + np.roll(M, -1, axis=2)
        )
        M *= 1.0 - k
        M += k * nb
        M *= decay

    def compute_gradients(self) -> None:
        """中心差分梯度（环面边界）。粒子只读这一层局部信息。"""
        R = self.resource
        self.grad[0, 0] = 0.5 * (np.roll(R, -1, axis=1) - np.roll(R, 1, axis=1))
        self.grad[0, 1] = 0.5 * (np.roll(R, -1, axis=0) - np.roll(R, 1, axis=0))
        M = self.marker
        self.grad[1:, 0] = 0.5 * (np.roll(M, -1, axis=2) - np.roll(M, 1, axis=2))
        self.grad[1:, 1] = 0.5 * (np.roll(M, -1, axis=1) - np.roll(M, 1, axis=1))

    def total_resource(self) -> float:
        return float(self.resource.sum())

    def total_marker(self) -> np.ndarray:
        return self.marker.sum(axis=(1, 2))
