"""GPU-1：化学场容器（资源 / 标记 / 损伤 / 梯度）。

与 CPU `alife.world.Fields` 一一对应；本模块只搬运已有更新式，不新增任何生命机制。

分阶段 API（GPU-2 需要，不能把 `step()` 当黑盒）：
- `step_regen()`：资源再生（对应 engine.step 第 1 步）
- `step_diffuse()`：标记扩散+衰减（对应第 2 步）
- `step()`：便捷组合 = regen + diffuse（仅 GPU-1 场阶段）
- `total_resource()/total_marker()`：f32 归约，**只能用于统计，不能用于能量账本**
  （GPU f32 归约误差约 1.3e-6，CPU 账本要求 <1e-9；账本须 CPU f64/定点，且不能每步回传）。
"""

from __future__ import annotations

import numpy as np
import taichi as ti

from ..config import Config
from . import init_vulkan
from . import kernels


class GPUFields:
    """资源场、标记场、(静态) 损伤场、梯度缓冲。"""

    def __init__(self, cfg: Config):
        init_vulkan()
        self.cfg = cfg
        G, C = cfg.grid, cfg.markers
        self.G, self.C = G, C
        self.resource = ti.field(dtype=ti.f32, shape=(G, G))
        self.target = ti.field(dtype=ti.f32, shape=(G, G))
        self.marker_a = ti.field(dtype=ti.f32, shape=(C, G, G))
        self.marker_b = ti.field(dtype=ti.f32, shape=(C, G, G))
        self.marker_is_a = True
        self.damage = ti.field(dtype=ti.f32, shape=(G, G))
        self.grad = ti.field(dtype=ti.f32, shape=(C + 1, 2, G, G))
        # M4B：初始为 0、不扩散、不自动衰减的持久局部世界状态。
        self.persistent_substrate = ti.field(dtype=ti.f32, shape=(G, G))
        # 单步写入汇总缓冲；每步清零，不进入 checkpoint。
        self.persistent_substrate_delta = ti.field(dtype=ti.f32, shape=(G, G))
        # GPU-4 每步临时缓冲（粒子相位用）：按格需求/缩放、占据计数、3x3 邻居数
        self.cell_demand = ti.field(dtype=ti.f32, shape=(G, G))
        self.absorb_scale = ti.field(dtype=ti.f32, shape=(G, G))
        self.occ = ti.field(dtype=ti.i32, shape=(G, G))
        self.nb = ti.field(dtype=ti.f32, shape=(G, G))

    def reset_step_buffers(self) -> None:
        self.cell_demand.fill(0.0)
        self.absorb_scale.fill(1.0)
        self.occ.fill(0)
        self.nb.fill(0.0)
        self.persistent_substrate_delta.fill(0.0)

    # ---------- 数据搬运（只在初始化 / 对照 / checkpoint 时用） ----------

    def load_from_cpu_fields(self, cpu_fields) -> None:
        self.resource.from_numpy(np.ascontiguousarray(cpu_fields.resource.astype(np.float32)))
        self.target.from_numpy(np.ascontiguousarray(cpu_fields.target.astype(np.float32)))
        self.damage.from_numpy(np.ascontiguousarray(cpu_fields.damage.astype(np.float32)))
        self.marker_a.from_numpy(np.ascontiguousarray(cpu_fields.marker.astype(np.float32)))
        self.persistent_substrate.fill(0.0)
        self.persistent_substrate_delta.fill(0.0)
        self.marker_is_a = True

    def marker_numpy(self) -> np.ndarray:
        return self.marker_current().to_numpy()

    def marker_current(self):
        """当前有效的标记场缓冲（双缓冲轮换后）。"""
        return self.marker_a if self.marker_is_a else self.marker_b

    def resource_numpy(self) -> np.ndarray:
        return self.resource.to_numpy()

    def grad_numpy(self) -> np.ndarray:
        return self.grad.to_numpy()

    # ---------- 分阶段更新（顺序必须与 engine.step 一致） ----------

    def step_regen(self) -> None:
        """资源再生。"""
        kernels.regen(self.resource, self.target, self.G, self.cfg.resource_regen)

    def step_diffuse(self) -> None:
        """标记扩散+衰减（双缓冲：读旧写新）。粒子发射（emit）属于 GPU-2，尚未实现。"""
        src = self.marker_a if self.marker_is_a else self.marker_b
        dst = self.marker_b if self.marker_is_a else self.marker_a
        kernels.diffuse_decay(
            src, dst, self.G, self.C, self.cfg.marker_diffusion, self.cfg.marker_decay
        )
        self.marker_is_a = not self.marker_is_a

    def step(self) -> None:
        """GPU-1 便捷组合：regen → diffuse。GPU-2 起请用分阶段 API 并显式插入 emit。"""
        self.step_regen()
        self.step_diffuse()

    def compute_gradients(self) -> None:
        src = self.marker_a if self.marker_is_a else self.marker_b
        kernels.gradients(self.resource, src, self.grad, self.G, self.C)

    def total_resource(self) -> float:
        return float(self.resource.to_numpy(dtype=np.float64).sum())

    # ---------- 统计归约（f32，仅统计用；不是账本） ----------

    def total_resource(self) -> float:
        return float(self.resource.to_numpy(dtype=np.float64).sum())

    def total_marker(self) -> np.ndarray:
        return self.marker_numpy().astype(np.float64).sum(axis=(1, 2))
