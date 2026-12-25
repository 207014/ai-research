"""M5 dynamic bond graph storage.

Edge slots are engineering capacity only. Biological/group identity never appears here.
"""
from __future__ import annotations

import numpy as np
import taichi as ti

from . import init_vulkan
from .m5_config import M5Config


class M5Bonds:
    def __init__(self, cfg: M5Config):
        init_vulkan()
        B = int(cfg.max_bonds)
        N = int(cfg.n_max)
        self.B, self.N = B, N

        self.alive = ti.field(dtype=ti.i32, shape=B)
        self.a = ti.field(dtype=ti.i32, shape=B)
        self.b = ti.field(dtype=ti.i32, shape=B)
        self.strength = ti.field(dtype=ti.f32, shape=B)
        self.rest_length = ti.field(dtype=ti.f32, shape=B)
        self.last_flow = ti.field(dtype=ti.f32, shape=B)

        # Rebuilt deterministic adjacency: degree -> prefix offsets -> edge ids.
        self.degree = ti.field(dtype=ti.i32, shape=N)
        self.offset = ti.field(dtype=ti.i32, shape=N + 1)
        self.cursor = ti.field(dtype=ti.i32, shape=N)
        self.adj_edge = ti.field(dtype=ti.i32, shape=2 * B)
        self.adj_other = ti.field(dtype=ti.i32, shape=2 * B)

        # Deterministic free edge slots.
        self.free_list = ti.field(dtype=ti.i32, shape=B)
        self.free_count = ti.field(dtype=ti.i32, shape=1)

        self.alive.fill(0)
        self.a.fill(-1)
        self.b.fill(-1)
        self.strength.fill(0.0)
        self.rest_length.fill(0.0)
        self.last_flow.fill(0.0)
        free = np.arange(B, dtype=np.int32)
        self.free_list.from_numpy(free)
        self.free_count[0] = B
        self.degree.fill(0)
        self.offset.fill(0)
        self.cursor.fill(0)
        self.adj_edge.fill(-1)
        self.adj_other.fill(-1)

    def alive_count_host(self) -> int:
        return int(np.count_nonzero(self.alive.to_numpy()))
