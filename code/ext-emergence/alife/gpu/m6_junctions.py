"""M6 persistent local junction graph.

A junction is only a physical interface edge. It carries no species/group/partner label.
Creation may be driven unilaterally by one endpoint; maintenance and transport remain
explicitly paid/conserved low-level physics.
"""
from __future__ import annotations

import numpy as np
import taichi as ti

from . import init_vulkan
from .m6_config import M6Config


class M6Junctions:
    def __init__(self, cfg: M6Config):
        init_vulkan()
        B = int(cfg.max_junctions)
        N = int(cfg.n_max)
        self.B, self.N = B, N

        self.alive = ti.field(dtype=ti.i32, shape=B)
        self.a = ti.field(dtype=ti.i32, shape=B)
        self.b = ti.field(dtype=ti.i32, shape=B)
        self.strength = ti.field(dtype=ti.f32, shape=B)
        self.permeability = ti.field(dtype=ti.f32, shape=B)
        self.rest_length = ti.field(dtype=ti.f32, shape=B)
        self.last_energy_flow = ti.field(dtype=ti.f32, shape=B)  # + a -> b
        self.desired_material_flow = ti.field(dtype=ti.i32, shape=(B, 4))  # + a -> b
        self.actual_material_flow = ti.field(dtype=ti.i32, shape=(B, 4))

        # Deterministic adjacency rebuilt after topology changes.
        self.degree = ti.field(dtype=ti.i32, shape=N)
        self.offset = ti.field(dtype=ti.i32, shape=N + 1)
        self.cursor = ti.field(dtype=ti.i32, shape=N)
        self.adj_edge = ti.field(dtype=ti.i32, shape=2 * B)
        self.adj_other = ti.field(dtype=ti.i32, shape=2 * B)

        # Deterministic free slots / engineering capacity accounting.
        self.free_list = ti.field(dtype=ti.i32, shape=B)
        self.free_count = ti.field(dtype=ti.i32, shape=1)
        self.capacity_blocked = ti.field(dtype=ti.i32, shape=1)

        self.alive.fill(0)
        self.a.fill(-1)
        self.b.fill(-1)
        self.strength.fill(0.0)
        self.permeability.fill(0.0)
        self.rest_length.fill(0.0)
        self.last_energy_flow.fill(0.0)
        self.desired_material_flow.fill(0)
        self.actual_material_flow.fill(0)
        self.degree.fill(0)
        self.offset.fill(0)
        self.cursor.fill(0)
        self.adj_edge.fill(-1)
        self.adj_other.fill(-1)
        self.free_list.from_numpy(np.arange(B, dtype=np.int32))
        self.free_count[0] = B
        self.capacity_blocked[0] = 0

    def alive_count_host(self) -> int:
        return int(np.count_nonzero(self.alive.to_numpy()))

    def pairs_host(self) -> np.ndarray:
        alive = self.alive.to_numpy().astype(bool)
        if not np.any(alive):
            return np.zeros((0, 2), dtype=np.int32)
        return np.stack([self.a.to_numpy()[alive], self.b.to_numpy()[alive]], axis=1)
