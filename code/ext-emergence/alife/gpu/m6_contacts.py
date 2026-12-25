"""Transient M6 contact-interface storage.

Contacts are rebuilt from geometry every step. They are not biological relations.
Desired/actual material flux is stored explicitly so multi-neighbor donor competition can
be scaled against one shared inventory before any transfer commits.
"""
from __future__ import annotations

import numpy as np
import taichi as ti

from . import init_vulkan
from .m6_config import M6Config


class M6Contacts:
    def __init__(self, cfg: M6Config):
        init_vulkan()
        C = int(cfg.max_contacts)
        N = int(cfg.n_max)
        self.C, self.N = C, N

        self.count = ti.field(dtype=ti.i32, shape=1)
        self.a = ti.field(dtype=ti.i32, shape=C)
        self.b = ti.field(dtype=ti.i32, shape=C)
        self.distance = ti.field(dtype=ti.f32, shape=C)
        self.overlap = ti.field(dtype=ti.f32, shape=C)
        self.permeability = ti.field(dtype=ti.f32, shape=C)
        self.desired_material_flow = ti.field(dtype=ti.i32, shape=(C, 4))  # + a->b, - b->a
        self.actual_material_flow = ti.field(dtype=ti.i32, shape=(C, 4))
        self.donor_demand = ti.field(dtype=ti.i32, shape=(N, 4))
        # Deterministic parallel pair construction scratch.  Each body counts only q>p,
        # then a tiny serial prefix sum assigns a stable p-major contact range.  This is
        # engineering bookkeeping only; it does not alter contact physics.
        self.pair_count = ti.field(dtype=ti.i32, shape=N)
        self.pair_offset = ti.field(dtype=ti.i32, shape=N + 1)
        # Exact sorted contact adjacency.  The pair list stores each p<q edge once; these
        # arrays expand it to both directions in ascending neighbor-slot order so per-body
        # floating accumulation matches the historical q-ascending scan exactly.
        self.neighbor_count = ti.field(dtype=ti.i32, shape=N)
        self.neighbor_offset = ti.field(dtype=ti.i32, shape=N + 1)
        self.neighbor_cursor = ti.field(dtype=ti.i32, shape=N)
        self.neighbors = ti.field(dtype=ti.i32, shape=2 * C)
        self.capacity_blocked = ti.field(dtype=ti.i32, shape=1)

        self.count[0] = 0
        self.a.fill(-1)
        self.b.fill(-1)
        self.distance.fill(0.0)
        self.overlap.fill(0.0)
        self.permeability.fill(0.0)
        self.desired_material_flow.fill(0)
        self.actual_material_flow.fill(0)
        self.donor_demand.fill(0)
        self.pair_count.fill(0)
        self.pair_offset.fill(0)
        self.neighbor_count.fill(0)
        self.neighbor_offset.fill(0)
        self.neighbor_cursor.fill(0)
        self.neighbors.fill(-1)
        self.capacity_blocked[0] = 0

    def count_host(self) -> int:
        return int(self.count[0])

    def pairs_host(self) -> np.ndarray:
        n = self.count_host()
        if n <= 0:
            return np.zeros((0, 2), dtype=np.int32)
        return np.stack([self.a.to_numpy()[:n], self.b.to_numpy()[:n]], axis=1)
