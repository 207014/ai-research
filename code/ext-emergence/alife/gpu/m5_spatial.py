"""Deterministic GPU spatial index for M5 local physics.

The index is rebuilt from primitive-unit slots in ascending slot order. No atomics are used,
so same seed does not depend on Vulkan scheduling order.
"""
import taichi as ti

from . import init_vulkan
from .m5_config import M5Config


@ti.kernel
def _rebuild_spatial(
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    cell_count: ti.template(),
    cell_offset: ti.template(),
    cell_cursor: ti.template(),
    members: ti.template(),
    unit_cell: ti.template(),
    N: ti.i32,
    G: ti.i32,
):
    for c in range(G * G):
        cell_count[c] = 0
    for p in range(N):
        unit_cell[p] = -1

    ti.loop_config(serialize=True)
    for p in range(N):
        if phase[p] != 0:
            ix = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_x[p]), ti.i32)))
            iy = ti.max(0, ti.min(G - 1, ti.cast(ti.floor(pos_y[p]), ti.i32)))
            cid = iy * G + ix
            unit_cell[p] = cid
            cell_count[cid] += 1

    ti.loop_config(serialize=True)
    for c in range(G * G + 1):
        if c == 0:
            cell_offset[c] = 0
        else:
            cell_offset[c] = cell_offset[c - 1] + cell_count[c - 1]

    for c in range(G * G):
        cell_cursor[c] = cell_offset[c]
    for k in range(N):
        members[k] = -1

    ti.loop_config(serialize=True)
    for p in range(N):
        cid = unit_cell[p]
        if cid >= 0:
            k = cell_cursor[cid]
            members[k] = p
            cell_cursor[cid] = k + 1


class M5SpatialIndex:
    def __init__(self, cfg: M5Config):
        init_vulkan()
        G, N = int(cfg.grid), int(cfg.n_max)
        self.G, self.N = G, N
        self.cell_count = ti.field(dtype=ti.i32, shape=G * G)
        self.cell_offset = ti.field(dtype=ti.i32, shape=G * G + 1)
        self.cell_cursor = ti.field(dtype=ti.i32, shape=G * G)
        self.members = ti.field(dtype=ti.i32, shape=N)
        self.unit_cell = ti.field(dtype=ti.i32, shape=N)
        self.cell_count.fill(0)
        self.cell_offset.fill(0)
        self.cell_cursor.fill(0)
        self.members.fill(-1)
        self.unit_cell.fill(-1)

    def rebuild(self, units) -> None:
        _rebuild_spatial(
            units.phase,
            units.pos_x,
            units.pos_y,
            self.cell_count,
            self.cell_offset,
            self.cell_cursor,
            self.members,
            self.unit_cell,
            self.N,
            self.G,
        )
