"""Observer-only GPU packing buffers for M6.

The live viewer must never change world dynamics. These buffers only gather already-committed
world state into a few contiguous arrays so observation does not force dozens of independent
GPU->CPU transfers per frame.
"""
import taichi as ti

from . import init_vulkan
from .m6_config import M6Config
from .m6_geometry import body_radius_from_material


@ti.kernel
def _pack_motion_state(
    phase: ti.template(), pos_x: ti.template(), pos_y: ti.template(),
    vel_x: ti.template(), vel_y: ti.template(), work_energy: ti.template(),
    material: ti.template(), pid: ti.template(), genome_len: ti.template(),
    builder_slot: ti.template(), builder_pid: ti.template(),
    active_slots: ti.template(), active_count: ti.template(),
    free_units: ti.template(), free_count: ti.template(),
    junction_alive: ti.template(), junction_a: ti.template(), junction_b: ti.template(),
    junction_strength: ti.template(), junction_rest_length: ti.template(),
    junction_last_energy_flow: ti.template(), junction_permeability: ti.template(),
    body_float: ti.types.ndarray(dtype=ti.f32, ndim=2),
    body_int: ti.types.ndarray(dtype=ti.i64, ndim=2),
    junction_int: ti.template(), junction_float: ti.template(),
    N: ti.i32, B: ti.i32, material_scale: ti.i32,
    base_radius: ti.f32, reference_mass: ti.f32,
):
    active_n = active_count[0]
    for row in range(active_n):
        p = active_slots[row]
        total = 0
        for k in ti.static(range(4)):
            total += material[p, k]
        body_float[row, 0] = pos_x[p]
        body_float[row, 1] = pos_y[p]
        body_float[row, 2] = vel_x[p]
        body_float[row, 3] = vel_y[p]
        body_float[row, 4] = work_energy[p]
        body_float[row, 5] = ti.cast(total, ti.f32) / ti.cast(material_scale, ti.f32)
        body_float[row, 6] = body_radius_from_material(
            material, p, material_scale, base_radius, reference_mass
        )
        body_int[row, 0] = ti.cast(pid[p], ti.i64)
        body_int[row, 1] = ti.cast(phase[p], ti.i64)
        body_int[row, 2] = ti.cast(genome_len[p], ti.i64)
        relation = 0
        if (phase[p] == 1) and (builder_slot[p] >= 0):
            relation = 1
        body_int[row, 3] = ti.cast(relation, ti.i64)
        body_int[row, 4] = ti.cast(builder_pid[p], ti.i64)
        body_int[row, 5] = ti.cast(p, ti.i64)

    # E11 freezes the free list at step start. start_constructions_serial consumes its prefix,
    # so N-active_n-free_count is exactly the number of newborn carriers created this step.
    newborn_n = ti.max(0, N - active_n - free_count[0])
    for born_i in range(newborn_n):
        p = free_units[born_i]
        row = active_n + born_i
        total = 0
        for k in ti.static(range(4)):
            total += material[p, k]
        body_float[row, 0] = pos_x[p]
        body_float[row, 1] = pos_y[p]
        body_float[row, 2] = vel_x[p]
        body_float[row, 3] = vel_y[p]
        body_float[row, 4] = work_energy[p]
        body_float[row, 5] = ti.cast(total, ti.f32) / ti.cast(material_scale, ti.f32)
        body_float[row, 6] = body_radius_from_material(
            material, p, material_scale, base_radius, reference_mass
        )
        body_int[row, 0] = ti.cast(pid[p], ti.i64)
        body_int[row, 1] = ti.cast(phase[p], ti.i64)
        body_int[row, 2] = ti.cast(genome_len[p], ti.i64)
        relation = 0
        if (phase[p] == 1) and (builder_slot[p] >= 0):
            relation = 1
        body_int[row, 3] = ti.cast(relation, ti.i64)
        body_int[row, 4] = ti.cast(builder_pid[p], ti.i64)
        body_int[row, 5] = ti.cast(p, ti.i64)

    for e in range(B):
        a = junction_a[e]
        b = junction_b[e]
        valid = 0
        if junction_alive[e] != 0 and a >= 0 and a < N and b >= 0 and b < N:
            if phase[a] == 1 and phase[b] == 1:
                valid = 1
        junction_int[e, 0] = valid
        junction_int[e, 1] = ti.cast(pid[a], ti.i64) if valid != 0 else ti.i64(0)
        junction_int[e, 2] = ti.cast(pid[b], ti.i64) if valid != 0 else ti.i64(0)
        junction_float[e, 0] = junction_strength[e]
        junction_float[e, 1] = junction_rest_length[e]
        junction_float[e, 2] = junction_last_energy_flow[e]
        junction_float[e, 3] = junction_permeability[e]


class M6ObserverBuffers:
    """Derived display scratch. Never checkpointed and never read by M6 dynamics."""

    def __init__(self, cfg: M6Config):
        init_vulkan()
        self.N = int(cfg.n_max)
        self.B = int(cfg.max_junctions)
        self.junction_int = ti.field(dtype=ti.i64, shape=(self.B, 3))
        self.junction_float = ti.field(dtype=ti.f32, shape=(self.B, 4))

    def pack_motion(self, units, junctions, construction, cfg: M6Config):
        active_n = int(units.active_count[0])
        free_n = int(construction.free_count[0])
        newborn_n = max(0, self.N - active_n - free_n)
        rows = active_n + newborn_n
        alloc_rows = max(1, rows)
        body_float = ti.ndarray(dtype=ti.f32, shape=(alloc_rows, 7))
        body_int = ti.ndarray(dtype=ti.i64, shape=(alloc_rows, 6))
        _pack_motion_state(
            units.phase, units.pos_x, units.pos_y, units.vel_x, units.vel_y,
            units.work_energy, units.material, units.pid, units.genome_len,
            units.builder_slot, units.builder_pid,
            units.active_slots, units.active_count,
            construction.free_units, construction.free_count,
            junctions.alive, junctions.a, junctions.b, junctions.strength,
            junctions.rest_length, junctions.last_energy_flow, junctions.permeability,
            body_float, body_int, self.junction_int, self.junction_float,
            self.N, self.B, int(cfg.material_scale), float(cfg.base_radius),
            float(cfg.reference_mass),
        )
        return (
            body_float.to_numpy()[:rows],
            body_int.to_numpy()[:rows],
            self.junction_int.to_numpy(),
            self.junction_float.to_numpy(),
        )
