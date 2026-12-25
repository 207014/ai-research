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
    phase: ti.template(),
    pos_x: ti.template(),
    pos_y: ti.template(),
    vel_x: ti.template(),
    vel_y: ti.template(),
    work_energy: ti.template(),
    material: ti.template(),
    pid: ti.template(),
    genome_len: ti.template(),
    builder_slot: ti.template(),
    builder_pid: ti.template(),
    junction_alive: ti.template(),
    junction_a: ti.template(),
    junction_b: ti.template(),
    junction_strength: ti.template(),
    junction_rest_length: ti.template(),
    junction_last_energy_flow: ti.template(),
    junction_permeability: ti.template(),
    body_float: ti.template(),
    body_int: ti.template(),
    junction_int: ti.template(),
    junction_float: ti.template(),
    N: ti.i32,
    B: ti.i32,
    material_scale: ti.i32,
    base_radius: ti.f32,
    reference_mass: ti.f32,
):
    for p in range(N):
        total = 0
        for k in ti.static(range(4)):
            total += material[p, k]
        mass = ti.cast(total, ti.f32) / ti.cast(material_scale, ti.f32)
        body_float[p, 0] = pos_x[p]
        body_float[p, 1] = pos_y[p]
        body_float[p, 2] = vel_x[p]
        body_float[p, 3] = vel_y[p]
        body_float[p, 4] = work_energy[p]
        body_float[p, 5] = mass
        body_float[p, 6] = body_radius_from_material(
            material, p, material_scale, base_radius, reference_mass
        )
        body_int[p, 0] = ti.cast(pid[p], ti.i64)
        body_int[p, 1] = ti.cast(phase[p], ti.i64)
        body_int[p, 2] = ti.cast(genome_len[p], ti.i64)
        body_int[p, 3] = ti.cast(
            (phase[p] == 1) and (builder_slot[p] >= 0) and (builder_pid[p] >= 0), ti.i64
        )
        body_int[p, 4] = ti.cast(builder_pid[p], ti.i64)

    for e in range(B):
        junction_int[e, 0] = junction_alive[e]
        junction_int[e, 1] = junction_a[e]
        junction_int[e, 2] = junction_b[e]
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
        self.body_float = ti.field(dtype=ti.f32, shape=(self.N, 7))
        self.body_int = ti.field(dtype=ti.i64, shape=(self.N, 5))
        self.junction_int = ti.field(dtype=ti.i32, shape=(self.B, 3))
        self.junction_float = ti.field(dtype=ti.f32, shape=(self.B, 4))

    def pack_motion(self, units, junctions, cfg: M6Config) -> None:
        _pack_motion_state(
            units.phase,
            units.pos_x,
            units.pos_y,
            units.vel_x,
            units.vel_y,
            units.work_energy,
            units.material,
            units.pid,
            units.genome_len,
            units.builder_slot,
            units.builder_pid,
            junctions.alive,
            junctions.a,
            junctions.b,
            junctions.strength,
            junctions.rest_length,
            junctions.last_energy_flow,
            junctions.permeability,
            self.body_float,
            self.body_int,
            self.junction_int,
            self.junction_float,
            self.N,
            self.B,
            int(cfg.material_scale),
            float(cfg.base_radius),
            float(cfg.reference_mass),
        )
