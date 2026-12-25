"""M5 primitive-unit SoA state.

phase: 0=empty, 1=active, 2=nascent. There is deliberately no organism/species/group field.
"""
from __future__ import annotations

import numpy as np
import taichi as ti

from . import init_vulkan
from .m5_config import M5Config


EMPTY = 0
ACTIVE = 1
NASCENT = 2


class M5Units:
    def __init__(self, cfg: M5Config):
        init_vulkan()
        self.cfg = cfg
        N = int(cfg.n_max)
        L = int(cfg.genome_max_instructions)
        C = int(cfg.chemical_channels)
        self.N, self.L, self.C = N, L, C

        # Persistent physical state.
        self.phase = ti.field(dtype=ti.i32, shape=N)
        self.pos_x = ti.field(dtype=ti.f32, shape=N)
        self.pos_y = ti.field(dtype=ti.f32, shape=N)
        self.vel_x = ti.field(dtype=ti.f32, shape=N)
        self.vel_y = ti.field(dtype=ti.f32, shape=N)
        self.energy = ti.field(dtype=ti.f32, shape=N)
        self.pid = ti.field(dtype=ti.i32, shape=N)  # observer/RNG stable key only
        self.age = ti.field(dtype=ti.i32, shape=N)  # observer only

        # Open hereditary reaction sequence: one logical 64-bit instruction = lo+hi u32.
        self.genome_len = ti.field(dtype=ti.i32, shape=N)
        self.genome_lo = ti.field(dtype=ti.u32, shape=(N, L))
        self.genome_hi = ti.field(dtype=ti.u32, shape=(N, L))

        # Computation capacity scales with genome capacity; only [0:genome_len) is semantic.
        self.scratch = ti.field(dtype=ti.f32, shape=(N, L))
        self.state = ti.field(dtype=ti.f32, shape=(N, L))
        self.state_delta = ti.field(dtype=ti.f32, shape=(N, L))
        self.state_write_amount = ti.field(dtype=ti.f32, shape=N)

        # Previous-step/derived local physical inputs.
        self.contact_pressure = ti.field(dtype=ti.f32, shape=N)
        self.contact_signal_sum = ti.field(dtype=ti.f32, shape=N)
        self.contact_force_x = ti.field(dtype=ti.f32, shape=N)
        self.contact_force_y = ti.field(dtype=ti.f32, shape=N)
        self.contact_damage = ti.field(dtype=ti.f32, shape=N)
        self.bonded_signal_sum = ti.field(dtype=ti.f32, shape=N)
        self.last_bond_net_flow = ti.field(dtype=ti.f32, shape=N)
        self.bond_load_sum = ti.field(dtype=ti.f32, shape=N)
        self.bond_force_x = ti.field(dtype=ti.f32, shape=N)
        self.bond_force_y = ti.field(dtype=ti.f32, shape=N)

        # Reaction outputs for this step.
        self.force_x = ti.field(dtype=ti.f32, shape=N)
        self.force_y = ti.field(dtype=ti.f32, shape=N)
        self.uptake_drive = ti.field(dtype=ti.f32, shape=N)
        self.chemical_emit = ti.field(dtype=ti.f32, shape=(N, C))
        self.substrate_write = ti.field(dtype=ti.f32, shape=N)
        self.surface_signal = ti.field(dtype=ti.f32, shape=N)
        self.bond_affinity = ti.field(dtype=ti.f32, shape=N)
        self.bond_energy_potential = ti.field(dtype=ti.f32, shape=N)
        self.build_effort = ti.field(dtype=ti.f32, shape=N)
        self.build_offset_x = ti.field(dtype=ti.f32, shape=N)
        self.build_offset_y = ti.field(dtype=ti.f32, shape=N)
        self.template_weight = ti.field(dtype=ti.f32, shape=N)

        # Cost/diagnostic buffers for exact phase accounting.
        self.substrate_write_amount = ti.field(dtype=ti.f32, shape=N)
        self.chemical_emit_amount = ti.field(dtype=ti.f32, shape=N)
        self.requested_uptake = ti.field(dtype=ti.f32, shape=N)

        # Nascent construction state. A nascent slot already owns one matter quantum.
        self.builder_slot = ti.field(dtype=ti.i32, shape=N)
        self.builder_pid = ti.field(dtype=ti.i32, shape=N)
        self.build_start_step = ti.field(dtype=ti.i32, shape=N)
        self.copy_progress = ti.field(dtype=ti.i32, shape=N)
        self.copy_target_len = ti.field(dtype=ti.i32, shape=N)
        self.copy_base_len = ti.field(dtype=ti.i32, shape=N)
        # 0 none, 1 delete, 2 insert, 3 duplicate
        self.copy_struct_kind = ti.field(dtype=ti.i32, shape=N)
        self.copy_struct_pos = ti.field(dtype=ti.i32, shape=N)
        self.copy_dup_src = ti.field(dtype=ti.i32, shape=N)
        self.copy_dup_len = ti.field(dtype=ti.i32, shape=N)
        self.seed_energy_reserved = ti.field(dtype=ti.f32, shape=N)

        self._initialize()

    def _initialize(self) -> None:
        cfg = self.cfg
        N = self.N
        n = int(cfg.n_init)
        rng = np.random.default_rng(int(cfg.seed))

        phase = np.zeros(N, dtype=np.int32)
        phase[:n] = ACTIVE
        x = np.zeros(N, dtype=np.float32)
        y = np.zeros(N, dtype=np.float32)
        x[:n] = (rng.random(n) * cfg.grid).astype(np.float32)
        y[:n] = (rng.random(n) * cfg.grid).astype(np.float32)
        energy = np.zeros(N, dtype=np.float32)
        energy[:n] = np.float32(cfg.init_energy)
        pid = np.zeros(N, dtype=np.int32)
        pid[:n] = np.arange(n, dtype=np.int32)

        self.phase.from_numpy(phase)
        self.pos_x.from_numpy(x)
        self.pos_y.from_numpy(y)
        self.energy.from_numpy(energy)
        self.pid.from_numpy(pid)
        self.vel_x.fill(0.0)
        self.vel_y.fill(0.0)
        self.age.fill(0)
        self.genome_len.fill(0)
        self.genome_lo.fill(0)
        self.genome_hi.fill(0)
        self.state.fill(0.0)
        self.reset_transient()
        self.builder_slot.fill(-1)
        self.builder_pid.fill(-1)
        self.build_start_step.fill(-1)
        self.copy_progress.fill(0)
        self.copy_target_len.fill(0)
        self.copy_base_len.fill(0)
        self.copy_struct_kind.fill(0)
        self.copy_struct_pos.fill(0)
        self.copy_dup_src.fill(0)
        self.copy_dup_len.fill(0)
        self.seed_energy_reserved.fill(0.0)

    def reset_transient(self) -> None:
        self.scratch.fill(0.0)
        self.state_delta.fill(0.0)
        self.state_write_amount.fill(0.0)
        self.contact_pressure.fill(0.0)
        self.contact_signal_sum.fill(0.0)
        self.contact_force_x.fill(0.0)
        self.contact_force_y.fill(0.0)
        self.contact_damage.fill(0.0)
        self.bonded_signal_sum.fill(0.0)
        self.bond_load_sum.fill(0.0)
        self.bond_force_x.fill(0.0)
        self.bond_force_y.fill(0.0)
        self.force_x.fill(0.0)
        self.force_y.fill(0.0)
        self.uptake_drive.fill(0.0)
        self.chemical_emit.fill(0.0)
        self.substrate_write.fill(0.0)
        self.bond_affinity.fill(0.0)
        self.bond_energy_potential.fill(0.0)
        self.build_effort.fill(0.0)
        self.build_offset_x.fill(0.0)
        self.build_offset_y.fill(0.0)
        self.template_weight.fill(0.0)
        self.substrate_write_amount.fill(0.0)
        self.chemical_emit_amount.fill(0.0)
        self.requested_uptake.fill(0.0)
        # surface_signal and last_bond_net_flow intentionally persist one step as physical inputs.
        self.surface_signal.fill(0.0)
        self.last_bond_net_flow.fill(0.0)

    def phase_counts_host(self) -> tuple[int, int, int]:
        phase = self.phase.to_numpy()
        return (
            int(np.count_nonzero(phase == EMPTY)),
            int(np.count_nonzero(phase == ACTIVE)),
            int(np.count_nonzero(phase == NASCENT)),
        )

    def matter_quanta_in_units_host(self) -> int:
        phase = self.phase.to_numpy()
        return int(np.count_nonzero(phase != EMPTY))
