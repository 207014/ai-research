"""M6 variable-mass compartment state.

``phase`` is only slot occupancy, never a life-cycle permission gate:
0 EMPTY, 1 STRUCTURE.

Old checkpoints may contain 2 (NASCENT) or 3 (INERT); both are migrated to STRUCTURE on load.
Construction/copy is an independent physical relation represented by ``builder_slot/builder_pid``
and copy-progress fields. A material structure is never disabled merely by a lifecycle label.
"""
from __future__ import annotations

import math
import numpy as np
import taichi as ti

from . import init_vulkan
from .m6_config import M6Config

EMPTY = 0
STRUCTURE = 1
LEGACY_NASCENT = 2
LEGACY_INERT = 3

class M6Units:
    def __init__(self, cfg: M6Config):
        init_vulkan()
        self.cfg = cfg
        N = int(cfg.n_max)
        L = int(cfg.genome_max_instructions)
        K = int(cfg.material_states)
        C = int(cfg.signal_channels)
        self.N, self.L, self.K, self.C = N, L, K, C

        # Persistent physical state.
        self.phase = ti.field(dtype=ti.i32, shape=N)
        # Derived step-start occupancy index. Slot order is ascending, so replacing full-slot
        # scans with active scans preserves every existing carrier's causal order exactly.
        self.active_slots = ti.field(dtype=ti.i32, shape=N)
        self.active_count = ti.field(dtype=ti.i32, shape=1)
        self.pos_x = ti.field(dtype=ti.f32, shape=N)
        self.pos_y = ti.field(dtype=ti.f32, shape=N)
        self.vel_x = ti.field(dtype=ti.f32, shape=N)
        self.vel_y = ti.field(dtype=ti.f32, shape=N)
        self.work_energy = ti.field(dtype=ti.f32, shape=N)
        self.material = ti.field(dtype=ti.i32, shape=(N, K))  # exact fixed-point microquanta
        self.pid = ti.field(dtype=ti.i64, shape=N)  # stable RNG/observer key, never a reaction input
        self.birth_step = ti.field(dtype=ti.i64, shape=N)  # observer coordinate only; age is derived

        # Open hereditary reaction sequence.
        self.genome_len = ti.field(dtype=ti.i32, shape=N)
        self.genome_lo = ti.field(dtype=ti.u32, shape=(N, L))
        self.genome_hi = ti.field(dtype=ti.u32, shape=(N, L))
        self.scratch = ti.field(dtype=ti.f32, shape=(N, L))
        self.state = ti.field(dtype=ti.f32, shape=(N, L))
        self.state_delta = ti.field(dtype=ti.f32, shape=(N, L))
        self.state_write_amount = ti.field(dtype=ti.f32, shape=N)

        # Previous-step / locally derived physical inputs.
        self.contact_pressure = ti.field(dtype=ti.f32, shape=N)
        self.contact_signal_sum = ti.field(dtype=ti.f32, shape=N)
        self.junction_signal_sum = ti.field(dtype=ti.f32, shape=N)
        self.last_junction_energy_flow = ti.field(dtype=ti.f32, shape=N)
        self.last_material_flow = ti.field(dtype=ti.i32, shape=(N, K))
        self.junction_load_sum = ti.field(dtype=ti.f32, shape=N)
        self.interface_state = ti.field(dtype=ti.f32, shape=N)

        self.contact_force_x = ti.field(dtype=ti.f32, shape=N)
        self.contact_force_y = ti.field(dtype=ti.f32, shape=N)
        self.junction_force_x = ti.field(dtype=ti.f32, shape=N)
        self.junction_force_y = ti.field(dtype=ti.f32, shape=N)

        # Reaction outputs for current step.
        self.force_x = ti.field(dtype=ti.f32, shape=N)
        self.force_y = ti.field(dtype=ti.f32, shape=N)
        self.material_transport = ti.field(dtype=ti.f32, shape=(N, K))
        self.material_convert = ti.field(dtype=ti.f32, shape=(N, K - 1))
        self.signal_emit = ti.field(dtype=ti.f32, shape=(N, C))
        self.substrate_write = ti.field(dtype=ti.f32, shape=N)
        self.surface_signal = ti.field(dtype=ti.f32, shape=N)
        self.junction_affinity = ti.field(dtype=ti.f32, shape=N)
        self.junction_energy_potential = ti.field(dtype=ti.f32, shape=N)
        self.material_potential = ti.field(dtype=ti.f32, shape=(N, K))
        self.interface_barrier = ti.field(dtype=ti.f32, shape=N)
        self.surface_work = ti.field(dtype=ti.f32, shape=N)
        self.build_effort = ti.field(dtype=ti.f32, shape=N)
        self.build_offset_x = ti.field(dtype=ti.f32, shape=N)
        self.build_offset_y = ti.field(dtype=ti.f32, shape=N)
        self.build_matter_allocation = ti.field(dtype=ti.f32, shape=N)
        self.template_weight = ti.field(dtype=ti.f32, shape=N)
        self.fragment_potential = ti.field(dtype=ti.f32, shape=N)
        self.fragment_permeability = ti.field(dtype=ti.f32, shape=N)
        self.detrital_energy_uptake = ti.field(dtype=ti.f32, shape=N)

        # Exact per-step material requests/actual transfers. These are transient physical
        # bookkeeping, not hereditary state. Positive transport means environment -> body;
        # negative means body -> environment.
        self.transport_request_micro = ti.field(dtype=ti.i32, shape=(N, K))
        self.transport_actual_micro = ti.field(dtype=ti.i32, shape=(N, K))
        self.conversion_request_micro = ti.field(dtype=ti.i32, shape=(N, K - 1))
        self.conversion_actual_micro = ti.field(dtype=ti.i32, shape=(N, K - 1))
        self.detrital_request = ti.field(dtype=ti.f32, shape=N)
        self.detrital_actual = ti.field(dtype=ti.f32, shape=N)

        # Construction/copy relation. This is independent from ``phase``: a newly separated
        # body is an ordinary STRUCTURE immediately, even while this relation remains open.
        self.builder_slot = ti.field(dtype=ti.i32, shape=N)
        self.builder_pid = ti.field(dtype=ti.i64, shape=N)
        self.copy_progress = ti.field(dtype=ti.i32, shape=N)
        self.copy_target_len = ti.field(dtype=ti.i32, shape=N)
        self.copy_base_len = ti.field(dtype=ti.i32, shape=N)
        self.copy_struct_kind = ti.field(dtype=ti.i32, shape=N)
        self.copy_struct_pos = ti.field(dtype=ti.i32, shape=N)
        self.copy_dup_src = ti.field(dtype=ti.i32, shape=N)
        self.copy_dup_len = ti.field(dtype=ti.i32, shape=N)

        # HGT/fragment-copy progress is per receiver. A later junction layer selects the source.
        self.fragment_source_slot = ti.field(dtype=ti.i32, shape=N)
        self.fragment_source_pid = ti.field(dtype=ti.i64, shape=N)
        self.fragment_progress = ti.field(dtype=ti.i32, shape=N)
        self.fragment_target_len = ti.field(dtype=ti.i32, shape=N)
        self.fragment_copy_credit = ti.field(dtype=ti.f32, shape=N)
        self.fragment_source_start = ti.field(dtype=ti.i32, shape=N)
        self.fragment_receiver_pos = ti.field(dtype=ti.i32, shape=N)
        self.fragment_mode = ti.field(dtype=ti.i32, shape=N)  # 0 none, 1 insertion, 2 replacement
        self.fragment_interface_kind = ti.field(dtype=ti.i32, shape=N)  # 0 none, 1 contact, 2 junction
        # E7.1: only persistent junction edges have a stable physical slot identity.
        # Direct-contact slots are rebuilt each step, so contact sessions store -1 here.
        self.fragment_interface_slot = ti.field(dtype=ti.i32, shape=N)
        self.fragment_buffer_lo = ti.field(dtype=ti.u32, shape=(N, 4))
        self.fragment_buffer_hi = ti.field(dtype=ti.u32, shape=(N, 4))

        self._initialize()

    def _initialize(self) -> None:
        cfg = self.cfg
        N, K = self.N, self.K
        n = int(cfg.n_init)
        rng = np.random.default_rng(int(cfg.seed))

        phase = np.zeros(N, dtype=np.int32)
        phase[:n] = STRUCTURE
        x = np.zeros(N, dtype=np.float32)
        y = np.zeros(N, dtype=np.float32)
        x[:n] = (rng.random(n) * cfg.grid).astype(np.float32)
        y[:n] = (rng.random(n) * cfg.grid).astype(np.float32)
        energy = np.zeros(N, dtype=np.float32)
        energy[:n] = np.float32(cfg.init_work_energy)
        material = np.zeros((N, K), dtype=np.int32)
        body_micro = cfg.mass_to_micro(cfg.init_body_mass)
        material[:n, int(cfg.initial_body_state)] = np.int32(body_micro)
        pid = np.zeros(N, dtype=np.int64)
        pid[:n] = np.arange(n, dtype=np.int64)

        self.phase.from_numpy(phase)
        active = np.full(N, -1, dtype=np.int32)
        active[:n] = np.arange(n, dtype=np.int32)
        self.active_slots.from_numpy(active)
        self.active_count[0] = n
        self.pos_x.from_numpy(x)
        self.pos_y.from_numpy(y)
        self.work_energy.from_numpy(energy)
        self.material.from_numpy(material)
        self.pid.from_numpy(pid)
        interface_state = np.zeros(N, dtype=np.float32)
        interface_state[:n] = np.float32(cfg.interface_barrier_base)
        self.interface_state.from_numpy(interface_state)
        self.vel_x.fill(0.0)
        self.vel_y.fill(0.0)
        self.birth_step.fill(0)
        self.genome_len.fill(0)
        self.genome_lo.fill(0)
        self.genome_hi.fill(0)
        self.state.fill(0.0)
        self.reset_transient()

        self.builder_slot.fill(-1)
        self.builder_pid.fill(0)
        self.copy_progress.fill(0)
        self.copy_target_len.fill(0)
        self.copy_base_len.fill(0)
        self.copy_struct_kind.fill(0)
        self.copy_struct_pos.fill(0)
        self.copy_dup_src.fill(0)
        self.copy_dup_len.fill(0)
        self.fragment_source_slot.fill(-1)
        self.fragment_source_pid.fill(0)
        self.fragment_progress.fill(0)
        self.fragment_target_len.fill(0)
        self.fragment_copy_credit.fill(0.0)
        self.fragment_source_start.fill(0)
        self.fragment_receiver_pos.fill(0)
        self.fragment_mode.fill(0)
        self.fragment_interface_kind.fill(0)
        self.fragment_interface_slot.fill(-1)
        self.fragment_buffer_lo.fill(0)
        self.fragment_buffer_hi.fill(0)

    def reset_transient(self) -> None:
        self.scratch.fill(0.0)
        self.state_delta.fill(0.0)
        self.state_write_amount.fill(0.0)
        self.contact_pressure.fill(0.0)
        self.contact_signal_sum.fill(0.0)
        self.junction_signal_sum.fill(0.0)
        self.junction_load_sum.fill(0.0)
        self.contact_force_x.fill(0.0)
        self.contact_force_y.fill(0.0)
        self.junction_force_x.fill(0.0)
        self.junction_force_y.fill(0.0)
        self.force_x.fill(0.0)
        self.force_y.fill(0.0)
        self.material_transport.fill(0.0)
        self.material_convert.fill(0.0)
        self.signal_emit.fill(0.0)
        self.substrate_write.fill(0.0)
        self.surface_signal.fill(0.0)
        self.junction_affinity.fill(0.0)
        self.junction_energy_potential.fill(0.0)
        self.material_potential.fill(0.0)
        self.interface_barrier.fill(0.0)
        self.surface_work.fill(0.0)
        self.build_effort.fill(0.0)
        self.build_offset_x.fill(0.0)
        self.build_offset_y.fill(0.0)
        self.build_matter_allocation.fill(0.0)
        self.template_weight.fill(0.0)
        self.fragment_potential.fill(0.0)
        self.fragment_permeability.fill(0.0)
        self.detrital_energy_uptake.fill(0.0)
        self.transport_request_micro.fill(0)
        self.transport_actual_micro.fill(0)
        self.conversion_request_micro.fill(0)
        self.conversion_actual_micro.fill(0)
        self.detrital_request.fill(0.0)
        self.detrital_actual.fill(0.0)
        # last_junction_energy_flow and last_material_flow are previous-step inputs and are
        # cleared explicitly by the phase that produces their replacements.

    def phase_counts_host(self) -> tuple[int, int]:
        phase = self.phase.to_numpy()
        return int(np.count_nonzero(phase == EMPTY)), int(np.count_nonzero(phase == STRUCTURE))

    def structure_counts_host(self) -> tuple[int, int]:
        """Observer counts: material structures and open construction relations."""
        phase = self.phase.to_numpy()
        structures = phase == STRUCTURE
        relation = structures & (self.builder_slot.to_numpy() >= 0)
        return (
            int(np.count_nonzero(structures)),
            int(np.count_nonzero(relation)),
        )

    def material_micro_in_units_host(self) -> int:
        return int(self.material.to_numpy().astype(np.int64).sum(dtype=np.int64))

    def body_mass_host(self) -> np.ndarray:
        micro = self.material.to_numpy().astype(np.int64).sum(axis=1)
        return micro.astype(np.float64) / float(self.cfg.material_scale)

    def body_radius_host(self) -> np.ndarray:
        mass = self.body_mass_host()
        ratio = np.maximum(mass, 0.0) / float(self.cfg.reference_mass)
        radius = float(self.cfg.base_radius) * np.sqrt(ratio)
        radius[mass <= 0.0] = 0.0
        return radius

    def body_radius_from_micro(self, material_micro: int) -> float:
        if int(material_micro) <= 0:
            return 0.0
        mass = self.cfg.micro_to_mass(int(material_micro))
        return float(self.cfg.base_radius) * math.sqrt(mass / float(self.cfg.reference_mass))
