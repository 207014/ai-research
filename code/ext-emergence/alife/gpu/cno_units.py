"""CNO v1 structure-local persistent state.

Runtime occupancy is only EMPTY/STRUCTURE.  Organization is a continuous physical property,
never a life-stage permission bit.
"""
from __future__ import annotations

import numpy as np
import taichi as ti

from . import init_vulkan
from .cno_config import CNOConfig

EMPTY = 0
STRUCTURE = 1


class CNOUnits:
    def __init__(self, cfg: CNOConfig):
        init_vulkan()
        self.cfg = cfg
        N = int(cfg.n_max)
        L = int(cfg.genome_max_instructions)
        R = int(cfg.working_registers)
        C = int(cfg.signal_channels)
        self.N, self.L, self.R, self.C = N, L, R, C

        # Occupancy / identity / geometry.
        self.phase = ti.field(dtype=ti.i32, shape=N)
        self.active_slots = ti.field(dtype=ti.i32, shape=N)
        self.active_count = ti.field(dtype=ti.i32, shape=1)
        self.free_slots = ti.field(dtype=ti.i32, shape=N)
        self.free_count = ti.field(dtype=ti.i32, shape=1)
        self.pid = ti.field(dtype=ti.i64, shape=N)
        self.birth_step = ti.field(dtype=ti.i64, shape=N)
        self.pos_x = ti.field(dtype=ti.f32, shape=N)
        self.pos_y = ti.field(dtype=ti.f32, shape=N)
        # Last actual overdamped displacement; not a kinetic-energy reservoir.
        self.vel_x = ti.field(dtype=ti.f32, shape=N)
        self.vel_y = ti.field(dtype=ti.f32, shape=N)

        # Conserved body matter and energetic/organizational state.
        self.material = ti.field(dtype=ti.i32, shape=(N, 4))
        self.work_energy = ti.field(dtype=ti.f32, shape=N)
        self.order_micro = ti.field(dtype=ti.i32, shape=N)
        self.order_decay_credit = ti.field(dtype=ti.f32, shape=N)
        self.decompose_credit = ti.field(dtype=ti.f32, shape=N)
        self.local_heat = ti.field(dtype=ti.f32, shape=N)

        # Heritable program + non-heritable experience state.
        self.genome_len = ti.field(dtype=ti.i32, shape=N)
        self.genome_lo = ti.field(dtype=ti.u32, shape=(N, L))
        self.genome_hi = ti.field(dtype=ti.u32, shape=(N, L))
        self.pc = ti.field(dtype=ti.i32, shape=N)
        self.cycle_fraction = ti.field(dtype=ti.f32, shape=N)
        self.work_register = ti.field(dtype=ti.f32, shape=(N, R))
        self.long_memory = ti.field(dtype=ti.f32, shape=(N, L))
        self.executed_instructions = ti.field(dtype=ti.i32, shape=N)

        # Low-level current-step requests.
        self.request_move_x = ti.field(dtype=ti.f32, shape=N)
        self.request_move_y = ti.field(dtype=ti.f32, shape=N)
        self.request_transport = ti.field(dtype=ti.f32, shape=(N, 4))
        self.request_conversion = ti.field(dtype=ti.f32, shape=(N, 3))
        self.request_signal = ti.field(dtype=ti.f32, shape=(N, C))
        self.request_repair = ti.field(dtype=ti.f32, shape=N)
        self.request_reproduce = ti.field(dtype=ti.f32, shape=N)
        self.request_repro_offset_x = ti.field(dtype=ti.f32, shape=N)
        self.request_repro_offset_y = ti.field(dtype=ti.f32, shape=N)
        self.request_child_fraction = ti.field(dtype=ti.f32, shape=N)
        self.request_junction_signal = ti.field(dtype=ti.f32, shape=(N, C))
        self.request_junction_affinity = ti.field(dtype=ti.f32, shape=N)

        # Persistent one-step-latency junction message + derived current junction inputs.
        self.junction_surface_signal = ti.field(dtype=ti.f32, shape=(N, C))
        self.junction_input = ti.field(dtype=ti.f32, shape=(N, C))
        self.junction_strength_sum = ti.field(dtype=ti.f32, shape=N)
        self.junction_order_sum_micro = ti.field(dtype=ti.i64, shape=N)
        # Derived growth proposal scratch.  Target is a current slot reference only inside
        # one synchronous step; neither field is scientific persistent state.
        self.junction_target_slot = ti.field(dtype=ti.i32, shape=N)
        self.junction_growth_proposal_micro = ti.field(dtype=ti.i32, shape=N)
        self.junction_growth_demand_micro = ti.field(dtype=ti.i64, shape=N)

        # Exact material action scratch.
        self.transport_request_micro = ti.field(dtype=ti.i32, shape=(N, 4))
        self.transport_actual_micro = ti.field(dtype=ti.i32, shape=(N, 4))
        self.conversion_request_micro = ti.field(dtype=ti.i32, shape=(N, 3))
        self.conversion_actual_micro = ti.field(dtype=ti.i32, shape=(N, 3))

        # Reproduction: copy first, split matter only after the buffer is complete.
        self.repro_progress = ti.field(dtype=ti.i32, shape=N)
        self.repro_target_len = ti.field(dtype=ti.i32, shape=N)
        self.repro_base_len = ti.field(dtype=ti.i32, shape=N)
        self.repro_start_step = ti.field(dtype=ti.i64, shape=N)
        self.repro_fidelity_level = ti.field(dtype=ti.i32, shape=N)
        self.repro_struct_kind = ti.field(dtype=ti.i32, shape=N)  # 0 none,1 del,2 ins,3 dup
        self.repro_struct_pos = ti.field(dtype=ti.i32, shape=N)
        self.repro_dup_src = ti.field(dtype=ti.i32, shape=N)
        self.repro_child_fraction = ti.field(dtype=ti.f32, shape=N)
        self.repro_offset_x = ti.field(dtype=ti.f32, shape=N)
        self.repro_offset_y = ti.field(dtype=ti.f32, shape=N)
        self.repro_buffer_lo = ti.field(dtype=ti.u32, shape=(N, L))
        self.repro_buffer_hi = ti.field(dtype=ti.u32, shape=(N, L))

        # Engineering rejection detectors are process-local flags, not biology and not counts.
        self.pid_counter_lo = ti.field(dtype=ti.u32, shape=1)
        self.pid_counter_hi = ti.field(dtype=ti.u32, shape=1)
        self.pid_domain_exhausted = ti.field(dtype=ti.i32, shape=1)
        self.unit_capacity_blocked = ti.field(dtype=ti.i32, shape=1)
        self.genome_capacity_blocked = ti.field(dtype=ti.i32, shape=1)
        self.work_register_capacity_blocked = ti.field(dtype=ti.i32, shape=1)

        self._initialize(cfg)

    def _initialize(self, cfg: CNOConfig) -> None:
        N, L, R = self.N, self.L, self.R
        phase = np.zeros(N, dtype=np.int32)
        phase[: cfg.n_init] = STRUCTURE
        pid = np.zeros(N, dtype=np.int64)
        pid[: cfg.n_init] = np.arange(cfg.n_init, dtype=np.int64)
        birth = np.zeros(N, dtype=np.int64)

        # Deterministic initial positions are an initial condition, never an input to selection.
        rng = np.random.default_rng(int(cfg.seed) & 0xFFFFFFFF)
        px = np.zeros(N, dtype=np.float32)
        py = np.zeros(N, dtype=np.float32)
        if cfg.n_init:
            px[: cfg.n_init] = rng.uniform(0.0, float(cfg.grid), size=cfg.n_init).astype(np.float32)
            py[: cfg.n_init] = rng.uniform(0.0, float(cfg.grid), size=cfg.n_init).astype(np.float32)

        material = np.zeros((N, 4), dtype=np.int32)
        body_micro = cfg.mass_to_micro(cfg.init_body_mass)
        material[: cfg.n_init, int(cfg.init_body_state)] = body_micro
        order = np.zeros(N, dtype=np.int32)
        initial_order_micro = min(
            body_micro, int(np.floor(body_micro * float(cfg.initial_order_fraction) + 1e-9))
        )
        order[: cfg.n_init] = initial_order_micro
        work = np.zeros(N, dtype=np.float32)
        work[: cfg.n_init] = float(cfg.init_work_energy)

        self.phase.from_numpy(phase)
        self.pid.from_numpy(pid)
        self.birth_step.from_numpy(birth)
        self.pos_x.from_numpy(px)
        self.pos_y.from_numpy(py)
        self.material.from_numpy(material)
        self.order_micro.from_numpy(order)
        self.work_energy.from_numpy(work)
        self.vel_x.fill(0.0); self.vel_y.fill(0.0)
        self.order_decay_credit.fill(0.0); self.decompose_credit.fill(0.0); self.local_heat.fill(0.0)
        self.genome_len.fill(0); self.genome_lo.fill(0); self.genome_hi.fill(0)
        self.pc.fill(0); self.cycle_fraction.fill(0.0)
        self.work_register.fill(0.0); self.long_memory.fill(0.0); self.executed_instructions.fill(0)
        self.request_move_x.fill(0.0); self.request_move_y.fill(0.0)
        self.request_transport.fill(0.0); self.request_conversion.fill(0.0); self.request_signal.fill(0.0)
        self.request_repair.fill(0.0); self.request_reproduce.fill(0.0)
        self.request_repro_offset_x.fill(0.0); self.request_repro_offset_y.fill(0.0)
        self.request_child_fraction.fill(0.0)
        self.request_junction_signal.fill(0.0); self.request_junction_affinity.fill(0.0)
        self.junction_surface_signal.fill(0.0); self.junction_input.fill(0.0)
        self.junction_strength_sum.fill(0.0)
        self.junction_order_sum_micro.fill(0)
        self.junction_target_slot.fill(-1); self.junction_growth_proposal_micro.fill(0)
        self.junction_growth_demand_micro.fill(0)
        self.transport_request_micro.fill(0); self.transport_actual_micro.fill(0)
        self.conversion_request_micro.fill(0); self.conversion_actual_micro.fill(0)
        self.repro_progress.fill(0); self.repro_target_len.fill(0); self.repro_base_len.fill(0)
        self.repro_start_step.fill(0); self.repro_fidelity_level.fill(0)
        self.repro_struct_kind.fill(0); self.repro_struct_pos.fill(0)
        self.repro_dup_src.fill(0); self.repro_child_fraction.fill(0.0)
        self.repro_offset_x.fill(0.0); self.repro_offset_y.fill(0.0)
        self.repro_buffer_lo.fill(0); self.repro_buffer_hi.fill(0)
        self.set_pid_counter_host(int(cfg.n_init))
        self.pid_domain_exhausted.fill(0)
        self.unit_capacity_blocked.fill(0)
        self.genome_capacity_blocked.fill(0)
        self.work_register_capacity_blocked.fill(0)

        active = np.zeros(N, dtype=np.int32)
        free = np.zeros(N, dtype=np.int32)
        if cfg.n_init:
            active[: cfg.n_init] = np.arange(cfg.n_init, dtype=np.int32)
        if cfg.n_init < N:
            free[: N - cfg.n_init] = np.arange(cfg.n_init, N, dtype=np.int32)
        self.active_slots.from_numpy(active)
        self.free_slots.from_numpy(free)
        self.active_count.from_numpy(np.asarray([int(cfg.n_init)], dtype=np.int32))
        self.free_count.from_numpy(np.asarray([int(N - cfg.n_init)], dtype=np.int32))

    def material_micro_host(self) -> int:
        return int(self.material.to_numpy().astype(np.int64).sum(dtype=np.int64))

    def structure_count_host(self) -> int:
        return int(np.count_nonzero(self.phase.to_numpy() == STRUCTURE))

    @staticmethod
    def _u32_bits_as_i32_literal(value: int) -> int:
        """Represent one u32 bit-pattern with a host literal Taichi can pass as default i32."""
        v = int(value) & 0xFFFFFFFF
        return v if v <= 0x7FFFFFFF else v - (1 << 32)

    def set_pid_counter_host(self, value: int) -> None:
        """Set exact next-PID coordinate, including the terminal 2^63 sentinel.

        Taichi 1.7.4/Vulkan does not reliably upload u32 shape=1 fields via host element
        assignment/from_numpy(), and fill() parses Python integer literals through default i32
        before casting to u32.  Passing the same 32 bits as a signed-i32 literal keeps the
        scientific two-u32 representation exact across the host/backend boundary.
        """
        value = int(value)
        if value < 0 or value > (1 << 63):
            raise ValueError("next-PID counter must lie in [0, 2^63]")
        lo = value & 0xFFFFFFFF
        hi = (value >> 32) & 0xFFFFFFFF
        self.pid_counter_lo.fill(self._u32_bits_as_i32_literal(lo))
        self.pid_counter_hi.fill(self._u32_bits_as_i32_literal(hi))

    def pid_counter_host(self) -> int:
        return (int(self.pid_counter_hi[0]) << 32) | int(self.pid_counter_lo[0])
