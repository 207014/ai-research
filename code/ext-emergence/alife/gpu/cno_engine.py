"""CNO v1 engine: one synchronous physical world step.

This engine is independent of M6Engine.  Its ordering is frozen in CNO_V1_THEORY.md.
"""
from __future__ import annotations

import numpy as np

from .cno_ancestor import seed_ancestor_program
from .cno_config import CNOConfig
from .cno_fields import CNOFields
from .cno_junctions import CNOJunctions
from .cno_units import CNOUnits
from . import cno_kernels as ck
from . import cno_junction_kernels as jk

MAX_COORDINATE_I64 = (1 << 63) - 1


class CNORejectedTransition(RuntimeError):
    """A computed transition that is not a scientific world state and must be discarded."""


class CNOEngineeringCapacityExceeded(CNORejectedTransition):
    pass


class CNOIdentityDomainExhausted(CNORejectedTransition):
    pass


class CNOTimeDomainExhausted(RuntimeError):
    pass


class CNOEngine:
    def __init__(self, cfg: CNOConfig | None = None, *, seed_ancestor: bool = True):
        self.cfg = cfg or CNOConfig()
        self.units = CNOUnits(self.cfg)
        self.fields = CNOFields(self.cfg)
        self.junctions = CNOJunctions(self.cfg)
        self.t = 0
        self._transition_rejected_reason: str | None = None
        if seed_ancestor:
            seed_ancestor_program(self.units)
        self.expected_material_micro = int(self.cfg.total_material_micro())

    def _pump_center(self) -> tuple[float, float]:
        G = float(self.cfg.grid)
        x = (float(self.cfg.pump_center_x0) + float(self.t) * float(self.cfg.pump_velocity_x)) % G
        y = (float(self.cfg.pump_center_y0) + float(self.t) * float(self.cfg.pump_velocity_y)) % G
        return x, y

    def step(self) -> None:
        c, u, f, j = self.cfg, self.units, self.fields, self.junctions
        if self._transition_rejected_reason is not None:
            raise CNORejectedTransition(
                "engine contains a rejected transition and cannot continue: "
                + self._transition_rejected_reason
            )
        if int(self.t) >= MAX_COORDINATE_I64:
            raise CNOTimeDomainExhausted(
                "CNO non-negative signed-i64 world-time coordinate is exhausted"
            )
        # Rejection detectors describe only this candidate transition.  They are not biology.
        u.unit_capacity_blocked.fill(0)
        u.genome_capacity_blocked.fill(0)
        u.work_register_capacity_blocked.fill(0)
        u.pid_domain_exhausted.fill(0)
        j.capacity_blocked.fill(0)
        eps = c.chemical_potentials()

        # 1. Step-start ownership is frozen. Newborn carriers never enter this list this step.
        ck.rebuild_slot_index(u.phase, u.active_slots, u.active_count, u.free_slots, u.free_count, u.N)
        ck.detect_work_register_capacity(
            u.phase, u.order_micro, u.work_register_capacity_blocked,
            u.active_slots, u.active_count, u.R,
            c.material_scale, c.working_registers_per_order_mass,
        )
        if int(u.work_register_capacity_blocked[0]) != 0:
            self._transition_rejected_reason = "working-register engineering allocation exhausted"
            raise CNOEngineeringCapacityExceeded(self._transition_rejected_reason)

        # 2. The only external free-energy source.
        cx, cy = self._pump_center()
        ck.moving_pump_s3_to_s0(
            f.free_material, f.pump_credit, f.external_pump_energy_in,
            f.cumulative_external_pump_energy_in,
            c.grid, c.material_scale, cx, cy, c.pump_radius, c.pump_rate_mass_per_cell,
            eps[0], eps[3],
        )

        # 3. Read-old field evolution. Current-step emissions/heat appear only after compute.
        ck.diffuse_signal(
            f.signal_current(), f.signal_next(), c.grid, c.signal_channels,
            c.signal_diffusion, c.signal_decay,
        )
        f.swap_signal()
        ck.diffuse_thermal(
            f.thermal_current(), f.thermal_next(), f.external_thermal_energy_out,
            f.cumulative_external_thermal_energy_out,
            c.grid, c.thermal_diffusion, c.thermal_retention,
        )
        f.swap_thermal()

        # 4. Current environmental observables.
        ck.compute_world_gradients(
            f.free_material, f.free_grad, f.signal_current(), f.signal_grad,
            c.grid, c.signal_channels, c.material_scale,
        )

        # 5. Memory hardware/leakage plus previous-step persistent-junction input.
        ck.decay_memory_and_clear_requests(
            u.phase, u.genome_len, u.order_micro, u.work_register, u.long_memory,
            u.local_heat, u.executed_instructions,
            u.request_move_x, u.request_move_y, u.request_transport, u.request_conversion,
            u.request_signal, u.request_junction_signal, u.request_junction_affinity,
            u.request_repair, u.request_reproduce,
            u.request_repro_offset_x, u.request_repro_offset_y, u.request_child_fraction,
            u.active_slots, u.active_count, u.L, u.R, u.C,
            c.material_scale, c.working_registers_per_order_mass,
            c.long_memory_slots_per_order_mass,
            c.working_memory_retention, c.long_memory_retention,
        )
        jk.validate_decay_and_compute_inputs_serial(
            j.alive, j.a, j.b, j.a_pid, j.b_pid, j.order_micro, j.decay_credit,
            u.phase, u.pid, u.pos_x, u.pos_y, u.material,
            u.order_micro, u.junction_surface_signal, u.junction_input,
            u.junction_strength_sum, u.junction_order_sum_micro,
            f.thermal_current(), u.active_slots, u.active_count,
            j.B, u.N, u.C, c.grid, c.material_scale,
            c.base_radius, c.reference_mass, c.junction_radius_factor,
            c.junction_order_scale, c.junction_anchor_strength_per_order_mass,
            c.junction_order_energy_per_unit,
            c.junction_order_decay_rate,
        )

        # 6-7. O creates finite physical compute opportunities; each completed word pays work.
        ck.execute_microcode(
            u.phase, u.pos_x, u.pos_y, u.vel_x, u.vel_y,
            u.work_energy, u.material, u.order_micro,
            u.genome_len, u.genome_lo, u.genome_hi, u.pc,
            u.cycle_fraction, u.work_register, u.long_memory,
            f.free_material, f.free_grad, f.signal_current(), f.signal_grad,
            f.thermal_current(), u.junction_input, u.junction_strength_sum,
            u.local_heat, u.executed_instructions,
            u.request_move_x, u.request_move_y, u.request_transport, u.request_conversion,
            u.request_signal, u.request_junction_signal, u.request_junction_affinity,
            u.request_repair, u.request_reproduce,
            u.request_repro_offset_x, u.request_repro_offset_y, u.request_child_fraction,
            u.active_slots, u.active_count, u.L, u.R, u.C, c.grid, c.material_scale,
            c.compute_cycles_per_order_mass, c.working_registers_per_order_mass,
            c.long_memory_slots_per_order_mass,
            c.compute_base_cost, c.sensor_read_cost,
            c.work_register_read_cost, c.work_register_write_cost,
            c.long_memory_read_cost, c.long_memory_write_cost,
        )

        # 8a. Metabolism first: chemical conversion establishes this step's usable work reservoir.
        ck.prepare_conversion_requests(
            u.phase, u.work_energy, u.material, u.request_conversion, u.conversion_request_micro,
            u.active_slots, u.active_count, c.material_scale, c.conversion_cap_mass,
            *eps, c.conversion_loss_per_mass,
        )
        ck.commit_conversion(
            u.phase, u.work_energy, u.material, u.conversion_request_micro, u.conversion_actual_micro,
            u.local_heat, u.active_slots, u.active_count, c.material_scale,
            *eps, c.conversion_loss_per_mass,
        )

        # 8b. Exact shared environmental uptake, then local releases.
        f.transport_demand.fill(0)
        ck.prepare_transport_requests(
            u.phase, u.work_energy, u.material, u.request_transport, u.transport_request_micro,
            u.active_slots, u.active_count, c.material_scale,
            c.transport_cap_mass, c.transport_work_cost_per_mass,
        )
        ck.accumulate_transport_demand_serial(
            u.phase, u.pos_x, u.pos_y, u.transport_request_micro, f.transport_demand,
            u.active_slots, u.active_count, c.grid,
        )
        ck.compute_transport_actual(
            u.phase, u.pos_x, u.pos_y, f.free_material,
            u.transport_request_micro, f.transport_demand, u.transport_actual_micro,
            u.active_slots, u.active_count, c.grid,
        )
        ck.commit_transport_serial(
            u.phase, u.pos_x, u.pos_y, u.work_energy, u.material, u.order_micro,
            u.order_decay_credit, u.decompose_credit,
            f.free_material, u.transport_actual_micro, u.local_heat,
            u.active_slots, u.active_count, c.grid, c.material_scale,
            c.transport_work_cost_per_mass, c.order_energy_per_mass,
        )
        ck.enforce_order_hardware_substrate(
            u.phase, u.order_micro, u.genome_len, u.genome_lo, u.genome_hi,
            u.pc, u.work_register, u.long_memory,
            u.repro_progress, u.repro_target_len, u.repro_base_len, u.repro_start_step,
            u.repro_fidelity_level,
            u.repro_struct_kind, u.repro_struct_pos, u.repro_dup_src,
            u.repro_child_fraction, u.repro_offset_x, u.repro_offset_y,
            u.repro_buffer_lo, u.repro_buffer_hi,
            u.active_slots, u.active_count, u.L, u.R, c.material_scale,
            c.hereditary_slots_per_order_mass,
            c.working_registers_per_order_mass, c.long_memory_slots_per_order_mass,
        )

        # 8c. Paid local information emission.
        ck.commit_signal_serial(
            u.phase, u.pos_x, u.pos_y, u.work_energy, u.request_signal,
            f.signal_delta, u.local_heat, u.active_slots, u.active_count,
            c.grid, c.signal_channels, c.signal_emit_scale, c.signal_emit_cost_per_unit,
        )
        ck.apply_signal_delta(f.signal_current(), f.signal_delta, c.grid, c.signal_channels)

        # 8d-e. Paid motion and organization repair use only work that physically exists now.
        ck.commit_movement(
            u.phase, u.pos_x, u.pos_y, u.vel_x, u.vel_y, u.work_energy, u.material,
            u.request_move_x, u.request_move_y, u.local_heat,
            u.active_slots, u.active_count, c.grid, c.material_scale,
            c.move_scale, c.max_move_distance, c.movement_cost_per_mass_distance,
        )
        ck.commit_repair(
            u.phase, u.material, u.work_energy, u.order_micro, u.decompose_credit, u.request_repair,
            u.local_heat, u.active_slots, u.active_count, c.material_scale,
            c.repair_cap_mass, c.order_energy_per_mass, c.repair_loss_per_mass,
        )
        # Repair can increase O and thereby create real working-memory hardware.  Storage R is
        # not allowed to cap that biology: reject this whole candidate and replay after an
        # engineering-only R expansion whenever newly physical slots do not fit.
        ck.detect_work_register_capacity(
            u.phase, u.order_micro, u.work_register_capacity_blocked,
            u.active_slots, u.active_count, u.R,
            c.material_scale, c.working_registers_per_order_mass,
        )
        if int(u.work_register_capacity_blocked[0]) != 0:
            self._transition_rejected_reason = "working-register engineering allocation exhausted"
            raise CNOEngineeringCapacityExceeded(self._transition_rejected_reason)

        # 9. Existing interfaces must still be local after transport/movement before they can
        # grow or carry this step's newly emitted message.
        jk.prune_invalid_junctions_to_local_heat_serial(
            j.alive, j.a, j.b, j.a_pid, j.b_pid, j.order_micro, j.decay_credit,
            u.phase, u.pid, u.pos_x, u.pos_y, u.material, u.local_heat,
            j.B, u.N, c.grid, c.material_scale,
            c.base_radius, c.reference_mass, c.junction_radius_factor,
            c.junction_order_scale, c.junction_order_energy_per_unit,
        )
        jk.enforce_anchor_capacity_to_local_heat_serial(
            j.alive, j.a, j.b, j.a_pid, j.b_pid, j.order_micro, j.decay_credit,
            u.phase, u.order_micro, u.junction_order_sum_micro, u.local_heat,
            u.active_slots, u.active_count, j.B,
            c.material_scale, c.junction_order_scale,
            c.junction_anchor_strength_per_order_mass,
            c.junction_order_energy_per_unit,
        )
        jk.prepare_junction_growth_proposals(
            u.phase, u.pid, u.pos_x, u.pos_y, u.material,
            u.work_energy, u.request_junction_affinity,
            u.junction_target_slot, u.junction_growth_proposal_micro,
            u.active_slots, u.active_count, c.grid,
            c.material_scale, c.base_radius, c.reference_mass, c.junction_radius_factor,
            c.junction_order_scale, c.junction_order_energy_per_unit,
            c.junction_growth_loss_per_unit, c.junction_growth_cap_fraction,
        )
        jk.accumulate_junction_growth_demand_serial(
            j.alive, j.a, j.b, j.a_pid, j.b_pid, j.order_micro,
            u.phase, u.pid, u.junction_target_slot, u.junction_growth_proposal_micro,
            u.junction_growth_demand_micro,
            u.active_slots, u.active_count, j.B, c.junction_order_scale,
        )
        jk.commit_junction_growth_pairs_serial(
            j.alive, j.a, j.b, j.a_pid, j.b_pid, j.order_micro, j.decay_credit,
            j.capacity_blocked, u.phase, u.pid, u.order_micro, u.work_energy,
            u.junction_target_slot, u.junction_growth_proposal_micro,
            u.junction_order_sum_micro, u.junction_growth_demand_micro, u.local_heat,
            u.active_slots, u.active_count, j.B,
            c.material_scale, c.junction_order_scale,
            c.junction_anchor_strength_per_order_mass,
            c.junction_order_energy_per_unit, c.junction_growth_loss_per_unit,
        )
        if int(j.capacity_blocked[0]) != 0:
            self._transition_rejected_reason = "junction engineering allocation exhausted"
            raise CNOEngineeringCapacityExceeded(self._transition_rejected_reason)
        jk.recompute_strength_sum_serial(
            j.alive, j.a, j.b, j.order_micro, u.phase,
            u.junction_strength_sum, u.junction_order_sum_micro,
            u.active_slots, u.active_count, j.B, c.junction_order_scale,
        )
        jk.pay_and_store_junction_signal(
            u.phase, u.work_energy, u.request_junction_signal,
            u.junction_surface_signal, u.junction_strength_sum, u.local_heat,
            u.active_slots, u.active_count, u.C,
            c.junction_signal_scale, c.junction_signal_cost_per_unit,
        )

        # 10. Copy information before material division. Capacity hits are engineering censorship
        # and are rejected/replayed by the process supervisor, never accepted as biology.
        ck.progress_reproduction_copy(
            u.phase, u.pid, u.work_energy, u.order_micro, u.local_heat,
            u.genome_len, u.genome_lo, u.genome_hi,
            u.request_reproduce, u.request_child_fraction,
            u.request_repro_offset_x, u.request_repro_offset_y,
            u.repro_progress, u.repro_target_len, u.repro_base_len,
            u.repro_start_step, u.repro_fidelity_level,
            u.repro_struct_kind, u.repro_struct_pos, u.repro_dup_src,
            u.repro_child_fraction, u.repro_offset_x, u.repro_offset_y,
            u.repro_buffer_lo, u.repro_buffer_hi, u.genome_capacity_blocked,
            u.active_slots, u.active_count, u.L, c.material_scale,
            c.hereditary_slots_per_order_mass, c.seed, self.t,
            c.reproduction_copy_bandwidth, c.reproduction_copy_cost_per_instruction,
            c.reproduction_fidelity_work_per_level, c.reproduction_radius,
            c.mutation_threshold_u32(c.mutation_source_remap_rate),
            c.mutation_threshold_u32(c.mutation_destination_remap_rate),
            c.mutation_threshold_u32(c.mutation_gain_step_rate),
            c.mutation_threshold_u32(c.mutation_bias_step_rate),
            c.mutation_threshold_u32(c.mutation_predicate_remap_rate),
            c.mutation_threshold_u32(c.mutation_insert_rate),
            c.mutation_threshold_u32(c.mutation_delete_rate),
            c.mutation_threshold_u32(c.mutation_duplicate_rate),
        )
        if int(u.genome_capacity_blocked[0]) != 0:
            self._transition_rejected_reason = "genome engineering allocation exhausted"
            raise CNOEngineeringCapacityExceeded(self._transition_rejected_reason)
        ck.divide_ready_reproductions_serial(
            u.phase, u.pid, u.birth_step, u.pos_x, u.pos_y, u.vel_x, u.vel_y,
            u.work_energy, u.material, u.order_micro, u.order_decay_credit,
            u.decompose_credit, u.local_heat, u.genome_len, u.genome_lo, u.genome_hi,
            u.pc, u.cycle_fraction, u.work_register, u.long_memory, u.executed_instructions,
            u.request_move_x, u.request_move_y, u.request_transport, u.request_conversion,
            u.request_signal, u.request_junction_signal, u.request_junction_affinity,
            u.junction_surface_signal, u.junction_input, u.junction_strength_sum,
            u.request_repair, u.request_reproduce,
            u.request_repro_offset_x, u.request_repro_offset_y, u.request_child_fraction,
            u.transport_request_micro, u.transport_actual_micro,
            u.conversion_request_micro, u.conversion_actual_micro,
            u.repro_progress, u.repro_target_len, u.repro_base_len, u.repro_start_step,
            u.repro_fidelity_level,
            u.repro_struct_kind, u.repro_struct_pos, u.repro_dup_src,
            u.repro_child_fraction, u.repro_offset_x, u.repro_offset_y,
            u.repro_buffer_lo, u.repro_buffer_hi,
            u.free_slots, u.free_count, u.pid_counter_lo, u.pid_counter_hi,
            u.unit_capacity_blocked, u.pid_domain_exhausted, u.active_slots, u.active_count,
            u.N, u.L, u.R, u.C, c.grid, c.material_scale,
            c.hereditary_slots_per_order_mass, self.t,
        )
        if int(u.pid_domain_exhausted[0]) != 0:
            self._transition_rejected_reason = "non-negative signed-i64 PID domain exhausted"
            raise CNOIdentityDomainExhausted(self._transition_rejected_reason)
        if int(u.unit_capacity_blocked[0]) != 0:
            self._transition_rejected_reason = "body engineering allocation exhausted"
            raise CNOEngineeringCapacityExceeded(self._transition_rejected_reason)

        # 11-13. Entropic organization loss and corpse decomposition are the same physical chain.
        ck.passive_order_decay_and_decomposition_serial(
            u.phase, u.pid, u.pos_x, u.pos_y, u.work_energy, u.material,
            u.order_micro, u.order_decay_credit, u.decompose_credit,
            f.free_material, u.local_heat, u.active_slots, u.active_count,
            c.grid, c.material_scale, self.t,
            c.order_decay_rate, c.decomposition_rate, c.order_energy_per_mass,
            *eps,
        )
        ck.enforce_order_hardware_substrate(
            u.phase, u.order_micro, u.genome_len, u.genome_lo, u.genome_hi,
            u.pc, u.work_register, u.long_memory,
            u.repro_progress, u.repro_target_len, u.repro_base_len, u.repro_start_step,
            u.repro_fidelity_level,
            u.repro_struct_kind, u.repro_struct_pos, u.repro_dup_src,
            u.repro_child_fraction, u.repro_offset_x, u.repro_offset_y,
            u.repro_buffer_lo, u.repro_buffer_hi,
            u.active_slots, u.active_count, u.L, u.R, c.material_scale,
            c.hereditary_slots_per_order_mass,
            c.working_registers_per_order_mass, c.long_memory_slots_per_order_mass,
        )

        # Reproduction/decomposition can shrink endpoint radii after the earlier prune. Re-close
        # the same junction invariant before local heat is committed and a checkpoint can exist.
        jk.prune_invalid_junctions_to_local_heat_serial(
            j.alive, j.a, j.b, j.a_pid, j.b_pid, j.order_micro, j.decay_credit,
            u.phase, u.pid, u.pos_x, u.pos_y, u.material, u.local_heat,
            j.B, u.N, c.grid, c.material_scale,
            c.base_radius, c.reference_mass, c.junction_radius_factor,
            c.junction_order_scale, c.junction_order_energy_per_unit,
        )
        jk.enforce_anchor_capacity_to_local_heat_serial(
            j.alive, j.a, j.b, j.a_pid, j.b_pid, j.order_micro, j.decay_credit,
            u.phase, u.order_micro, u.junction_order_sum_micro, u.local_heat,
            u.active_slots, u.active_count, j.B,
            c.material_scale, c.junction_order_scale,
            c.junction_anchor_strength_per_order_mass,
            c.junction_order_energy_per_unit,
        )
        jk.recompute_strength_sum_serial(
            j.alive, j.a, j.b, j.order_micro, u.phase,
            u.junction_strength_sum, u.junction_order_sum_micro,
            u.active_slots, u.active_count, j.B, c.junction_order_scale,
        )
        jk.clear_surface_without_conductance(
            u.phase, u.junction_surface_signal, u.junction_strength_sum,
            u.active_slots, u.active_count, u.C,
        )
        ck.commit_local_heat_serial(
            u.pos_x, u.pos_y, u.local_heat, f.thermal_current(),
            u.active_slots, u.active_count, c.grid,
        )

        self.t += 1

    def material_total_micro_host(self) -> int:
        return self.units.material_micro_host() + self.fields.free_material_micro_host()

    def stored_energy_host(self) -> float:
        c, u, f = self.cfg, self.units, self.fields
        eps = np.asarray(c.chemical_potentials(), dtype=np.float64)
        body = u.material.to_numpy().astype(np.float64)
        free = f.free_material.to_numpy().astype(np.float64)
        chem_micro = body.sum(axis=0) + free.sum(axis=(1, 2))
        e_chem = float(np.dot(chem_micro, eps) / float(c.material_scale))
        e_work = float(u.work_energy.to_numpy().astype(np.float64).sum(dtype=np.float64))
        e_order = float(
            u.order_micro.to_numpy().astype(np.float64).sum(dtype=np.float64)
            / float(c.material_scale) * float(c.order_energy_per_mass)
        )
        e_order += float(
            self.junctions.order_micro_host()
            / float(c.junction_order_scale) * float(c.junction_order_energy_per_unit)
        )
        e_heat = float(f.thermal_current().to_numpy().astype(np.float64).sum(dtype=np.float64))
        return e_chem + e_work + e_order + e_heat

    def external_energy_last_step_host(self) -> tuple[float, float]:
        return (
            float(self.fields.external_pump_energy_in[None]),
            float(self.fields.external_thermal_energy_out[None]),
        )

    def cumulative_external_energy_host(self) -> tuple[float, float]:
        return (
            float(self.fields.cumulative_external_pump_energy_in[None]),
            float(self.fields.cumulative_external_thermal_energy_out[None]),
        )

    def capacity_counters_host(self) -> dict[str, int]:
        return {
            "unit": int(self.units.unit_capacity_blocked[0]),
            "genome": int(self.units.genome_capacity_blocked[0]),
            "work_register": int(self.units.work_register_capacity_blocked[0]),
            "junction": int(self.junctions.capacity_blocked[0]),
        }

    @property
    def transition_rejected_reason(self) -> str | None:
        return self._transition_rejected_reason

    def assert_host_invariants(self) -> None:
        phase = self.units.phase.to_numpy()
        material = self.units.material.to_numpy().astype(np.int64)
        q = material.sum(axis=1)
        order = self.units.order_micro.to_numpy().astype(np.int64)
        if np.any(material < 0):
            raise AssertionError("negative body material")
        if np.any((phase == 0) != (q == 0)):
            raise AssertionError("CNO occupancy invariant broken: EMPTY iff Q==0")
        if np.any((phase == 1) != (q > 0)):
            raise AssertionError("CNO occupancy invariant broken: STRUCTURE iff Q>0")
        if np.any(order < 0) or np.any(order > q):
            raise AssertionError("CNO organization invariant broken: 0<=O<=Q")
        material_total = self.material_total_micro_host()
        if material_total != self.expected_material_micro:
            raise AssertionError(
                f"CNO material ledger broken: {material_total} != {self.expected_material_micro}"
            )
        if np.any(self.units.work_energy.to_numpy() < -1e-6):
            raise AssertionError("negative work energy")

        wr = self.units.work_register.to_numpy()
        lm = self.units.long_memory.to_numpy()
        if np.any(wr < -1.000001) or np.any(wr > 1.000001):
            raise AssertionError("working-memory value outside [-1,1]")
        if np.any(lm < -1.000001) or np.any(lm > 1.000001):
            raise AssertionError("long-memory value outside [-1,1]")

        genome_len = self.units.genome_len.to_numpy().astype(np.int64)
        repro_progress = self.units.repro_progress.to_numpy().astype(np.int64)
        repro_target = self.units.repro_target_len.to_numpy().astype(np.int64)
        repro_fidelity = self.units.repro_fidelity_level.to_numpy().astype(np.int64)
        if np.any(genome_len < 0) or np.any(repro_progress < 0) or np.any(repro_target < 0):
            raise AssertionError("negative hereditary length/progress")
        if np.any(repro_progress > repro_target):
            raise AssertionError("reproduction progress exceeds frozen target")
        if np.any(repro_fidelity < 0) or np.any(repro_fidelity > 32):
            raise AssertionError("reproduction fidelity level outside [0,32]")
        if np.any((repro_target <= 0) & (repro_fidelity != 0)):
            raise AssertionError("closed reproduction session retains fidelity metadata")
        if np.any(genome_len > self.units.L) or np.any(repro_progress > self.units.L):
            raise AssertionError("written hereditary state exceeds engineering allocation")
        for p in np.flatnonzero(phase == 1):
            hcap = self.cfg.hereditary_capacity_slots(int(order[p]))
            if int(genome_len[p]) + int(repro_progress[p]) > hcap:
                raise AssertionError("hereditary state exceeds O-derived physical substrate")
            o_mass = np.float32(order[p]) / np.float32(self.cfg.material_scale)
            r_access = self.cfg.working_register_capacity_slots(int(order[p]))
            if r_access > self.units.R:
                raise AssertionError("O-derived working-memory hardware exceeds engineering allocation")
            m_access = min(
                int(genome_len[p]),
                max(0, int(np.floor(np.float32(self.cfg.long_memory_slots_per_order_mass) * o_mass))),
            )
            if np.any(np.abs(wr[p, r_access:]) > 1e-7):
                raise AssertionError("working-memory state survives outside current O hardware")
            if np.any(np.abs(lm[p, m_access:int(genome_len[p])]) > 1e-7):
                raise AssertionError("long-memory state survives outside current O hardware")

        j = self.junctions
        alive = j.alive.to_numpy() != 0
        ja = j.a.to_numpy()
        jb = j.b.to_numpy()
        jap = j.a_pid.to_numpy()
        jbp = j.b_pid.to_numpy()
        jo = j.order_micro.to_numpy()
        jc = j.decay_credit.to_numpy()
        if np.any(jo[alive] <= 0) or np.any(jo[alive] > int(self.cfg.junction_order_scale)):
            raise AssertionError("junction order outside physical range")
        if np.any(jc[alive] < -1e-6) or np.any(jc[alive] >= 1.000001):
            raise AssertionError("junction decay credit outside [0,1)")
        if np.any(jo[~alive] != 0):
            raise AssertionError("inactive junction retains order energy")

        px = self.units.pos_x.to_numpy()
        py = self.units.pos_y.to_numpy()
        pids = self.units.pid.to_numpy()
        active_pids = pids[phase == 1]
        if np.any(active_pids < 0) or np.unique(active_pids).size != active_pids.size:
            raise AssertionError("active PID domain/uniqueness invariant broken")
        next_pid = self.units.pid_counter_host()
        if next_pid > (1 << 63):
            raise AssertionError("next-PID counter exceeds terminal identity sentinel")
        if active_pids.size and np.any(active_pids.astype(object) >= next_pid):
            raise AssertionError("active PID is not below monotone next-PID counter")
        seen_pairs: set[tuple[int, int]] = set()
        incident_order = np.zeros(self.units.N, dtype=np.int64)
        G = float(self.cfg.grid)
        for edge in np.flatnonzero(alive):
            p = int(ja[edge])
            qslot = int(jb[edge])
            if not (0 <= p < self.units.N and 0 <= qslot < self.units.N) or p == qslot:
                raise AssertionError("invalid junction endpoint slot")
            if phase[p] != 1 or phase[qslot] != 1:
                raise AssertionError("junction endpoint is not STRUCTURE")
            if int(pids[p]) != int(jap[edge]) or int(pids[qslot]) != int(jbp[edge]):
                raise AssertionError("junction endpoint PID mismatch")
            pair = tuple(sorted((int(jap[edge]), int(jbp[edge]))))
            if pair in seen_pairs:
                raise AssertionError("duplicate junction for one endpoint PID pair")
            seen_pairs.add(pair)
            incident_order[p] += int(jo[edge])
            incident_order[qslot] += int(jo[edge])

            mp = float(q[p]) / float(self.cfg.material_scale)
            mq = float(q[qslot]) / float(self.cfg.material_scale)
            rp = float(self.cfg.base_radius) * np.sqrt(max(0.0, mp) / float(self.cfg.reference_mass))
            rq = float(self.cfg.base_radius) * np.sqrt(max(0.0, mq) / float(self.cfg.reference_mass))
            dx = float(px[p] - px[qslot])
            dy = float(py[p] - py[qslot])
            dx -= np.floor(dx / G + 0.5) * G
            dy -= np.floor(dy / G + 0.5) * G
            limit = float(self.cfg.junction_radius_factor) * (rp + rq)
            if dx * dx + dy * dy > limit * limit + 1e-6:
                raise AssertionError("junction survives outside local geometry")

        surface = self.units.junction_surface_signal.to_numpy()
        for p in np.flatnonzero(phase == 1):
            acap = self.cfg.junction_anchor_capacity_micro(int(order[p]))
            if int(incident_order[p]) > acap:
                raise AssertionError("junction order exceeds O-derived endpoint anchor capacity")
            if incident_order[p] == 0 and np.any(np.abs(surface[p]) > 1e-7):
                raise AssertionError("junction message persists without physical conduit")

        if self.t < 0:
            raise AssertionError("negative world step")
        if self.t > MAX_COORDINATE_I64:
            raise AssertionError("world step exceeds non-negative signed-i64 coordinate domain")
