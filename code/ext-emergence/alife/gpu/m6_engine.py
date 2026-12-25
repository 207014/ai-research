"""Complete M6 material-ecology world.

M6 is intentionally separate from M5.  A world step wires every frozen low-level primitive
at once: variable body mass, chemistry, contact/junction transport, finite-bandwidth budding,
fragment heredity, persistent state and environmental traces.  No species/group/predator/
cooperator identity is present in the dynamics.
"""
from __future__ import annotations

import math

import numpy as np

from . import init_vulkan
from . import kernels as legacy_kernels
from .m6_ancestor import seed_ancestor_population
from .m6_config import M6Config
from .m6_construction import M6Construction
from .m6_contacts import M6Contacts
from .m6_fields import M6Fields
from .m6_hgt import M6HGT
from .m6_junctions import M6Junctions
from .m6_observer import M6ObserverBuffers
from .m6_spatial import M6SpatialIndex
from .m6_units import EMPTY, M6Units
from . import m6_carrier_kernels as carrierk
from . import m6_construction_kernels as buildk
from . import m6_contact_kernels as contactk
from . import m6_ecology_kernels as ecok
from . import m6_engine_kernels as engk
from . import m6_hgt_kernels as hgtk
from . import m6_junction_kernels as junck
from . import m6_reaction_kernels as reactk


class M6Engine:
    def __init__(
        self,
        cfg: M6Config | None = None,
        *,
        seed_ancestor_program: bool = True,
        standing_variation: bool = True,
    ) -> None:
        init_vulkan()
        self.cfg = M6Config() if cfg is None else cfg
        cfg = self.cfg
        self.fields = M6Fields(cfg)
        self.units = M6Units(cfg)
        self.contacts = M6Contacts(cfg)
        self.spatial = M6SpatialIndex(cfg)
        self.junctions = M6Junctions(cfg)
        self.construction = M6Construction(cfg)
        self.hgt = M6HGT(cfg)
        self.observer = M6ObserverBuffers(cfg)
        self.t = 0
        if seed_ancestor_program and int(cfg.n_init) > 0:
            seed_ancestor_population(self.units, cfg, standing_variation=standing_variation)
        buildk.rebuild_step_slot_index(
            self.units.phase, self.units.active_slots, self.units.active_count,
            self.construction.free_units, self.construction.free_count, self.units.N,
        )
        self._rebuild_junction_index()

    def _rebuild_junction_index(self) -> None:
        j = self.junctions
        junck.rebuild_junction_index(
            j.alive, j.a, j.b, self.units.phase,
            j.degree, j.offset, j.cursor, j.adj_edge, j.adj_other,
            j.free_list, j.free_count,
            self.units.active_slots, self.units.active_count,
            j.B, j.N,
        )

    def _build_contacts(self, *, rebuild_spatial: bool = True) -> None:
        contactk.build_contacts_deterministic_parallel(
            self.units, self.contacts, self.cfg,
            spatial=self.spatial,
            rebuild_spatial=rebuild_spatial,
        )

    def _build_junction_candidates(self, *, rebuild_spatial: bool = True) -> None:
        contactk.build_junction_candidates_deterministic_parallel(
            self.units, self.contacts, self.cfg,
            spatial=self.spatial,
            rebuild_spatial=rebuild_spatial,
        )

    def _compute_junction_inputs(self) -> None:
        cfg, u, j = self.cfg, self.units, self.junctions
        junck.compute_junction_inputs_and_desired_material(
            u.phase, u.pos_x, u.pos_y, u.surface_signal, u.material_potential,
            j.alive, j.a, j.b, j.strength, j.permeability, j.rest_length,
            j.desired_material_flow,
            u.junction_signal_sum, u.junction_load_sum,
            u.junction_force_x, u.junction_force_y,
            u.active_slots, u.active_count, u.N, j.B, float(cfg.grid), int(cfg.material_scale),
            float(cfg.junction_spring_k), float(cfg.contact_material_flux_k),
            float(cfg.contact_material_flux_cap_mass), float(cfg.junction_material_conductance_bonus),
        )

    def step(self) -> None:
        cfg, u, f, c, j, cons, hgt = (
            self.cfg, self.units, self.fields, self.contacts, self.junctions, self.construction, self.hgt
        )
        G = int(cfg.grid)
        eps = cfg.chemical_potentials()

        # E11: freeze storage ownership at the synchronous step boundary. Slots that become
        # EMPTY later in this step are not eligible for a different carrier until next step.
        buildk.rebuild_step_slot_index(
            u.phase, u.active_slots, u.active_count, cons.free_units, cons.free_count, u.N
        )

        # E14: clear only the previous touched support before rebuilding the canonical
        # step-start carrier->cell domain.  Full derived-field clears belong only to
        # initialization/checkpoint recovery, never to a physical step.
        engk.clear_previous_touched_buffers(
            self.spatial.occupied_cells, self.spatial.occupied_count,
            f.body_presence_raw, f.signal_delta, f.substrate_delta,
            f.material_uptake_demand, f.detrital_demand, G, u.C,
        )
        ecok.reset_energy_step_counters(
            f.pump_system_energy_added, f.pump_external_energy_draw, f.explicit_energy_dissipated
        )

        # Identity-free external source: only recharges low-potential environmental matter.
        ecok.environment_pump_s3_to_s0(
            f.free_material, f.pump_fractional_credit,
            f.pump_system_energy_added, f.pump_external_energy_draw,
            G, int(cfg.material_scale), float(cfg.environment_pump_rate),
            float(eps[0]), float(eps[3]), float(cfg.environment_pump_loss),
        )

        # E14: build the one canonical step-start cell domain.  Position membership is reused
        # by local-field sampling and contact/junction broad phase until movement closes the step.
        self.spatial.rebuild(u)

        # Read-old environmental/body fields only on their true causal support.
        span = max(1, int(math.ceil(float(cfg.body_presence_radius))))
        ecok.deposit_body_presence_from_unit_cell_serial(
            u.phase, self.spatial.unit_cell, u.material, f.body_presence_raw,
            u.active_slots, u.active_count, G, int(cfg.material_scale),
        )
        ecok.smooth_body_presence_samples(
            f.body_presence_raw, f.body_presence,
            self.spatial.sample_cells, self.spatial.sample_count,
            G, span, float(cfg.body_presence_radius),
        )
        ecok.body_presence_gradient_occupied(
            f.body_presence, f.body_presence_grad,
            self.spatial.occupied_cells, self.spatial.occupied_count, G,
        )
        ecok.material_gradients_occupied(
            f.free_material, f.material_grad,
            self.spatial.occupied_cells, self.spatial.occupied_count,
            G, int(cfg.material_scale),
        )
        engk.signal_gradients_occupied(
            f.signal_current(), f.signal_grad,
            self.spatial.occupied_cells, self.spatial.occupied_count, G, u.C,
        )

        # Previous committed contact/junction outputs are inputs to this reaction step.
        self._build_contacts(rebuild_spatial=False)
        self._compute_junction_inputs()

        reactk.clear_reaction_step(
            u.phase, u.genome_len, u.scratch, u.state_delta, u.state_write_amount,
            u.force_x, u.force_y, u.material_transport, u.material_convert,
            u.signal_emit, u.substrate_write, u.surface_signal,
            u.junction_affinity, u.junction_energy_potential, u.material_potential,
            u.interface_barrier, u.surface_work,
            u.build_effort, u.build_offset_x, u.build_offset_y, u.build_matter_allocation,
            u.template_weight, u.fragment_potential, u.fragment_permeability,
            u.detrital_energy_uptake,
            u.active_slots, u.active_count, u.N, u.L, u.C,
        )
        reactk.eval_reactions(
            u.phase, u.pos_x, u.pos_y, u.vel_x, u.vel_y,
            u.work_energy, u.material,
            u.genome_len, u.genome_lo, u.genome_hi, u.scratch, u.state, u.state_delta,
            u.contact_pressure, u.contact_signal_sum, u.junction_signal_sum,
            u.last_junction_energy_flow, u.last_material_flow, u.junction_load_sum,
            u.interface_state,
            f.free_material, f.material_grad, f.detrital_energy,
            f.signal_current(), f.signal_grad, f.persistent_substrate,
            f.body_presence, f.body_presence_grad,
            u.force_x, u.force_y, u.material_transport, u.material_convert,
            u.signal_emit, u.substrate_write, u.surface_signal,
            u.junction_affinity, u.junction_energy_potential, u.material_potential,
            u.interface_barrier, u.surface_work,
            u.build_effort, u.build_offset_x, u.build_offset_y, u.build_matter_allocation,
            u.template_weight, u.fragment_potential, u.fragment_permeability,
            u.detrital_energy_uptake,
            u.active_slots, u.active_count, u.N, u.L, G, u.C, int(cfg.material_scale),
        )
        reactk.commit_persistent_state_paid(
            u.phase, u.work_energy, u.genome_len, u.state, u.state_delta, u.state_write_amount,
            f.explicit_energy_dissipated, u.active_slots, u.active_count, u.N, u.L, float(cfg.state_write_cost_per_unit),
        )

        # Generic environment writes are paid before they affect the world.
        engk.commit_signal_substrate_and_pay_serial(
            u.phase, u.pos_x, u.pos_y, u.work_energy,
            u.signal_emit, u.substrate_write,
            f.signal_delta, f.substrate_delta, f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, G, u.C,
            float(cfg.signal_emit_scale), float(cfg.substrate_write_scale),
            float(cfg.signal_emit_cost_per_unit), float(cfg.substrate_write_cost_per_unit),
        )
        engk.apply_signal_substrate_deltas_occupied(
            f.signal_current(), f.signal_delta, f.persistent_substrate, f.substrate_delta,
            self.spatial.occupied_cells, self.spatial.occupied_count, G, u.C,
        )

        # Every current-step material transfer contributes to the same previous-flow signal.
        reactk.clear_last_material_flow(u.last_material_flow, u.active_slots, u.active_count, u.N)

        # Environment <-> body matter transport.
        ecok.prepare_transport_requests(
            u.phase, u.work_energy, u.material, u.material_transport, u.transport_request_micro,
            u.active_slots, u.active_count, u.N, int(cfg.material_scale), float(cfg.transport_cap_mass),
            float(cfg.transport_work_cost_per_mass),
        )
        ecok.accumulate_uptake_demand_serial(
            u.phase, u.pos_x, u.pos_y, u.transport_request_micro,
            f.material_uptake_demand, u.active_slots, u.active_count, u.N, G,
        )
        ecok.compute_transport_actual(
            u.phase, u.pos_x, u.pos_y, f.free_material,
            u.transport_request_micro, f.material_uptake_demand, u.transport_actual_micro,
            u.active_slots, u.active_count, u.N, G,
        )
        ecok.commit_transport_serial(
            u.phase, u.pos_x, u.pos_y, u.work_energy, u.material, f.free_material,
            u.transport_actual_micro, u.last_material_flow, f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, G, int(cfg.material_scale), float(cfg.transport_work_cost_per_mass),
        )
        carrierk.reconcile_zero_material_carriers_serial(
            u.phase, u.pos_x, u.pos_y, u.work_energy, u.material,
            f.detrital_energy, f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, G, float(cfg.leaked_work_recovery_efficiency),
        )

        # Same-body chemistry is matter-conserving and energy-closed against the potential ladder.
        ecok.prepare_conversion_requests(
            u.phase, u.work_energy, u.material, u.material_convert, u.conversion_request_micro,
            u.active_slots, u.active_count, u.N, int(cfg.material_scale), float(cfg.conversion_cap_mass),
            float(eps[0]), float(eps[1]), float(eps[2]), float(eps[3]),
            float(cfg.conversion_loss_per_mass),
        )
        ecok.commit_conversion_serial(
            u.phase, u.work_energy, u.material,
            u.conversion_request_micro, u.conversion_actual_micro, f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, int(cfg.material_scale),
            float(eps[0]), float(eps[1]), float(eps[2]), float(eps[3]),
            float(cfg.conversion_loss_per_mass),
        )

        # Recoverable leaked work is a real local pool, not a death reward.
        ecok.prepare_detrital_demand_serial(
            u.phase, u.pos_x, u.pos_y, u.detrital_energy_uptake,
            u.detrital_request, f.detrital_demand, u.active_slots, u.active_count, u.N, G, float(cfg.detrital_uptake_cap),
        )
        ecok.compute_detrital_scale_occupied(
            f.detrital_energy, f.detrital_demand, f.detrital_scale,
            self.spatial.occupied_cells, self.spatial.occupied_count, G,
        )
        ecok.commit_detrital_uptake_serial(
            u.phase, u.pos_x, u.pos_y, u.work_energy,
            u.detrital_request, u.detrital_actual, f.detrital_energy, f.detrital_scale,
            f.explicit_energy_dissipated, u.active_slots, u.active_count, u.N, G,
            float(cfg.detrital_uptake_efficiency), float(cfg.detrital_uptake_cost_per_unit),
        )

        # Current interface controls are paid and energy-limited before any pairwise action.
        contactk.prepare_interface_physics_and_pay(
            u.phase, u.work_energy,
            u.interface_barrier, u.surface_work, u.material_potential,
            u.junction_energy_potential, u.fragment_potential, u.fragment_permeability,
            u.interface_state, f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, float(cfg.interface_barrier_base), float(cfg.barrier_work_scale),
            float(cfg.barrier_cost_per_unit), float(cfg.surface_work_cost_per_unit),
            float(cfg.material_potential_cost_per_unit),
            float(cfg.junction_energy_potential_cost_per_unit),
            float(cfg.fragment_potential_cost_per_unit), float(cfg.fragment_permeability_cost_per_unit),
        )

        # Existing persistent interfaces can break; new interfaces use the same continuous local physics.
        junck.update_prune_and_pay_junctions_serial(
            u.phase, u.pos_x, u.pos_y, u.material, u.work_energy,
            u.junction_affinity, u.surface_work, u.interface_state,
            j.alive, j.a, j.b, j.strength, j.permeability, j.rest_length, j.last_energy_flow,
            f.explicit_energy_dissipated, j.B, float(G), int(cfg.material_scale),
            float(cfg.base_radius), float(cfg.reference_mass), float(cfg.junction_break_distance_factor),
            float(cfg.junction_maintenance_cost), float(cfg.junction_material_conductance_bonus),
        )
        self._rebuild_junction_index()
        # Positions have not changed since the first contact build this step. Material may have,
        # so refresh only mass-dependent radii and reuse the exact same spatial membership.
        self.spatial.refresh_radii(u)
        self._build_junction_candidates(rebuild_spatial=False)
        junck.create_junctions_from_candidates_serial(
            c.count, c.a, c.b, c.distance,
            u.phase, u.material, u.work_energy,
            u.junction_affinity, u.surface_work, u.interface_state,
            j.alive, j.a, j.b, j.strength, j.permeability, j.rest_length, j.last_energy_flow,
            j.desired_material_flow, j.actual_material_flow,
            j.degree, j.offset, j.adj_other,
            j.free_list, j.free_count, j.capacity_blocked, f.explicit_energy_dissipated,
            int(cfg.material_scale), float(cfg.base_radius), float(cfg.reference_mass),
            float(cfg.junction_create_cost),
        )
        self._rebuild_junction_index()

        # Rebuild direct contacts with current paid interface state, then compute current junction mechanics.
        # No position/material change occurred between the candidate build and this contact
        # rebuild, so the exact spatial index is still valid and does not need a third rebuild.
        self._build_contacts(rebuild_spatial=False)
        self._compute_junction_inputs()

        # Direct contacts and persistent junctions share one old-inventory donor ledger.
        contactk.accumulate_contact_donor_demand_serial(
            c.count, c.a, c.b, c.desired_material_flow, c.donor_demand, u.active_slots, u.active_count, u.N
        )
        junck.add_junction_donor_demand_serial(
            j.alive, j.a, j.b, j.desired_material_flow, c.donor_demand, j.B
        )
        contactk.scale_contact_material_flows(
            c.count, c.a, c.b, c.desired_material_flow, c.actual_material_flow,
            c.donor_demand, u.material,
        )
        junck.scale_junction_material_flows(
            j.alive, j.a, j.b, j.desired_material_flow, j.actual_material_flow,
            c.donor_demand, u.material, j.B,
        )
        contactk.commit_contact_material_flows_serial(
            c.count, c.a, c.b, c.actual_material_flow, u.material, u.last_material_flow
        )
        junck.commit_junction_material_flows_serial(
            j.alive, j.a, j.b, j.actual_material_flow, u.material, u.last_material_flow, j.B
        )
        carrierk.reconcile_zero_material_carriers_serial(
            u.phase, u.pos_x, u.pos_y, u.work_energy, u.material,
            f.detrital_energy, f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, G, float(cfg.leaked_work_recovery_efficiency),
        )

        # Generic lossy work-energy exchange along current junctions.
        junck.junction_energy_flux_serial(
            j.alive, j.a, j.b, j.strength, j.permeability, j.last_energy_flow,
            u.phase, u.work_energy, u.junction_energy_potential, u.last_junction_energy_flow,
            f.explicit_energy_dissipated, u.active_slots, u.active_count, u.N, j.B,
            float(cfg.junction_energy_flux_k), float(cfg.junction_energy_flux_max),
            float(cfg.junction_energy_flux_loss),
        )

        # E7 phase 8: only sessions that already existed at step start can make copy progress.
        # Their buffered payload is atomically committed after all current-step reaction work is done.
        hgtk.progress_fragment_sessions_serial(
            u.phase, u.work_energy, u.pid, u.genome_len, u.genome_lo, u.genome_hi,
            u.fragment_potential, u.fragment_permeability,
            c.count, c.a, c.b, c.permeability,
            j.alive, j.a, j.b, j.permeability,
            u.fragment_source_slot, u.fragment_source_pid,
            u.fragment_progress, u.fragment_target_len, u.fragment_copy_credit,
            u.fragment_source_start, u.fragment_receiver_pos,
            u.fragment_mode, u.fragment_interface_kind, u.fragment_interface_slot,
            u.fragment_buffer_lo, u.fragment_buffer_hi,
            f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, u.L, j.B, int(cfg.fragment_copy_bandwidth_instructions),
            int(cfg.seed), int(self.t), float(cfg.fragment_copy_cost_per_instruction),
            float(cfg.copy_point_error_rate), float(cfg.copy_channel_remap_rate),
        )
        hgtk.commit_completed_fragment_sessions_serial(
            u.phase, u.genome_len, u.genome_lo, u.genome_hi, u.state, u.scratch,
            u.fragment_source_slot, u.fragment_source_pid,
            u.fragment_progress, u.fragment_target_len, u.fragment_copy_credit,
            u.fragment_source_start, u.fragment_receiver_pos,
            u.fragment_mode, u.fragment_interface_kind, u.fragment_interface_slot,
            u.fragment_buffer_lo, u.fragment_buffer_hi, hgt.genome_capacity_blocked, u.active_slots, u.active_count, u.N, u.L,
        )

        # E7 phase 9: choose/start new sessions only after old sessions progressed.  No copy is
        # performed here, so a newly opened hereditary interface first consumes bandwidth next step.
        hgtk.collect_fragment_candidates_serial(
            u.phase, u.pid, u.fragment_potential, u.fragment_permeability,
            c.count, c.a, c.b, c.permeability,
            j.alive, j.a, j.b, j.permeability,
            hgt.candidate_source, hgt.candidate_source_pid, hgt.candidate_kind,
            hgt.candidate_slot, hgt.candidate_drive, u.active_slots, u.active_count, u.N, j.B,
        )
        hgtk.start_fragment_sessions_serial(
            u.phase, u.pid, u.genome_len,
            hgt.candidate_source, hgt.candidate_kind, hgt.candidate_slot,
            u.fragment_source_slot, u.fragment_source_pid,
            u.fragment_progress, u.fragment_target_len, u.fragment_copy_credit,
            u.fragment_source_start, u.fragment_receiver_pos,
            u.fragment_mode, u.fragment_interface_kind, u.fragment_interface_slot,
            u.fragment_buffer_lo, u.fragment_buffer_hi,
            hgt.genome_capacity_blocked, u.active_slots, u.active_count, u.N, u.L, int(cfg.seed), int(self.t),
        )

        # Physical movement uses program, contact and junction mechanics together.
        engk.integrate_structure_motion(
            u.phase, u.pid, u.pos_x, u.pos_y, u.vel_x, u.vel_y,
            u.work_energy,
            u.force_x, u.force_y, u.contact_force_x, u.contact_force_y,
            u.junction_force_x, u.junction_force_y,
            f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, float(G), int(cfg.seed), int(self.t),
            float(cfg.force_scale), float(cfg.v_max), float(cfg.noise), float(cfg.movement_cost),
        )

        # Existing construction relations copy and receive real builder matter before new buds start.
        buildk.progress_construction_copy_serial(
            u.phase, u.pos_x, u.pos_y, u.work_energy, f.explicit_energy_dissipated, u.pid,
            u.genome_len, u.genome_lo, u.genome_hi, u.state, u.scratch, u.template_weight,
            j.strength, j.degree, j.offset, j.adj_edge, j.adj_other,
            u.builder_slot, u.builder_pid, u.copy_progress, u.copy_target_len, u.copy_base_len,
            u.copy_struct_kind, u.copy_struct_pos, u.copy_dup_src, u.copy_dup_len,
            u.active_slots, u.active_count, u.N, u.L, float(G), float(cfg.construction_radius),
            int(cfg.copy_bandwidth_instructions), int(cfg.seed), int(self.t),
            float(cfg.copy_cost_per_instruction), float(cfg.copy_point_error_rate),
            float(cfg.copy_channel_remap_rate),
        )
        # E10: copy completion is itself the first terminating event of the local conduit.
        # Close it before any parental material allocation in this same synchronous step.
        buildk.finalize_completed_construction(
            u.copy_progress, u.copy_target_len,
            u.builder_slot, u.builder_pid, u.active_slots, u.active_count, u.N,
        )
        buildk.prepare_build_material_requests(
            u.phase, u.builder_slot, u.builder_pid, u.pid, u.material, u.build_matter_allocation,
            cons.build_request_material, cons.builder_total_demand,
            u.active_slots, u.active_count, u.N, int(cfg.material_scale), float(cfg.build_material_cap_mass), int(self.t),
        )
        buildk.energy_scale_build_requests(
            u.phase, u.builder_slot, u.builder_pid, u.pid, u.work_energy,
            cons.build_request_material, cons.builder_total_demand,
            u.active_slots, u.active_count, u.N, int(cfg.material_scale), float(cfg.transport_work_cost_per_mass),
        )
        buildk.accumulate_build_demand_serial(
            u.phase, u.builder_slot, u.builder_pid, u.pid,
            cons.build_request_material, cons.builder_demand, u.active_slots, u.active_count, u.N,
        )
        buildk.scale_build_material_requests(
            u.phase, u.builder_slot, u.builder_pid, u.pid, u.material,
            cons.build_request_material, cons.build_actual_material, cons.builder_demand, u.active_slots, u.active_count, u.N,
        )
        buildk.commit_build_material_serial(
            u.phase, u.builder_slot, u.builder_pid, u.pid, u.work_energy, u.material,
            cons.build_actual_material, u.last_material_flow, f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, int(cfg.material_scale), float(cfg.transport_work_cost_per_mass),
        )
        carrierk.reconcile_zero_material_carriers_serial(
            u.phase, u.pos_x, u.pos_y, u.work_energy, u.material,
            f.detrital_energy, f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, G, float(cfg.leaked_work_recovery_efficiency),
        )
        buildk.detach_invalid_construction(
            u.phase, u.pos_x, u.pos_y, u.pid, u.genome_len, u.copy_progress,
            u.builder_slot, u.builder_pid, u.active_slots, u.active_count, u.N, float(G), float(cfg.construction_radius),
        )

        # E8/E9: maintenance is continuous leakage for structures that existed during this
        # integration interval. New compartments are registered only after this interval closes,
        # so no newborn is charged for time during which it did not yet exist.
        ecok.pay_maintenance_and_leak_serial(
            u.phase, u.pid, u.pos_x, u.pos_y, u.work_energy, u.material, u.genome_len,
            f.free_material, f.detrital_energy, u.last_material_flow, f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, G, int(self.t), int(cfg.material_scale),
            int(cfg.mass_cap_to_micro(cfg.structure_leak_cap_mass)), float(cfg.maintenance_per_mass),
            float(cfg.leaked_work_recovery_efficiency),
        )
        ecok.decay_detrital_energy_serial(
            f.detrital_energy, f.explicit_energy_dissipated, G, float(cfg.detrital_decay)
        )

        # Maintenance may have physically emptied either endpoint of an old construction
        # relation. Close only those now-invalid relations. The free-slot set remains the E11
        # step-start snapshot, so a carrier retired during this step cannot be reused now.
        buildk.detach_invalid_construction(
            u.phase, u.pos_x, u.pos_y, u.pid, u.genome_len, u.copy_progress,
            u.builder_slot, u.builder_pid, u.active_slots, u.active_count, u.N, float(G), float(cfg.construction_radius),
        )

        # E9: a new compartment is seeded after maintenance and may receive one ordinary
        # finite-bandwidth hereditary preload. Reaction evaluation is already over, therefore
        # this prefix becomes executable only in the next synchronous step and cannot cascade.
        buildk.start_constructions_serial(
            u.phase, u.pos_x, u.pos_y, u.vel_x, u.vel_y, u.work_energy, u.material, u.last_material_flow,
            u.surface_signal, u.last_junction_energy_flow,
            u.pid, u.birth_step, u.interface_state,
            u.fragment_source_slot, u.fragment_source_pid, u.fragment_progress, u.fragment_target_len,
            u.fragment_copy_credit, u.fragment_source_start, u.fragment_receiver_pos, u.fragment_mode,
            u.fragment_interface_kind, u.fragment_interface_slot, u.fragment_buffer_lo, u.fragment_buffer_hi,
            u.genome_len, u.genome_lo, u.genome_hi, u.state, u.scratch,
            u.build_effort, u.build_offset_x, u.build_offset_y, u.template_weight,
            j.strength, j.degree, j.offset, j.adj_edge, j.adj_other,
            cons.free_units, cons.free_count, cons.pid_counter_lo, cons.pid_counter_hi,
            u.builder_slot, u.builder_pid,
            u.copy_progress, u.copy_target_len, u.copy_base_len,
            u.copy_struct_kind, u.copy_struct_pos, u.copy_dup_src, u.copy_dup_len,
            cons.unit_capacity_blocked, cons.genome_capacity_blocked,
            f.detrital_energy, f.explicit_energy_dissipated,
            u.active_slots, u.active_count, u.N, u.L, G, int(cfg.seed), int(self.t),
            float(cfg.construction_radius),
            int(cfg.mass_cap_to_micro(cfg.construction_seed_cap_mass)), int(cfg.material_scale),
            float(cfg.transport_work_cost_per_mass), float(cfg.interface_barrier_base),
            float(cfg.copy_insert_rate), float(cfg.copy_delete_rate), float(cfg.copy_duplicate_rate),
            int(cfg.copy_bandwidth_instructions), float(cfg.copy_cost_per_instruction),
            float(cfg.copy_point_error_rate), float(cfg.copy_channel_remap_rate),
            float(cfg.leaked_work_recovery_efficiency),
        )
        # A seed split can retire the builder atomically. No later causal stage reads
        # construction this step, but close every now-invalid conduit before state exposure.
        buildk.detach_invalid_construction(
            u.phase, u.pos_x, u.pos_y, u.pid, u.genome_len, u.copy_progress,
            u.builder_slot, u.builder_pid, u.active_slots, u.active_count, u.N, float(G), float(cfg.construction_radius),
        )

        # Emitted generic signal diffuses/decays after all bodies read the old field.
        legacy_kernels.diffuse_decay(
            f.signal_current(), f.signal_next(), G, u.C,
            float(cfg.signal_diffusion), float(cfg.signal_decay),
        )
        f.swap_signal()
        self.t += 1

    # ---------------- host audit/observer helpers; never used to decide dynamics ----------------
    def phase_counts(self) -> tuple[int, int]:
        return self.units.phase_counts_host()

    def structure_counts(self) -> tuple[int, int]:
        return self.units.structure_counts_host()

    def material_total_micro_host(self) -> int:
        return int(self.units.material_micro_in_units_host()) + int(self.fields.free_material_micro_host())

    def stored_energy_host(self) -> float:
        u, f = self.units, self.fields
        phase = u.phase.to_numpy()
        work = u.work_energy.to_numpy().astype(np.float64)
        body = u.material.to_numpy().astype(np.float64)
        free = f.free_material.to_numpy().astype(np.float64)
        eps = np.asarray(self.cfg.chemical_potentials(), dtype=np.float64)
        chem_body = float((body * eps[None, :]).sum(dtype=np.float64)) / float(self.cfg.material_scale)
        chem_free = float((free * eps[:, None, None]).sum(dtype=np.float64)) / float(self.cfg.material_scale)
        det = f.detrital_energy_host()
        return float(work[phase != EMPTY].sum(dtype=np.float64) + chem_body + chem_free + det)

    def capacity_counters_host(self) -> dict[str, int]:
        return {
            "unit": int(self.construction.unit_capacity_blocked[0]),
            "genome": int(self.construction.genome_capacity_blocked[0]) + int(self.hgt.genome_capacity_blocked[0]),
            "hgt_genome": int(self.hgt.genome_capacity_blocked[0]),
            "contact": int(self.contacts.capacity_blocked[0]),
            "junction": int(self.junctions.capacity_blocked[0]),
        }

    def junction_count_host(self) -> int:
        return self.junctions.alive_count_host()
