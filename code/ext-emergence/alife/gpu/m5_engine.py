"""M5 unified universal-composition GPU engine.

This engine is deliberately separate from EngineGPU. It contains no legacy theta/w/u/sigma
hereditary axes and never calls the Stage1 single-particle divide kernel.

Scientific rule: P1-P7 are wired into the same step. Engineering tests may isolate a primitive,
but a formal M5 world must use this complete engine rather than selectively enabling features.
"""
from __future__ import annotations

import math

import numpy as np
import taichi as ti

from . import init_vulkan
from .m5_ancestor import seed_ancestor
from .m5_bonds import M5Bonds
from .m5_config import M5Config
from .m5_fields import M5Fields
from .m5_spatial import M5SpatialIndex
from .m5_units import ACTIVE, EMPTY, NASCENT, M5Units
from . import m5_bond_kernels as bondk
from . import m5_construction_kernels as buildk
from . import m5_contact_kernels as contactk
from . import m5_reaction_kernels as reactk


class M5Engine:
    """One complete M5 world.

    Host reads in helper methods are audit/test/observer operations only. ``step()`` itself keeps
    the persistent dynamics on GPU and does not use host state to decide biology.
    """

    def __init__(self, cfg: M5Config | None = None, *, seed_ancestor_program: bool = True):
        init_vulkan()
        self.cfg = M5Config() if cfg is None else cfg
        cfg = self.cfg

        self.fields = M5Fields(cfg)
        self.units = M5Units(cfg)
        self.bonds = M5Bonds(cfg)
        self.spatial = M5SpatialIndex(cfg)

        N = int(cfg.n_max)
        self.free_units = ti.field(dtype=ti.i32, shape=N)
        self.free_unit_count = ti.field(dtype=ti.i32, shape=1)
        self.new_build_slots = ti.field(dtype=ti.i32, shape=N)
        self.new_build_count = ti.field(dtype=ti.i32, shape=1)
        self.pid_counter = ti.field(dtype=ti.i32, shape=1)

        # Engineering-capacity censorship counters. They never affect dynamics.
        self.unit_capacity_blocked = ti.field(dtype=ti.i32, shape=1)
        self.genome_capacity_blocked = ti.field(dtype=ti.i32, shape=1)
        self.bond_capacity_blocked = ti.field(dtype=ti.i32, shape=1)

        self.free_units.fill(-1)
        self.free_unit_count[0] = 0
        self.new_build_slots.fill(-1)
        self.new_build_count[0] = 0
        self.pid_counter[0] = int(cfg.n_init)
        self.unit_capacity_blocked[0] = 0
        self.genome_capacity_blocked[0] = 0
        self.bond_capacity_blocked[0] = 0
        self.t = 0

        if seed_ancestor_program and int(cfg.n_init) > 0:
            seed_ancestor(self.units, int(cfg.n_init))

        self._rebuild_structural_indices()

    # ------------------------------------------------------------------
    # deterministic derived indices
    def _rebuild_bonds(self) -> None:
        b = self.bonds
        bondk.rebuild_bond_index(
            b.alive, b.a, b.b,
            b.degree, b.offset, b.cursor,
            b.adj_edge, b.adj_other,
            b.free_list, b.free_count,
            b.B, self.units.N,
        )

    def _rebuild_structural_indices(self) -> None:
        self.spatial.rebuild(self.units)
        self._rebuild_bonds()
        buildk.rebuild_free_units(
            self.units.phase, self.free_units, self.free_unit_count, self.units.N
        )

    # ------------------------------------------------------------------
    def step(self) -> None:
        """Advance the complete M5 physics by one synchronous step."""
        cfg, u, f, b, s = self.cfg, self.units, self.fields, self.bonds, self.spatial
        G = int(cfg.grid)
        contact_span = max(1, int(math.ceil(float(cfg.contact_radius))))
        bond_span = max(1, int(math.ceil(float(cfg.bond_radius))))
        construction_span = max(
            1,
            int(math.ceil(float(cfg.construction_radius) + 2.0 * float(cfg.unit_radius))),
        )

        # P1 environment free-energy input; construction matter is never regenerated here.
        f.reset_step_buffers()
        f.step_regen()

        # Physical geometry at the beginning of the step includes ACTIVE and NASCENT matter.
        s.rebuild(u)

        # P3 old bond graph is cleaned only by physical validity first.
        bondk.prune_physical_bonds(
            b.alive, b.a, b.b,
            u.phase, u.pos_x, u.pos_y,
            b.B, float(G), float(cfg.bond_break_distance),
        )
        self._rebuild_bonds()

        # P2/P4 inputs are from the previous committed physical state. Surface signal and
        # last_bond_net_flow are intentionally not cleared until after this read phase.
        contactk.compute_contact_inputs(
            u.phase, u.pos_x, u.pos_y, u.vel_x, u.vel_y, u.surface_signal,
            s.cell_offset, s.members, s.unit_cell,
            u.contact_pressure, u.contact_signal_sum,
            u.contact_force_x, u.contact_force_y, u.contact_damage,
            u.N, G, contact_span,
            float(cfg.contact_radius), float(cfg.repulsion_k), float(cfg.contact_damage_k),
        )
        bondk.compute_bond_inputs(
            u.phase, u.pos_x, u.pos_y, u.surface_signal,
            b.alive, b.strength, b.rest_length,
            b.offset, b.adj_edge, b.adj_other,
            u.bonded_signal_sum, u.bond_load_sum,
            u.bond_force_x, u.bond_force_y,
            u.N, float(G), float(cfg.bond_spring_k),
        )

        f.compute_gradients()

        # P7 one open reaction sequence controls all low-level actions. Scratch is one-step;
        # persistent state is read-old/write-next.
        reactk.clear_reaction_step(
            u.phase,
            u.scratch, u.state_delta, u.state_write_amount,
            u.force_x, u.force_y, u.uptake_drive,
            u.chemical_emit, u.substrate_write,
            u.surface_signal, u.bond_affinity, u.bond_energy_potential,
            u.build_effort, u.build_offset_x, u.build_offset_y, u.template_weight,
            u.substrate_write_amount, u.chemical_emit_amount, u.requested_uptake,
            u.N, u.L, u.C,
        )
        reactk.eval_reactions(
            u.phase,
            u.pos_x, u.pos_y, u.vel_x, u.vel_y,
            u.energy, u.genome_len, u.genome_lo, u.genome_hi,
            u.scratch, u.state, u.state_delta,
            u.contact_pressure, u.contact_signal_sum, u.bonded_signal_sum,
            u.last_bond_net_flow, u.bond_load_sum,
            f.resource, f.free_matter, f.damage, f.persistent_substrate,
            f.chemical_current(), f.grad,
            u.force_x, u.force_y, u.uptake_drive,
            u.chemical_emit, u.substrate_write,
            u.surface_signal, u.bond_affinity, u.bond_energy_potential,
            u.build_effort, u.build_offset_x, u.build_offset_y, u.template_weight,
            u.N, u.L, G, u.C,
        )
        reactk.commit_persistent_state(
            u.phase, u.genome_len, u.state, u.state_delta,
            u.state_write_amount, u.N, u.L,
        )

        # M4B/general chemistry writes are deterministic local reductions. New field values are
        # committed only after every unit has read the old values.
        reactk.accumulate_field_actions_serial(
            u.phase, u.pos_x, u.pos_y,
            u.chemical_emit, u.substrate_write,
            u.substrate_write_amount, u.chemical_emit_amount,
            f.chemical_delta, f.substrate_delta,
            u.N, G, u.C,
            float(cfg.chemical_emit_scale), float(cfg.substrate_write_scale),
        )
        reactk.commit_field_actions(
            f.persistent_substrate, f.substrate_delta,
            f.chemical_current(), f.chemical_delta,
            G, u.C,
        )

        # Resource acquisition is a conserved field->unit transfer, shared fairly by actual
        # demand within each cell. There is no heritable legacy uptake scalar.
        reactk.accumulate_resource_demand_serial(
            u.phase, u.pos_x, u.pos_y, u.uptake_drive,
            u.requested_uptake, f.resource_demand,
            u.N, G, float(cfg.uptake_scale), float(cfg.uptake_cap),
        )
        reactk.compute_resource_scale_and_remove(
            f.resource, f.resource_demand, f.resource_scale, G
        )
        reactk.apply_resource_uptake(
            u.phase, u.pos_x, u.pos_y, u.energy,
            u.requested_uptake, f.resource_scale, u.N, G,
        )
        f.step_diffuse_chemicals()

        # P3 current program may release old bonds, then create new local bonds. Creation sees
        # only current positions and local current affinity; no species/lineage labels exist.
        bondk.release_requested_bonds(
            b.alive, b.a, b.b, u.phase, u.bond_affinity, b.B
        )
        self._rebuild_bonds()
        bondk.create_bonds_serial(
            u.phase, u.pos_x, u.pos_y, u.energy,
            u.bond_affinity,
            s.cell_offset, s.members, s.unit_cell,
            b.offset, b.adj_other,
            b.alive, b.a, b.b, b.strength, b.rest_length, b.last_flow,
            b.free_list, b.free_count, self.bond_capacity_blocked,
            u.N, b.B, G, bond_span,
            float(cfg.bond_radius), float(cfg.bond_rest_length), float(cfg.bond_create_cost),
        )
        self._rebuild_bonds()

        # P4 energy flow is a generic lossy potential-driven transfer. Newly created bonds can
        # transfer energy now; their mechanical force begins next step, preserving read-old forces.
        bondk.clear_next_bond_flow(u.last_bond_net_flow, u.N)
        bondk.bond_flux_and_maintenance_serial(
            b.alive, b.a, b.b, b.strength, b.last_flow,
            u.phase, u.energy, u.bond_energy_potential, u.last_bond_net_flow,
            b.B,
            float(cfg.bond_maintenance_cost), float(cfg.bond_flux_k),
            float(cfg.bond_flux_max), float(cfg.bond_flux_loss), float(cfg.bond_energy_floor),
        )

        # P2 motion uses program force plus old-state contact/bond mechanics. Only ACTIVE units move.
        contactk.move_active_units(
            u.phase, u.pid,
            u.pos_x, u.pos_y, u.vel_x, u.vel_y,
            u.force_x, u.force_y,
            u.contact_force_x, u.contact_force_y,
            u.bond_force_x, u.bond_force_y,
            u.N, float(G), int(cfg.seed), int(self.t),
            float(cfg.force_scale), float(cfg.v_max), float(cfg.noise),
        )

        contactk.pay_active_costs_and_damage(
            u.phase, u.genome_len, u.energy,
            u.vel_x, u.vel_y,
            u.state_write_amount, u.substrate_write_amount, u.chemical_emit_amount,
            u.contact_damage, u.pos_x, u.pos_y, f.damage,
            u.N, G,
            float(cfg.maintenance), float(cfg.reaction_exec_cost_per_instruction),
            float(cfg.movement_cost), float(cfg.state_write_cost_per_unit),
            float(cfg.substrate_write_cost_per_unit), float(cfg.chemical_emit_cost_per_unit),
        )
        # Age current active units before nascent completion; a unit born at the end of this step
        # starts age 0 rather than receiving a step it did not execute.
        contactk.increment_active_age(u.phase, u.age, u.N)

        # P6 existing nascent units copy at finite bandwidth. Newly started construction below
        # cannot copy until the next step.
        buildk.progress_nascent_copy_serial(
            u.phase, u.energy, u.pid,
            u.genome_len, u.genome_lo, u.genome_hi, u.state, u.scratch,
            u.template_weight, b.strength, b.offset, b.adj_edge, b.adj_other,
            u.builder_slot, u.builder_pid,
            u.copy_progress, u.copy_target_len, u.copy_base_len,
            u.copy_struct_kind, u.copy_struct_pos, u.copy_dup_src, u.copy_dup_len,
            u.N, u.L, int(cfg.copy_bandwidth_instructions), int(cfg.seed), int(self.t),
            float(cfg.copy_cost_per_instruction), float(cfg.copy_point_error_rate),
        )

        # Construction acts at post-movement positions and competes for exact integer matter.
        s.rebuild(u)
        buildk.rebuild_free_units(u.phase, self.free_units, self.free_unit_count, u.N)
        self.new_build_count[0] = 0
        buildk.start_constructions_serial(
            u.phase, u.pos_x, u.pos_y, u.vel_x, u.vel_y,
            u.energy, u.pid, u.age,
            u.genome_len, u.genome_lo, u.genome_hi, u.state, u.scratch,
            u.build_effort, u.build_offset_x, u.build_offset_y, u.template_weight,
            u.surface_signal, u.last_bond_net_flow,
            f.free_matter,
            s.cell_offset, s.members, s.unit_cell,
            b.strength, b.offset, b.adj_edge, b.adj_other,
            self.free_units, self.free_unit_count, self.pid_counter,
            u.builder_slot, u.builder_pid, u.build_start_step,
            u.copy_progress, u.copy_target_len, u.copy_base_len,
            u.copy_struct_kind, u.copy_struct_pos, u.copy_dup_src, u.copy_dup_len,
            u.seed_energy_reserved,
            self.new_build_slots, self.new_build_count,
            self.unit_capacity_blocked, self.genome_capacity_blocked,
            u.N, u.L, G, construction_span, int(cfg.seed), int(self.t),
            float(cfg.construction_threshold), float(cfg.construction_radius),
            float(2.0 * cfg.unit_radius),
            float(cfg.construction_start_cost), float(cfg.construction_energy_scale),
            float(cfg.construction_min_seed_energy), float(cfg.construction_max_seed_energy),
            float(cfg.copy_insert_rate), float(cfg.copy_delete_rate), float(cfg.copy_duplicate_rate),
        )

        # Death is not a reward event. It only returns the body's matter quantum locally; any
        # remaining stored energy is dissipated. If a builder dies, its incomplete nascent units
        # are then aborted and their matter is also returned without energy refund.
        buildk.death_return_matter_serial(
            u.phase, u.pos_x, u.pos_y, u.energy,
            u.genome_len, u.genome_lo, u.genome_hi, u.state, u.scratch,
            f.free_matter, u.N, u.L, G,
        )
        buildk.abort_invalid_nascent_serial(
            u.phase, u.pos_x, u.pos_y, u.energy, u.pid,
            u.genome_len, u.genome_lo, u.genome_hi, u.state, u.scratch,
            u.builder_slot, u.builder_pid, u.build_start_step, u.copy_progress,
            u.copy_target_len, u.copy_base_len, u.copy_struct_kind, u.copy_struct_pos,
            u.copy_dup_src, u.copy_dup_len, u.seed_energy_reserved,
            f.free_matter, u.N, u.L, G, int(self.t), int(cfg.construction_timeout_steps),
        )
        bondk.remove_bonds_touching_nonactive(b.alive, b.a, b.b, u.phase, b.B)

        self.t += 1

    # ------------------------------------------------------------------
    # Audit/observer helpers. Never called by the production step.
    def phase_counts(self) -> tuple[int, int, int]:
        return self.units.phase_counts_host()

    def matter_total_host(self) -> int:
        free = self.fields.free_matter.to_numpy().astype(np.int64).sum(dtype=np.int64)
        occupied = self.units.matter_quanta_in_units_host()
        return int(free) + int(occupied)

    def stored_energy_host(self) -> float:
        phase = self.units.phase.to_numpy()
        energy = self.units.energy.to_numpy().astype(np.float64)
        resource = self.fields.resource.to_numpy().astype(np.float64)
        return float(resource.sum(dtype=np.float64) + energy[phase != EMPTY].sum(dtype=np.float64))

    def capacity_counters_host(self) -> dict[str, int]:
        return {
            "unit": int(self.unit_capacity_blocked[0]),
            "genome": int(self.genome_capacity_blocked[0]),
            "bond": int(self.bond_capacity_blocked[0]),
        }

    def bond_count_host(self) -> int:
        return self.bonds.alive_count_host()
