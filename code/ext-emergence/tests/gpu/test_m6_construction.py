"""M6 continuous real-mass construction and finite-bandwidth heredity gates."""
from __future__ import annotations

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.m6_config import M6Config
from alife.gpu.m6_construction import M6Construction
from alife.gpu.m6_fields import M6Fields
from alife.gpu.m6_junctions import M6Junctions
from alife.gpu.m6_reaction import DST_FORCE_X, SRC_CONST_ONE, decode_reaction_v3, encode_reaction_v3
from alife.gpu.m6_units import EMPTY, STRUCTURE, M6Units
from alife.gpu import m6_construction_kernels as bk
from alife.gpu import m6_ecology_kernels as ek
from alife.gpu import m6_junction_kernels as jk
from alife.gpu import m6_reaction_kernels as rk


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime_per_test():
    ti.reset(); ti.init(arch=ti.vulkan)
    yield


def _cfg(**overrides):
    base = dict(
        seed=9641, grid=8, n_init=1, n_max=5, max_contacts=16, max_junctions=16,
        genome_max_instructions=32, signal_channels=2, material_scale=1000,
        total_material_mass=3.0, init_body_mass=1.0,
        construction_seed_cap_mass=0.08, construction_radius=1.0,
        build_material_cap_mass=0.30, transport_work_cost_per_mass=0.1,
        copy_bandwidth_instructions=1, copy_cost_per_instruction=0.01,
        copy_point_error_rate=0.0, copy_channel_remap_rate=0.0,
        copy_insert_rate=0.0, copy_delete_rate=0.0, copy_duplicate_rate=0.0,
        maintenance_per_mass=0.0,
    )
    base.update(overrides)
    return M6Config(**base)


def _seed_genome(u, slot, words):
    lo=u.genome_lo.to_numpy(); hi=u.genome_hi.to_numpy(); ln=u.genome_len.to_numpy()
    lo[slot,:]=0; hi[slot,:]=0
    for i,(a,b) in enumerate(words): lo[slot,i]=np.uint32(a); hi[slot,i]=np.uint32(b)
    ln[slot]=len(words)
    u.genome_lo.from_numpy(lo); u.genome_hi.from_numpy(hi); u.genome_len.from_numpy(ln)


def _set_build_outputs(u, slot=0, *, effort=1.0, alloc=1.0, ox=0.6, oy=0.0, weight=1.0):
    a=u.build_effort.to_numpy(); a[slot]=effort; u.build_effort.from_numpy(a)
    a=u.build_matter_allocation.to_numpy(); a[slot]=alloc; u.build_matter_allocation.from_numpy(a)
    a=u.build_offset_x.to_numpy(); a[slot]=ox; u.build_offset_x.from_numpy(a)
    a=u.build_offset_y.to_numpy(); a[slot]=oy; u.build_offset_y.from_numpy(a)
    a=u.template_weight.to_numpy(); a[slot]=weight; u.template_weight.from_numpy(a)


def _reset_energy(f):
    ek.reset_energy_step_counters(
        f.pump_system_energy_added, f.pump_external_energy_draw, f.explicit_energy_dissipated
    )


def _start(
    u,f,j,c,cfg,step=0,p_insert=None,p_delete=None,p_dup=None,
    initial_bandwidth=None, initial_copy_cost=None, rebuild_free=True,
):
    if rebuild_free:
        bk.rebuild_step_slot_index(
            u.phase,u.active_slots,u.active_count,c.free_units,c.free_count,u.N
        )
    jk.rebuild_junction_index(
        j.alive,j.a,j.b,u.phase,j.degree,j.offset,j.cursor,j.adj_edge,j.adj_other,
        j.free_list,j.free_count,u.active_slots,u.active_count,j.B,j.N,
    )
    _reset_energy(f)
    bk.start_constructions_serial(
        u.phase,u.pos_x,u.pos_y,u.vel_x,u.vel_y,u.work_energy,u.material,u.last_material_flow,
        u.surface_signal,u.last_junction_energy_flow,
        u.pid,u.birth_step,u.interface_state,
        u.fragment_source_slot,u.fragment_source_pid,u.fragment_progress,u.fragment_target_len,
        u.fragment_copy_credit,u.fragment_source_start,u.fragment_receiver_pos,u.fragment_mode,
        u.fragment_interface_kind,u.fragment_interface_slot,u.fragment_buffer_lo,u.fragment_buffer_hi,
        u.genome_len,u.genome_lo,u.genome_hi,u.state,u.scratch,u.build_effort,u.build_offset_x,u.build_offset_y,
        u.template_weight,j.strength,j.degree,j.offset,j.adj_edge,j.adj_other,c.free_units,c.free_count,
        c.pid_counter_lo,c.pid_counter_hi,
        u.builder_slot,u.builder_pid,u.copy_progress,u.copy_target_len,u.copy_base_len,
        u.copy_struct_kind,u.copy_struct_pos,u.copy_dup_src,u.copy_dup_len,c.unit_capacity_blocked,
        c.genome_capacity_blocked,f.detrital_energy,f.explicit_energy_dissipated,
        u.active_slots,u.active_count,u.N,u.L,cfg.grid,cfg.seed,step,
        cfg.construction_radius,cfg.mass_cap_to_micro(cfg.construction_seed_cap_mass),
        cfg.material_scale,cfg.transport_work_cost_per_mass,cfg.interface_barrier_base,
        cfg.copy_insert_rate if p_insert is None else p_insert,
        cfg.copy_delete_rate if p_delete is None else p_delete,
        cfg.copy_duplicate_rate if p_dup is None else p_dup,
        cfg.copy_bandwidth_instructions if initial_bandwidth is None else initial_bandwidth,
        cfg.copy_cost_per_instruction if initial_copy_cost is None else initial_copy_cost,
        cfg.copy_point_error_rate,cfg.copy_channel_remap_rate,cfg.leaked_work_recovery_efficiency,
    )


def _copy(u,j,c,f,cfg,step,bandwidth=None):
    # This helper is the next synchronous boundary: a child created by _start enters active
    # dynamics only here, exactly like M6Engine.step().
    bk.rebuild_step_slot_index(
        u.phase,u.active_slots,u.active_count,c.free_units,c.free_count,u.N
    )
    bk.progress_construction_copy_serial(
        u.phase,u.pos_x,u.pos_y,u.work_energy,f.explicit_energy_dissipated,u.pid,u.genome_len,u.genome_lo,u.genome_hi,
        u.state,u.scratch,u.template_weight,j.strength,j.degree,j.offset,j.adj_edge,j.adj_other,
        u.builder_slot,u.builder_pid,u.copy_progress,u.copy_target_len,u.copy_base_len,
        u.copy_struct_kind,u.copy_struct_pos,u.copy_dup_src,u.copy_dup_len,
        u.active_slots,u.active_count,u.N,u.L,float(cfg.grid),cfg.construction_radius,
        cfg.copy_bandwidth_instructions if bandwidth is None else bandwidth,cfg.seed,step,
        cfg.copy_cost_per_instruction,cfg.copy_point_error_rate,cfg.copy_channel_remap_rate,
    )


def test_construction_amount_is_continuous_request_not_minimum_birth_mass():
    cfg=_cfg(); u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    words=[encode_reaction_v3(0,2),encode_reaction_v3(1,3),encode_reaction_v3(2,4)]
    _seed_genome(u,0,words); _set_build_outputs(u, effort=0.25)
    mat=u.material.to_numpy(); mat[0]=[400,300,200,100]; u.material.from_numpy(mat)
    e=u.work_energy.to_numpy(); e[0]=1.0; u.work_energy.from_numpy(e)
    before=u.material_micro_in_units_host()
    _start(u,f,j,c,cfg)
    assert int(u.phase.to_numpy()[1])==STRUCTURE
    assert int(u.builder_slot.to_numpy()[1])==0
    child=u.material.to_numpy()[1]
    assert tuple(child)==(8,6,4,2)
    assert int(child.sum())==20  # 0.25 * 0.08 cap, not a 0.08 minimum
    assert int(u.genome_len.to_numpy()[1])==1
    assert u.material_micro_in_units_host()==before
    assert float(u.work_energy.to_numpy()[0])==pytest.approx(0.988,abs=2e-6)
    assert float(f.explicit_energy_dissipated[None])==pytest.approx(0.012,abs=2e-6)


def test_sub_microquantum_request_creates_nothing_only_due_to_numeric_resolution():
    cfg=_cfg(); u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    _seed_genome(u,0,[encode_reaction_v3(0,2)])
    _set_build_outputs(u, effort=0.001)  # floor(0.001*80) == 0 microquanta
    _start(u,f,j,c,cfg)
    assert int(c.pid_counter[0])==cfg.n_init
    assert int(u.phase.to_numpy()[1])==0


def test_each_paid_instruction_immediately_extends_executable_child_prefix():
    cfg=_cfg(copy_bandwidth_instructions=4,copy_cost_per_instruction=0.01)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    words=[encode_reaction_v3(0,2),encode_reaction_v3(1,3),encode_reaction_v3(2,4)]
    _seed_genome(u,0,words); _set_build_outputs(u,effort=0.25)
    # 0.017 work pays the 0.002 seed transport and exactly one 0.01 copy word, leaving
    # insufficient work for a second word in the same initial bandwidth burst.
    e=u.work_energy.to_numpy(); e[0]=0.017; u.work_energy.from_numpy(e)
    _start(u,f,j,c,cfg)
    assert int(u.copy_progress.to_numpy()[1])==1
    assert int(u.genome_len.to_numpy()[1])==1
    assert int(u.phase.to_numpy()[1])==STRUCTURE
    assert int(u.builder_slot.to_numpy()[1])==0
    assert float(u.work_energy.to_numpy()[0])==pytest.approx(0.005,abs=2e-6)
    _copy(u,j,c,f,cfg,step=1)
    assert int(u.copy_progress.to_numpy()[1])==1
    assert int(u.genome_len.to_numpy()[1])==1


def test_initial_copy_can_be_zero_when_builder_can_only_pay_real_seed_transfer():
    cfg=_cfg(copy_bandwidth_instructions=4,copy_cost_per_instruction=0.02)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    words=[encode_reaction_v3(0,2),encode_reaction_v3(1,3)]
    _seed_genome(u,0,words); _set_build_outputs(u,effort=0.25)
    # 20 micro seed at transport cost 0.1 costs exactly 0.002 work. No work is left to
    # preload an instruction, and E9 must not gift one merely to keep the child viable.
    e=u.work_energy.to_numpy(); e[0]=0.002; u.work_energy.from_numpy(e)
    _start(u,f,j,c,cfg)
    assert int(u.phase.to_numpy()[1])==STRUCTURE
    assert int(u.material.to_numpy()[1].sum())==20
    assert int(u.copy_progress.to_numpy()[1])==0
    assert int(u.genome_len.to_numpy()[1])==0
    assert int(u.builder_slot.to_numpy()[1])==0
    assert float(u.work_energy.to_numpy()[0])==pytest.approx(0.0,abs=2e-6)


def test_open_construction_relation_does_not_gate_execution_of_copied_prefix():
    cfg=_cfg(copy_bandwidth_instructions=1,copy_cost_per_instruction=0.01)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    first=encode_reaction_v3(SRC_CONST_ONE,DST_FORCE_X,gain=1.0)
    words=[first,encode_reaction_v3(1,3),encode_reaction_v3(2,4)]
    _seed_genome(u,0,words); _set_build_outputs(u,effort=0.25); _start(u,f,j,c,cfg)
    assert int(u.copy_progress.to_numpy()[1])==1
    assert int(u.copy_target_len.to_numpy()[1])==3
    assert int(u.builder_slot.to_numpy()[1])==0
    bk.rebuild_step_slot_index(u.phase,u.active_slots,u.active_count,c.free_units,c.free_count,u.N)
    rk.clear_reaction_step(
        u.phase,u.genome_len,u.scratch,u.state_delta,u.state_write_amount,u.force_x,u.force_y,
        u.material_transport,u.material_convert,u.signal_emit,u.substrate_write,u.surface_signal,
        u.junction_affinity,u.junction_energy_potential,u.material_potential,u.interface_barrier,
        u.surface_work,u.build_effort,u.build_offset_x,u.build_offset_y,u.build_matter_allocation,
        u.template_weight,u.fragment_potential,u.fragment_permeability,u.detrital_energy_uptake,
        u.active_slots,u.active_count,u.N,u.L,u.C,
    )
    rk.eval_reactions(
        u.phase,u.pos_x,u.pos_y,u.vel_x,u.vel_y,u.work_energy,u.material,
        u.genome_len,u.genome_lo,u.genome_hi,u.scratch,u.state,u.state_delta,
        u.contact_pressure,u.contact_signal_sum,u.junction_signal_sum,u.last_junction_energy_flow,
        u.last_material_flow,u.junction_load_sum,u.interface_state,
        f.free_material,f.material_grad,f.detrital_energy,f.signal_current(),f.signal_grad,
        f.persistent_substrate,f.body_presence,f.body_presence_grad,
        u.force_x,u.force_y,u.material_transport,u.material_convert,u.signal_emit,u.substrate_write,
        u.surface_signal,u.junction_affinity,u.junction_energy_potential,u.material_potential,
        u.interface_barrier,u.surface_work,u.build_effort,u.build_offset_x,u.build_offset_y,
        u.build_matter_allocation,u.template_weight,u.fragment_potential,u.fragment_permeability,
        u.detrital_energy_uptake,u.active_slots,u.active_count,u.N,u.L,cfg.grid,u.C,cfg.material_scale,
    )
    assert float(u.force_x.to_numpy()[1])==pytest.approx(np.tanh(1.0),rel=1e-5)


def test_copy_completion_only_ends_relation_independent_of_child_mass():
    cfg=_cfg(copy_bandwidth_instructions=4)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    words=[encode_reaction_v3(0,2),encode_reaction_v3(1,3),encode_reaction_v3(2,4)]
    _seed_genome(u,0,words); _set_build_outputs(u,effort=0.25)
    e=u.work_energy.to_numpy(); e[0]=2.0; u.work_energy.from_numpy(e)
    _start(u,f,j,c,cfg); assert int(u.material.to_numpy()[1].sum())==20
    assert int(u.copy_progress.to_numpy()[1])==3
    assert int(u.genome_len.to_numpy()[1])==3
    assert int(u.phase.to_numpy()[1])==STRUCTURE
    assert int(u.builder_slot.to_numpy()[1])==-1
    assert int(u.material.to_numpy()[1].sum())==20


def test_losing_builder_detaches_child_without_killing_or_refunding_it():
    cfg=_cfg(copy_bandwidth_instructions=1)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    words=[encode_reaction_v3(0,2),encode_reaction_v3(1,3),encode_reaction_v3(2,4)]
    _seed_genome(u,0,words); _set_build_outputs(u,effort=0.25); _start(u,f,j,c,cfg)
    child_mass=int(u.material.to_numpy()[1].sum())
    assert int(u.genome_len.to_numpy()[1])==1
    total_before=u.material_micro_in_units_host()+f.free_material_micro_host()
    mat=u.material.to_numpy(); released=mat[0].copy(); mat[0]=0; u.material.from_numpy(mat)
    free=f.free_material.to_numpy(); free[:,0,0]+=released; f.free_material.from_numpy(free)
    bk.rebuild_step_slot_index(u.phase,u.active_slots,u.active_count,c.free_units,c.free_count,u.N)
    phase=u.phase.to_numpy(); phase[0]=EMPTY; u.phase.from_numpy(phase)
    bk.detach_invalid_construction(
        u.phase,u.pos_x,u.pos_y,u.pid,u.genome_len,u.copy_progress,
        u.builder_slot,u.builder_pid,u.active_slots,u.active_count,u.N,float(cfg.grid),cfg.construction_radius,
    )
    assert int(u.phase.to_numpy()[1])==STRUCTURE
    assert int(u.material.to_numpy()[1].sum())==child_mass
    assert int(u.genome_len.to_numpy()[1])==1
    assert int(u.builder_slot.to_numpy()[1])==-1
    assert u.material_micro_in_units_host()+f.free_material_micro_host()==total_before


def test_forced_insertion_remains_syntax_connected_and_finite_bandwidth():
    cfg=_cfg(copy_bandwidth_instructions=16)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    words=[encode_reaction_v3(0,2),encode_reaction_v3(1,3),encode_reaction_v3(2,4)]
    _seed_genome(u,0,words); _set_build_outputs(u); _start(u,f,j,c,cfg,p_insert=1.0,p_delete=0.0,p_dup=0.0)
    assert int(u.copy_target_len.to_numpy()[1])==4
    insert_pos=int(u.copy_struct_pos.to_numpy()[1])
    assert int(u.copy_progress.to_numpy()[1])==4
    assert int(u.genome_len.to_numpy()[1])==4
    w=decode_reaction_v3(int(u.genome_lo.to_numpy()[1,insert_pos]),int(u.genome_hi.to_numpy()[1,insert_pos]))
    assert 0<=w.src<26 and 0<=w.dst<22 and w.gain!=0.0


def test_copy_cost_is_explicit_dissipation_not_hidden_energy_loss():
    cfg=_cfg(copy_bandwidth_instructions=4,copy_cost_per_instruction=0.02)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    words=[encode_reaction_v3(0,2),encode_reaction_v3(1,3),encode_reaction_v3(2,4)]
    _seed_genome(u,0,words); _set_build_outputs(u)
    e=u.work_energy.to_numpy(); e[0]=1.0; u.work_energy.from_numpy(e)
    before=float(u.work_energy.to_numpy()[0]); _start(u,f,j,c,cfg)
    assert int(u.copy_progress.to_numpy()[1])==3
    seed_cost=0.08*cfg.transport_work_cost_per_mass
    total_loss=before-float(u.work_energy.to_numpy()[0])
    assert total_loss-seed_cost==pytest.approx(0.06,abs=2e-6)
    assert float(f.explicit_energy_dissipated[None])-seed_cost==pytest.approx(0.06,abs=2e-6)


def test_physical_mass_caps_quantize_downward_never_above_declared_limit():
    cfg=_cfg(material_scale=1024)
    assert cfg.mass_cap_to_micro(0.08)==81
    assert cfg.mass_cap_to_micro(0.01)==10
    assert cfg.micro_to_mass(cfg.mass_cap_to_micro(0.08))<=0.08
    assert cfg.micro_to_mass(cfg.mass_cap_to_micro(0.01))<=0.01


def test_construction_conduit_breaks_on_real_separation_without_erasing_child():
    cfg=_cfg(copy_bandwidth_instructions=1,copy_cost_per_instruction=0.01,construction_radius=1.0)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    words=[encode_reaction_v3(0,2),encode_reaction_v3(1,3),encode_reaction_v3(2,4)]
    _seed_genome(u,0,words)
    px=u.pos_x.to_numpy(); py=u.pos_y.to_numpy(); px[0]=2.0; py[0]=2.0
    u.pos_x.from_numpy(px); u.pos_y.from_numpy(py)
    _set_build_outputs(u,effort=0.25,ox=0.5,oy=0.0)
    e=u.work_energy.to_numpy(); e[0]=1.0; u.work_energy.from_numpy(e)
    _start(u,f,j,c,cfg)
    assert int(u.builder_slot.to_numpy()[1])==0
    copied=int(u.copy_progress.to_numpy()[1]); child_mass=int(u.material.to_numpy()[1].sum())

    px=u.pos_x.to_numpy(); px[1]=4.0; u.pos_x.from_numpy(px)
    _copy(u,j,c,f,cfg,step=1)
    assert int(u.builder_slot.to_numpy()[1])==-1
    assert int(u.copy_progress.to_numpy()[1])==copied
    assert int(u.genome_len.to_numpy()[1])==copied
    assert int(u.phase.to_numpy()[1])==STRUCTURE
    assert int(u.material.to_numpy()[1].sum())==child_mass


def test_seed_split_of_final_builder_microquantum_retires_zero_mass_carrier_after_preload():
    cfg=_cfg(
        material_scale=1000,construction_seed_cap_mass=0.08,
        transport_work_cost_per_mass=0.0,copy_bandwidth_instructions=1,
        copy_cost_per_instruction=0.0,leaked_work_recovery_efficiency=0.25,
    )
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    word=encode_reaction_v3(0,2)
    _seed_genome(u,0,[word]); _set_build_outputs(u,effort=1.0)
    mat=u.material.to_numpy(); mat[:]=0; mat[0,0]=1; u.material.from_numpy(mat)
    e=u.work_energy.to_numpy(); e[0]=0.4; u.work_energy.from_numpy(e)
    _start(u,f,j,c,cfg)

    assert int(u.material.to_numpy()[0].sum())==0
    assert int(u.phase.to_numpy()[0])==EMPTY
    assert float(u.work_energy.to_numpy()[0])==pytest.approx(0.0,abs=1e-7)
    assert int(u.phase.to_numpy()[1])==STRUCTURE
    assert int(u.material.to_numpy()[1].sum())==1
    assert int(u.genome_len.to_numpy()[1])==1
    assert int(u.builder_slot.to_numpy()[1])==-1
    assert float(f.detrital_energy.to_numpy().sum())==pytest.approx(0.1,abs=1e-6)
    assert float(f.explicit_energy_dissipated[None])==pytest.approx(0.3,abs=1e-6)


def test_e11_step_start_free_list_does_not_reuse_slot_released_midstep():
    cfg=_cfg(n_init=2,n_max=2,total_material_mass=3.0,copy_cost_per_instruction=0.0)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    _seed_genome(u,0,[encode_reaction_v3(0,2)])
    _set_build_outputs(u,slot=0,effort=0.25)
    e=u.work_energy.to_numpy(); e[0]=1.0; u.work_energy.from_numpy(e)

    # Freeze the step's storage ownership while both slots still carry structures.
    bk.rebuild_step_slot_index(u.phase,u.active_slots,u.active_count,c.free_units,c.free_count,u.N)
    assert int(c.free_count[0])==0

    # Slot 1 becomes EMPTY later in this same synchronous step. It must not enter the already
    # frozen free list, so construction cannot reuse it until the next step boundary.
    phase=u.phase.to_numpy(); material=u.material.to_numpy()
    phase[1]=EMPTY; material[1,:]=0
    u.phase.from_numpy(phase); u.material.from_numpy(material)
    before_pid=int(c.pid_counter[0])
    _start(u,f,j,c,cfg,rebuild_free=False)
    assert int(c.pid_counter[0])==before_pid
    assert int(u.phase.to_numpy()[1])==EMPTY

    # At the next synchronous boundary the same genuinely empty slot becomes available.
    _start(u,f,j,c,cfg,rebuild_free=True)
    assert int(c.pid_counter[0])==before_pid+1
    assert int(u.phase.to_numpy()[1])==STRUCTURE


def test_e11_initial_seed_is_symmetric_previous_step_material_flow():
    cfg=_cfg(copy_cost_per_instruction=0.0)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    _seed_genome(u,0,[encode_reaction_v3(0,2)])
    _set_build_outputs(u,effort=0.25)
    _start(u,f,j,c,cfg)
    child=u.material.to_numpy()[1].copy()
    flow=u.last_material_flow.to_numpy()
    assert np.array_equal(flow[0],-child)
    assert np.array_equal(flow[1],child)
    assert np.array_equal(flow.sum(axis=0),np.zeros(4,dtype=flow.dtype))


def test_e11_existing_construction_allocation_is_symmetric_previous_step_material_flow():
    cfg=_cfg(copy_bandwidth_instructions=1,copy_cost_per_instruction=0.0,build_material_cap_mass=0.30)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    words=[encode_reaction_v3(0,2),encode_reaction_v3(1,3),encode_reaction_v3(2,4)]
    _seed_genome(u,0,words); _set_build_outputs(u,effort=0.25,alloc=1.0)
    e=u.work_energy.to_numpy(); e[0]=2.0; u.work_energy.from_numpy(e)
    _start(u,f,j,c,cfg)
    assert int(u.builder_slot.to_numpy()[1])==0
    bk.rebuild_step_slot_index(u.phase,u.active_slots,u.active_count,c.free_units,c.free_count,u.N)
    u.last_material_flow.fill(0)

    bk.prepare_build_material_requests(
        u.phase,u.builder_slot,u.builder_pid,u.pid,u.material,u.build_matter_allocation,
        c.build_request_material,c.builder_total_demand,u.active_slots,u.active_count,u.N,cfg.material_scale,
        cfg.build_material_cap_mass,1,
    )
    bk.energy_scale_build_requests(
        u.phase,u.builder_slot,u.builder_pid,u.pid,u.work_energy,
        c.build_request_material,c.builder_total_demand,u.active_slots,u.active_count,u.N,cfg.material_scale,
        cfg.transport_work_cost_per_mass,
    )
    bk.accumulate_build_demand_serial(
        u.phase,u.builder_slot,u.builder_pid,u.pid,c.build_request_material,c.builder_demand,u.active_slots,u.active_count,u.N
    )
    bk.scale_build_material_requests(
        u.phase,u.builder_slot,u.builder_pid,u.pid,u.material,
        c.build_request_material,c.build_actual_material,c.builder_demand,u.active_slots,u.active_count,u.N,
    )
    bk.commit_build_material_serial(
        u.phase,u.builder_slot,u.builder_pid,u.pid,u.work_energy,u.material,
        c.build_actual_material,u.last_material_flow,f.explicit_energy_dissipated,
        u.active_slots,u.active_count,u.N,cfg.material_scale,cfg.transport_work_cost_per_mass,
    )
    flow=u.last_material_flow.to_numpy()
    assert int(flow[1].sum())>0
    assert np.array_equal(flow[0],-flow[1])
    assert np.array_equal(flow.sum(axis=0),np.zeros(4,dtype=flow.dtype))


def test_e11_pid_counter_crosses_32bit_boundary_without_wrap_or_aliasing():
    cfg=_cfg(copy_cost_per_instruction=0.0)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg); c=M6Construction(cfg)
    _seed_genome(u,0,[encode_reaction_v3(0,2)])
    _set_build_outputs(u,effort=0.25)
    e=u.work_energy.to_numpy(); e[0]=1.0; u.work_energy.from_numpy(e)
    c.pid_counter[0]=(1<<32)-1
    _start(u,f,j,c,cfg)
    assert int(u.pid.to_numpy()[1])==(1<<32)-1
    assert int(c.pid_counter[0])==(1<<32)
    assert int(c.pid_counter_lo[0])==0
    assert int(c.pid_counter_hi[0])==1

    # A later carrier uses the high word as part of its real 64-bit PID, not a wrapped alias.
    _set_build_outputs(u,effort=0.25)
    _start(u,f,j,c,cfg)
    assert (1<<32) in set(map(int,u.pid.to_numpy().tolist()))
    assert int(c.pid_counter[0])==(1<<32)+1