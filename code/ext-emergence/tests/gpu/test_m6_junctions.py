"""M6 persistent junction gates: unilateral attachment, paid maintenance and conserved flows."""
from __future__ import annotations

import numpy as np
import pytest


ti = pytest.importorskip("taichi")

from alife.gpu.m6_config import M6Config
from alife.gpu.m6_contacts import M6Contacts
from alife.gpu.m6_fields import M6Fields
from alife.gpu.m6_junctions import M6Junctions
from alife.gpu.m6_units import M6Units
from alife.gpu import m6_contact_kernels as ck
from alife.gpu import m6_ecology_kernels as ek
from alife.gpu import m6_junction_kernels as jk
from alife.gpu import m6_reaction_kernels as rk


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime_per_test():
    ti.reset(); ti.init(arch=ti.vulkan)
    yield


def _cfg(**overrides) -> M6Config:
    base = dict(
        seed=9631, grid=8, n_init=2, n_max=5, max_contacts=32, max_junctions=16,
        genome_max_instructions=16, signal_channels=2, material_scale=1000,
        total_material_mass=5.0, init_body_mass=1.0,
        construction_seed_cap_mass=0.08, base_radius=0.5, reference_mass=1.0,
        interface_barrier_base=0.2, barrier_cost_per_unit=0.0,
        surface_work_cost_per_unit=0.0, material_potential_cost_per_unit=0.0,
        junction_energy_potential_cost_per_unit=0.0,
        junction_radius_factor=1.3,
        junction_break_distance_factor=2.0,
        junction_create_cost=0.05, junction_maintenance_cost=0.01,
        junction_spring_k=1.0, junction_energy_flux_k=0.2,
        junction_energy_flux_max=0.1, junction_energy_flux_loss=0.25,
        contact_material_flux_k=1.0, contact_material_flux_cap_mass=0.10,
        junction_material_conductance_bonus=1.0,
        maintenance_per_mass=0.0,
    )
    base.update(overrides)
    return M6Config(**base)


def _xy(u: M6Units, coords):
    x=u.pos_x.to_numpy(); y=u.pos_y.to_numpy()
    for i,(xx,yy) in enumerate(coords): x[i]=xx; y[i]=yy
    u.pos_x.from_numpy(x); u.pos_y.from_numpy(y)


def _reset_energy(f: M6Fields):
    ek.reset_energy_step_counters(f.pump_system_energy_added, f.pump_external_energy_draw, f.explicit_energy_dissipated)


def _prepare_interfaces(u, f, cfg):
    _reset_energy(f)
    ck.prepare_interface_physics_and_pay(
        u.phase,u.work_energy,u.interface_barrier,u.surface_work,u.material_potential,u.junction_energy_potential,
        u.fragment_potential,u.fragment_permeability,u.interface_state,
        f.explicit_energy_dissipated,u.active_slots,u.active_count,u.N,cfg.interface_barrier_base,cfg.barrier_work_scale,
        cfg.barrier_cost_per_unit,cfg.surface_work_cost_per_unit,cfg.material_potential_cost_per_unit,
        cfg.junction_energy_potential_cost_per_unit,
        cfg.fragment_potential_cost_per_unit,cfg.fragment_permeability_cost_per_unit,
    )


def _rebuild(u: M6Units, j: M6Junctions):
    jk.rebuild_junction_index(
        j.alive,j.a,j.b,u.phase,j.degree,j.offset,j.cursor,j.adj_edge,j.adj_other,
        j.free_list,j.free_count,u.active_slots,u.active_count,j.B,j.N,
    )


def _create(u,j,f,cfg):
    c=M6Contacts(cfg)
    ck.build_junction_candidates_deterministic_parallel(u,c,cfg)
    jk.create_junctions_from_candidates_serial(
        c.count,c.a,c.b,c.distance,
        u.phase,u.material,u.work_energy,u.junction_affinity,u.surface_work,u.interface_state,
        j.alive,j.a,j.b,j.strength,j.permeability,j.rest_length,j.last_energy_flow,
        j.desired_material_flow,j.actual_material_flow,j.degree,j.offset,j.adj_other,
        j.free_list,j.free_count,j.capacity_blocked,f.explicit_energy_dissipated,
        cfg.material_scale,cfg.base_radius,cfg.reference_mass,cfg.junction_create_cost,
    )

def test_one_programmed_endpoint_can_attach_to_passive_structure_and_pay_creation_and_maintenance_cost():
    cfg=_cfg()
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg)
    _xy(u,[(3.0,3.0),(3.8,3.0)])
    aff=u.junction_affinity.to_numpy(); aff[0]=2.0; aff[1]=0.0; u.junction_affinity.from_numpy(aff)
    e=u.work_energy.to_numpy(); e[0]=0.2; e[1]=0.2; u.work_energy.from_numpy(e)
    _prepare_interfaces(u,f,cfg); _rebuild(u,j); _create(u,j,f,cfg)
    assert j.alive_count_host()==1
    assert tuple(j.pairs_host()[0])==(0,1)
    out_e=u.work_energy.to_numpy()
    assert out_e[0]==pytest.approx(0.15,abs=2e-6)
    assert out_e[1]==pytest.approx(0.2,abs=2e-6)  # zero-support endpoint contributes no paid drive
    assert float(f.explicit_energy_dissipated[None])==pytest.approx(0.05,abs=2e-6)

    _reset_energy(f)
    jk.update_prune_and_pay_junctions_serial(
        u.phase,u.pos_x,u.pos_y,u.material,u.work_energy,u.junction_affinity,u.surface_work,u.interface_state,
        j.alive,j.a,j.b,j.strength,j.permeability,j.rest_length,j.last_energy_flow,
        f.explicit_energy_dissipated,j.B,float(cfg.grid),cfg.material_scale,cfg.base_radius,
        cfg.reference_mass,cfg.junction_break_distance_factor,cfg.junction_maintenance_cost,
        cfg.junction_material_conductance_bonus,
    )
    assert j.alive_count_host()==1
    assert u.work_energy.to_numpy()[0]==pytest.approx(0.14,abs=2e-6)
    assert u.work_energy.to_numpy()[1]==pytest.approx(0.2,abs=2e-6)


def test_barrier_resists_creation_and_negative_drive_continuously_weakens_existing_edge():
    cfg=_cfg(junction_create_cost=0.0,junction_maintenance_cost=0.0)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg)
    _xy(u,[(3.0,3.0),(3.8,3.0)])
    aff=u.junction_affinity.to_numpy(); aff[0]=2.0; u.junction_affinity.from_numpy(aff)
    barrier=u.interface_barrier.to_numpy(); barrier[1]=3.0; u.interface_barrier.from_numpy(barrier)
    _prepare_interfaces(u,f,cfg); _rebuild(u,j); _create(u,j,f,cfg)
    assert j.alive_count_host()==0

    # Remove resistance, create edge, then one endpoint expresses negative affinity.
    barrier[:]=0.0; u.interface_barrier.from_numpy(barrier)
    _prepare_interfaces(u,f,cfg); _rebuild(u,j); _create(u,j,f,cfg)
    assert j.alive_count_host()==1
    strength_before=float(j.strength.to_numpy()[0])
    aff=u.junction_affinity.to_numpy(); aff[0]=-1.0; aff[1]=0.0; u.junction_affinity.from_numpy(aff)
    jk.update_prune_and_pay_junctions_serial(
        u.phase,u.pos_x,u.pos_y,u.material,u.work_energy,u.junction_affinity,u.surface_work,u.interface_state,
        j.alive,j.a,j.b,j.strength,j.permeability,j.rest_length,j.last_energy_flow,
        f.explicit_energy_dissipated,j.B,float(cfg.grid),cfg.material_scale,cfg.base_radius,
        cfg.reference_mass,cfg.junction_break_distance_factor,cfg.junction_maintenance_cost,
        cfg.junction_material_conductance_bonus,
    )
    assert j.alive_count_host()==1
    strength_after=float(j.strength.to_numpy()[0])
    assert 0.0 < strength_after < strength_before


def test_unpaid_junction_maintenance_weakens_edge_instead_of_binary_failure():
    cfg=_cfg(junction_create_cost=0.0,junction_maintenance_cost=0.20,interface_barrier_base=0.0)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg)
    _xy(u,[(3.0,3.0),(3.8,3.0)])
    aff=u.junction_affinity.to_numpy(); aff[:2]=0.5; u.junction_affinity.from_numpy(aff)
    e=u.work_energy.to_numpy(); e[:2]=0.0; u.work_energy.from_numpy(e)
    alive=j.alive.to_numpy(); a=j.a.to_numpy(); b=j.b.to_numpy(); s=j.strength.to_numpy()
    perm=j.permeability.to_numpy(); rest=j.rest_length.to_numpy()
    alive[0]=1; a[0]=0; b[0]=1; s[0]=0.5; perm[0]=1.0; rest[0]=0.8
    j.alive.from_numpy(alive); j.a.from_numpy(a); j.b.from_numpy(b); j.strength.from_numpy(s)
    j.permeability.from_numpy(perm); j.rest_length.from_numpy(rest)
    before=float(j.strength.to_numpy()[0])
    _reset_energy(f)
    jk.update_prune_and_pay_junctions_serial(
        u.phase,u.pos_x,u.pos_y,u.material,u.work_energy,u.junction_affinity,u.surface_work,u.interface_state,
        j.alive,j.a,j.b,j.strength,j.permeability,j.rest_length,j.last_energy_flow,
        f.explicit_energy_dissipated,j.B,float(cfg.grid),cfg.material_scale,cfg.base_radius,
        cfg.reference_mass,cfg.junction_break_distance_factor,cfg.junction_maintenance_cost,
        cfg.junction_material_conductance_bonus,
    )
    assert j.alive_count_host()==1
    after=float(j.strength.to_numpy()[0])
    assert 0.0 < after < before
    assert float(f.explicit_energy_dissipated[None])==pytest.approx(0.0,abs=1e-8)


def test_junction_transfers_signal_material_and_mechanical_force_without_identity_rules():
    cfg=_cfg(junction_create_cost=0.0,junction_maintenance_cost=0.0,interface_barrier_base=0.0)
    u=M6Units(cfg); j=M6Junctions(cfg)
    _xy(u,[(3.0,3.0),(4.0,3.0)])
    # Install one physical edge directly to isolate its transport semantics.
    alive=j.alive.to_numpy(); a=j.a.to_numpy(); b=j.b.to_numpy(); strength=j.strength.to_numpy();
    perm=j.permeability.to_numpy(); rest=j.rest_length.to_numpy()
    alive[0]=1; a[0]=0; b[0]=1; strength[0]=1.0; perm[0]=1.0; rest[0]=0.5
    j.alive.from_numpy(alive); j.a.from_numpy(a); j.b.from_numpy(b); j.strength.from_numpy(strength)
    j.permeability.from_numpy(perm); j.rest_length.from_numpy(rest)
    sig=u.surface_signal.to_numpy(); sig[0]=1.5; sig[1]=-0.5; u.surface_signal.from_numpy(sig)
    mu=u.material_potential.to_numpy(); mu[:]=0.0; mu[0,0]=2.0; mu[1,0]=-2.0; u.material_potential.from_numpy(mu)
    mat=u.material.to_numpy(); mat[:]=0; mat[0,0]=500; mat[1,0]=500; u.material.from_numpy(mat)
    before=u.material_micro_in_units_host()

    jk.compute_junction_inputs_and_desired_material(
        u.phase,u.pos_x,u.pos_y,u.surface_signal,u.material_potential,j.alive,j.a,j.b,j.strength,
        j.permeability,j.rest_length,j.desired_material_flow,u.junction_signal_sum,u.junction_load_sum,
        u.junction_force_x,u.junction_force_y,u.active_slots,u.active_count,u.N,j.B,float(cfg.grid),cfg.material_scale,
        cfg.junction_spring_k,cfg.contact_material_flux_k,cfg.contact_material_flux_cap_mass,
        cfg.junction_material_conductance_bonus,
    )
    js=u.junction_signal_sum.to_numpy()
    assert js[0]==pytest.approx(-0.5) and js[1]==pytest.approx(1.5)
    fx=u.junction_force_x.to_numpy()
    assert fx[0]>0 and fx[1]<0 and fx[0]==pytest.approx(-fx[1],rel=1e-6)
    assert j.desired_material_flow.to_numpy()[0,0]>0

    # Shared donor-demand ledger; with no direct contacts it starts at zero.
    demand=np.zeros_like(j.degree.to_numpy()[:,None].repeat(4,axis=1),dtype=np.int32)
    # Use M6Contacts' donor_demand field because engine will share the same ledger between interfaces.
    c=M6Contacts(cfg); c.donor_demand.fill(0)
    jk.add_junction_donor_demand_serial(j.alive,j.a,j.b,j.desired_material_flow,c.donor_demand,j.B)
    jk.scale_junction_material_flows(j.alive,j.a,j.b,j.desired_material_flow,j.actual_material_flow,
                                     c.donor_demand,u.material,j.B)
    rk.clear_last_material_flow(u.last_material_flow,u.active_slots,u.active_count,u.N)
    jk.commit_junction_material_flows_serial(j.alive,j.a,j.b,j.actual_material_flow,u.material,u.last_material_flow,j.B)
    out=u.material.to_numpy()
    assert out[0,0]<500 and out[1,0]>500
    assert u.material_micro_in_units_host()==before


def test_direct_contact_and_junction_share_one_donor_inventory_before_commit():
    cfg=_cfg(n_init=3,total_material_mass=4.0,interface_barrier_base=0.0,
             junction_create_cost=0.0,junction_maintenance_cost=0.0,contact_padding=0.0)
    u=M6Units(cfg); c=M6Contacts(cfg); j=M6Junctions(cfg)
    # donor0 directly contacts receiver1; receiver2 is farther away but has a persistent junction.
    # donor0 only has 0.1 mass, so its radius is ~0.158 rather than the reference 0.5.
    # Put receiver1 inside the true variable-radius contact distance; receiver2 remains remote.
    _xy(u,[(3.0,3.0),(3.5,3.0),(4.4,3.0)])
    mat=u.material.to_numpy(); mat[:]=0; mat[0,0]=100; mat[1,0]=1000; mat[2,0]=1000; u.material.from_numpy(mat)
    mu=u.material_potential.to_numpy(); mu[:]=0.0; mu[0,0]=2.0; mu[1,0]=-2.0; mu[2,0]=-2.0; u.material_potential.from_numpy(mu)
    sw=u.surface_work.to_numpy(); sw[:]=4.0; u.surface_work.from_numpy(sw)
    # Direct contact pair(s).
    f=M6Fields(cfg); _prepare_interfaces(u,f,cfg)
    ck.build_contacts_deterministic_parallel(u, c, cfg)
    # Explicit junction 0--2.
    alive=j.alive.to_numpy(); a=j.a.to_numpy(); b=j.b.to_numpy(); strength=j.strength.to_numpy(); perm=j.permeability.to_numpy(); rest=j.rest_length.to_numpy()
    alive[0]=1; a[0]=0; b[0]=2; strength[0]=1; perm[0]=1; rest[0]=1.4
    j.alive.from_numpy(alive); j.a.from_numpy(a); j.b.from_numpy(b); j.strength.from_numpy(strength); j.permeability.from_numpy(perm); j.rest_length.from_numpy(rest)
    jk.compute_junction_inputs_and_desired_material(
        u.phase,u.pos_x,u.pos_y,u.surface_signal,u.material_potential,j.alive,j.a,j.b,j.strength,j.permeability,
        j.rest_length,j.desired_material_flow,u.junction_signal_sum,u.junction_load_sum,u.junction_force_x,u.junction_force_y,
        u.active_slots,u.active_count,u.N,j.B,float(cfg.grid),cfg.material_scale,cfg.junction_spring_k,cfg.contact_material_flux_k,
        cfg.contact_material_flux_cap_mass,cfg.junction_material_conductance_bonus,
    )
    # One shared donor demand accumulates both routes before either route is scaled/committed.
    ck.accumulate_contact_donor_demand_serial(c.count,c.a,c.b,c.desired_material_flow,c.donor_demand,u.active_slots,u.active_count,u.N)
    jk.add_junction_donor_demand_serial(j.alive,j.a,j.b,j.desired_material_flow,c.donor_demand,j.B)
    assert c.donor_demand.to_numpy()[0,0] > 100
    ck.scale_contact_material_flows(c.count,c.a,c.b,c.desired_material_flow,c.actual_material_flow,c.donor_demand,u.material)
    jk.scale_junction_material_flows(j.alive,j.a,j.b,j.desired_material_flow,j.actual_material_flow,c.donor_demand,u.material,j.B)
    direct_out=0
    pairs=c.pairs_host(); ca=c.actual_material_flow.to_numpy()
    for e,(aa,bb) in enumerate(pairs):
        if aa==0 and ca[e,0]>0: direct_out += int(ca[e,0])
        elif bb==0 and ca[e,0]<0: direct_out += int(-ca[e,0])
    junction_out=int(j.actual_material_flow.to_numpy()[0,0])
    assert direct_out>0 and junction_out>0 and direct_out+junction_out<=100
    rk.clear_last_material_flow(u.last_material_flow,u.active_slots,u.active_count,u.N)
    ck.commit_contact_material_flows_serial(c.count,c.a,c.b,c.actual_material_flow,u.material,u.last_material_flow)
    jk.commit_junction_material_flows_serial(j.alive,j.a,j.b,j.actual_material_flow,u.material,u.last_material_flow,j.B)
    assert u.material.to_numpy()[0,0]==100-direct_out-junction_out


def test_junction_energy_flow_is_conserved_except_declared_loss():
    cfg=_cfg(junction_energy_flux_loss=0.25)
    u=M6Units(cfg); f=M6Fields(cfg); j=M6Junctions(cfg)
    alive=j.alive.to_numpy(); a=j.a.to_numpy(); b=j.b.to_numpy(); s=j.strength.to_numpy(); p=j.permeability.to_numpy()
    alive[0]=1; a[0]=0; b[0]=1; s[0]=1.0; p[0]=1.0
    j.alive.from_numpy(alive); j.a.from_numpy(a); j.b.from_numpy(b); j.strength.from_numpy(s); j.permeability.from_numpy(p)
    e=u.work_energy.to_numpy(); e[0]=1.0; e[1]=0.2; u.work_energy.from_numpy(e)
    pot=u.junction_energy_potential.to_numpy(); pot[0]=1.0; pot[1]=-1.0; u.junction_energy_potential.from_numpy(pot)
    _reset_energy(f)
    jk.junction_energy_flux_serial(j.alive,j.a,j.b,j.strength,j.permeability,j.last_energy_flow,
        u.phase,u.work_energy,u.junction_energy_potential,u.last_junction_energy_flow,
        f.explicit_energy_dissipated,u.active_slots,u.active_count,u.N,j.B,cfg.junction_energy_flux_k,cfg.junction_energy_flux_max,
        cfg.junction_energy_flux_loss)
    out=u.work_energy.to_numpy()
    assert out[0]==pytest.approx(0.9,abs=2e-6)
    assert out[1]==pytest.approx(0.275,abs=2e-6)
    assert float(f.explicit_energy_dissipated[None])==pytest.approx(0.025,abs=2e-6)
    assert float(j.last_energy_flow.to_numpy()[0])==pytest.approx(0.1,abs=2e-6)


def test_spatial_junction_candidates_preserve_exact_p_major_q_order_across_torus():
    cfg = _cfg(
        grid=8, n_init=6, n_max=8, max_contacts=128, total_material_mass=140.0,
        base_radius=0.5, reference_mass=1.0, junction_radius_factor=1.3,
    )
    u = M6Units(cfg); c = M6Contacts(cfg)
    _xy(u, [(0.05, 4.0), (7.95, 4.0), (2.0, 2.0), (5.0, 5.0), (1.2, 6.7), (6.2, 1.3)])
    mat = u.material.to_numpy(); mat[:] = 0
    masses = [100.0, 1.0, 4.0, 9.0, 0.25, 2.25]
    for p, mass in enumerate(masses):
        mat[p, 0] = int(round(mass * cfg.material_scale))
    u.material.from_numpy(mat)

    ck.build_junction_candidates_deterministic_parallel(u, c, cfg)

    phase = u.phase.to_numpy(); x = u.pos_x.to_numpy(); y = u.pos_y.to_numpy()
    body_mass = mat.astype(np.int64).sum(axis=1) / float(cfg.material_scale)
    radius = cfg.base_radius * np.sqrt(body_mass / cfg.reference_mass)

    def torus_delta(a, b):
        d = float(a) - float(b)
        return d - np.floor(d / cfg.grid + 0.5) * cfg.grid

    expected = []
    occupied = np.flatnonzero(phase != 0)
    for ii, p in enumerate(occupied):
        for q in occupied[ii + 1:]:
            dx = torus_delta(x[p], x[q]); dy = torus_delta(y[p], y[q])
            reach = cfg.junction_radius_factor * (radius[p] + radius[q])
            if dx * dx + dy * dy <= reach * reach:
                expected.append((int(p), int(q)))

    assert c.pairs_host().tolist() == [list(pair) for pair in expected]
