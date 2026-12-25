"""M6 material/energy ecological-closure mechanism gates."""
from __future__ import annotations

import math
import numpy as np
import pytest


ti = pytest.importorskip("taichi")

from alife.gpu.m6_config import M6Config
from alife.gpu.m6_fields import M6Fields
from alife.gpu.m6_spatial import M6SpatialIndex
from alife.gpu.m6_units import EMPTY, STRUCTURE, M6Units
from alife.gpu import m6_ecology_kernels as ek
from alife.gpu import m6_engine_kernels as engk
from alife.gpu import m6_reaction_kernels as rk
from alife.gpu.m6_reaction import SRC_BODY_PRESENCE_GX, DST_FORCE_X, encode_reaction_v3


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime_per_test():
    ti.reset()
    ti.init(arch=ti.vulkan)
    yield


def _cfg(**overrides) -> M6Config:
    base = dict(
        seed=9611,
        grid=8,
        n_init=2,
        n_max=8,
        max_junctions=16,
        genome_max_instructions=16,
        signal_channels=2,
        material_scale=1000,
        total_material_mass=5.0,
        init_body_mass=1.0,
        construction_seed_cap_mass=0.08,
        transport_cap_mass=0.01,
        transport_work_cost_per_mass=0.0,
        conversion_cap_mass=0.02,
        conversion_loss_per_mass=0.01,
        maintenance_per_mass=0.0,
        environment_pump_rate=0.5,
        environment_pump_loss=0.05,
        structure_leak_cap_mass=0.01,
        leaked_work_recovery_efficiency=0.8,
        detrital_uptake_efficiency=0.8,
        detrital_uptake_cap=0.1,
        detrital_uptake_cost_per_unit=0.001,
    )
    base.update(overrides)
    return M6Config(**base)


def _material_total(u: M6Units, f: M6Fields) -> int:
    return u.material_micro_in_units_host() + f.free_material_micro_host()


def _set_positions_same_cell(u: M6Units, x=3.2, y=4.2):
    px = u.pos_x.to_numpy(); py = u.pos_y.to_numpy()
    px[:2] = x; py[:2] = y
    u.pos_x.from_numpy(px); u.pos_y.from_numpy(py)


def test_body_presence_is_mass_only_for_all_material_structures():
    cfg = _cfg(n_init=3, n_max=4, total_material_mass=4.0, body_presence_radius=2.0)
    u = M6Units(cfg); f = M6Fields(cfg); spatial = M6SpatialIndex(cfg)
    px = u.pos_x.to_numpy(); py = u.pos_y.to_numpy()
    px[:3] = [1.2, 4.2, 6.2]; py[:3] = [1.2, 1.2, 6.2]
    u.pos_x.from_numpy(px); u.pos_y.from_numpy(py)
    mat = u.material.to_numpy(); mat[:] = 0
    mat[0, 0] = 1000; mat[1, 1] = 500; mat[2, 3] = 250
    u.material.from_numpy(mat)

    spatial.rebuild(u)
    ek.deposit_body_presence_from_unit_cell_serial(
        u.phase, spatial.unit_cell, u.material, f.body_presence_raw,
        u.active_slots, u.active_count, cfg.grid, cfg.material_scale,
    )
    raw = f.body_presence_raw.to_numpy()
    assert raw[1, 1] == pytest.approx(1.0)
    assert raw[1, 4] == pytest.approx(0.5)
    assert raw[6, 6] == pytest.approx(0.25)
    assert raw.sum() == pytest.approx(1.75)

    ek.smooth_body_presence_samples(
        f.body_presence_raw, f.body_presence, spatial.sample_cells, spatial.sample_count,
        cfg.grid, 2, 2.0,
    )
    ek.body_presence_gradient_occupied(
        f.body_presence, f.body_presence_grad,
        spatial.occupied_cells, spatial.occupied_count, cfg.grid,
    )
    field = f.body_presence.to_numpy()
    assert field[1, 1] > 0 and field[1, 4] > 0 and field[6, 6] > 0
    assert np.isfinite(f.body_presence_grad.to_numpy()).all()


def test_environment_pump_moves_exact_matter_and_separates_system_injection_from_source_draw():
    cfg = _cfg(n_init=0, total_material_mass=0.1)
    f = M6Fields(cfg)
    arr = np.zeros((4, cfg.grid, cfg.grid), dtype=np.int32)
    arr[3, 2, 3] = 100
    f.free_material.from_numpy(arr)
    ek.reset_energy_step_counters(f.pump_system_energy_added, f.pump_external_energy_draw, f.explicit_energy_dissipated)
    before = f.free_material_micro_host()
    eps = cfg.chemical_potentials()
    ek.environment_pump_s3_to_s0(
        f.free_material, f.pump_fractional_credit,
        f.pump_system_energy_added, f.pump_external_energy_draw,
        cfg.grid, cfg.material_scale, cfg.environment_pump_rate,
        eps[0], eps[3], cfg.environment_pump_loss,
    )
    out = f.free_material.to_numpy()
    assert out[3, 2, 3] == 50
    assert out[0, 2, 3] == 50
    assert f.free_material_micro_host() == before == 100
    stored = 0.05 * (eps[0] - eps[3])
    assert float(f.pump_system_energy_added[None]) == pytest.approx(stored, rel=1e-6)
    assert float(f.pump_external_energy_draw[None]) == pytest.approx(stored * 1.05, rel=1e-6)


def test_competing_uptake_is_proportional_not_slot_priority_and_material_is_exact():
    cfg = _cfg()
    u = M6Units(cfg); f = M6Fields(cfg)
    _set_positions_same_cell(u)
    free = np.zeros((4, cfg.grid, cfg.grid), dtype=np.int32)
    free[0, 4, 3] = 15
    f.free_material.from_numpy(free)
    before = _material_total(u, f)
    action = u.material_transport.to_numpy(); action[:] = 0.0; action[:2, 0] = 1.0
    u.material_transport.from_numpy(action)
    rk.clear_last_material_flow(u.last_material_flow, u.active_slots,u.active_count,u.N)
    ek.reset_energy_step_counters(f.pump_system_energy_added, f.pump_external_energy_draw, f.explicit_energy_dissipated)
    ek.prepare_transport_requests(
        u.phase, u.work_energy, u.material, u.material_transport, u.transport_request_micro,
        u.active_slots,u.active_count,u.N, cfg.material_scale, cfg.transport_cap_mass, cfg.transport_work_cost_per_mass,
    )
    ek.accumulate_uptake_demand_serial(
        u.phase, u.pos_x, u.pos_y, u.transport_request_micro, f.material_uptake_demand, u.active_slots,u.active_count,u.N, cfg.grid,
    )
    ek.compute_transport_actual(
        u.phase, u.pos_x, u.pos_y, f.free_material, u.transport_request_micro,
        f.material_uptake_demand, u.transport_actual_micro, u.active_slots,u.active_count,u.N, cfg.grid,
    )
    actual = u.transport_actual_micro.to_numpy()
    assert actual[0, 0] == actual[1, 0] == 7
    ek.commit_transport_serial(
        u.phase, u.pos_x, u.pos_y, u.work_energy, u.material, f.free_material,
        u.transport_actual_micro, u.last_material_flow, f.explicit_energy_dissipated,
        u.active_slots,u.active_count,u.N, cfg.grid, cfg.material_scale, cfg.transport_work_cost_per_mass,
    )
    assert f.free_material.to_numpy()[0, 4, 3] == 1
    mat = u.material.to_numpy()
    assert mat[0, 0] == 1007 and mat[1, 0] == 1007
    assert _material_total(u, f) == before


def test_adjacent_downhill_and_uphill_conversion_conserve_matter_and_close_energy():
    cfg = _cfg(n_init=1, n_max=2, total_material_mass=2.0)
    u = M6Units(cfg); f = M6Fields(cfg)
    eps = cfg.chemical_potentials()
    mat = u.material.to_numpy(); mat[:] = 0; mat[0, 0] = 100; u.material.from_numpy(mat)
    energy = u.work_energy.to_numpy(); energy[0] = 0.1; u.work_energy.from_numpy(energy)
    action = u.material_convert.to_numpy(); action[:] = 0.0; action[0, 0] = 1.0; u.material_convert.from_numpy(action)
    before_m = u.material_micro_in_units_host()
    before_e = float(u.work_energy.to_numpy()[0])
    ek.reset_energy_step_counters(f.pump_system_energy_added, f.pump_external_energy_draw, f.explicit_energy_dissipated)
    ek.prepare_conversion_requests(
        u.phase, u.work_energy, u.material, u.material_convert, u.conversion_request_micro,
        u.active_slots,u.active_count,u.N, cfg.material_scale, cfg.conversion_cap_mass, *eps, cfg.conversion_loss_per_mass,
    )
    ek.commit_conversion_serial(
        u.phase, u.work_energy, u.material, u.conversion_request_micro, u.conversion_actual_micro,
        f.explicit_energy_dissipated, u.active_slots,u.active_count,u.N, cfg.material_scale, *eps, cfg.conversion_loss_per_mass,
    )
    out = u.material.to_numpy()
    assert out[0, 0] == 80 and out[0, 1] == 20
    assert u.material_micro_in_units_host() == before_m
    dm = 0.020
    expected_gain = dm * ((eps[0] - eps[1]) - cfg.conversion_loss_per_mass)
    expected_loss = dm * cfg.conversion_loss_per_mass
    assert float(u.work_energy.to_numpy()[0]) - before_e == pytest.approx(expected_gain, abs=2e-7)
    assert float(f.explicit_energy_dissipated[None]) == pytest.approx(expected_loss, abs=2e-7)

    # Reverse the exact same amount uphill. It must pay potential difference + loss.
    action[:] = 0.0; action[0, 0] = -1.0; u.material_convert.from_numpy(action)
    e_before_up = float(u.work_energy.to_numpy()[0])
    ek.reset_energy_step_counters(f.pump_system_energy_added, f.pump_external_energy_draw, f.explicit_energy_dissipated)
    ek.prepare_conversion_requests(
        u.phase, u.work_energy, u.material, u.material_convert, u.conversion_request_micro,
        u.active_slots,u.active_count,u.N, cfg.material_scale, cfg.conversion_cap_mass, *eps, cfg.conversion_loss_per_mass,
    )
    ek.commit_conversion_serial(
        u.phase, u.work_energy, u.material, u.conversion_request_micro, u.conversion_actual_micro,
        f.explicit_energy_dissipated, u.active_slots,u.active_count,u.N, cfg.material_scale, *eps, cfg.conversion_loss_per_mass,
    )
    out2 = u.material.to_numpy()
    assert out2[0, 0] == 100 and out2[0, 1] == 0
    expected_cost = dm * ((eps[0] - eps[1]) + cfg.conversion_loss_per_mass)
    assert e_before_up - float(u.work_energy.to_numpy()[0]) == pytest.approx(expected_cost, abs=2e-7)
    assert float(f.explicit_energy_dissipated[None]) == pytest.approx(expected_loss, abs=2e-7)


def test_maintenance_shortfall_causes_continuous_leakage_without_lifecycle_death_gate():
    cfg = _cfg(
        n_init=1, n_max=2, total_material_mass=2.0,
        maintenance_per_mass=0.01, structure_leak_cap_mass=0.01,
    )
    u = M6Units(cfg); f = M6Fields(cfg)
    px=u.pos_x.to_numpy(); py=u.pos_y.to_numpy(); px[0]=2.2; py[0]=3.2; u.pos_x.from_numpy(px); u.pos_y.from_numpy(py)
    e = u.work_energy.to_numpy(); e[0] = 0.005; u.work_energy.from_numpy(e)
    before = _material_total(u, f)
    ek.reset_energy_step_counters(f.pump_system_energy_added, f.pump_external_energy_draw, f.explicit_energy_dissipated)
    rk.clear_last_material_flow(u.last_material_flow, u.active_slots,u.active_count,u.N)
    ek.pay_maintenance_and_leak_serial(
        u.phase, u.pid, u.pos_x, u.pos_y, u.work_energy, u.material, u.genome_len,
        f.free_material, f.detrital_energy, u.last_material_flow, f.explicit_energy_dissipated,
        u.active_slots,u.active_count,u.N, cfg.grid, 0, cfg.material_scale, cfg.mass_to_micro(cfg.structure_leak_cap_mass),
        cfg.maintenance_per_mass, cfg.leaked_work_recovery_efficiency,
    )
    # One-mass body owes .01 work, pays .005 => 50% shortfall => leaks 5/10 microquanta.
    assert u.phase.to_numpy()[0] == STRUCTURE
    assert int(u.material.to_numpy()[0].sum()) == 995
    assert int(f.free_material.to_numpy()[:,3,2].sum()) >= 5
    assert _material_total(u, f) == before
    assert float(u.work_energy.to_numpy()[0]) == pytest.approx(0.0)
    assert float(f.explicit_energy_dissipated[None]) == pytest.approx(0.005, abs=1e-7)


def test_programmable_structure_only_becomes_empty_when_real_body_material_reaches_zero():
    cfg = _cfg(n_init=1, n_max=2, total_material_mass=1.0, maintenance_per_mass=1.0, structure_leak_cap_mass=1.0)
    u=M6Units(cfg); f=M6Fields(cfg)
    mat=u.material.to_numpy(); mat[:]=0; mat[0,0]=7; u.material.from_numpy(mat)
    free=f.free_material.to_numpy(); free[:]=0; free[0,0,0]=3; f.free_material.from_numpy(free)
    e=u.work_energy.to_numpy(); e[0]=0.0; u.work_energy.from_numpy(e)
    before=_material_total(u,f)
    rk.clear_last_material_flow(u.last_material_flow,u.active_slots,u.active_count,u.N)
    ek.reset_energy_step_counters(f.pump_system_energy_added,f.pump_external_energy_draw,f.explicit_energy_dissipated)
    ek.pay_maintenance_and_leak_serial(
        u.phase,u.pid,u.pos_x,u.pos_y,u.work_energy,u.material,u.genome_len,
        f.free_material,f.detrital_energy,u.last_material_flow,f.explicit_energy_dissipated,
        u.active_slots,u.active_count,u.N,cfg.grid,0,cfg.material_scale,1000,cfg.maintenance_per_mass,
        cfg.leaked_work_recovery_efficiency,
    )
    assert int(u.phase.to_numpy()[0]) == EMPTY
    assert int(u.material.to_numpy()[0].sum()) == 0
    assert _material_total(u,f) == before


def test_zero_material_carrier_releases_recoverable_work_locally_then_frees_slot():
    cfg = _cfg(n_init=1, n_max=2, total_material_mass=1.0, maintenance_per_mass=1.0)
    u = M6Units(cfg); f = M6Fields(cfg)
    px=u.pos_x.to_numpy(); py=u.pos_y.to_numpy(); px[0]=2.2; py[0]=3.2
    u.pos_x.from_numpy(px); u.pos_y.from_numpy(py)
    mat=u.material.to_numpy(); released=mat[0].copy(); mat[0]=0; u.material.from_numpy(mat)
    free=f.free_material.to_numpy(); free[:,0,0]+=released; f.free_material.from_numpy(free)
    en=u.work_energy.to_numpy(); en[0]=1.0; u.work_energy.from_numpy(en)
    before=_material_total(u,f)
    ek.reset_energy_step_counters(f.pump_system_energy_added,f.pump_external_energy_draw,f.explicit_energy_dissipated)
    rk.clear_last_material_flow(u.last_material_flow,u.active_slots,u.active_count,u.N)
    ek.pay_maintenance_and_leak_serial(
        u.phase,u.pid,u.pos_x,u.pos_y,u.work_energy,u.material,u.genome_len,
        f.free_material,f.detrital_energy,u.last_material_flow,f.explicit_energy_dissipated,
        u.active_slots,u.active_count,u.N,cfg.grid,0,cfg.material_scale,cfg.mass_to_micro(cfg.structure_leak_cap_mass),
        cfg.maintenance_per_mass,cfg.leaked_work_recovery_efficiency,
    )
    assert int(u.phase.to_numpy()[0]) == EMPTY
    assert _material_total(u,f) == before
    assert float(u.work_energy.to_numpy()[0]) == pytest.approx(0.0,abs=1e-7)
    assert float(f.detrital_energy.to_numpy()[3,2]) == pytest.approx(0.8,abs=1e-6)
    assert float(f.explicit_energy_dissipated[None]) == pytest.approx(0.2,abs=1e-6)


def test_detrital_energy_can_only_be_taken_once_and_competition_is_scaled():
    cfg = _cfg()
    u = M6Units(cfg); f = M6Fields(cfg); spatial = M6SpatialIndex(cfg)
    _set_positions_same_cell(u, 3.2, 3.2)
    spatial.rebuild(u)
    det = np.zeros((cfg.grid, cfg.grid), dtype=np.float32); det[3, 3] = 0.1; f.detrital_energy.from_numpy(det)
    act = u.detrital_energy_uptake.to_numpy(); act[:2] = 1.0; u.detrital_energy_uptake.from_numpy(act)
    e0 = u.work_energy.to_numpy().copy()
    ek.reset_energy_step_counters(f.pump_system_energy_added, f.pump_external_energy_draw, f.explicit_energy_dissipated)
    ek.prepare_detrital_demand_serial(
        u.phase, u.pos_x, u.pos_y, u.detrital_energy_uptake,
        u.detrital_request, f.detrital_demand, u.active_slots,u.active_count,u.N, cfg.grid, cfg.detrital_uptake_cap,
    )
    ek.compute_detrital_scale_occupied(
        f.detrital_energy, f.detrital_demand, f.detrital_scale,
        spatial.occupied_cells, spatial.occupied_count, cfg.grid,
    )
    ek.commit_detrital_uptake_serial(
        u.phase, u.pos_x, u.pos_y, u.work_energy, u.detrital_request, u.detrital_actual,
        f.detrital_energy, f.detrital_scale, f.explicit_energy_dissipated, u.active_slots,u.active_count,u.N, cfg.grid,
        cfg.detrital_uptake_efficiency, cfg.detrital_uptake_cost_per_unit,
    )
    actual = u.detrital_actual.to_numpy()
    assert actual[0] == pytest.approx(0.05, abs=1e-6)
    assert actual[1] == pytest.approx(0.05, abs=1e-6)
    assert f.detrital_energy.to_numpy()[3, 3] == pytest.approx(0.0, abs=1e-6)
    expected_gain = 0.05 * (cfg.detrital_uptake_efficiency - cfg.detrital_uptake_cost_per_unit)
    out_e = u.work_energy.to_numpy()
    assert out_e[0] - e0[0] == pytest.approx(expected_gain, abs=2e-6)
    assert out_e[1] - e0[1] == pytest.approx(expected_gain, abs=2e-6)


def test_net_negative_detrital_uptake_is_limited_by_existing_work_and_never_borrows_energy():
    cfg = _cfg(
        n_init=1,
        n_max=2,
        total_material_mass=2.0,
        detrital_uptake_efficiency=0.25,
        detrital_uptake_cost_per_unit=0.75,
        detrital_uptake_cap=1.0,
    )
    u = M6Units(cfg); f = M6Fields(cfg); spatial = M6SpatialIndex(cfg)
    px = u.pos_x.to_numpy(); py = u.pos_y.to_numpy(); px[0] = 3.2; py[0] = 3.2
    u.pos_x.from_numpy(px); u.pos_y.from_numpy(py)
    spatial.rebuild(u)
    e = u.work_energy.to_numpy(); e[0] = 0.10; u.work_energy.from_numpy(e)
    det = np.zeros((cfg.grid, cfg.grid), dtype=np.float32); det[3, 3] = 1.0; f.detrital_energy.from_numpy(det)
    act = u.detrital_energy_uptake.to_numpy(); act[0] = 1.0; u.detrital_energy_uptake.from_numpy(act)
    ek.reset_energy_step_counters(f.pump_system_energy_added, f.pump_external_energy_draw, f.explicit_energy_dissipated)
    ek.prepare_detrital_demand_serial(
        u.phase, u.pos_x, u.pos_y, u.detrital_energy_uptake,
        u.detrital_request, f.detrital_demand, u.active_slots,u.active_count,u.N, cfg.grid, cfg.detrital_uptake_cap,
    )
    ek.compute_detrital_scale_occupied(
        f.detrital_energy, f.detrital_demand, f.detrital_scale,
        spatial.occupied_cells, spatial.occupied_count, cfg.grid,
    )
    ek.commit_detrital_uptake_serial(
        u.phase, u.pos_x, u.pos_y, u.work_energy, u.detrital_request, u.detrital_actual,
        f.detrital_energy, f.detrital_scale, f.explicit_energy_dissipated, u.active_slots,u.active_count,u.N, cfg.grid,
        cfg.detrital_uptake_efficiency, cfg.detrital_uptake_cost_per_unit,
    )
    # Net deficit is 0.50 work per unit, so 0.10 existing work can finance at most 0.20 uptake.
    assert float(u.detrital_actual.to_numpy()[0]) == pytest.approx(0.20, abs=2e-6)
    assert float(u.work_energy.to_numpy()[0]) == pytest.approx(0.0, abs=2e-6)
    assert float(f.detrital_energy.to_numpy()[3, 3]) == pytest.approx(0.80, abs=2e-6)
    # Stored system energy change is exactly the declared dissipation: loss from conversion plus paid cost.
    assert float(f.explicit_energy_dissipated[None]) == pytest.approx(0.30, abs=2e-6)


def test_reaction_v3_can_read_identity_free_body_presence_gradient():
    cfg = _cfg(n_init=1, n_max=2, total_material_mass=2.0)
    u = M6Units(cfg); f = M6Fields(cfg)
    px = u.pos_x.to_numpy(); py = u.pos_y.to_numpy(); px[0] = 3.2; py[0] = 3.2; u.pos_x.from_numpy(px); u.pos_y.from_numpy(py)
    grad = f.body_presence_grad.to_numpy(); grad[0, 3, 3] = 1.0; f.body_presence_grad.from_numpy(grad)
    lo, hi = encode_reaction_v3(SRC_BODY_PRESENCE_GX, DST_FORCE_X, gain=1.0)
    gl = u.genome_len.to_numpy(); gl[0] = 1; u.genome_len.from_numpy(gl)
    glo = u.genome_lo.to_numpy(); ghi = u.genome_hi.to_numpy(); glo[0, 0] = lo; ghi[0, 0] = hi; u.genome_lo.from_numpy(glo); u.genome_hi.from_numpy(ghi)
    rk.clear_reaction_step(
        u.phase, u.genome_len, u.scratch, u.state_delta, u.state_write_amount, u.force_x, u.force_y,
        u.material_transport, u.material_convert, u.signal_emit, u.substrate_write,
        u.surface_signal, u.junction_affinity, u.junction_energy_potential, u.material_potential,
        u.interface_barrier, u.surface_work, u.build_effort, u.build_offset_x, u.build_offset_y,
        u.build_matter_allocation, u.template_weight, u.fragment_potential, u.fragment_permeability,
        u.detrital_energy_uptake, u.active_slots,u.active_count,u.N, u.L, u.C,
    )
    rk.eval_reactions(
        u.phase, u.pos_x, u.pos_y, u.vel_x, u.vel_y, u.work_energy, u.material,
        u.genome_len, u.genome_lo, u.genome_hi, u.scratch, u.state, u.state_delta,
        u.contact_pressure, u.contact_signal_sum, u.junction_signal_sum, u.last_junction_energy_flow,
        u.last_material_flow, u.junction_load_sum, u.interface_state,
        f.free_material, f.material_grad, f.detrital_energy, f.signal_current(), f.signal_grad,
        f.persistent_substrate, f.body_presence, f.body_presence_grad,
        u.force_x, u.force_y, u.material_transport, u.material_convert, u.signal_emit,
        u.substrate_write, u.surface_signal, u.junction_affinity, u.junction_energy_potential,
        u.material_potential, u.interface_barrier, u.surface_work, u.build_effort,
        u.build_offset_x, u.build_offset_y, u.build_matter_allocation, u.template_weight,
        u.fragment_potential, u.fragment_permeability, u.detrital_energy_uptake,
        u.active_slots,u.active_count,u.N, u.L, cfg.grid, u.C, cfg.material_scale,
    )
    assert float(u.force_x.to_numpy()[0]) == pytest.approx(math.tanh(1.0), rel=1e-5)


def test_programmed_propulsion_is_continuously_limited_by_paid_work_energy():
    cfg = _cfg(
        n_init=1, n_max=2, total_material_mass=2.0,
        force_scale=1.0, movement_cost=0.5, v_max=10.0, noise=0.0,
    )
    u = M6Units(cfg); f = M6Fields(cfg)
    px=u.pos_x.to_numpy(); py=u.pos_y.to_numpy(); px[0]=1.0; py[0]=1.0
    u.pos_x.from_numpy(px); u.pos_y.from_numpy(py)
    fx=u.force_x.to_numpy(); fx[0]=1.0; u.force_x.from_numpy(fx)
    en=u.work_energy.to_numpy(); en[0]=0.0; u.work_energy.from_numpy(en)
    ek.reset_energy_step_counters(
        f.pump_system_energy_added,f.pump_external_energy_draw,f.explicit_energy_dissipated
    )
    engk.integrate_structure_motion(
        u.phase,u.pid,u.pos_x,u.pos_y,u.vel_x,u.vel_y,u.work_energy,
        u.force_x,u.force_y,u.contact_force_x,u.contact_force_y,
        u.junction_force_x,u.junction_force_y,f.explicit_energy_dissipated,
        u.active_slots,u.active_count,u.N,float(cfg.grid),cfg.seed,0,cfg.force_scale,cfg.v_max,cfg.noise,cfg.movement_cost,
    )
    assert float(u.pos_x.to_numpy()[0])==pytest.approx(1.0,abs=1e-7)
    assert float(u.vel_x.to_numpy()[0])==pytest.approx(0.0,abs=1e-7)

    en=u.work_energy.to_numpy(); en[0]=0.25; u.work_energy.from_numpy(en)
    engk.integrate_structure_motion(
        u.phase,u.pid,u.pos_x,u.pos_y,u.vel_x,u.vel_y,u.work_energy,
        u.force_x,u.force_y,u.contact_force_x,u.contact_force_y,
        u.junction_force_x,u.junction_force_y,f.explicit_energy_dissipated,
        u.active_slots,u.active_count,u.N,float(cfg.grid),cfg.seed,1,cfg.force_scale,cfg.v_max,cfg.noise,cfg.movement_cost,
    )
    assert float(u.vel_x.to_numpy()[0])==pytest.approx(0.5,abs=1e-6)
    assert float(u.pos_x.to_numpy()[0])==pytest.approx(1.5,abs=1e-6)
    assert float(u.work_energy.to_numpy()[0])==pytest.approx(0.0,abs=1e-7)
    assert float(f.explicit_energy_dissipated[None])==pytest.approx(0.25,abs=1e-6)
