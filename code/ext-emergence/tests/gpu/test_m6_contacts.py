"""M6 generic contact-interface gates.

These tests deliberately avoid words like predator/prey in engine assertions. They prove
only low-level interface physics: paid programmed potentials, exact material transfer, fair
multi-contact donor scaling and permeability-dependent repulsion.
"""
from __future__ import annotations

import numpy as np
import pytest


ti = pytest.importorskip("taichi")

from alife.gpu.m6_config import M6Config
from alife.gpu.m6_contacts import M6Contacts
from alife.gpu.m6_fields import M6Fields
from alife.gpu.m6_units import STRUCTURE, M6Units
from alife.gpu import m6_contact_kernels as ck
from alife.gpu import m6_ecology_kernels as ek
from alife.gpu import m6_reaction_kernels as rk


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime_per_test():
    ti.reset()
    ti.init(arch=ti.vulkan)
    yield


def _cfg(**overrides) -> M6Config:
    base = dict(
        seed=9621,
        grid=8,
        n_init=3,
        n_max=6,
        max_contacts=32,
        max_junctions=16,
        genome_max_instructions=16,
        signal_channels=2,
        material_scale=1000,
        total_material_mass=6.0,
        init_body_mass=1.0,
        construction_seed_cap_mass=0.08,
        base_radius=0.5,
        reference_mass=1.0,
        contact_padding=0.1,
        repulsion_k=1.0,
        interface_barrier_base=0.5,
        barrier_work_scale=1.0,
        barrier_cost_per_unit=0.1,
        surface_work_cost_per_unit=0.1,
        material_potential_cost_per_unit=0.1,
        junction_energy_potential_cost_per_unit=0.0,
        fragment_potential_cost_per_unit=0.0,
        fragment_permeability_cost_per_unit=0.0,
        contact_material_flux_k=1.0,
        contact_material_flux_cap_mass=0.10,
        maintenance_per_mass=0.0,
    )
    base.update(overrides)
    return M6Config(**base)


def _set_xy(u: M6Units, coords: list[tuple[float, float]]) -> None:
    x = u.pos_x.to_numpy(); y = u.pos_y.to_numpy()
    for i, (xx, yy) in enumerate(coords):
        x[i] = xx; y[i] = yy
    u.pos_x.from_numpy(x); u.pos_y.from_numpy(y)


def _reset_energy_counters(f: M6Fields) -> None:
    ek.reset_energy_step_counters(
        f.pump_system_energy_added, f.pump_external_energy_draw, f.explicit_energy_dissipated
    )


def _prepare_interfaces(u: M6Units, f: M6Fields, cfg: M6Config) -> None:
    _reset_energy_counters(f)
    ck.prepare_interface_physics_and_pay(
        u.phase, u.work_energy, u.interface_barrier, u.surface_work, u.material_potential,
        u.junction_energy_potential, u.fragment_potential, u.fragment_permeability,
        u.interface_state, f.explicit_energy_dissipated, u.active_slots,u.active_count,u.N,
        cfg.interface_barrier_base, cfg.barrier_work_scale, cfg.barrier_cost_per_unit,
        cfg.surface_work_cost_per_unit, cfg.material_potential_cost_per_unit,
        cfg.junction_energy_potential_cost_per_unit,
        cfg.fragment_potential_cost_per_unit, cfg.fragment_permeability_cost_per_unit,
    )


def _build_contacts(u: M6Units, c: M6Contacts, cfg: M6Config) -> None:
    ck.build_contacts_deterministic_parallel(u, c, cfg)


def _commit_contact_flux(u: M6Units, c: M6Contacts) -> None:
    rk.clear_last_material_flow(u.last_material_flow, u.active_slots,u.active_count,u.N)
    ck.accumulate_contact_donor_demand_serial(
        c.count, c.a, c.b, c.desired_material_flow, c.donor_demand, u.active_slots,u.active_count,u.N
    )
    ck.scale_contact_material_flows(
        c.count, c.a, c.b, c.desired_material_flow, c.actual_material_flow,
        c.donor_demand, u.material,
    )
    ck.commit_contact_material_flows_serial(
        c.count, c.a, c.b, c.actual_material_flow, u.material, u.last_material_flow
    )


def test_active_interface_outputs_are_energy_limited_and_paid_before_contact_physics():
    cfg = _cfg(n_init=1, n_max=2, total_material_mass=2.0)
    u = M6Units(cfg); f = M6Fields(cfg)
    e = u.work_energy.to_numpy(); e[0] = 0.06; u.work_energy.from_numpy(e)
    barrier = u.interface_barrier.to_numpy(); barrier[0] = 1.0; u.interface_barrier.from_numpy(barrier)
    sw = u.surface_work.to_numpy(); sw[0] = 1.0; u.surface_work.from_numpy(sw)
    mu = u.material_potential.to_numpy(); mu[0] = [1.0, -1.0, 0.5, -0.5]; u.material_potential.from_numpy(mu)

    # Requested cost = .1 + .1 + .3 = .5, but only .06 is available: all programmed controls
    # must be uniformly scaled to 0.12 of requested amplitude.
    _prepare_interfaces(u, f, cfg)
    assert float(u.work_energy.to_numpy()[0]) == pytest.approx(0.0, abs=1e-7)
    assert float(u.interface_barrier.to_numpy()[0]) == pytest.approx(0.12, rel=2e-5)
    assert float(u.surface_work.to_numpy()[0]) == pytest.approx(0.12, rel=2e-5)
    assert np.allclose(u.material_potential.to_numpy()[0], [0.12, -0.12, 0.06, -0.06], atol=2e-6)
    assert float(u.interface_state.to_numpy()[0]) == pytest.approx(0.62, rel=2e-5)
    assert float(f.explicit_energy_dissipated[None]) == pytest.approx(0.06, rel=2e-5)


def test_program_controlled_junction_energy_potential_is_paid_and_energy_limited():
    cfg = _cfg(
        n_init=1, n_max=2, total_material_mass=2.0,
        barrier_cost_per_unit=0.0,
        surface_work_cost_per_unit=0.0,
        material_potential_cost_per_unit=0.0,
        junction_energy_potential_cost_per_unit=0.2,
    )
    u = M6Units(cfg); f = M6Fields(cfg)
    e = u.work_energy.to_numpy(); e[0] = 0.05; u.work_energy.from_numpy(e)
    pot = u.junction_energy_potential.to_numpy(); pot[0] = 1.0; u.junction_energy_potential.from_numpy(pot)
    _prepare_interfaces(u, f, cfg)
    # Requested cost is 0.2 but only 0.05 is available, so the actual potential is scaled to 0.25.
    assert float(u.junction_energy_potential.to_numpy()[0]) == pytest.approx(0.25, rel=2e-5)
    assert float(u.work_energy.to_numpy()[0]) == pytest.approx(0.0, abs=1e-7)
    assert float(f.explicit_energy_dissipated[None]) == pytest.approx(0.05, rel=2e-5)


def test_fragment_controls_share_one_paid_active_interface_budget():
    cfg = _cfg(
        n_init=1, n_max=2, total_material_mass=2.0,
        barrier_cost_per_unit=0.0,
        surface_work_cost_per_unit=0.0,
        material_potential_cost_per_unit=0.0,
        junction_energy_potential_cost_per_unit=0.0,
        fragment_potential_cost_per_unit=0.2,
        fragment_permeability_cost_per_unit=0.2,
    )
    u = M6Units(cfg); f = M6Fields(cfg)
    e = u.work_energy.to_numpy(); e[0] = 0.10; u.work_energy.from_numpy(e)
    a = u.fragment_potential.to_numpy(); a[0] = -1.0; u.fragment_potential.from_numpy(a)
    a = u.fragment_permeability.to_numpy(); a[0] = 1.0; u.fragment_permeability.from_numpy(a)
    _prepare_interfaces(u, f, cfg)
    # Requested programmed-control cost is .4, only .1 exists: both controls get the same .25 scale.
    assert float(u.fragment_potential.to_numpy()[0]) == pytest.approx(-0.25, rel=2e-5)
    assert float(u.fragment_permeability.to_numpy()[0]) == pytest.approx(0.25, rel=2e-5)
    assert float(u.work_energy.to_numpy()[0]) == pytest.approx(0.0, abs=1e-7)
    assert float(f.explicit_energy_dissipated[None]) == pytest.approx(0.10, rel=2e-5)


def test_generic_contact_potential_moves_real_body_material_and_exact_total_is_conserved():
    cfg = _cfg(n_init=2, total_material_mass=4.0,
               barrier_cost_per_unit=0.0, surface_work_cost_per_unit=0.0,
               material_potential_cost_per_unit=0.0, interface_barrier_base=0.0)
    u = M6Units(cfg); f = M6Fields(cfg); c = M6Contacts(cfg)
    _set_xy(u, [(3.0, 3.0), (3.7, 3.0)])
    mat = u.material.to_numpy(); mat[:] = 0
    mat[0, 0] = 1000; mat[1, 0] = 1000; u.material.from_numpy(mat)
    mu = u.material_potential.to_numpy(); mu[:] = 0.0
    mu[0, 0] = -1.0; mu[1, 0] = +1.0; u.material_potential.from_numpy(mu)
    sw = u.surface_work.to_numpy(); sw[:2] = 4.0; u.surface_work.from_numpy(sw)
    before = int(u.material.to_numpy().astype(np.int64).sum()) + f.free_material_micro_host()

    _prepare_interfaces(u, f, cfg)
    _build_contacts(u, c, cfg)
    assert c.count_host() == 1
    # desired sign uses mu_a-mu_b: negative means b -> a, so body0 receives body1 matter.
    desired = c.desired_material_flow.to_numpy()[0, 0]
    assert desired < 0
    _commit_contact_flux(u, c)
    out = u.material.to_numpy()
    assert out[0, 0] > 1000
    assert out[1, 0] < 1000
    assert out[0, 0] - 1000 == 1000 - out[1, 0]
    after = int(out.astype(np.int64).sum()) + f.free_material_micro_host()
    assert after == before
    lf = u.last_material_flow.to_numpy()
    assert lf[0, 0] > 0 and lf[1, 0] < 0 and lf[0, 0] == -lf[1, 0]


def test_three_receivers_share_one_donor_inventory_proportionally_not_by_contact_order():
    cfg = _cfg(n_init=4, n_max=6, total_material_mass=6.0,
               barrier_cost_per_unit=0.0, surface_work_cost_per_unit=0.0,
               material_potential_cost_per_unit=0.0, interface_barrier_base=0.0,
               contact_padding=0.5, contact_material_flux_cap_mass=0.10)
    u = M6Units(cfg); c = M6Contacts(cfg)
    # body0 donor in center; 1/2/3 receivers around it, but receivers are outside each other's
    # contact radius so only three donor edges exist.
    _set_xy(u, [(4.0, 4.0), (4.9, 4.0), (3.1, 4.0), (4.0, 4.9)])
    mat = u.material.to_numpy(); mat[:] = 0
    mat[0, 0] = 90
    mat[1, 0] = 1000; mat[2, 0] = 1000; mat[3, 0] = 1000
    u.material.from_numpy(mat)
    mu = u.material_potential.to_numpy(); mu[:] = 0.0
    mu[0, 0] = +2.0
    mu[1:4, 0] = -2.0
    u.material_potential.from_numpy(mu)
    sw = u.surface_work.to_numpy(); sw[:4] = 4.0; u.surface_work.from_numpy(sw)
    # No energy-cost preprocessing is needed because all costs are zero.
    f = M6Fields(cfg); _prepare_interfaces(u, f, cfg); _build_contacts(u, c, cfg)
    # There may be receiver-receiver geometric contacts due to padding; only donor outflows count.
    ck.accumulate_contact_donor_demand_serial(c.count, c.a, c.b, c.desired_material_flow, c.donor_demand, u.active_slots,u.active_count,u.N)
    demand = c.donor_demand.to_numpy()[0, 0]
    assert demand >= 3 * 90  # each desired edge wants at least donor's whole stock in aggregate
    ck.scale_contact_material_flows(
        c.count, c.a, c.b, c.desired_material_flow, c.actual_material_flow,
        c.donor_demand, u.material,
    )
    actual = c.actual_material_flow.to_numpy()
    pairs = c.pairs_host()
    donor_edges = []
    for e, (a, b) in enumerate(pairs):
        if a == 0 or b == 0:
            j = int(actual[e, 0])
            outgoing = j if a == 0 else -j
            if outgoing > 0:
                donor_edges.append(outgoing)
    assert len(donor_edges) == 3
    assert max(donor_edges) - min(donor_edges) <= 1
    assert sum(donor_edges) <= 90
    _commit_contact_flux(u, c)
    out = u.material.to_numpy()
    assert out[0, 0] == 90 - sum(donor_edges)
    gains = [out[i, 0] - 1000 for i in (1, 2, 3)]
    assert sorted(gains) == sorted(donor_edges)


def test_same_contact_flux_can_drain_an_unprogrammed_structure_without_special_opcode():
    cfg = _cfg(n_init=2, total_material_mass=4.0,
               barrier_cost_per_unit=0.0, surface_work_cost_per_unit=0.0,
               material_potential_cost_per_unit=0.0, interface_barrier_base=0.0)
    u = M6Units(cfg); f = M6Fields(cfg); c = M6Contacts(cfg)
    _set_xy(u, [(3.0, 3.0), (3.7, 3.0)])
    mat = u.material.to_numpy(); mat[:] = 0; mat[0, 2] = 500; mat[1, 2] = 500; u.material.from_numpy(mat)
    mu = u.material_potential.to_numpy(); mu[:] = 0.0; mu[0, 2] = -2.0; u.material_potential.from_numpy(mu)
    sw = u.surface_work.to_numpy(); sw[0] = 5.0; u.surface_work.from_numpy(sw)
    before = u.material_micro_in_units_host()
    _prepare_interfaces(u, f, cfg)
    assert u.phase.to_numpy()[1] == STRUCTURE and float(u.interface_state.to_numpy()[1]) == pytest.approx(0.0)
    _build_contacts(u, c, cfg); _commit_contact_flux(u, c)
    out = u.material.to_numpy()
    assert out[0, 2] > 500 and out[1, 2] < 500
    assert u.material_micro_in_units_host() == before


def test_high_permeability_shared_interface_continuously_reduces_hard_repulsion():
    base = dict(n_init=2, total_material_mass=4.0,
                barrier_cost_per_unit=0.0, surface_work_cost_per_unit=0.0,
                material_potential_cost_per_unit=0.0)
    cfg_closed = _cfg(**base, interface_barrier_base=1.0)
    u0 = M6Units(cfg_closed); f0 = M6Fields(cfg_closed); c0 = M6Contacts(cfg_closed)
    _set_xy(u0, [(3.0, 3.0), (3.5, 3.0)])
    _prepare_interfaces(u0, f0, cfg_closed); _build_contacts(u0, c0, cfg_closed)
    closed_force = abs(float(u0.contact_force_x.to_numpy()[0]))
    closed_perm = float(c0.permeability.to_numpy()[0])

    ti.reset(); ti.init(arch=ti.vulkan)
    cfg_open = _cfg(**base, interface_barrier_base=0.0)
    u1 = M6Units(cfg_open); f1 = M6Fields(cfg_open); c1 = M6Contacts(cfg_open)
    _set_xy(u1, [(3.0, 3.0), (3.5, 3.0)])
    sw = u1.surface_work.to_numpy(); sw[:2] = 4.0; u1.surface_work.from_numpy(sw)
    _prepare_interfaces(u1, f1, cfg_open); _build_contacts(u1, c1, cfg_open)
    open_force = abs(float(u1.contact_force_x.to_numpy()[0]))
    open_perm = float(c1.permeability.to_numpy()[0])

    assert open_perm > closed_perm
    assert open_perm > 0.99
    assert open_force < closed_force * 0.05


def test_spatial_contact_index_is_exact_on_torus_with_variable_and_world_spanning_radii():
    cfg = _cfg(
        grid=8, n_init=6, n_max=8, max_contacts=128, total_material_mass=140.0,
        base_radius=0.5, reference_mass=1.0, contact_padding=0.1,
    )
    u = M6Units(cfg); c = M6Contacts(cfg)
    _set_xy(u, [(0.05, 4.0), (7.95, 4.0), (2.0, 2.0), (5.0, 5.0), (1.2, 6.7), (6.2, 1.3)])
    mat = u.material.to_numpy(); mat[:] = 0
    # radius(body0)=5.0, so its exact search span crosses half of this 8x8 torus.
    masses = [100.0, 1.0, 4.0, 9.0, 0.25, 2.25]
    for p, mass in enumerate(masses):
        mat[p, 0] = int(round(mass * cfg.material_scale))
    u.material.from_numpy(mat)

    _build_contacts(u, c, cfg)

    phase = u.phase.to_numpy()
    x = u.pos_x.to_numpy(); y = u.pos_y.to_numpy()
    body_mass = mat.astype(np.int64).sum(axis=1) / float(cfg.material_scale)
    radius = cfg.base_radius * np.sqrt(body_mass / cfg.reference_mass)

    def torus_delta(a, b):
        d = float(a) - float(b)
        return d - np.floor(d / cfg.grid + 0.5) * cfg.grid

    expected = []
    expected_neighbors = {p: [] for p in range(cfg.n_max)}
    occupied = np.flatnonzero(phase != 0)
    for ii, p in enumerate(occupied):
        for q in occupied[ii + 1:]:
            dx = torus_delta(x[p], x[q]); dy = torus_delta(y[p], y[q])
            reach = radius[p] + radius[q] + cfg.contact_padding
            if dx * dx + dy * dy <= reach * reach:
                expected.append((int(p), int(q)))
                expected_neighbors[int(p)].append(int(q))
                expected_neighbors[int(q)].append(int(p))

    assert c.pairs_host().tolist() == [list(pair) for pair in expected]
    offsets = c.neighbor_offset.to_numpy(); counts = c.neighbor_count.to_numpy(); neighbors = c.neighbors.to_numpy()
    for p in occupied:
        got = neighbors[offsets[p]:offsets[p] + counts[p]].tolist()
        assert got == sorted(expected_neighbors[int(p)])
