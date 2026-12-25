"""M5 composition/locality reachability gates.

These tests prove low-level physical expressibility only. They do not reward or require any
particular evolved high-level behavior.
"""
from __future__ import annotations

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.m5_config import M5Config
from alife.gpu.m5_engine import M5Engine
from alife.gpu import m5_bond_kernels as bondk
from alife.gpu.m5_reaction import (
    SRC_CONST_ONE,
    DST_BOND_AFFINITY,
    DST_BUILD_EFFORT,
    DST_BUILD_OFFSET_X,
    DST_TEMPLATE_WEIGHT,
    encode_reaction,
)
from alife.gpu.m5_units import ACTIVE, EMPTY, NASCENT


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime():
    ti.reset(); ti.init(arch=ti.vulkan)
    yield


def _cfg(n: int, *, bond_radius: float = 0.9) -> M5Config:
    return M5Config(
        seed=9401, grid=32, n_init=n, n_max=n, max_bonds=32,
        genome_max_instructions=8, chemical_channels=1, total_matter_quanta=n,
        init_energy=1.0, resource_base=1.0, resource_patch=0.0, resource_regen=0.0,
        uptake_cap=0.0, uptake_scale=0.0, chemical_diffusion=0.0, chemical_decay=1.0,
        damage_base=0.0, damage_patch=0.0, maintenance=0.0,
        reaction_exec_cost_per_instruction=0.0, movement_cost=0.0, force_scale=0.0, noise=0.0,
        unit_radius=0.2, contact_radius=0.2, repulsion_k=0.0, contact_damage_k=0.0,
        bond_radius=bond_radius, bond_rest_length=0.8, bond_spring_k=0.0,
        bond_break_distance=1.4, bond_create_cost=0.0, bond_maintenance_cost=0.0,
        bond_flux_k=0.0, construction_start_cost=0.0, copy_cost_per_instruction=0.0,
    )


def _set_positions(eng: M5Engine, coords: list[tuple[float, float]]) -> None:
    x = eng.units.pos_x.to_numpy(); y = eng.units.pos_y.to_numpy()
    for i, (xx, yy) in enumerate(coords): x[i], y[i] = xx, yy
    eng.units.pos_x.from_numpy(x.astype(np.float32)); eng.units.pos_y.from_numpy(y.astype(np.float32))
    eng.spatial.rebuild(eng.units)


def _create_all_local_bonds(eng: M5Engine) -> set[tuple[int, int]]:
    eng.units.bond_affinity.fill(1.0)
    eng._rebuild_bonds(); eng.spatial.rebuild(eng.units)
    bondk.create_bonds_serial(
        eng.units.phase, eng.units.pos_x, eng.units.pos_y, eng.units.energy,
        eng.units.bond_affinity,
        eng.spatial.cell_offset, eng.spatial.members, eng.spatial.unit_cell,
        eng.bonds.offset, eng.bonds.adj_other,
        eng.bonds.alive, eng.bonds.a, eng.bonds.b,
        eng.bonds.strength, eng.bonds.rest_length, eng.bonds.last_flow,
        eng.bonds.free_list, eng.bonds.free_count, eng.bond_capacity_blocked,
        eng.units.N, eng.bonds.B, int(eng.cfg.grid), 1,
        float(eng.cfg.bond_radius), float(eng.cfg.bond_rest_length), float(eng.cfg.bond_create_cost),
    )
    eng._rebuild_bonds()
    alive = eng.bonds.alive.to_numpy().astype(bool)
    aa = eng.bonds.a.to_numpy()[alive]; bb = eng.bonds.b.to_numpy()[alive]
    return {tuple(sorted((int(a), int(b)))) for a, b in zip(aa, bb)}


@pytest.mark.parametrize(
    "coords, expected",
    [
        ([(5.0, 5.0), (5.8, 5.0), (6.6, 5.0), (7.4, 5.0)], {(0,1),(1,2),(2,3)}),
        ([(10.0,10.0),(10.8,10.0),(10.8,10.8),(10.0,10.8)], {(0,1),(1,2),(2,3),(0,3)}),
        ([(15.0,15.0),(15.75,15.0),(14.625,15.65),(14.625,14.35)], {(0,1),(0,2),(0,3)}),
    ],
    ids=["chain", "ring", "branch"],
)
def test_local_bond_physics_reaches_chain_ring_and_branch(coords, expected):
    eng = M5Engine(_cfg(len(coords)), seed_ancestor_program=False)
    _set_positions(eng, coords)
    assert _create_all_local_bonds(eng) == expected
    assert eng.capacity_counters_host()["bond"] == 0


def test_bond_breaks_when_physical_distance_exceeds_limit():
    eng = M5Engine(_cfg(2), seed_ancestor_program=False)
    _set_positions(eng, [(5.0,5.0),(5.8,5.0)])
    assert _create_all_local_bonds(eng) == {(0,1)}
    _set_positions(eng, [(5.0,5.0),(9.0,5.0)])
    bondk.prune_physical_bonds(
        eng.bonds.alive, eng.bonds.a, eng.bonds.b,
        eng.units.phase, eng.units.pos_x, eng.units.pos_y,
        eng.bonds.B, float(eng.cfg.grid), float(eng.cfg.bond_break_distance),
    )
    eng._rebuild_bonds()
    assert eng.bond_count_host() == 0


def test_bond_signal_is_local_cross_node_causal_input():
    eng = M5Engine(_cfg(3), seed_ancestor_program=False)
    _set_positions(eng, [(5.0,5.0),(5.8,5.0),(8.0,5.0)])
    assert _create_all_local_bonds(eng) == {(0,1)}
    signal = eng.units.surface_signal.to_numpy(); signal[:] = 0; signal[0] = 0.75; signal[2] = 9.0
    eng.units.surface_signal.from_numpy(signal.astype(np.float32))
    bondk.compute_bond_inputs(
        eng.units.phase, eng.units.pos_x, eng.units.pos_y, eng.units.surface_signal,
        eng.bonds.alive, eng.bonds.strength, eng.bonds.rest_length,
        eng.bonds.offset, eng.bonds.adj_edge, eng.bonds.adj_other,
        eng.units.bonded_signal_sum, eng.units.bond_load_sum,
        eng.units.bond_force_x, eng.units.bond_force_y,
        eng.units.N, float(eng.cfg.grid), 0.0,
    )
    got = eng.units.bonded_signal_sum.to_numpy()
    assert float(got[1]) == pytest.approx(0.75, abs=1e-7)
    assert float(got[2]) == pytest.approx(0.0, abs=1e-7)


def test_engine_source_contains_no_legacy_theta_division_path():
    import ast
    import inspect
    import alife.gpu.m5_engine as module
    src = inspect.getsource(module)
    tree = ast.parse(src)
    names = {n.id.lower() for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attrs = {n.attr.lower() for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    identifiers = names | attrs
    assert "divide_serial" not in identifiers
    assert "theta" not in identifiers
    assert "group" not in identifiers
    assert "species" not in identifiers


def test_one_structure_can_construct_multiple_units_that_form_independent_component():
    cfg = M5Config(
        seed=9417, grid=16, n_init=1, n_max=4, max_bonds=16,
        genome_max_instructions=16, chemical_channels=1, total_matter_quanta=3,
        init_energy=3.0, resource_base=1.0, resource_patch=0.0, resource_regen=0.0,
        uptake_cap=0.0, uptake_scale=0.0, chemical_diffusion=0.0, chemical_decay=1.0,
        damage_base=0.0, damage_patch=0.0, maintenance=0.0,
        reaction_exec_cost_per_instruction=0.0, movement_cost=0.0, force_scale=0.0, noise=0.0,
        unit_radius=0.2, contact_radius=0.2, repulsion_k=0.0, contact_damage_k=0.0,
        bond_radius=0.7, bond_rest_length=0.5, bond_spring_k=0.0,
        bond_break_distance=0.9, bond_create_cost=0.0, bond_maintenance_cost=0.0, bond_flux_k=0.0,
        construction_radius=1.0, construction_threshold=0.5, construction_start_cost=0.0,
        construction_energy_scale=0.05, construction_min_seed_energy=0.05,
        construction_max_seed_energy=0.05, copy_bandwidth_instructions=16,
        copy_cost_per_instruction=0.0, copy_point_error_rate=0.0,
        copy_insert_rate=0.0, copy_delete_rate=0.0, copy_duplicate_rate=0.0,
        construction_timeout_steps=64,
    )
    eng = M5Engine(cfg, seed_ancestor_program=False)
    _set_positions(eng, [(5.0, 5.0)])
    seq = [
        encode_reaction(SRC_CONST_ONE, DST_BOND_AFFINITY, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_BUILD_EFFORT, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_BUILD_OFFSET_X, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_TEMPLATE_WEIGHT, gain=1.0),
    ]
    lo = eng.units.genome_lo.to_numpy(); hi = eng.units.genome_hi.to_numpy(); ln = eng.units.genome_len.to_numpy()
    for g, (a, b) in enumerate(seq): lo[0, g] = np.uint32(a); hi[0, g] = np.uint32(b)
    ln[0] = len(seq)
    eng.units.genome_lo.from_numpy(lo); eng.units.genome_hi.from_numpy(hi); eng.units.genome_len.from_numpy(ln.astype(np.int32))
    matter = eng.fields.free_matter.to_numpy(); total = int(matter.sum()); matter[:] = 0
    assert total == 2
    # One local construction quantum at each site the same builder will physically visit.
    matter[5, 5] = 1
    matter[5, 4] = 1
    eng.fields.free_matter.from_numpy(matter.astype(np.int32)); eng._rebuild_structural_indices()

    eng.step()  # first local construction starts near x=6.0
    assert np.count_nonzero(eng.units.phase.to_numpy() == NASCENT) == 1

    # Move the still-same builder locally before the next construction. This is a reachability
    # proof, not an evolutionary-result test: the engine must permit multiple construction sites.
    x = eng.units.pos_x.to_numpy(); x[0] = 4.5; eng.units.pos_x.from_numpy(x.astype(np.float32))
    eng._rebuild_structural_indices()
    eng.step()  # child1 completes; child2 starts near x=5.5
    assert np.count_nonzero(eng.units.phase.to_numpy() == ACTIVE) == 2
    assert np.count_nonzero(eng.units.phase.to_numpy() == NASCENT) == 1
    eng.step()  # child2 completes
    eng.step()  # both children execute affinity and create their local bond

    phase = eng.units.phase.to_numpy()
    pids = eng.units.pid.to_numpy()
    children = [int(i) for i in np.flatnonzero((phase == ACTIVE) & (np.arange(len(phase)) != 0))]
    assert len(children) == 2
    child_pids = {int(pids[i]) for i in children}
    alive = eng.bonds.alive.to_numpy().astype(bool)
    aa = eng.bonds.a.to_numpy()[alive]; bb = eng.bonds.b.to_numpy()[alive]
    bonded_pid_pairs = {
        frozenset((int(pids[int(a)]), int(pids[int(b)]))) for a, b in zip(aa, bb)
    }
    assert frozenset(child_pids) in bonded_pid_pairs
    # The builder is physically outside bond range, so the newly constructed pair is already
    # an independent connected component without any engine-level group object.
    assert all(0 not in (int(a), int(b)) for a, b in zip(aa, bb))
    assert eng.matter_total_host() == 3
    assert eng.capacity_counters_host() == {"unit": 0, "genome": 0, "bond": 0}
