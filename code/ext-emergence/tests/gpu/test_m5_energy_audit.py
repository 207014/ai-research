"""Independent CPU-f64 / integer accounting gates for M5 energy and matter."""
from __future__ import annotations

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.m5_config import M5Config
from alife.gpu.m5_engine import M5Engine
from alife.gpu.m5_energy_audit import (
    f64_active_cost,
    f64_resource_regen_delta,
    matter_total_int,
    stored_energy_f64,
)
from alife.gpu.m5_reaction import (
    SRC_CONST_ONE,
    DST_BOND_AFFINITY,
    DST_BOND_ENERGY_POTENTIAL,
    DST_BUILD_EFFORT,
    DST_BUILD_OFFSET_X,
    DST_CHEMICAL_EMIT,
    DST_FORCE_Y,
    DST_PERSISTENT_STATE_REL,
    DST_SUBSTRATE_WRITE,
    DST_TEMPLATE_WEIGHT,
    DST_UPTAKE_DRIVE,
    encode_reaction,
)
from alife.gpu.m5_units import NASCENT


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime():
    ti.reset()
    ti.init(arch=ti.vulkan)
    yield


def _cfg(**overrides) -> M5Config:
    base = dict(
        seed=9201,
        grid=8,
        n_init=1,
        n_max=4,
        max_bonds=8,
        genome_max_instructions=16,
        chemical_channels=1,
        total_matter_quanta=2,
        init_energy=1.0,
        resource_base=1.0,
        resource_patch=0.0,
        resource_regen=0.0,
        init_resource_frac=1.0,
        uptake_cap=0.0,
        uptake_scale=0.0,
        chemical_diffusion=0.0,
        chemical_decay=1.0,
        chemical_emit_scale=0.0,
        chemical_emit_cost_per_unit=0.0,
        damage_base=0.0,
        damage_patch=0.0,
        maintenance=0.0,
        reaction_exec_cost_per_instruction=0.0,
        state_write_cost_per_unit=0.0,
        substrate_write_scale=1.0,
        substrate_write_cost_per_unit=0.0,
        movement_cost=0.0,
        force_scale=0.0,
        v_max=1.0,
        noise=0.0,
        unit_radius=0.25,
        contact_radius=0.20,
        repulsion_k=0.0,
        contact_damage_k=0.0,
        bond_radius=1.0,
        bond_rest_length=0.6,
        bond_spring_k=0.0,
        bond_break_distance=2.0,
        bond_create_cost=0.0,
        bond_maintenance_cost=0.0,
        bond_flux_k=0.0,
        bond_flux_max=0.1,
        bond_flux_loss=0.0,
        construction_radius=1.0,
        construction_threshold=0.5,
        construction_start_cost=0.0,
        construction_energy_scale=0.05,
        construction_min_seed_energy=0.05,
        construction_max_seed_energy=0.05,
        copy_bandwidth_instructions=2,
        copy_cost_per_instruction=0.0,
        copy_point_error_rate=0.0,
        copy_insert_rate=0.0,
        copy_delete_rate=0.0,
        copy_duplicate_rate=0.0,
        construction_timeout_steps=64,
    )
    base.update(overrides)
    return M5Config(**base)


def _install(eng: M5Engine, slot: int, seq: list[tuple[int, int]]) -> None:
    lo = eng.units.genome_lo.to_numpy()
    hi = eng.units.genome_hi.to_numpy()
    ln = eng.units.genome_len.to_numpy()
    lo[slot, :] = 0
    hi[slot, :] = 0
    for g, (a, b) in enumerate(seq):
        lo[slot, g] = np.uint32(a)
        hi[slot, g] = np.uint32(b)
    ln[slot] = len(seq)
    eng.units.genome_lo.from_numpy(lo.astype(np.uint32, copy=False))
    eng.units.genome_hi.from_numpy(hi.astype(np.uint32, copy=False))
    eng.units.genome_len.from_numpy(ln.astype(np.int32, copy=False))


def _positions(eng: M5Engine, coords: list[tuple[float, float]]) -> None:
    x = eng.units.pos_x.to_numpy()
    y = eng.units.pos_y.to_numpy()
    for i, (xx, yy) in enumerate(coords):
        x[i], y[i] = xx, yy
    eng.units.pos_x.from_numpy(x.astype(np.float32))
    eng.units.pos_y.from_numpy(y.astype(np.float32))
    eng._rebuild_structural_indices()


def _all_free_matter_at(eng: M5Engine, ix: int, iy: int) -> None:
    m = eng.fields.free_matter.to_numpy()
    total = int(m.astype(np.int64).sum())
    m[:, :] = 0
    m[iy, ix] = total
    eng.fields.free_matter.from_numpy(m.astype(np.int32))


def test_resource_regen_matches_independent_f64_accounting():
    cfg = _cfg(n_init=0, n_max=1, total_matter_quanta=0, init_resource_frac=0.4, resource_regen=0.0125)
    eng = M5Engine(cfg, seed_ancestor_program=False)
    before_r = eng.fields.resource.to_numpy().astype(np.float64)
    target = eng.fields.target.to_numpy().astype(np.float64)
    before = stored_energy_f64(eng)
    expected = f64_resource_regen_delta(before_r, target, cfg.resource_regen)

    eng.step()
    actual = stored_energy_f64(eng) - before
    assert actual == pytest.approx(expected, abs=3e-6)
    assert matter_total_int(eng) == 0


def test_resource_uptake_is_internal_energy_transfer_not_creation():
    cfg = _cfg(uptake_scale=0.02, uptake_cap=0.02, total_matter_quanta=1)
    eng = M5Engine(cfg, seed_ancestor_program=False)
    _install(eng, 0, [encode_reaction(SRC_CONST_ONE, DST_UPTAKE_DRIVE, gain=2.0)])
    before = stored_energy_f64(eng)
    resource_before = float(eng.fields.resource.to_numpy().sum(dtype=np.float64))
    energy_before = float(eng.units.energy.to_numpy()[0])

    eng.step()

    after = stored_energy_f64(eng)
    resource_after = float(eng.fields.resource.to_numpy().sum(dtype=np.float64))
    energy_after = float(eng.units.energy.to_numpy()[0])
    assert after == pytest.approx(before, abs=3e-6)
    assert resource_before - resource_after == pytest.approx(energy_after - energy_before, abs=3e-6)


def test_active_costs_match_independent_f64_equation():
    cfg = _cfg(
        total_matter_quanta=1,
        maintenance=0.003,
        reaction_exec_cost_per_instruction=0.0007,
        state_write_cost_per_unit=0.002,
        substrate_write_scale=0.4,
        substrate_write_cost_per_unit=0.003,
        chemical_emit_scale=0.25,
        chemical_emit_cost_per_unit=0.004,
        movement_cost=0.005,
        force_scale=0.2,
        damage_base=0.006,
    )
    eng = M5Engine(cfg, seed_ancestor_program=False)
    seq = [
        encode_reaction(SRC_CONST_ONE, DST_PERSISTENT_STATE_REL, gain=0.5, dst_addr=0),
        encode_reaction(SRC_CONST_ONE, DST_SUBSTRATE_WRITE, gain=0.4),
        encode_reaction(SRC_CONST_ONE, DST_CHEMICAL_EMIT, gain=0.3, selector=0),
        encode_reaction(SRC_CONST_ONE, DST_FORCE_Y, gain=0.25),
    ]
    _install(eng, 0, seq)
    before = stored_energy_f64(eng)

    eng.step()

    after = stored_energy_f64(eng)
    x = float(eng.units.pos_x.to_numpy()[0])
    y = float(eng.units.pos_y.to_numpy()[0])
    G = cfg.grid
    ix = max(0, min(G - 1, int(np.floor(x))))
    iy = max(0, min(G - 1, int(np.floor(y))))
    expected_cost = f64_active_cost(
        maintenance=cfg.maintenance,
        genome_len=len(seq),
        exec_cost_per_instruction=cfg.reaction_exec_cost_per_instruction,
        movement_cost=cfg.movement_cost,
        vx=float(eng.units.vel_x.to_numpy()[0]),
        vy=float(eng.units.vel_y.to_numpy()[0]),
        state_write_cost=cfg.state_write_cost_per_unit,
        state_write_amount=float(eng.units.state_write_amount.to_numpy()[0]),
        substrate_write_cost=cfg.substrate_write_cost_per_unit,
        substrate_write_amount=float(eng.units.substrate_write_amount.to_numpy()[0]),
        chemical_emit_cost=cfg.chemical_emit_cost_per_unit,
        chemical_emit_amount=float(eng.units.chemical_emit_amount.to_numpy()[0]),
        contact_damage=float(eng.units.contact_damage.to_numpy()[0]),
        environment_damage=float(eng.fields.damage.to_numpy()[iy, ix]),
    )
    assert after - before == pytest.approx(-expected_cost, abs=3e-6)


def test_bond_creation_cost_and_flux_loss_have_no_hidden_source():
    cfg = _cfg(
        n_init=2,
        n_max=2,
        total_matter_quanta=2,
        bond_create_cost=0.01,
        bond_maintenance_cost=0.002,
        bond_flux_k=1.0,
        bond_flux_max=0.1,
        bond_flux_loss=0.25,
    )
    eng = M5Engine(cfg, seed_ancestor_program=False)
    _positions(eng, [(3.0, 3.0), (3.5, 3.0)])
    _install(eng, 0, [
        encode_reaction(SRC_CONST_ONE, DST_BOND_AFFINITY, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_BOND_ENERGY_POTENTIAL, gain=2.0),
    ])
    _install(eng, 1, [
        encode_reaction(SRC_CONST_ONE, DST_BOND_AFFINITY, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_BOND_ENERGY_POTENTIAL, gain=-2.0),
    ])
    before = stored_energy_f64(eng)

    eng.step()

    after = stored_energy_f64(eng)
    assert eng.bond_count_host() == 1
    # Strength clamps to 1.0. One creation costs .01 total; maintenance costs .002 total;
    # max flux .1 loses .025 at lambda=.25. Internal transfer itself contributes zero net energy.
    expected_loss = 0.01 + 0.002 + 0.025
    assert after - before == pytest.approx(-expected_loss, abs=4e-6)


def test_construction_moves_seed_energy_but_only_start_cost_is_dissipated_and_matter_is_exact():
    cfg = _cfg(
        n_init=1,
        n_max=3,
        total_matter_quanta=2,
        construction_start_cost=0.04,
        construction_min_seed_energy=0.12,
        construction_max_seed_energy=0.12,
        construction_energy_scale=0.12,
    )
    eng = M5Engine(cfg, seed_ancestor_program=False)
    _positions(eng, [(3.25, 3.25)])
    _all_free_matter_at(eng, 3, 3)
    _install(eng, 0, [
        encode_reaction(SRC_CONST_ONE, DST_BUILD_EFFORT, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_BUILD_OFFSET_X, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_TEMPLATE_WEIGHT, gain=1.0),
    ])
    before_e = stored_energy_f64(eng)
    before_m = matter_total_int(eng)

    eng.step()

    after_e = stored_energy_f64(eng)
    phase = eng.units.phase.to_numpy()
    child = int(np.flatnonzero(phase == NASCENT)[0])
    assert float(eng.units.energy.to_numpy()[child]) == pytest.approx(0.12, abs=2e-6)
    assert after_e - before_e == pytest.approx(-0.04, abs=3e-6)
    assert matter_total_int(eng) == before_m == 2


def test_copy_cost_scales_with_actual_copied_instruction_count():
    cfg = _cfg(
        n_init=1,
        n_max=3,
        total_matter_quanta=2,
        construction_start_cost=0.0,
        construction_min_seed_energy=0.05,
        construction_max_seed_energy=0.05,
        copy_bandwidth_instructions=2,
        copy_cost_per_instruction=0.007,
    )
    eng = M5Engine(cfg, seed_ancestor_program=False)
    _positions(eng, [(3.25, 3.25)])
    _all_free_matter_at(eng, 3, 3)
    _install(eng, 0, [
        encode_reaction(SRC_CONST_ONE, DST_BUILD_EFFORT, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_BUILD_OFFSET_X, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_TEMPLATE_WEIGHT, gain=1.0),
    ])
    eng.step()  # create nascent; no same-step copying
    child = int(np.flatnonzero(eng.units.phase.to_numpy() == NASCENT)[0])
    before = stored_energy_f64(eng)
    progress_before = int(eng.units.copy_progress.to_numpy()[child])

    eng.step()

    after = stored_energy_f64(eng)
    progress_after = int(eng.units.copy_progress.to_numpy()[child])
    copied = progress_after - progress_before
    assert copied == 2
    assert after - before == pytest.approx(-cfg.copy_cost_per_instruction * copied, abs=3e-6)


def test_builder_death_aborts_nascent_dissipates_reserved_energy_and_returns_matter():
    cfg = _cfg(
        n_init=1,
        n_max=3,
        total_matter_quanta=2,
        construction_start_cost=0.0,
        construction_min_seed_energy=0.15,
        construction_max_seed_energy=0.15,
    )
    eng = M5Engine(cfg, seed_ancestor_program=False)
    _positions(eng, [(3.25, 3.25)])
    _all_free_matter_at(eng, 3, 3)
    _install(eng, 0, [
        encode_reaction(SRC_CONST_ONE, DST_BUILD_EFFORT, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_BUILD_OFFSET_X, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_TEMPLATE_WEIGHT, gain=1.0),
    ])
    eng.step()
    assert NASCENT in eng.units.phase.to_numpy()
    e = eng.units.energy.to_numpy()
    e[0] = 0.0
    eng.units.energy.from_numpy(e.astype(np.float32))
    before = stored_energy_f64(eng)
    before_m = matter_total_int(eng)
    nascent_energy = float(e[eng.units.phase.to_numpy() == NASCENT].sum(dtype=np.float64))

    eng.step()

    after = stored_energy_f64(eng)
    assert after - before == pytest.approx(-nascent_energy, abs=3e-6)
    assert matter_total_int(eng) == before_m == 2
    assert eng.phase_counts() == (3, 0, 0)
