"""M5 universal-composition core mechanism gates.

These are mechanism tests, not evolutionary-result experiments. They construct minimal physical
states to prove conservation, causality and the absence of legacy single-particle privileges.
"""
from __future__ import annotations

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.m5_config import M5Config
from alife.gpu.m5_engine import M5Engine
from alife.gpu import m5_construction_kernels as buildk
from alife.gpu.m5_reaction import (
    SRC_CONST_ONE,
    SRC_PERSISTENT_STATE_REL,
    DST_BOND_AFFINITY,
    DST_BOND_ENERGY_POTENTIAL,
    DST_BUILD_EFFORT,
    DST_BUILD_OFFSET_X,
    DST_FORCE_X,
    DST_PERSISTENT_STATE_REL,
    DST_TEMPLATE_WEIGHT,
    decode_reaction,
    encode_reaction,
)
from alife.gpu.m5_units import ACTIVE, EMPTY, NASCENT


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime_per_m5_test():
    """M5 has many more GPU fields than the legacy engine.

    Production long-run/multiworld already uses one world per process. Unit tests instead create
    many short-lived worlds in one pytest process; Taichi field trees are runtime-owned and do not
    follow Python GC lifetime. Reset before each mechanism test so the test harness matches the
    production process boundary instead of accumulating unrelated worlds in one Vulkan runtime.
    """
    ti.reset()
    ti.init(arch=ti.vulkan)
    yield


def _cfg(**overrides) -> M5Config:
    base = dict(
        seed=7501,
        grid=16,
        n_init=1,
        n_max=4,
        max_bonds=8,
        genome_max_instructions=16,
        chemical_channels=2,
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
        substrate_write_cost_per_unit=0.0,
        movement_cost=0.0,
        force_scale=0.0,
        v_max=1.0,
        noise=0.0,
        unit_radius=0.30,
        contact_radius=0.20,
        repulsion_k=0.0,
        contact_damage_k=0.0,
        bond_radius=1.0,
        bond_rest_length=0.75,
        bond_spring_k=0.0,
        bond_break_distance=2.0,
        bond_create_cost=0.0,
        bond_maintenance_cost=0.0,
        bond_flux_k=1.0,
        bond_flux_max=0.1,
        bond_flux_loss=0.25,
        construction_radius=1.0,
        construction_threshold=0.5,
        construction_start_cost=0.05,
        construction_energy_scale=0.10,
        construction_min_seed_energy=0.10,
        construction_max_seed_energy=0.10,
        copy_bandwidth_instructions=1,
        copy_cost_per_instruction=0.02,
        copy_point_error_rate=0.0,
        copy_insert_rate=0.0,
        copy_delete_rate=0.0,
        copy_duplicate_rate=0.0,
        construction_timeout_steps=64,
    )
    base.update(overrides)
    return M5Config(**base)


def _set_positions(engine: M5Engine, coords: list[tuple[float, float]]) -> None:
    x = engine.units.pos_x.to_numpy()
    y = engine.units.pos_y.to_numpy()
    for i, (xx, yy) in enumerate(coords):
        x[i] = xx
        y[i] = yy
    engine.units.pos_x.from_numpy(x.astype(np.float32))
    engine.units.pos_y.from_numpy(y.astype(np.float32))


def _set_energy(engine: M5Engine, values: list[float]) -> None:
    e = engine.units.energy.to_numpy()
    for i, value in enumerate(values):
        e[i] = value
    engine.units.energy.from_numpy(e.astype(np.float32))


def _install_genome(engine: M5Engine, slot: int, seq: list[tuple[int, int]]) -> None:
    lo = engine.units.genome_lo.to_numpy()
    hi = engine.units.genome_hi.to_numpy()
    lengths = engine.units.genome_len.to_numpy()
    lo[slot, :] = 0
    hi[slot, :] = 0
    for g, (wlo, whi) in enumerate(seq):
        lo[slot, g] = np.uint32(wlo)
        hi[slot, g] = np.uint32(whi)
    lengths[slot] = len(seq)
    engine.units.genome_lo.from_numpy(lo.astype(np.uint32, copy=False))
    engine.units.genome_hi.from_numpy(hi.astype(np.uint32, copy=False))
    engine.units.genome_len.from_numpy(lengths.astype(np.int32, copy=False))


def _put_all_free_matter_at(engine: M5Engine, ix: int, iy: int) -> None:
    matter = engine.fields.free_matter.to_numpy()
    total = int(matter.astype(np.int64).sum())
    matter[:, :] = 0
    matter[iy, ix] = total
    engine.fields.free_matter.from_numpy(matter.astype(np.int32, copy=False))


def _build_genome() -> list[tuple[int, int]]:
    return [
        encode_reaction(SRC_CONST_ONE, DST_BUILD_EFFORT, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_BUILD_OFFSET_X, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_TEMPLATE_WEIGHT, gain=1.0),
    ]


def test_m5_config_has_no_legacy_heritable_axes_and_structural_rates_form_distribution():
    cfg = _cfg()
    for forbidden in ("theta", "w", "u", "sigma", "marker_mut_prob", "division_cost"):
        assert not hasattr(cfg, forbidden), forbidden
    with pytest.raises(ValueError):
        _cfg(copy_insert_rate=0.5, copy_delete_rate=0.4, copy_duplicate_rate=0.2)


def test_reaction_v2_codec_preserves_full_low_level_fields():
    lo, hi = encode_reaction(
        18,
        1,
        gain=-3.25,
        bias=1.5,
        src_addr=-37,
        dst_addr=91,
        selector=203,
        reserved=17,
    )
    w = decode_reaction(lo, hi)
    assert w.src == 18
    assert w.dst == 1
    assert w.gain == pytest.approx(-3.25)
    assert w.bias == pytest.approx(1.5)
    assert w.src_addr == -37
    assert w.dst_addr == 91
    assert w.selector == 203
    assert w.reserved == 17


def test_integer_matter_ledger_is_exact_through_empty_world_step_and_death():
    cfg = _cfg(total_matter_quanta=1, n_max=2)
    eng = M5Engine(cfg, seed_ancestor_program=False)
    assert eng.matter_total_host() == 1
    assert eng.phase_counts() == (1, 1, 0)

    _set_energy(eng, [0.0])
    eng.step()

    assert eng.phase_counts() == (2, 0, 0)
    assert eng.matter_total_host() == 1
    assert int(eng.fields.free_matter.to_numpy().sum()) == 1


def test_construction_reserves_matter_then_copies_only_at_finite_bandwidth():
    cfg = _cfg(copy_bandwidth_instructions=1)
    eng = M5Engine(cfg, seed_ancestor_program=False)
    _set_positions(eng, [(5.25, 5.25)])
    _set_energy(eng, [1.0])
    _install_genome(eng, 0, _build_genome())
    _put_all_free_matter_at(eng, 5, 5)

    eng.step()  # construction starts, but no instruction is copied in the same step
    phase = eng.units.phase.to_numpy()
    child = int(np.flatnonzero(phase == NASCENT)[0])
    assert eng.phase_counts() == (2, 1, 1)
    assert eng.matter_total_host() == 2
    assert int(eng.fields.free_matter.to_numpy().sum()) == 0
    assert int(eng.units.copy_progress.to_numpy()[child]) == 0
    assert int(eng.units.copy_target_len.to_numpy()[child]) == 3
    assert int(eng.units.genome_len.to_numpy()[child]) == 0

    eng.step()
    assert int(eng.units.copy_progress.to_numpy()[child]) == 1
    assert int(eng.units.phase.to_numpy()[child]) == NASCENT
    eng.step()
    assert int(eng.units.copy_progress.to_numpy()[child]) == 2
    assert int(eng.units.phase.to_numpy()[child]) == NASCENT
    eng.step()
    assert int(eng.units.phase.to_numpy()[child]) == ACTIVE
    assert int(eng.units.genome_len.to_numpy()[child]) == 3
    assert int(eng.units.age.to_numpy()[child]) == 0
    assert eng.matter_total_host() == 2


def test_partial_copy_progress_charges_each_instruction_once_without_repeating_work():
    cfg = _cfg(copy_bandwidth_instructions=3, copy_cost_per_instruction=0.02)
    eng = M5Engine(cfg, seed_ancestor_program=False)
    _set_positions(eng, [(5.25, 5.25)])
    _set_energy(eng, [1.0])
    _install_genome(eng, 0, _build_genome())
    _put_all_free_matter_at(eng, 5, 5)
    eng.step()

    child = int(np.flatnonzero(eng.units.phase.to_numpy() == NASCENT)[0])
    _set_energy(eng, [0.025, float(eng.units.energy.to_numpy()[child])])
    eng.step()
    assert int(eng.units.copy_progress.to_numpy()[child]) == 1
    assert float(eng.units.energy.to_numpy()[0]) == pytest.approx(0.005, abs=2e-6)

    _set_energy(eng, [0.025, float(eng.units.energy.to_numpy()[child])])
    eng.step()
    assert int(eng.units.copy_progress.to_numpy()[child]) == 2
    assert float(eng.units.energy.to_numpy()[0]) == pytest.approx(0.005, abs=2e-6)


def test_bond_flux_is_local_conservative_except_declared_loss():
    cfg = _cfg(n_init=2, n_max=2, total_matter_quanta=2, bond_flux_loss=0.25)
    eng = M5Engine(cfg, seed_ancestor_program=False)
    _set_positions(eng, [(5.0, 5.0), (5.5, 5.0)])
    _set_energy(eng, [0.5, 0.5])

    affinity = encode_reaction(SRC_CONST_ONE, DST_BOND_AFFINITY, gain=2.0)
    positive = encode_reaction(SRC_CONST_ONE, DST_BOND_ENERGY_POTENTIAL, gain=2.0)
    negative = encode_reaction(SRC_CONST_ONE, DST_BOND_ENERGY_POTENTIAL, gain=-2.0)
    _install_genome(eng, 0, [affinity, positive])
    _install_genome(eng, 1, [affinity, negative])

    eng.step()

    assert eng.bond_count_host() == 1
    e = eng.units.energy.to_numpy()
    # raw potential difference is above flux_max, so 0.1 leaves unit 0, 0.075 reaches unit 1.
    assert float(e[0]) == pytest.approx(0.4, abs=2e-6)
    assert float(e[1]) == pytest.approx(0.575, abs=2e-6)
    assert float(e[0] + e[1]) == pytest.approx(0.975, abs=3e-6)
    assert float(eng.bonds.last_flow.to_numpy()[eng.bonds.alive.to_numpy().astype(bool)][0]) == pytest.approx(
        0.1, abs=2e-6
    )


def test_persistent_state_is_read_old_write_next_not_same_step_future_value():
    cfg = _cfg(n_max=1, total_matter_quanta=1)
    eng = M5Engine(cfg, seed_ancestor_program=False)
    write_state = encode_reaction(SRC_CONST_ONE, DST_PERSISTENT_STATE_REL, gain=1.0, dst_addr=0)
    read_state = encode_reaction(SRC_PERSISTENT_STATE_REL, DST_FORCE_X, gain=1.0, src_addr=-1)
    _install_genome(eng, 0, [write_state, read_state])

    eng.step()
    first_force = float(eng.units.force_x.to_numpy()[0])
    state_after_first = float(eng.units.state.to_numpy()[0, 0])
    assert first_force == pytest.approx(0.0, abs=1e-8)
    assert state_after_first == pytest.approx(np.tanh(1.0), abs=2e-6)

    eng.step()
    second_force = float(eng.units.force_x.to_numpy()[0])
    assert second_force == pytest.approx(np.tanh(state_after_first), abs=2e-6)
    assert second_force > 0.5


def test_builder_death_aborts_incomplete_construction_and_returns_both_matter_quanta():
    cfg = _cfg(copy_bandwidth_instructions=1, copy_cost_per_instruction=0.02)
    eng = M5Engine(cfg, seed_ancestor_program=False)
    _set_positions(eng, [(5.25, 5.25)])
    _set_energy(eng, [1.0])
    _install_genome(eng, 0, _build_genome())
    _put_all_free_matter_at(eng, 5, 5)
    eng.step()

    assert eng.phase_counts() == (2, 1, 1)
    _set_energy(eng, [0.0])
    eng.step()

    assert eng.phase_counts() == (4, 0, 0)
    assert eng.matter_total_host() == 2
    assert int(eng.fields.free_matter.to_numpy().sum()) == 2
    assert np.all(eng.units.energy.to_numpy() == 0.0)


def _hash01_ref(seed: int, step: int, pid: int, channel: int) -> float:
    mask = 0xFFFFFFFF
    h = (
        (seed & mask)
        ^ (((step & mask) * 2654435769) & mask)
        ^ (((pid & mask) * 2246822519) & mask)
        ^ (((channel & mask) * 3266489917) & mask)
    ) & mask
    h ^= h >> 16
    h = (h * 2246822519) & mask
    h ^= h >> 13
    h = (h * 3266489917) & mask
    h ^= h >> 16
    return (((h & mask) >> 8) + 0.5) / 16777216.0


def test_multitemplate_copy_can_mix_two_bonded_local_sources_instruction_by_instruction():
    cfg = _cfg(
        n_init=2,
        n_max=3,
        total_matter_quanta=3,
        genome_max_instructions=8,
        copy_bandwidth_instructions=8,
        copy_cost_per_instruction=0.0,
    )
    eng = M5Engine(cfg, seed_ancestor_program=False)
    _set_positions(eng, [(5.0, 5.0), (5.5, 5.0)])

    # Two distinguishable hereditary templates with the same length.
    lo = eng.units.genome_lo.to_numpy()
    hi = eng.units.genome_hi.to_numpy()
    lengths = eng.units.genome_len.to_numpy()
    for g in range(8):
        lo[0, g] = np.uint32(0x11110000 + g)
        hi[0, g] = np.uint32(0xAAAA0000 + g)
        lo[1, g] = np.uint32(0x22220000 + g)
        hi[1, g] = np.uint32(0xBBBB0000 + g)
    lengths[0] = lengths[1] = 8
    eng.units.genome_lo.from_numpy(lo)
    eng.units.genome_hi.from_numpy(hi)
    eng.units.genome_len.from_numpy(lengths.astype(np.int32))

    # One physical bond makes slot 1 a legal local template for builder slot 0.
    alive = eng.bonds.alive.to_numpy()
    a = eng.bonds.a.to_numpy()
    b = eng.bonds.b.to_numpy()
    strength = eng.bonds.strength.to_numpy()
    rest = eng.bonds.rest_length.to_numpy()
    alive[0] = 1
    a[0], b[0] = 0, 1
    strength[0], rest[0] = 1.0, 0.5
    eng.bonds.alive.from_numpy(alive.astype(np.int32))
    eng.bonds.a.from_numpy(a.astype(np.int32))
    eng.bonds.b.from_numpy(b.astype(np.int32))
    eng.bonds.strength.from_numpy(strength.astype(np.float32))
    eng.bonds.rest_length.from_numpy(rest.astype(np.float32))
    eng._rebuild_bonds()

    weights = eng.units.template_weight.to_numpy()
    weights[0] = weights[1] = 1.0
    eng.units.template_weight.from_numpy(weights.astype(np.float32))

    phase = eng.units.phase.to_numpy()
    phase[2] = NASCENT
    eng.units.phase.from_numpy(phase.astype(np.int32))
    pids = eng.units.pid.to_numpy()
    pids[2] = 2
    eng.units.pid.from_numpy(pids.astype(np.int32))
    eng.units.builder_slot[2] = 0
    eng.units.builder_pid[2] = int(pids[0])
    eng.units.copy_progress[2] = 0
    eng.units.copy_target_len[2] = 8
    eng.units.copy_base_len[2] = 8
    eng.units.copy_struct_kind[2] = 0

    buildk.progress_nascent_copy_serial(
        eng.units.phase, eng.units.energy, eng.units.pid,
        eng.units.genome_len, eng.units.genome_lo, eng.units.genome_hi,
        eng.units.state, eng.units.scratch,
        eng.units.template_weight, eng.bonds.strength,
        eng.bonds.offset, eng.bonds.adj_edge, eng.bonds.adj_other,
        eng.units.builder_slot, eng.units.builder_pid,
        eng.units.copy_progress, eng.units.copy_target_len, eng.units.copy_base_len,
        eng.units.copy_struct_kind, eng.units.copy_struct_pos,
        eng.units.copy_dup_src, eng.units.copy_dup_len,
        eng.units.N, eng.units.L, 8, int(cfg.seed), 0, 0.0, 0.0,
    )

    child_lo = eng.units.genome_lo.to_numpy()[2, :8]
    child_hi = eng.units.genome_hi.to_numpy()[2, :8]
    expected_sources = [0 if _hash01_ref(cfg.seed, 0, 2, 6000 + g) < 0.5 else 1 for g in range(8)]
    assert 0 in expected_sources and 1 in expected_sources
    for g, src in enumerate(expected_sources):
        assert int(child_lo[g]) == int(lo[src, g])
        assert int(child_hi[g]) == int(hi[src, g])
    assert int(eng.units.phase.to_numpy()[2]) == ACTIVE
    assert int(eng.units.genome_len.to_numpy()[2]) == 8


def _m5_persistent_snapshot(eng: M5Engine) -> dict[str, np.ndarray | int]:
    return {
        "t": int(eng.t),
        "phase": eng.units.phase.to_numpy(),
        "x": eng.units.pos_x.to_numpy(),
        "y": eng.units.pos_y.to_numpy(),
        "vx": eng.units.vel_x.to_numpy(),
        "vy": eng.units.vel_y.to_numpy(),
        "energy": eng.units.energy.to_numpy(),
        "pid": eng.units.pid.to_numpy(),
        "genome_len": eng.units.genome_len.to_numpy(),
        "genome_lo": eng.units.genome_lo.to_numpy(),
        "genome_hi": eng.units.genome_hi.to_numpy(),
        "state": eng.units.state.to_numpy(),
        "builder": eng.units.builder_slot.to_numpy(),
        "copy_progress": eng.units.copy_progress.to_numpy(),
        "free_matter": eng.fields.free_matter.to_numpy(),
        "resource": eng.fields.resource.to_numpy(),
        "substrate": eng.fields.persistent_substrate.to_numpy(),
        "bond_alive": eng.bonds.alive.to_numpy(),
        "bond_a": eng.bonds.a.to_numpy(),
        "bond_b": eng.bonds.b.to_numpy(),
        "bond_strength": eng.bonds.strength.to_numpy(),
        "pid_counter": eng.pid_counter.to_numpy(),
    }


def test_same_seed_complete_m5_step_is_bitwise_deterministic():
    cfg = _cfg(
        seed=7599,
        n_init=1,
        n_max=3,
        total_matter_quanta=2,
        noise=0.01,
        copy_point_error_rate=0.2,
        copy_insert_rate=0.1,
        copy_delete_rate=0.1,
        copy_duplicate_rate=0.1,
    )
    a = M5Engine(cfg, seed_ancestor_program=False)
    b = M5Engine(cfg, seed_ancestor_program=False)
    for eng in (a, b):
        _set_positions(eng, [(5.25, 5.25)])
        _set_energy(eng, [1.0])
        _install_genome(eng, 0, _build_genome())
        _put_all_free_matter_at(eng, 5, 5)

    for _ in range(6):
        a.step()
        b.step()

    sa = _m5_persistent_snapshot(a)
    sb = _m5_persistent_snapshot(b)
    assert sa.keys() == sb.keys()
    for key in sa:
        va, vb = sa[key], sb[key]
        if isinstance(va, np.ndarray):
            assert np.array_equal(va, vb), key
        else:
            assert va == vb, key
