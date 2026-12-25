"""M5 checkpoint exact-resume tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.m5_checkpoint import load_checkpoint, save_checkpoint, state_digest
from alife.gpu.m5_config import M5Config
from alife.gpu.m5_engine import M5Engine
from alife.gpu.m5_reaction import (
    SRC_CONST_ONE,
    DST_BOND_AFFINITY,
    DST_BUILD_EFFORT,
    DST_BUILD_OFFSET_X,
    DST_SURFACE_SIGNAL,
    DST_TEMPLATE_WEIGHT,
    encode_reaction,
)
from alife.gpu.m5_units import NASCENT


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime():
    ti.reset()
    ti.init(arch=ti.vulkan)
    yield


def _cfg() -> M5Config:
    return M5Config(
        seed=8107,
        grid=16,
        n_init=2,
        n_max=4,
        max_bonds=8,
        genome_max_instructions=16,
        chemical_channels=2,
        total_matter_quanta=3,
        init_energy=1.0,
        resource_base=1.0,
        resource_patch=0.0,
        resource_regen=0.0,
        uptake_cap=0.0,
        uptake_scale=0.0,
        chemical_diffusion=0.0,
        chemical_decay=1.0,
        damage_base=0.0,
        damage_patch=0.0,
        maintenance=0.0,
        reaction_exec_cost_per_instruction=0.0,
        movement_cost=0.0,
        force_scale=0.0,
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
        bond_flux_k=0.0,
        construction_radius=1.0,
        construction_threshold=0.5,
        construction_start_cost=0.05,
        construction_energy_scale=0.10,
        construction_min_seed_energy=0.10,
        construction_max_seed_energy=0.10,
        copy_bandwidth_instructions=1,
        copy_cost_per_instruction=0.01,
        copy_point_error_rate=0.0,
        copy_insert_rate=0.0,
        copy_delete_rate=0.0,
        copy_duplicate_rate=0.0,
        construction_timeout_steps=64,
    )


def _prepare(eng: M5Engine) -> None:
    x = eng.units.pos_x.to_numpy()
    y = eng.units.pos_y.to_numpy()
    x[:2] = np.asarray([5.0, 5.5], dtype=np.float32)
    y[:2] = np.asarray([5.0, 5.0], dtype=np.float32)
    eng.units.pos_x.from_numpy(x)
    eng.units.pos_y.from_numpy(y)

    seq = [
        encode_reaction(SRC_CONST_ONE, DST_BOND_AFFINITY, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_SURFACE_SIGNAL, gain=0.75),
        encode_reaction(SRC_CONST_ONE, DST_BUILD_EFFORT, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_BUILD_OFFSET_X, gain=2.0),
        encode_reaction(SRC_CONST_ONE, DST_TEMPLATE_WEIGHT, gain=1.0),
    ]
    lo = eng.units.genome_lo.to_numpy()
    hi = eng.units.genome_hi.to_numpy()
    lengths = eng.units.genome_len.to_numpy()
    for p in range(2):
        for g, (wlo, whi) in enumerate(seq):
            lo[p, g] = np.uint32(wlo)
            hi[p, g] = np.uint32(whi)
        lengths[p] = len(seq)
    eng.units.genome_lo.from_numpy(lo)
    eng.units.genome_hi.from_numpy(hi)
    eng.units.genome_len.from_numpy(lengths.astype(np.int32))

    matter = eng.fields.free_matter.to_numpy()
    total = int(matter.astype(np.int64).sum())
    matter[:, :] = 0
    matter[5, 5] = total
    eng.fields.free_matter.from_numpy(matter.astype(np.int32))
    eng._rebuild_structural_indices()


def test_m5_checkpoint_resume_is_bitwise_exact_with_bond_and_nascent(tmp_path: Path):
    cfg = _cfg()
    continuous = M5Engine(cfg, seed_ancestor_program=False)
    split = M5Engine(cfg, seed_ancestor_program=False)
    _prepare(continuous)
    _prepare(split)

    continuous.step()
    split.step()
    assert split.bond_count_host() == 1
    assert NASCENT in split.units.phase.to_numpy()

    # Explicitly make both previous-step physical inputs nonzero at the checkpoint boundary.
    for eng in (continuous, split):
        sig = eng.units.surface_signal.to_numpy()
        flow = eng.units.last_bond_net_flow.to_numpy()
        sig[:2] = np.asarray([0.25, -0.5], dtype=np.float32)
        flow[:2] = np.asarray([-0.03, 0.02], dtype=np.float32)
        eng.units.surface_signal.from_numpy(sig)
        eng.units.last_bond_net_flow.from_numpy(flow)

    save_checkpoint(split, tmp_path)
    restored = load_checkpoint(tmp_path / "m5_checkpoint_000000000001.json")
    assert state_digest(restored) == state_digest(split)

    for _ in range(5):
        continuous.step()
        restored.step()

    assert state_digest(restored) == state_digest(continuous)
    assert restored.matter_total_host() == continuous.matter_total_host() == cfg.total_matter_quanta


def test_m5_checkpoint_roundtrip_preserves_capacity_counters_and_chemical_pingpong(tmp_path: Path):
    eng = M5Engine(_cfg(), seed_ancestor_program=False)
    _prepare(eng)
    eng.unit_capacity_blocked[0] = 7
    eng.genome_capacity_blocked[0] = 11
    eng.bond_capacity_blocked[0] = 13
    eng.fields.chemical_is_a = False
    eng.fields.chemical_a.fill(0.125)
    eng.fields.chemical_b.fill(-0.25)

    save_checkpoint(eng, tmp_path)
    restored = load_checkpoint(tmp_path / "m5_checkpoint_000000000000.json")

    assert state_digest(restored) == state_digest(eng)
    assert restored.capacity_counters_host() == {"unit": 7, "genome": 11, "bond": 13}
    assert restored.fields.chemical_is_a is False


def test_m5_checkpoint_rejects_corrupted_state_file(tmp_path: Path):
    eng = M5Engine(_cfg(), seed_ancestor_program=False)
    save_checkpoint(eng, tmp_path)
    state_path = tmp_path / "m5_checkpoint_000000000000.npz"
    with open(state_path, "ab") as fh:
        fh.write(b"corruption")

    with pytest.raises(IOError, match="SHA256"):
        load_checkpoint(tmp_path / "m5_checkpoint_000000000000.json")


def test_m5_loader_explicitly_rejects_legacy_m4_checkpoint_metadata(tmp_path: Path):
    # Legacy M1-M4 checkpoint metadata has no M5 engine identity. M5 must never silently
    # reinterpret old particle/division physics as universal-composition physics.
    meta_path = tmp_path / "checkpoint_000000000010.json"
    meta_path.write_text(
        '{"format_version":4,"step":10,"config":{},"state_file":"legacy.npz",'
        '"state_sha256":"unused","marker_is_a":true}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="不是 M5 checkpoint"):
        load_checkpoint(meta_path)
