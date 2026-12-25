"""M6 material-ecology foundation gates.

These tests cover the frozen state model / codec / mutation supply only. They are not
claims that ecological phenomena have emerged.
"""
from __future__ import annotations

import numpy as np
import pytest


ti = pytest.importorskip("taichi")

from alife.gpu.m6_config import M6Config
from alife.gpu.m6_fields import M6Fields
from alife.gpu.m6_mutation import neutral_channel_reachability_audit, valid_random_reaction
from alife.gpu.m6_reaction import (
    CONNECTED_DEST_COUNT,
    CONNECTED_SOURCE_COUNT,
    channel_pair_distance,
    decode_reaction_v3,
    encode_reaction_v3,
    remap_destination,
    remap_source,
)
from alife.gpu.m6_units import EMPTY, STRUCTURE, M6Units
from tests.gpu.m6_rng_probe_kernels import legacy_hash_probe, m6_hash_probe


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime_per_test():
    ti.reset()
    ti.init(arch=ti.vulkan)
    yield


def _cfg(**overrides) -> M6Config:
    base = dict(
        seed=9601,
        grid=8,
        n_init=2,
        n_max=8,
        max_junctions=16,
        genome_max_instructions=32,
        signal_channels=2,
        material_scale=1000,
        total_material_mass=5.0,
        init_body_mass=1.0,
        construction_seed_cap_mass=0.08,
    )
    base.update(overrides)
    return M6Config(**base)


def test_m6_config_has_no_legacy_single_particle_genetic_axes():
    cfg = _cfg()
    for name in ("w", "u", "theta", "sigma", "unit_radius", "total_matter_quanta"):
        assert not hasattr(cfg, name)
    assert cfg.material_states == 4
    assert cfg.copy_channel_remap_rate == pytest.approx(0.010)
    assert cfg.copy_insert_rate == pytest.approx(0.025)
    assert cfg.copy_delete_rate == pytest.approx(0.035)
    assert cfg.copy_duplicate_rate == pytest.approx(0.004)


def test_reaction_v3_codec_roundtrip_and_channel_remap_preserves_other_fields():
    lo, hi = encode_reaction_v3(
        25,
        21,
        gain=-3.25,
        bias=1.5,
        src_addr=-17,
        dst_addr=31,
        selector=203,
        reserved=77,
    )
    w = decode_reaction_v3(lo, hi)
    assert (w.src, w.dst) == (25, 21)
    assert w.gain == pytest.approx(-3.25)
    assert w.bias == pytest.approx(1.5)
    assert (w.src_addr, w.dst_addr, w.selector, w.reserved) == (-17, 31, 203, 77)

    lo2 = remap_source(lo, 3)
    w2 = decode_reaction_v3(lo2, hi)
    assert w2.src == 3 and w2.dst == 21
    assert (w2.gain, w2.bias, w2.src_addr, w2.dst_addr, w2.selector, w2.reserved) == (
        w.gain,
        w.bias,
        w.src_addr,
        w.dst_addr,
        w.selector,
        w.reserved,
    )
    lo3 = remap_destination(lo2, 4)
    w3 = decode_reaction_v3(lo3, hi)
    assert (w3.src, w3.dst) == (3, 4)


def test_channel_remap_graph_has_diameter_two_over_all_572_pairs():
    max_distance = 0
    for s0 in range(CONNECTED_SOURCE_COUNT):
        for d0 in range(CONNECTED_DEST_COUNT):
            for s1 in range(CONNECTED_SOURCE_COUNT):
                for d1 in range(CONNECTED_DEST_COUNT):
                    max_distance = max(max_distance, channel_pair_distance(s0, d0, s1, d1))
    assert max_distance == 2


def test_valid_random_insertion_is_connected_and_nonzero_without_direction_bias_requirement():
    rng = np.random.default_rng(9602)
    gains = []
    for _ in range(4000):
        lo, hi = valid_random_reaction(rng)
        w = decode_reaction_v3(lo, hi)
        assert 0 <= w.src < CONNECTED_SOURCE_COUNT
        assert 0 <= w.dst < CONNECTED_DEST_COUNT
        assert w.gain != 0.0
        gains.append(w.gain)
    # Not a statistical science result; just catch a broken one-sided generator.
    assert any(g > 0 for g in gains)
    assert any(g < 0 for g in gains)


def test_frozen_10k_neutral_mutation_supply_reaches_all_sources_and_destinations():
    audit = neutral_channel_reachability_audit(_cfg(), offspring=10_000, base_len=8, seed=6102026)
    assert audit["source_coverage"] == CONNECTED_SOURCE_COUNT
    assert audit["destination_coverage"] == CONNECTED_DEST_COUNT
    # These are not tuning targets, only guards that the field-remap path actually executed.
    assert audit["source_remaps"] > 250
    assert audit["destination_remaps"] > 250
    assert audit["insertions"] > 150


def test_initial_fixed_point_material_ledger_is_exact_and_body_size_comes_from_mass():
    cfg = _cfg()
    units = M6Units(cfg)
    fields = M6Fields(cfg)

    assert units.phase_counts_host() == (6, 2)
    body_micro = units.material_micro_in_units_host()
    free_micro = fields.free_material_micro_host()
    assert body_micro + free_micro == cfg.total_material_micro() == 5000
    assert body_micro == 2 * cfg.mass_to_micro(cfg.init_body_mass)

    radii = units.body_radius_host()
    assert radii[0] == pytest.approx(cfg.base_radius)
    assert radii[1] == pytest.approx(cfg.base_radius)
    assert np.all(radii[2:] == 0.0)

    # Doubling one body's exact material increases radius by sqrt(2), not by a phenotype knob.
    material = units.material.to_numpy()
    material[0, cfg.initial_body_state] *= 2
    units.material.from_numpy(material)
    assert units.body_radius_host()[0] == pytest.approx(cfg.base_radius * np.sqrt(2.0), rel=1e-6)


def test_runtime_phase_is_only_empty_or_material_structure():
    cfg = _cfg(n_init=1, total_material_mass=2.0)
    units = M6Units(cfg)
    before = units.material_micro_in_units_host()
    assert set(np.unique(units.phase.to_numpy()).tolist()) <= {EMPTY, STRUCTURE}
    assert units.phase_counts_host() == (7, 1)
    assert units.material_micro_in_units_host() == before
    assert units.body_mass_host()[0] == pytest.approx(cfg.init_body_mass)
    assert units.body_radius_host()[0] > 0.0
    assert EMPTY == 0 and STRUCTURE == 1


def test_e11_64bit_counter_rng_preserves_old_stream_then_mixes_high_words():
    seed=9607; step=123456; pid=7654321; channel=77
    old=int(legacy_hash_probe(seed,step,pid,channel))
    assert int(m6_hash_probe(seed,step,pid,channel))==old
    assert int(m6_hash_probe(seed,step,(1<<32)+pid,channel))!=old
    assert int(m6_hash_probe(seed,(1<<32)+step,pid,channel))!=old
