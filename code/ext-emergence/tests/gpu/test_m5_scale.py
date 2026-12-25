"""Pre-result executable contract for the frozen M5 scale protocol."""
from __future__ import annotations

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

from alife.gpu.m5_config import M5Config
from alife.gpu.m5_engine import M5Engine
from alife.gpu.m5_scale import (
    BASE_COSTS,
    BASE_MUTATION,
    COST_MULTIPLIERS,
    FIXED,
    MUTATION_MULTIPLIERS,
    SCREEN_STEPS,
    VALIDATION_STEPS,
    build_config,
    regime_id,
    run_regime,
    sample_world,
    screen_all,
)
import alife.gpu.m5_scale as m5_scale


@pytest.fixture(autouse=True)
def _fresh_vulkan_runtime():
    ti.reset(); ti.init(arch=ti.vulkan)
    yield


def test_frozen_protocol_has_exact_nine_regimes_and_names():
    got = [regime_id(c, m) for c in COST_MULTIPLIERS for m in MUTATION_MULTIPLIERS]
    assert got == [
        "c025_m05", "c025_m10", "c025_m20",
        "c100_m05", "c100_m10", "c100_m20",
        "c400_m05", "c400_m10", "c400_m20",
    ]


def test_build_config_scales_only_registered_costs_and_mutations_and_records_steps():
    cfg = build_config(4.0, 2.0, 7, steps=VALIDATION_STEPS)
    assert cfg.seed == 7
    assert cfg.steps == VALIDATION_STEPS
    for name, base in BASE_COSTS.items():
        assert getattr(cfg, name) == pytest.approx(base * 4.0)
    for name, base in BASE_MUTATION.items():
        assert getattr(cfg, name) == pytest.approx(base * 2.0)
    for name, value in FIXED.items():
        assert getattr(cfg, name) == value

    screen = build_config(0.25, 0.5, 0, steps=SCREEN_STEPS)
    assert screen.steps == 2000
    assert screen.maintenance == FIXED["maintenance"]
    assert screen.bond_flux_loss == FIXED["bond_flux_loss"]
    assert screen.construction_min_seed_energy == FIXED["construction_min_seed_energy"]


def _tiny_cfg() -> M5Config:
    return M5Config(
        seed=9801, grid=12, steps=3, n_init=4, n_max=12, max_bonds=32,
        genome_max_instructions=16, chemical_channels=1, total_matter_quanta=8,
        init_energy=1.0, resource_base=1.0, resource_patch=0.0, resource_regen=0.0,
        uptake_cap=0.0, uptake_scale=0.0, chemical_diffusion=0.0, chemical_decay=1.0,
        damage_base=0.0, damage_patch=0.0, maintenance=0.0,
        reaction_exec_cost_per_instruction=0.0, state_write_cost_per_unit=0.0,
        substrate_write_cost_per_unit=0.0, chemical_emit_cost_per_unit=0.0,
        movement_cost=0.0, force_scale=0.0, noise=0.0,
        unit_radius=0.2, contact_radius=0.2, repulsion_k=0.0, contact_damage_k=0.0,
        bond_radius=0.8, bond_rest_length=0.6, bond_spring_k=0.0, bond_break_distance=1.5,
        bond_create_cost=0.0, bond_maintenance_cost=0.0, bond_flux_k=0.0,
        construction_radius=1.0, construction_threshold=0.5,
        construction_start_cost=0.0, construction_energy_scale=0.05,
        construction_min_seed_energy=0.05, construction_max_seed_energy=0.05,
        copy_bandwidth_instructions=16, copy_cost_per_instruction=0.0,
        copy_point_error_rate=0.0, copy_insert_rate=0.0, copy_delete_rate=0.0,
        copy_duplicate_rate=0.0, construction_timeout_steps=32,
    )


def test_observer_sample_is_read_only_and_exact_matter_ledger():
    eng = M5Engine(_tiny_cfg())
    phase_before = eng.units.phase.to_numpy().copy()
    pid_before = eng.units.pid.to_numpy().copy()
    genome_before = eng.units.genome_lo.to_numpy().copy()
    s = sample_world(eng)
    assert s["matter_total"] == eng.cfg.total_matter_quanta
    assert s["finite"] and s["energy_nonnegative"] and s["resource_nonnegative"]
    assert s["substrate_bounds"] and s["genome_bounds"]
    assert np.array_equal(eng.units.phase.to_numpy(), phase_before)
    assert np.array_equal(eng.units.pid.to_numpy(), pid_before)
    assert np.array_equal(eng.units.genome_lo.to_numpy(), genome_before)


def test_tiny_run_exercises_real_runner_and_returns_protocol_fields(tmp_path):
    cfg = _tiny_cfg()
    row = run_regime(
        cfg, 3, cost_multiplier=1.0, mutation_multiplier=1.0,
        sample_every=1, artifact_dir=tmp_path / "artifact",
    )
    assert row["regime"] == "c100_m10"
    assert row["steps"] == 3
    assert row["matter_exact_ok"] is True
    assert row["finite_ok"] is True
    assert row["capacity_ok"] is True
    assert row["artifact_error"] is None
    assert len(row["samples"]) == 4
    assert (tmp_path / "artifact" / "preview" / "latest.json").exists()
    assert (tmp_path / "artifact" / "checkpoint" / "latest.json").exists()


def test_screen_runs_every_official_world_through_fresh_process_worker(monkeypatch, tmp_path):
    calls = []

    def fake_worker(cost_multiplier, mutation_multiplier, seed, steps, *, out_json, artifact_dir):
        calls.append((cost_multiplier, mutation_multiplier, seed, steps, str(out_json), str(artifact_dir)))
        return {
            "regime": regime_id(cost_multiplier, mutation_multiplier),
            "screen_viable": True,
            "capacity_ok": True,
            "final_active": FIXED["n_init"],
            "final_nascent": 0,
            "final_active_descendants": 1,
            "observed_len_min": 6,
            "observed_len_max": 6,
            "max_bonds": 0,
            "max_largest_component": 1,
            "steps_per_second": 1.0,
            "samples": [],
            "config": {},
        }

    monkeypatch.setattr(m5_scale, "_run_worker_process", fake_worker)
    result = screen_all(tmp_path)
    assert len(calls) == 9
    assert all(seed == 0 and steps == SCREEN_STEPS for _, _, seed, steps, _, _ in calls)
    assert len({out_json for *_, out_json, _ in calls}) == 9
    assert len({artifact for *_, artifact in calls}) == 9
    assert result["regimes_total"] == 9
    assert result["protocol_screen_valid"] is True
