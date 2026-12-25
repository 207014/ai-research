"""Executable M5 physical-scale protocol frozen in M5_SCALE_PROTOCOL.md.

Scientific rule: regime definitions in this file are protocol constants. Do not edit them in
response to screen results. High-level patterns are observer outputs only and never affect regime
selection.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .m5_checkpoint import save_checkpoint
from .m5_config import M5Config
from .m5_engine import M5Engine
from .m5_preview import write_m5_preview_snapshot
from .m5_units import ACTIVE, EMPTY, NASCENT


COST_MULTIPLIERS = (0.25, 1.0, 4.0)
MUTATION_MULTIPLIERS = (0.5, 1.0, 2.0)
SCREEN_SEED = 0
SCREEN_STEPS = 2000
SAMPLE_EVERY = 100
VALIDATION_SEEDS = (1, 2, 3)
VALIDATION_STEPS = 8000

BASE_COSTS = {
    "reaction_exec_cost_per_instruction": 0.00001,
    "state_write_cost_per_unit": 0.00001,
    "substrate_write_cost_per_unit": 0.00001,
    "chemical_emit_cost_per_unit": 0.00020,
    "movement_cost": 0.00040,
    "bond_create_cost": 0.00200,
    "bond_maintenance_cost": 0.00002,
    "construction_start_cost": 0.01000,
    "copy_cost_per_instruction": 0.00050,
}
BASE_MUTATION = {
    "copy_point_error_rate": 0.002,
    "copy_insert_rate": 0.001,
    "copy_delete_rate": 0.001,
    "copy_duplicate_rate": 0.001,
}

# Explicitly copied from the frozen protocol so future M5Config defaults cannot silently drift
# official scale experiments.
FIXED = {
    "grid": 192,
    "n_init": 1200,
    "n_max": 6000,
    "max_bonds": 24000,
    "genome_max_instructions": 128,
    "chemical_channels": 3,
    "init_energy": 0.30,
    "total_matter_quanta": 6000,
    "resource_base": 1.0,
    "resource_patch": 0.8,
    "resource_regen": 0.0006,
    "init_resource_frac": 1.0,
    "uptake_cap": 0.012,
    "uptake_scale": 0.012,
    "chemical_diffusion": 0.25,
    "chemical_decay": 0.97,
    "chemical_emit_scale": 0.02,
    "damage_base": 0.0035,
    "damage_patch": 0.6,
    "maintenance": 0.0015,
    "substrate_write_scale": 1.0,
    "force_scale": 0.20,
    "v_max": 1.0,
    "noise": 0.02,
    "unit_radius": 0.45,
    "contact_radius": 1.00,
    "repulsion_k": 0.20,
    "contact_damage_k": 0.0005,
    "bond_radius": 1.10,
    "bond_rest_length": 0.90,
    "bond_spring_k": 0.15,
    "bond_break_distance": 1.80,
    "bond_flux_k": 0.01,
    "bond_flux_max": 0.02,
    "bond_flux_loss": 0.05,
    "bond_energy_floor": 0.0,
    "construction_radius": 0.90,
    "construction_threshold": 0.5,
    "construction_energy_scale": 0.05,
    "construction_min_seed_energy": 0.02,
    "construction_max_seed_energy": 0.20,
    "copy_bandwidth_instructions": 4,
    "construction_timeout_steps": 2048,
    "persistent_substrate_enabled": True,
}


def regime_id(cost_multiplier: float, mutation_multiplier: float) -> str:
    c = {0.25: "c025", 1.0: "c100", 4.0: "c400"}[float(cost_multiplier)]
    m = {0.5: "m05", 1.0: "m10", 2.0: "m20"}[float(mutation_multiplier)]
    return f"{c}_{m}"


def build_config(
    cost_multiplier: float,
    mutation_multiplier: float,
    seed: int,
    *,
    steps: int,
) -> M5Config:
    values = dict(FIXED)
    values["seed"] = int(seed)
    values["steps"] = int(steps)
    c = float(cost_multiplier)
    m = float(mutation_multiplier)
    values.update({name: float(base) * c for name, base in BASE_COSTS.items()})
    values.update({name: float(base) * m for name, base in BASE_MUTATION.items()})
    return M5Config(**values)


def _component_stats(eng: M5Engine, active_slots: np.ndarray) -> tuple[int, int, float, float]:
    n = int(active_slots.size)
    if n == 0:
        return 0, 0, 0.0, 0.0
    slot_to_local = {int(s): i for i, s in enumerate(active_slots)}
    parent = np.arange(n, dtype=np.int32)
    degree = np.zeros(n, dtype=np.int32)

    def find(i: int) -> int:
        while int(parent[i]) != i:
            parent[i] = parent[int(parent[i])]
            i = int(parent[i])
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    alive = eng.bonds.alive.to_numpy().astype(bool)
    aa = eng.bonds.a.to_numpy()[alive]
    bb = eng.bonds.b.to_numpy()[alive]
    for a, b in zip(aa, bb):
        ia = slot_to_local.get(int(a)); ib = slot_to_local.get(int(b))
        if ia is None or ib is None:
            continue
        degree[ia] += 1; degree[ib] += 1
        union(ia, ib)
    roots = np.asarray([find(i) for i in range(n)], dtype=np.int32)
    _, counts = np.unique(roots, return_counts=True)
    largest = int(counts.max()) if counts.size else 0
    bonded_fraction = float(np.mean(degree > 0))
    return int(counts.size), largest, float(largest / n), bonded_fraction


def sample_world(eng: M5Engine) -> dict[str, Any]:
    u, f = eng.units, eng.fields
    phase = u.phase.to_numpy().astype(np.int32)
    occupied = phase != EMPTY
    active_slots = np.flatnonzero(phase == ACTIVE)
    nascent = int(np.count_nonzero(phase == NASCENT))
    active = int(active_slots.size)
    pid = u.pid.to_numpy().astype(np.int64)
    energy = u.energy.to_numpy().astype(np.float64)
    x = u.pos_x.to_numpy().astype(np.float64)
    y = u.pos_y.to_numpy().astype(np.float64)
    lengths_all = u.genome_len.to_numpy().astype(np.int32)
    lo_all = u.genome_lo.to_numpy()
    hi_all = u.genome_hi.to_numpy()
    state_all = u.state.to_numpy().astype(np.float64)

    lengths = lengths_all[active_slots]
    unique: set[tuple[int, bytes, bytes]] = set()
    valid_state_count = 0
    nonzero_state_count = 0
    for slot, L0 in zip(active_slots, lengths):
        L = int(L0)
        lo = np.ascontiguousarray(lo_all[slot, :L], dtype=np.uint32)
        hi = np.ascontiguousarray(hi_all[slot, :L], dtype=np.uint32)
        unique.add((L, lo.tobytes(), hi.tobytes()))
        if L > 0:
            vals = np.asarray(state_all[slot, :L])
            valid_state_count += L
            nonzero_state_count += int(np.count_nonzero(np.abs(vals) > 1.0e-7))

    component_count, largest_component, largest_fraction, bonded_fraction = _component_stats(eng, active_slots)
    resource = f.resource.to_numpy().astype(np.float64)
    damage = f.damage.to_numpy().astype(np.float64)
    substrate = f.persistent_substrate.to_numpy().astype(np.float64)
    chemical = f.chemical_current().to_numpy().astype(np.float64)
    free_matter = f.free_matter.to_numpy().astype(np.int64)
    caps = eng.capacity_counters_host()
    matter_total = int(free_matter.sum(dtype=np.int64) + np.count_nonzero(occupied))

    finite = bool(
        np.isfinite(energy[occupied]).all()
        and np.isfinite(x[occupied]).all()
        and np.isfinite(y[occupied]).all()
        and np.isfinite(resource).all()
        and np.isfinite(damage).all()
        and np.isfinite(substrate).all()
        and np.isfinite(chemical).all()
    )
    energy_nonnegative = bool(np.all(energy[occupied] >= -1.0e-7))
    resource_nonnegative = bool(np.all(resource >= -1.0e-7))
    substrate_bounds = bool(np.all(substrate >= -1.000001) and np.all(substrate <= 1.000001))
    bounds_ok = bool(
        lengths.size == 0
        or (int(lengths.min()) >= 0 and int(lengths.max()) <= int(eng.cfg.genome_max_instructions))
    )
    active_descendants = int(np.count_nonzero(pid[active_slots] >= int(eng.cfg.n_init)))
    bond_count = eng.bond_count_host()

    return {
        "step": int(eng.t),
        "active": active,
        "nascent": nascent,
        "occupied": int(np.count_nonzero(occupied)),
        "free_matter": int(free_matter.sum(dtype=np.int64)),
        "matter_total": matter_total,
        "active_descendants": active_descendants,
        "pid_counter": int(eng.pid_counter[0]),
        "len_min": int(lengths.min()) if lengths.size else None,
        "len_median": float(np.median(lengths)) if lengths.size else None,
        "len_mean": float(np.mean(lengths)) if lengths.size else None,
        "len_p90": float(np.percentile(lengths, 90)) if lengths.size else None,
        "len_max": int(lengths.max()) if lengths.size else None,
        "unique_genomes": int(len(unique)),
        "persistent_state_nonzero_fraction": float(nonzero_state_count / valid_state_count) if valid_state_count else 0.0,
        "substrate_modified_cell_fraction": float(np.mean(np.abs(substrate) > 1.0e-7)),
        "chemical_mean_abs": float(np.mean(np.abs(chemical))),
        "bond_count": int(bond_count),
        "bonded_unit_fraction": bonded_fraction,
        "component_count": component_count,
        "largest_component": largest_component,
        "largest_component_fraction": largest_fraction,
        "unit_capacity_blocked": int(caps["unit"]),
        "genome_capacity_blocked": int(caps["genome"]),
        "bond_capacity_blocked": int(caps["bond"]),
        "finite": finite,
        "energy_nonnegative": energy_nonnegative,
        "resource_nonnegative": resource_nonnegative,
        "substrate_bounds": substrate_bounds,
        "genome_bounds": bounds_ok,
    }


def run_regime(
    cfg: M5Config,
    steps: int,
    *,
    cost_multiplier: float,
    mutation_multiplier: float,
    sample_every: int = SAMPLE_EVERY,
    artifact_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    eng = M5Engine(cfg)
    samples = [sample_world(eng)]
    t0 = time.perf_counter()
    while eng.t < int(steps):
        eng.step()
        if eng.t % int(sample_every) == 0 or eng.t == int(steps):
            samples.append(sample_world(eng))
    elapsed = time.perf_counter() - t0

    active_values = [int(s["active"]) for s in samples]
    finite_ok = all(bool(s["finite"]) for s in samples)
    energy_ok = all(bool(s["energy_nonnegative"]) for s in samples)
    resource_ok = all(bool(s["resource_nonnegative"]) for s in samples)
    substrate_ok = all(bool(s["substrate_bounds"]) for s in samples)
    genome_ok = all(bool(s["genome_bounds"]) for s in samples)
    matter_ok = all(int(s["matter_total"]) == int(cfg.total_matter_quanta) for s in samples)
    capacity_ok = all(
        int(s["unit_capacity_blocked"]) == 0
        and int(s["genome_capacity_blocked"]) == 0
        and int(s["bond_capacity_blocked"]) == 0
        for s in samples
    )
    final = samples[-1]
    screen_viable = bool(
        min(active_values) > 0
        and int(final["active"]) >= 0.15 * int(cfg.n_init)
        and int(final["active_descendants"]) > 0
        and finite_ok and energy_ok and resource_ok and substrate_ok and genome_ok and matter_ok and capacity_ok
    )

    artifact_error = None
    if artifact_dir is not None:
        try:
            root = Path(artifact_dir)
            write_m5_preview_snapshot(
                eng, root / "preview", world_id=f"{regime_id(cost_multiplier, mutation_multiplier)}_seed{cfg.seed}",
                display_name=f"M5 {regime_id(cost_multiplier, mutation_multiplier)} seed{cfg.seed}",
            )
            save_checkpoint(eng, root / "checkpoint", keep=1)
        except Exception as exc:  # recorded as protocol failure; never swallowed as success
            artifact_error = f"{type(exc).__name__}: {exc}"
            screen_viable = False

    observed_lengths = [
        int(v) for s in samples for v in (s["len_min"], s["len_max"]) if v is not None
    ]
    return {
        "regime": regime_id(cost_multiplier, mutation_multiplier),
        "cost_multiplier": float(cost_multiplier),
        "mutation_multiplier": float(mutation_multiplier),
        "seed": int(cfg.seed),
        "steps": int(steps),
        "sample_every": int(sample_every),
        "config": cfg.to_dict(),
        "screen_viable": screen_viable,
        "final_active": int(final["active"]),
        "final_nascent": int(final["nascent"]),
        "min_active": int(min(active_values)),
        "peak_active": int(max(active_values)),
        "successful_constructions": max(0, int(final["pid_counter"]) - int(cfg.n_init)),
        "final_active_descendants": int(final["active_descendants"]),
        "observed_len_min": min(observed_lengths) if observed_lengths else None,
        "observed_len_max": max(observed_lengths) if observed_lengths else None,
        "max_unique_genomes": max(int(s["unique_genomes"]) for s in samples),
        "max_bonds": max(int(s["bond_count"]) for s in samples),
        "max_bonded_unit_fraction": max(float(s["bonded_unit_fraction"]) for s in samples),
        "max_largest_component": max(int(s["largest_component"]) for s in samples),
        "max_largest_component_fraction": max(float(s["largest_component_fraction"]) for s in samples),
        "max_persistent_state_nonzero_fraction": max(float(s["persistent_state_nonzero_fraction"]) for s in samples),
        "max_substrate_modified_cell_fraction": max(float(s["substrate_modified_cell_fraction"]) for s in samples),
        "max_chemical_mean_abs": max(float(s["chemical_mean_abs"]) for s in samples),
        "finite_ok": finite_ok,
        "energy_nonnegative_ok": energy_ok,
        "resource_nonnegative_ok": resource_ok,
        "substrate_bounds_ok": substrate_ok,
        "genome_bounds_ok": genome_ok,
        "matter_exact_ok": matter_ok,
        "capacity_ok": capacity_ok,
        "artifact_error": artifact_error,
        "capacity_counters_final": eng.capacity_counters_host(),
        "wall_seconds": float(elapsed),
        "steps_per_second": float(int(steps) / max(elapsed, 1.0e-12)),
        "samples": samples,
    }


def dump_json(obj: Any, path: str | os.PathLike[str]) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, p)


def _run_worker_process(
    cost_multiplier: float,
    mutation_multiplier: float,
    seed: int,
    steps: int,
    *,
    out_json: str | os.PathLike[str],
    artifact_dir: str | os.PathLike[str],
) -> dict[str, Any]:
    """Run exactly one official world in a fresh OS process.

    Taichi/Vulkan allocations are process-owned in practice. Process isolation makes world
    lifetime exact: when one worker exits, the OS/driver reclaims all of its runtime resources
    before the next world is created. This is an engineering boundary only; protocol parameters
    and M5 dynamics are unchanged.
    """
    root = Path(__file__).resolve().parents[2]
    worker = root / "tools" / "m5_scale_worker.py"
    out_path = Path(out_json).resolve()
    artifact_path = Path(artifact_dir).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(worker),
        "--cost", str(float(cost_multiplier)),
        "--mutation", str(float(mutation_multiplier)),
        "--seed", str(int(seed)),
        "--steps", str(int(steps)),
        "--out-json", str(out_path),
        "--artifact-dir", str(artifact_path),
    ]
    subprocess.run(cmd, cwd=str(root), check=True)
    with open(out_path, encoding="utf-8") as fh:
        return json.load(fh)


def screen_all(out_dir: str = "results/m5_scale/screen") -> dict[str, Any]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in COST_MULTIPLIERS:
        for m in MUTATION_MULTIPLIERS:
            rid = regime_id(c, m)
            row = _run_worker_process(
                c, m, SCREEN_SEED, SCREEN_STEPS,
                out_json=out / f"{rid}_seed0.json",
                artifact_dir=out / "artifacts" / f"{rid}_seed0",
            )
            rows.append(row)
            print(
                f"{rid}: viable={row['screen_viable']} active={row['final_active']} "
                f"nascent={row['final_nascent']} descendants={row['final_active_descendants']} "
                f"len={row['observed_len_min']}..{row['observed_len_max']} bonds={row['max_bonds']} "
                f"largest={row['max_largest_component']} cap_ok={row['capacity_ok']} "
                f"{row['steps_per_second']:.1f} steps/s",
                flush=True,
            )
    viable = [str(r["regime"]) for r in rows if bool(r["screen_viable"])]
    any_capacity_hit = any(not bool(r["capacity_ok"]) for r in rows)
    result = {
        "protocol": "M5_SCALE_PROTOCOL.md @ tag m5-scale-protocol-frozen",
        "phase": "screen",
        "seed": SCREEN_SEED,
        "steps": SCREEN_STEPS,
        "regimes_total": len(rows),
        "screen_viable_regimes": viable,
        "n_screen_viable": len(viable),
        "any_capacity_hit": any_capacity_hit,
        "protocol_screen_valid": bool(not any_capacity_hit and len(rows) == 9),
        "rows": [{k: v for k, v in r.items() if k not in {"samples", "config"}} for r in rows],
    }
    dump_json(result, out / "summary.json")
    return result


def validate_viable(
    screen_summary_path: str = "results/m5_scale/screen/summary.json",
    out_dir: str = "results/m5_scale/validation",
) -> dict[str, Any]:
    with open(screen_summary_path, encoding="utf-8") as fh:
        screen = json.load(fh)
    if not bool(screen.get("protocol_screen_valid", False)):
        raise RuntimeError("M5 Phase A screen 无效（可能命中工程容量）；禁止进入 validation")
    viable = set(screen.get("screen_viable_regimes", []))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in COST_MULTIPLIERS:
        for m in MUTATION_MULTIPLIERS:
            rid = regime_id(c, m)
            if rid not in viable:
                continue
            for seed in VALIDATION_SEEDS:
                row = _run_worker_process(
                    c, m, seed, VALIDATION_STEPS,
                    out_json=out / f"{rid}_seed{seed}.json",
                    artifact_dir=out / "artifacts" / f"{rid}_seed{seed}",
                )
                rows.append(row)
                print(
                    f"{rid}/seed{seed}: viable={row['screen_viable']} active={row['final_active']} "
                    f"len={row['observed_len_min']}..{row['observed_len_max']} bonds={row['max_bonds']} "
                    f"largest={row['max_largest_component']} {row['steps_per_second']:.1f} steps/s",
                    flush=True,
                )
    by_regime: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_regime.setdefault(str(row["regime"]), []).append(row)
    result = {
        "protocol": "M5_SCALE_PROTOCOL.md @ tag m5-scale-protocol-frozen",
        "phase": "validation",
        "seeds": list(VALIDATION_SEEDS),
        "steps": VALIDATION_STEPS,
        "screen_viable_regimes": sorted(viable),
        "runs_total": len(rows),
        "by_regime": {
            rid: {
                "n_runs": len(rr),
                "n_viable": sum(bool(x["screen_viable"]) for x in rr),
                "all_three_viable": bool(len(rr) == 3 and all(bool(x["screen_viable"]) for x in rr)),
                "any_capacity_hit": any(not bool(x["capacity_ok"]) for x in rr),
                "final_active": [int(x["final_active"]) for x in rr],
                "observed_len_min": min(int(x["observed_len_min"]) for x in rr if x["observed_len_min"] is not None),
                "observed_len_max": max(int(x["observed_len_max"]) for x in rr if x["observed_len_max"] is not None),
                "max_bonds": max(int(x["max_bonds"]) for x in rr),
                "max_largest_component": max(int(x["max_largest_component"]) for x in rr),
                "max_unique_genomes": max(int(x["max_unique_genomes"]) for x in rr),
            }
            for rid, rr in sorted(by_regime.items())
        },
        "rows": [{k: v for k, v in r.items() if k not in {"samples", "config"}} for r in rows],
    }
    result["n_regimes_all_three_viable"] = sum(
        bool(v["all_three_viable"]) and not bool(v["any_capacity_hit"])
        for v in result["by_regime"].values()
    )
    result["protocol_validation_pass"] = bool(result["n_regimes_all_three_viable"] >= 1)
    dump_json(result, out / "summary.json")
    return result
