"""M3C：预注册的开放 genome 参数世界族与只读开放性观测。

协议来源：M3C_PROTOCOL.md。这里不得根据运行结果修改 regime 定义。
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Config
from .engine_gpu import EngineGPU


COST_FRACTIONS = (0.01, 0.05, 0.20)
MUTATION_MULTIPLIERS = (0.5, 1.0, 2.0)
INITIAL_GENOME_WORDS = 8
GENOME_MAX_WORDS = 64
SAMPLE_EVERY = 100
SCREEN_STEPS = 2000
VALIDATION_STEPS = 8000
SCREEN_SEED = 0
VALIDATION_SEEDS = (1, 2, 3)


def load_stage1_overrides(path: str = "results/calibration.json") -> dict[str, Any]:
    with open(path, encoding="utf-8-sig") as fh:
        raw = json.load(fh)
    chosen = raw.get("chosen")
    if not chosen:
        raise ValueError(f"{path} 没有 chosen 配置")
    return dict(chosen)


def regime_id(cost_fraction: float, mutation_multiplier: float) -> str:
    c = {0.01: "c01", 0.05: "c05", 0.20: "c20"}[float(cost_fraction)]
    m = {0.5: "m05", 1.0: "m10", 2.0: "m20"}[float(mutation_multiplier)]
    return f"{c}_{m}"


def build_config(
    base_overrides: dict[str, Any],
    cost_fraction: float,
    mutation_multiplier: float,
    seed: int,
) -> Config:
    cfg = Config(**dict(base_overrides))
    cfg.seed = int(seed)
    cfg.open_genome_enabled = True
    cfg.genome_program_enabled = True
    cfg.genome_init_words = INITIAL_GENOME_WORDS
    cfg.genome_max_words = GENOME_MAX_WORDS

    c = float(cost_fraction)
    m = float(mutation_multiplier)
    mu0 = float(cfg.marker_mut_prob)
    cfg.genome_copy_cost_per_word = float(cfg.division_cost) * c / INITIAL_GENOME_WORDS
    cfg.genome_exec_cost_per_word = float(cfg.maintenance) * c / INITIAL_GENOME_WORDS
    cfg.genome_point_rate = 2.0 * mu0 * m
    cfg.genome_insert_rate = 0.5 * mu0 * m
    cfg.genome_delete_rate = 0.5 * mu0 * m
    cfg.genome_duplicate_rate = 0.125 * mu0 * m
    return cfg


def _signed_gain_raw(words: np.ndarray) -> np.ndarray:
    return ((words.astype(np.uint32) >> np.uint32(10)) & np.uint32(0xFF)).astype(np.uint8)


def sample_open_genome(eng: EngineGPU) -> dict[str, Any]:
    alive_all = eng.parts.alive.to_numpy().astype(bool)
    idx = np.flatnonzero(alive_all)
    pop = int(idx.size)
    div_total, _ = eng.division_counts()
    if pop == 0:
        return {
            "step": int(eng.t),
            "pop": 0,
            "divisions": int(div_total),
            "len_min": None,
            "len_median": None,
            "len_mean": None,
            "len_p90": None,
            "len_max": None,
            "frac_at_cap": 0.0,
            "unique_genomes": 0,
            "actionable_carrier_fraction": 0.0,
            "nonzero_word_fraction": 0.0,
            "finite": True,
            "energy_nonnegative": True,
        }

    lengths_all = eng.parts.genome_len.to_numpy()
    words_all = eng.parts.genome_words.to_numpy()
    energy_all = eng.parts.energy.to_numpy()
    pos_x_all = eng.parts.pos_x.to_numpy()
    pos_y_all = eng.parts.pos_y.to_numpy()
    lengths = lengths_all[idx].astype(np.int32)
    words = words_all[idx]
    energies = energy_all[idx]

    unique = set()
    actionable_count = 0
    valid_words_total = 0
    nonzero_total = 0
    for row, L0 in zip(words, lengths):
        L = int(L0)
        valid = np.ascontiguousarray(row[:L], dtype=np.uint32)
        unique.add((L, valid.tobytes()))
        valid_words_total += L
        nonzero_total += int(np.count_nonzero(valid))
        if L:
            dst = ((valid >> np.uint32(5)) & np.uint32(31)).astype(np.int32)
            gain_raw = _signed_gain_raw(valid)
            if bool(np.any((dst >= 24) & (dst <= 27) & (gain_raw != 0))):
                actionable_count += 1

    finite = bool(
        np.isfinite(energies).all()
        and np.isfinite(pos_x_all[idx]).all()
        and np.isfinite(pos_y_all[idx]).all()
        and np.isfinite(eng.fields.resource.to_numpy()).all()
        and np.isfinite(eng.fields.marker_numpy()).all()
    )
    energy_nonnegative = bool(np.all(energies >= -1.0e-7))
    return {
        "step": int(eng.t),
        "pop": pop,
        "divisions": int(div_total),
        "len_min": int(np.min(lengths)),
        "len_median": float(np.median(lengths)),
        "len_mean": float(np.mean(lengths)),
        "len_p90": float(np.percentile(lengths, 90)),
        "len_max": int(np.max(lengths)),
        "frac_at_cap": float(np.mean(lengths >= int(eng.cfg.genome_max_words))),
        "unique_genomes": int(len(unique)),
        "actionable_carrier_fraction": float(actionable_count / pop),
        "nonzero_word_fraction": float(nonzero_total / valid_words_total) if valid_words_total else 0.0,
        "finite": finite,
        "energy_nonnegative": energy_nonnegative,
    }


def run_regime(
    cfg: Config,
    steps: int,
    *,
    cost_fraction: float,
    mutation_multiplier: float,
    sample_every: int = SAMPLE_EVERY,
) -> dict[str, Any]:
    eng = EngineGPU(cfg)
    samples = [sample_open_genome(eng)]
    t0 = time.perf_counter()
    while eng.t < int(steps):
        eng.step()
        if eng.t % int(sample_every) == 0 or eng.t == int(steps):
            samples.append(sample_open_genome(eng))
    elapsed = time.perf_counter() - t0

    pops = [int(s["pop"]) for s in samples]
    observed_lengths = [
        int(v)
        for s in samples
        for v in (s["len_min"], s["len_max"])
        if v is not None
    ]
    finite_ok = all(bool(s["finite"]) for s in samples)
    energy_ok = all(bool(s["energy_nonnegative"]) for s in samples)
    bounds_ok = all(
        (s["len_min"] is None)
        or (0 <= int(s["len_min"]) <= int(s["len_max"]) <= int(cfg.genome_max_words))
        for s in samples
    )
    final_pop = int(pops[-1])
    min_pop = int(min(pops))
    basic_viable = bool(
        min_pop > 0
        and final_pop >= 0.15 * int(cfg.n_init)
        and finite_ok
        and energy_ok
        and bounds_ok
    )
    actionable_ever = bool(any(float(s["actionable_carrier_fraction"]) > 0.0 for s in samples))
    below_init = bool(observed_lengths and min(observed_lengths) < INITIAL_GENOME_WORDS)
    above_init = bool(observed_lengths and max(observed_lengths) > INITIAL_GENOME_WORDS)
    hit_cap = bool(any(float(s["frac_at_cap"]) > 0.0 for s in samples))

    return {
        "regime": regime_id(cost_fraction, mutation_multiplier),
        "cost_fraction": float(cost_fraction),
        "mutation_multiplier": float(mutation_multiplier),
        "seed": int(cfg.seed),
        "steps": int(steps),
        "sample_every": int(sample_every),
        "config": cfg.to_dict(),
        "basic_viable": basic_viable,
        "final_pop": final_pop,
        "min_pop": min_pop,
        "peak_pop": int(max(pops)),
        "final_divisions": int(samples[-1]["divisions"]),
        "observed_len_min": int(min(observed_lengths)) if observed_lengths else None,
        "observed_len_max": int(max(observed_lengths)) if observed_lengths else None,
        "below_initial_length_seen": below_init,
        "above_initial_length_seen": above_init,
        "actionable_ever": actionable_ever,
        "max_actionable_carrier_fraction": float(
            max(float(s["actionable_carrier_fraction"]) for s in samples)
        ),
        "max_unique_genomes": int(max(int(s["unique_genomes"]) for s in samples)),
        "max_frac_at_cap": float(max(float(s["frac_at_cap"]) for s in samples)),
        "hit_cap": hit_cap,
        "finite_ok": finite_ok,
        "energy_nonnegative_ok": energy_ok,
        "bounds_ok": bounds_ok,
        "wall_seconds": float(elapsed),
        "steps_per_second": float(steps / max(elapsed, 1.0e-12)),
        "samples": samples,
    }


def dump_json(obj: Any, path: str | os.PathLike[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def screen_all(
    out_dir: str = "results/m3c/screen",
    calibration: str = "results/calibration.json",
) -> dict[str, Any]:
    base = load_stage1_overrides(calibration)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in COST_FRACTIONS:
        for m in MUTATION_MULTIPLIERS:
            cfg = build_config(base, c, m, SCREEN_SEED)
            row = run_regime(cfg, SCREEN_STEPS, cost_fraction=c, mutation_multiplier=m)
            dump_json(row, out / f"{row['regime']}_seed0.json")
            rows.append(row)
            print(
                f"{row['regime']}: viable={row['basic_viable']} "
                f"pop={row['final_pop']} min={row['min_pop']} div={row['final_divisions']} "
                f"len={row['observed_len_min']}..{row['observed_len_max']} "
                f"actionable={row['max_actionable_carrier_fraction']:.3f} "
                f"unique={row['max_unique_genomes']} {row['steps_per_second']:.1f} steps/s",
                flush=True,
            )
    viable = [r["regime"] for r in rows if r["basic_viable"]]
    result = {
        "protocol": "M3C_PROTOCOL.md @ tag m3c-protocol-frozen",
        "phase": "screen",
        "seed": SCREEN_SEED,
        "steps": SCREEN_STEPS,
        "regimes_total": len(rows),
        "viable_regimes": viable,
        "n_viable": len(viable),
        "any_bidirectional_length": any(
            r["basic_viable"] and r["below_initial_length_seen"] and r["above_initial_length_seen"]
            for r in rows
        ),
        "any_actionable": any(r["basic_viable"] and r["actionable_ever"] for r in rows),
        "any_hit_cap": any(r["hit_cap"] for r in rows),
        "rows": [
            {k: v for k, v in r.items() if k not in {"samples", "config"}}
            for r in rows
        ],
    }
    dump_json(result, out / "summary.json")
    return result


def validate_viable(
    screen_summary_path: str = "results/m3c/screen/summary.json",
    out_dir: str = "results/m3c/validation",
    calibration: str = "results/calibration.json",
) -> dict[str, Any]:
    with open(screen_summary_path, encoding="utf-8") as fh:
        screen = json.load(fh)
    viable_ids = set(screen.get("viable_regimes", []))
    base = load_stage1_overrides(calibration)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in COST_FRACTIONS:
        for m in MUTATION_MULTIPLIERS:
            rid = regime_id(c, m)
            if rid not in viable_ids:
                continue
            for seed in VALIDATION_SEEDS:
                cfg = build_config(base, c, m, seed)
                row = run_regime(cfg, VALIDATION_STEPS, cost_fraction=c, mutation_multiplier=m)
                dump_json(row, out / f"{rid}_seed{seed}.json")
                rows.append(row)
                print(
                    f"{rid}/seed{seed}: viable={row['basic_viable']} pop={row['final_pop']} "
                    f"len={row['observed_len_min']}..{row['observed_len_max']} "
                    f"actionable={row['max_actionable_carrier_fraction']:.3f} "
                    f"unique={row['max_unique_genomes']} {row['steps_per_second']:.1f} steps/s",
                    flush=True,
                )
    by_regime: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_regime.setdefault(str(r["regime"]), []).append(r)
    result = {
        "protocol": "M3C_PROTOCOL.md @ tag m3c-protocol-frozen",
        "phase": "validation",
        "seeds": list(VALIDATION_SEEDS),
        "steps": VALIDATION_STEPS,
        "screen_viable_regimes": sorted(viable_ids),
        "runs_total": len(rows),
        "by_regime": {
            rid: {
                "n_runs": len(rr),
                "n_basic_viable": sum(bool(x["basic_viable"]) for x in rr),
                "final_pops": [int(x["final_pop"]) for x in rr],
                "observed_len_min": min(int(x["observed_len_min"]) for x in rr),
                "observed_len_max": max(int(x["observed_len_max"]) for x in rr),
                "actionable_runs": sum(bool(x["actionable_ever"]) for x in rr),
                "max_actionable_carrier_fraction": max(float(x["max_actionable_carrier_fraction"]) for x in rr),
                "max_unique_genomes": max(int(x["max_unique_genomes"]) for x in rr),
                "any_hit_cap": any(bool(x["hit_cap"]) for x in rr),
            }
            for rid, rr in sorted(by_regime.items())
        },
        "rows": [
            {k: v for k, v in r.items() if k not in {"samples", "config"}}
            for r in rows
        ],
    }
    dump_json(result, out / "summary.json")
    return result
