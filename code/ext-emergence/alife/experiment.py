"""实验编排：标定、阶段 1 正式实验、消融实验。

设计原则：
- 配置在跑之前固定并写进结果，避免看到结果再调参；
- 标定阶段有预先声明的选择规则；
- 每个配置跑 3 个种子，报告分布，不挑种子。
"""
from __future__ import annotations

import json
import os
import time
from typing import Iterable

import numpy as np

from .config import Config
from .engine import Engine
from .observe import Observer


def _json_default(obj):
    """把残留的 numpy 类型转成 Python 类型，保证结果 JSON 可复现保存。"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"not JSON serializable: {type(obj)!r}")


def _dump(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, default=_json_default)


# ---------------------------------------------------------------- 单次运行

def run_once(cfg: Config, steps: int | None = None, record_frames: bool = False) -> dict:
    steps = int(cfg.steps if steps is None else steps)
    # 让存档里的 config.steps 与实际跑的步数一致（审计指出过二者不一致）
    cfg.steps = steps
    eng = Engine(cfg, record_frames=record_frames)
    obs = Observer(eng)
    t0 = time.perf_counter()
    obs.sample()  # t=0
    for _ in range(steps):
        eng.step()
        if eng.t % cfg.sample_every == 0:
            obs.sample()
    elapsed = time.perf_counter() - t0
    summary = obs.finalize()
    summary["steps_per_second"] = float(steps / max(elapsed, 1e-9))
    summary["wall_seconds"] = float(elapsed)
    summary["config"] = cfg.to_dict()
    summary["series"] = obs.samples
    if record_frames:
        summary["frames_n"] = len(eng.frames)
    return {"summary": summary, "frames": eng.frames if record_frames else None}


# ---------------------------------------------------------------- 标定

# 预先声明：标定只在一个种子（0）上跑 4000 步，看存活区间。
# 选择规则（写死，防止事后挑配置）：
#   A. 终末种群在初始种群的 [15%, 300%] 之间，且 > 0；
#   B. 标定窗口内从未灭绝（pop 下限 > 0）；
#   C. 在满足 A、B 的配置里，按下面扫参表的固定顺序取第一个。
CALIBRATION_STEPS = 4000
CALIBRATION_GRID = [
    {"damage_base": 0.0035, "resource_regen": 0.0006, "maintenance": 0.0015},  # v0.2 默认
    {"damage_base": 0.0025, "resource_regen": 0.0006, "maintenance": 0.0015},
    {"damage_base": 0.0035, "resource_regen": 0.0004, "maintenance": 0.0015},
    {"damage_base": 0.0035, "resource_regen": 0.0006, "maintenance": 0.0018},
    {"damage_base": 0.0030, "resource_regen": 0.0008, "maintenance": 0.0015},
]


def calibrate(out_path: str, steps: int = CALIBRATION_STEPS) -> dict:
    rows = []
    chosen = None
    for i, over in enumerate(CALIBRATION_GRID):
        cfg = Config(**over)
        cfg.seed = 0
        res = run_once(cfg, steps=steps)
        s = res["summary"]
        pops = [x["pop"] for x in s["series"]]
        row = {
            "index": i,
            "overrides": over,
            "final_pop": s["final_pop"],
            "peak_pop": s["peak_pop"],
            "min_pop": int(min(pops)) if pops else 0,
            "max_cluster": s["max_cluster"],
            "wall_seconds": s["wall_seconds"],
            "steps_per_second": s["steps_per_second"],
            "ok_final": 0.15 * cfg.n_init <= s["final_pop"] <= 3.0 * cfg.n_init,
            "never_extinct": (min(pops) if pops else 0) > 0,
        }
        row["selected"] = bool(row["ok_final"] and row["never_extinct"])
        rows.append(row)
        if chosen is None and row["selected"]:
            chosen = over
    result = {"steps": steps, "rows": rows, "chosen": chosen}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    _dump(result, out_path)
    return result


# ---------------------------------------------------------------- 正式实验

def _summarize(rows: list[dict]) -> dict:
    pops = [r["final_pop"] for r in rows]
    events = [r["n_candidate_events"] for r in rows]
    uniques = [r["n_candidates_unique"] for r in rows]
    return {
        "n_seeds": len(rows),
        "final_pop_median": float(np.median(pops)) if pops else 0,
        "final_pop_min": int(min(pops)) if pops else 0,
        "final_pop_max": int(max(pops)) if pops else 0,
        "peak_pop_median": float(np.median([r["peak_pop"] for r in rows])) if rows else 0,
        "max_cluster_median": float(np.median([r["max_cluster"] for r in rows])) if rows else 0,
        "mean_boundary_ratio_median": float(np.median([r["median_boundary_ratio"] for r in rows])) if rows else 0,
        "div_dense_fraction_median": float(np.median([r["div_dense_fraction"] for r in rows])) if rows else 0,
        "assortment_median": float(np.median([r["mean_assortment"] for r in rows])) if rows else 0,
        "null_assortment_median": float(np.median([r["null_assortment"] for r in rows])) if rows else 0,
        "cluster_purity_median": float(np.median([r["mean_cluster_purity"] for r in rows])) if rows else 0,
        "candidate_events_median": float(np.median(events)) if events else 0,
        "unique_candidates_median": float(np.median(uniques)) if uniques else 0,
        "seeds_with_candidate": int(sum(1 for c in uniques if c >= 1)),
    }


def experiment(
    base_overrides: dict,
    seeds: Iterable[int],
    out_dir: str,
    steps: int | None = None,
    record_seed: int | None = 0,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    frames_path = None
    for seed in seeds:
        cfg = Config(**base_overrides)
        cfg.seed = int(seed)
        rec = record_seed is not None and int(seed) == int(record_seed)
        res = run_once(cfg, steps=steps, record_frames=rec)
        s = res["summary"]
        _dump(s, os.path.join(out_dir, f"seed{seed}.json"))
        if rec and res["frames"]:
            frames_path = os.path.join(out_dir, f"seed{seed}_frames.npz")
            from . import render as _render

            np.savez_compressed(frames_path, **_render.frames_to_arrays(res["frames"]))
        rows.append(s)
        print(
            f"[seed {seed}] pop={s['final_pop']} peak={s['peak_pop']} "
            f"max_cluster={s['max_cluster']} big_mean={s['mean_big_clusters']:.2f} "
            f"boundary_med={s['median_boundary_ratio']:.2f} "
            f"in_big={s['mean_in_big_frac']:.3f} "
            f"div_dense={s['div_dense_fraction']:.2f} "
            f"assort={s['mean_assortment']:.2f}(null {s['null_assortment']:.2f}) "
            f"cand_events={s['n_candidate_events']} "
            f"cand_unique={s['n_candidates_unique']} "
            f"ledger={s['ledger_relative_error']:.2e} "
            f"{s['steps_per_second']:.0f} steps/s"
        )
    summary = _summarize(rows)
    summary["per_seed"] = [
        {
            "seed": r["config"]["seed"],
            "final_pop": r["final_pop"],
            "peak_pop": r["peak_pop"],
            "max_cluster": r["max_cluster"],
            "mean_in_big_frac": r["mean_in_big_frac"],
            "median_boundary_ratio": r["median_boundary_ratio"],
            "max_boundary_ratio": r["max_boundary_ratio"],
            "div_dense_fraction": r["div_dense_fraction"],
            "mean_assortment": r["mean_assortment"],
            "null_assortment": r["null_assortment"],
            "mean_cluster_purity": r["mean_cluster_purity"],
            "mean_in_big_frac": r["mean_in_big_frac"],
            "n_candidate_events": r["n_candidate_events"],
            "n_candidates_unique": r["n_candidates_unique"],
            "acceptance_rate": r["acceptance_rate"],
            "final_traits": r["final_traits"],
            "ledger_relative_error": r["ledger_relative_error"],
        }
        for r in rows
    ]
    summary["config"] = base_overrides
    summary["steps"] = rows[0]["config"]["steps"] if rows else steps
    _dump(summary, os.path.join(out_dir, "summary.json"))
    summary["frames_path"] = frames_path
    return summary


# ---------------------------------------------------------------- 消融

ABLATIONS = {
    # 关闭趋化：粒子不再跟随任何化学梯度，其余物理不变
    "no_taxis": {"force_scale": 0.0},
    # 关闭标记沉积：没有化学场，既无趋化信号也无化学遮蔽
    "no_marker": {"emit_rate": 0.0},
    # 关闭损伤场：没有"必须聚集才能活"的环境压力
    "no_damage": {"damage_base": 0.0},
    # 关闭接触遮蔽：只剩化学遮蔽，检验"邻居遮挡"这条规则是否是团簇稳定的主因
    "no_contact": {"nb_half": 1.0e9},
}


def ablation(
    base_overrides: dict,
    seeds: Iterable[int],
    out_dir: str,
    steps: int | None = None,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    result = {}
    for name, over in ABLATIONS.items():
        merged = dict(base_overrides)
        merged.update(over)
        print(f"=== ablation {name} ===")
        sub = experiment(merged, seeds, os.path.join(out_dir, name), steps=steps, record_seed=None)
        subset = {k: sub[k] for k in (
            "n_seeds", "final_pop_median", "peak_pop_median", "max_cluster_median",
            "mean_boundary_ratio_median", "div_dense_fraction_median",
            "assortment_median", "null_assortment_median", "cluster_purity_median",
            "candidate_events_median", "unique_candidates_median", "seeds_with_candidate",
        )}
        result[name] = {"overrides": over, "summary": subset, "per_seed": sub["per_seed"]}
    _dump(result, os.path.join(out_dir, "summary.json"))
    return result


# ---------------------------------------------------------------- Stage 2A：接触能量转移

STAGE2A_TAU_GRID = [0.005, 0.02, 0.05]
STAGE2A_PRIMARY = [
    "final_pop",
    "net_income_per_particle_step",
    "absorbed_over_injected",
    "dense_survival_300",
    "sparse_survival_300",
    "div_dense_fraction",
    "cluster_lifetime_p50",
]
_FROZEN_IGNORE_KEYS = {"wall_seconds", "steps_per_second", "frames_n"}


def effect_direction(n_up: int, n_down: int) -> str:
    """预注册判读规则：3 个种子里 ≥2 个同向即记为 up/down；否则 mixed。"""
    if n_up >= 2:
        return "up"
    if n_down >= 2:
        return "down"
    return "mixed"


def frozen_diff(old, new, path: str = "") -> list[dict]:
    """比较冻结基线 JSON（old）与新结果（new）：只逐层比较 old 里存在的键，新键不算差异。"""
    diffs: list[dict] = []
    if isinstance(old, dict):
        if not isinstance(new, dict):
            return [{"path": path, "issue": "type", "new_type": type(new).__name__}]
        for key, val in old.items():
            if key in _FROZEN_IGNORE_KEYS:
                continue
            if key not in new:
                diffs.append({"path": f"{path}.{key}" if path else key, "issue": "missing_in_new"})
                continue
            if key == "config":
                new_cfg = new.get("config", {})
                for ck, cv in val.items():
                    if ck not in new_cfg:
                        diffs.append({"path": f"{path}.config.{ck}", "issue": "missing_in_new"})
                    elif new_cfg[ck] != cv:
                        diffs.append({"path": f"{path}.config.{ck}", "old": cv, "new": new_cfg[ck]})
                continue
            diffs.extend(frozen_diff(val, new[key], f"{path}.{key}" if path else key))
            if len(diffs) > 30:
                return diffs[:30]
    elif isinstance(old, list):
        if not isinstance(new, list):
            return [{"path": path, "issue": "type", "new_type": type(new).__name__}]
        if len(old) != len(new):
            return [{"path": path, "issue": "length", "old_len": len(old), "new_len": len(new)}]
        for i, (a, b) in enumerate(zip(old, new)):
            diffs.extend(frozen_diff(a, b, f"{path}[{i}]"))
            if len(diffs) > 30:
                return diffs[:30]
    else:
        if old != new:
            diffs.append({"path": path, "old": old, "new": new})
    return diffs[:30]


def _group_metrics(summary: dict) -> dict:
    flux = summary["flux"]
    return {
        "final_pop": summary["final_pop"],
        "peak_pop": summary["peak_pop"],
        "min_pop": summary["min_pop"],
        "max_cluster": summary["max_cluster"],
        "mean_in_big_frac": summary["mean_in_big_frac"],
        "net_income_per_particle_step": flux["net_income_per_particle_step"],
        "absorbed_over_injected": flux["absorbed_over_injected"],
        "transfer_gross_over_absorbed": flux["transfer_gross_over_absorbed"],
        "transfer_loss_frac": flux["transfer_loss_frac"],
        "cluster_lifetime_p50": summary["cluster_lifetime_p50"],
        "cluster_lifetime_p90": summary["cluster_lifetime_p90"],
        "n_long_lived_300": summary["n_long_lived_300"],
        "dense_survival_300": summary["dense_survival_300"],
        "sparse_survival_300": summary["sparse_survival_300"],
        "mean_dense_energy": summary["mean_dense_energy"],
        "mean_sparse_energy": summary["mean_sparse_energy"],
        "div_dense_fraction": summary["div_dense_fraction"],
        "ledger_relative_error": summary["ledger_relative_error"],
    }


def stage2a_calibrate(out_path: str, base_overrides: dict, steps: int = 4000, seed: int = 0) -> dict:
    """预注册的 τ 标定：候选表与选择规则见 RULES.md §Stage 2A。"""
    rows = []
    chosen = None
    for tau in STAGE2A_TAU_GRID:
        over = dict(base_overrides)
        over["transfer_tau"] = tau
        cfg = Config(**over)
        cfg.seed = int(seed)
        s = run_once(cfg, steps=steps)["summary"]
        flux = s["flux"]
        gross_frac = float(flux["transfer_gross_over_absorbed"])
        ok_survive = bool(s["min_pop"] > 0 and 0.15 * cfg.n_init <= s["final_pop"] <= 3.0 * cfg.n_init)
        ok_flux = bool(0.01 <= gross_frac <= 0.40)
        row = {
            "tau": tau,
            "final_pop": int(s["final_pop"]),
            "peak_pop": int(s["peak_pop"]),
            "min_pop": int(s["min_pop"]),
            "max_cluster": int(s["max_cluster"]),
            "gross_frac": gross_frac,
            "loss_frac": float(flux["transfer_loss_frac"]),
            "net_income_per_particle_step": float(flux["net_income_per_particle_step"]),
            "ok_survive": ok_survive,
            "ok_flux": ok_flux,
            "selected": bool(ok_survive and ok_flux),
            "steps_per_second": float(s["steps_per_second"]),
        }
        rows.append(row)
        if chosen is None and row["selected"]:
            chosen = tau
    result = {
        "steps": steps,
        "seed": seed,
        "grid": list(STAGE2A_TAU_GRID),
        "rows": rows,
        "chosen": chosen,
        "base_overrides": base_overrides,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    _dump(result, out_path)
    return result


def stage2a_experiment(
    base_overrides: dict,
    seeds: Iterable[int],
    out_dir: str,
    tau: float,
    steps: int = 8000,
    frozen_dir: str = "results/stage1",
) -> dict:
    seeds = [int(s) for s in seeds]
    os.makedirs(out_dir, exist_ok=True)
    groups: dict[str, dict] = {}
    freeze_diffs: list[dict] = []
    for group_name, group_tau in (("baseline", 0.0), ("transfer", float(tau))):
        over = dict(base_overrides)
        over["transfer_tau"] = group_tau
        group_dir = os.path.join(out_dir, group_name)
        os.makedirs(group_dir, exist_ok=True)
        rows = []
        for seed in seeds:
            cfg = Config(**over)
            cfg.seed = seed
            s = run_once(cfg, steps=steps)["summary"]
            _dump(s, os.path.join(group_dir, f"seed{seed}.json"))
            rows.append(s)
            if group_name == "baseline":
                frozen_path = os.path.join(frozen_dir, f"seed{seed}.json")
                if os.path.exists(frozen_path):
                    with open(frozen_path, encoding="utf-8") as fh:
                        frozen = json.load(fh)
                    freeze_diffs.extend(frozen_diff(frozen, s))
                else:
                    # 冻结文件缺失必须让 freeze_ok=False，不能静默跳过
                    freeze_diffs.append(
                        {"path": f"seed{seed}.json", "issue": "missing_frozen_file", "frozen_dir": frozen_dir}
                    )
        groups[group_name] = {"tau": group_tau, "rows": rows}

    result: dict = {
        "tau": float(tau),
        "seeds": seeds,
        "steps": steps,
        "freeze_diffs": freeze_diffs[:30],
        "freeze_ok": len(freeze_diffs) == 0,
        "groups": {},
    }
    for name, g in groups.items():
        metrics = [_group_metrics(r) for r in g["rows"]]
        keys = list(metrics[0].keys())
        median = {k: float(np.median([m[k] for m in metrics])) for k in keys}
        result["groups"][name] = {"tau": g["tau"], "per_seed": metrics, "median": median}

    b = result["groups"]["baseline"]["per_seed"]
    t = result["groups"]["transfer"]["per_seed"]
    effects = {}
    for key in STAGE2A_PRIMARY:
        bvals = [m[key] for m in b]
        tvals = [m[key] for m in t]
        deltas = [tv - bv for tv, bv in zip(tvals, bvals)]
        n_up = int(sum(1 for d in deltas if d > 0))
        n_down = int(sum(1 for d in deltas if d < 0))
        direction = effect_direction(n_up, n_down)
        effects[key] = {
            "baseline": bvals,
            "transfer": tvals,
            "delta": deltas,
            "n_up": n_up,
            "n_down": n_down,
            "direction": direction,
        }
    result["effects"] = effects
    result["n_effects_directional"] = int(sum(1 for v in effects.values() if v["direction"] != "mixed"))
    _dump(result, os.path.join(out_dir, "summary.json"))
    return result


# ---------------------------------------------------------------- 多世界（工程层，不改规则）

def multiworld(
    base_overrides: dict,
    worlds: int,
    out_dir: str,
    steps: int = 8000,
    base_seed: int = 0,
    record_first: bool = False,
) -> dict:
    """同一套规则 + 不同 seed 的独立世界，串行跑；世界之间没有任何通信。

    这是工程设施（规约 §41），不改变单世界动力学；性能优化（并行/GPU 多世界）属于 M2/M5，这里不冒充。
    """
    if worlds < 1:
        raise ValueError("worlds 必须 >= 1")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for w in range(int(worlds)):
        over = dict(base_overrides)
        cfg = Config(**over)
        cfg.seed = int(base_seed) + w
        rec = bool(record_first and w == 0)
        s = run_once(cfg, steps=steps, record_frames=rec)["summary"]
        world_dir = os.path.join(out_dir, f"world_{w:03d}")
        os.makedirs(world_dir, exist_ok=True)
        _dump(s, os.path.join(world_dir, "summary.json"))
        rows.append(s)
        print(
            f"[world {w:03d}] seed={cfg.seed} pop={s['final_pop']} peak={s['peak_pop']} "
            f"max_cluster={s['max_cluster']} unique_cand={s['n_candidates_unique']} "
            f"ledger={s['ledger_relative_error']:.2e} {s['steps_per_second']:.0f} steps/s"
        )
    keys = [
        "final_pop",
        "peak_pop",
        "max_cluster",
        "mean_in_big_frac",
        "median_boundary_ratio",
        "div_dense_fraction",
        "n_candidates_unique",
        "mean_assortment",
        "ledger_relative_error",
    ]
    per_world = []
    for w, s in enumerate(rows):
        row = {"world": w, "seed": int(base_seed) + w}
        row.update({k: s[k] for k in keys})
        per_world.append(row)
    median = {k: float(np.median([r[k] for r in per_world])) for k in keys}
    result = {
        "worlds": int(worlds),
        "steps": int(steps),
        "base_seed": int(base_seed),
        "config": base_overrides,
        "median": median,
        "per_world": per_world,
    }
    _dump(result, os.path.join(out_dir, "summary.json"))
    return result
