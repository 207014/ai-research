"""临时探针：查看种群长期轨迹，用于选择标定配置。

不属于正式实验；输出只用于判断"存活区间"是否稳定，
正式结论仍以 experiment.py 的固定配置 + 3 种子为准。
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife.config import Config  # noqa: E402
from alife.experiment import run_once  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--maintenance", type=float, nargs="+", default=[0.0015])
    ap.add_argument("--regen", type=float, nargs="+", default=[0.0006])
    ap.add_argument("--nmax", type=int, nargs="+", default=[6000])
    ap.add_argument("--frac", type=float, nargs="+", default=[1.0])
    ap.add_argument("--u", type=float, nargs="+", default=[0.004])
    ap.add_argument("--damage", type=float, nargs="+", default=[0.0012])
    ap.add_argument("--shield", type=float, nargs="+", default=[1.5])
    args = ap.parse_args()

    keys = ["maintenance", "regen", "nmax", "frac", "u", "damage", "shield"]
    values = [args.maintenance, args.regen, args.nmax, args.frac, args.u, args.damage, args.shield]
    names = ["maintenance", "regen", "nmax", "frac", "u0", "damage", "shield"]
    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        cfg = Config(
            maintenance=params["maintenance"],
            resource_regen=params["regen"],
            n_max=params["nmax"],
            init_resource_frac=params["frac"],
            init_u=params["u"],
            damage_base=params["damage"],
            shield_half=params["shield"],
        )
        cfg.seed = args.seed
        s = run_once(cfg, steps=args.steps)["summary"]
        series = [x["pop"] for x in s["series"]]
        pick = [series[i] for i in range(0, len(series), max(1, len(series) // 10))] if series else []
        row = {name: val for name, val in zip(names, combo)}
        row.update(
            {
                "steps": s["steps"],
                "final_pop": s["final_pop"],
                "peak_pop": s["peak_pop"],
                "min_pop": int(min(series)) if series else 0,
                "max_cluster": s["max_cluster"],
                "mean_big": round(s["mean_big_clusters"], 2),
                "boundary_med": round(s["median_boundary_ratio"], 2),
                "boundary_max": round(s["max_boundary_ratio"], 2),
                "in_big": round(s["mean_in_big_frac"], 3),
                "div_dense": round(s["div_dense_fraction"], 3),
                "cand_events": s["n_candidate_events"],
                "cand_unique": s["n_candidates_unique"],
                "accept_rate": round(s["acceptance_rate"], 3),
                "ledger": f"{s['ledger_relative_error']:.1e}",
                "mean_frac_ge5": round(s["mean_frac_ge5"], 3),
                "mean_frac_ge10": round(s["mean_frac_ge10"], 3),
                "w_self": round(s["final_traits"].get("w_self_mean", 0.0), 2),
                "w_self_pos": round(s["final_traits"].get("w_self_frac_pos", 0.0), 2),
                "w_res": round(s["final_traits"].get("w_res_mean", 0.0), 2),
                "trajectory": pick,
                "steps_per_second": round(s["steps_per_second"], 1),
            }
        )
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
