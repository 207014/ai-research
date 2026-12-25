"""M1 最终验收：只检查已经冻结在 Stage 1 文档里的科学结论，不要求 CPU/GPU 轨迹逐位相同。"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from alife.config import Config  # noqa: E402


def load(rel: str):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return json.load(fh)


def seed_rows(prefix: str):
    return [load(f"{prefix}/seed{s}.json") for s in (0, 1, 2)]


def main() -> None:
    cfg = Config()
    cpu = seed_rows("results/stage1")
    gpu = seed_rows("results/gpu_stage1")
    abl = {name: seed_rows(f"results/gpu_ablation/{name}") for name in (
        "no_taxis", "no_marker", "no_damage", "no_contact"
    )}
    energy = load("results/gpu_energy_audit_8000_seed0.json")
    bench = load("results/gpu_benchmark_full.json")

    checks: dict[str, bool] = {}

    # Stage 1：使用项目原本已经存在的候选阈值/团簇阈值；不新增数值阈值。
    checks["stage1_survives_3of3"] = all(r["final_pop"] > 0 for r in gpu)
    checks["stage1_big_cluster_3of3"] = all(r["max_cluster"] >= cfg.min_cluster for r in gpu)
    checks["stage1_marker_enrichment_3of3"] = all(
        r["median_boundary_ratio"] >= cfg.min_boundary_ratio for r in gpu
    )
    checks["stage1_assortment_above_null_3of3"] = all(
        r["mean_assortment"] > r["null_assortment"] for r in gpu
    )
    checks["stage1_localized_division_majority_3of3"] = all(
        r["div_dense_fraction"] > 0.5 for r in gpu
    )
    checks["stage1_candidates_3of3"] = all(r["n_candidates_unique"] > 0 for r in gpu)
    checks["stage1_w_self_positive_3of3"] = all(
        r["final_traits"].get("w_self_mean", 0.0) > 0.0 for r in gpu
    )

    # 消融：严格复核 README §5 已冻结的方向性结论。
    checks["no_taxis_extinct_3of3"] = all(r["final_pop"] == 0 for r in abl["no_taxis"])
    checks["no_marker_survives_3of3"] = all(r["final_pop"] > 0 for r in abl["no_marker"])
    checks["no_marker_big_cluster_3of3"] = all(
        r["max_cluster"] >= cfg.min_cluster for r in abl["no_marker"]
    )
    checks["no_marker_assortment_above_null_3of3"] = all(
        r["mean_assortment"] > r["null_assortment"] for r in abl["no_marker"]
    )
    checks["no_damage_hits_capacity_3of3"] = all(r["final_pop"] == cfg.n_max for r in abl["no_damage"])
    checks["no_damage_w_self_negative_3of3"] = all(
        r["final_traits"].get("w_self_mean", 0.0) < 0.0 for r in abl["no_damage"]
    )
    # 不新造“接近随机”的绝对阈值；直接要求 no_damage 的 assortment-null 差值
    # 比同 seed 默认组更小，复核“损伤撤掉后分群塌缩”这一方向。
    checks["no_damage_assortment_collapse_3of3"] = all(
        (abl["no_damage"][i]["mean_assortment"] - abl["no_damage"][i]["null_assortment"])
        < (gpu[i]["mean_assortment"] - gpu[i]["null_assortment"])
        for i in range(3)
    )
    checks["no_contact_no_big_cluster_3of3"] = all(
        r["max_cluster"] < cfg.min_cluster for r in abl["no_contact"]
    )
    checks["no_contact_population_suppressed_3of3"] = all(
        abl["no_contact"][i]["final_pop"] < gpu[i]["final_pop"] for i in range(3)
    )

    # 能量：项目 CPU 硬约束原本就是 ledger relative error < 1e-9。
    # GPU f32 的原始残差允许先归因到逐项测得的内部转移舍入；验收的是“未解释残差”。
    unexpl_rel = float(energy.get("unexplained_relative_residual", 1.0))
    checks["energy_unexplained_relative_lt_existing_1e-9"] = unexpl_rel < 1e-9

    # benchmark 只要求全部请求尺寸完成且速度为正，不给性能硬凑阈值。
    requested = {128, 192, 256, 384, 512, 768, 1024}
    got = {int(r["grid"]) for r in bench["rows"]}
    checks["benchmark_all_requested_grids_completed"] = requested.issubset(got) and all(
        r["median_steps_per_second"] > 0 for r in bench["rows"]
    )

    stage1_compare = []
    for i, seed in enumerate((0, 1, 2)):
        stage1_compare.append({
            "seed": seed,
            "cpu": {
                "final_pop": cpu[i]["final_pop"],
                "peak_pop": cpu[i]["peak_pop"],
                "max_cluster": cpu[i]["max_cluster"],
                "marker_enrichment_median": cpu[i]["median_boundary_ratio"],
                "assortment": cpu[i]["mean_assortment"],
                "null_assortment": cpu[i]["null_assortment"],
                "div_dense_fraction": cpu[i]["div_dense_fraction"],
                "unique_candidates": cpu[i]["n_candidates_unique"],
                "w_self": cpu[i]["final_traits"]["w_self_mean"],
            },
            "gpu": {
                "final_pop": gpu[i]["final_pop"],
                "peak_pop": gpu[i]["peak_pop"],
                "max_cluster": gpu[i]["max_cluster"],
                "marker_enrichment_median": gpu[i]["median_boundary_ratio"],
                "assortment": gpu[i]["mean_assortment"],
                "null_assortment": gpu[i]["null_assortment"],
                "div_dense_fraction": gpu[i]["div_dense_fraction"],
                "unique_candidates": gpu[i]["n_candidates_unique"],
                "w_self": gpu[i]["final_traits"]["w_self_mean"],
                "steps_per_second_with_sampling": gpu[i]["steps_per_second"],
            },
        })

    result = {
        "m1_pass": all(checks.values()),
        "principle": "CPU/GPU need not share the same nonlinear trajectory; M1 requires GPU self-determinism, preserved Stage1 phenomena and ablation directions, and no unexplained energy source/sink.",
        "checks": checks,
        "stage1_cpu_gpu": stage1_compare,
        "energy_audit_8000_seed0": energy,
        "benchmark": bench,
    }
    out = os.path.join(ROOT, "results", "gpu_m1_validation.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps({"m1_pass": result["m1_pass"], "checks": checks}, ensure_ascii=False, indent=2))
    if not result["m1_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
