"""Stage 2A 对照图：baseline(τ=0) vs transfer(τ=0.005) 逐种子柱状图。"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    s = json.load(open("results/stage2a/summary.json", encoding="utf-8"))
    base = s["groups"]["baseline"]["per_seed"]
    trans = s["groups"]["transfer"]["per_seed"]
    seeds = s["seeds"]
    metrics = [
        ("final_pop", "final population"),
        ("net_income_per_particle_step", "net energy / particle / step"),
        ("absorbed_over_injected", "absorbed / injected"),
        ("dense_survival_300", "dense survival @300"),
        ("sparse_survival_300", "sparse survival @300"),
        ("div_dense_fraction", "division in dense"),
        ("cluster_lifetime_p50", "cluster lifetime p50"),
        ("max_cluster", "max cluster"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.ravel()
    x = np.arange(len(seeds))
    for ax, (key, title) in zip(axes, metrics):
        b = [m[key] for m in base]
        t = [m[key] for m in trans]
        ax.bar(x - 0.2, b, width=0.38, label="baseline (tau=0)", color="#4c72b0")
        ax.bar(x + 0.2, t, width=0.38, label="transfer (tau=0.005)", color="#dd8452")
        ax.set_xticks(x)
        ax.set_xticklabels([f"seed {sd}" for sd in seeds])
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle("Stage 2A: contact energy transfer, 3 seeds x 8000 steps (pre-registered tau)", fontsize=11)
    fig.tight_layout()
    out = "results/stage2a/stage2a_compare.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
