"""跑多种子实验，输出读数、报告、曲线和配置。

    python run_experiment.py --seeds 5
    python run_experiment.py --seed 0 --steps 4480 --shift 2240 --out runs/quick
"""

import argparse
import csv
import dataclasses
import datetime
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ctfield.config import FieldConfig  # noqa: E402
from ctfield.encoding import FixedEncoding  # noqa: E402
from ctfield.metrics import aggregate, summarize  # noqa: E402
from ctfield.report import render_report  # noqa: E402
from ctfield.runner import simulate  # noqa: E402
from ctfield.streams import build_stream  # noqa: E402

TUPLE_FIELDS = {"tau_i", "lam_i", "eta_i", "alpha_i", "exc_i", "kappa_i"}
INT_FIELDS = {"n", "m", "V", "L", "delay", "symbol_ticks", "seed"}


def parse_overrides(items):
    overrides = {}
    for item in items:
        key, _, value = item.partition("=")
        if key in TUPLE_FIELDS:
            overrides[key] = tuple(float(part) for part in value.split(","))
        elif key in INT_FIELDS:
            overrides[key] = int(value)
        else:
            overrides[key] = float(value)
    return overrides


def make_plots(agg, steps, shift, path):
    curves = agg["curves"]
    ticks = np.linspace(0, steps - 1, len(curves["ep"]))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Continuous-time conduction field: fixed-step integration, no branches", fontsize=12)

    ax = axes[0][0]
    ax.plot(ticks, curves["ep"], label="e_pred (learned)")
    ax.plot(ticks, curves["ea"], label="e_act (learned)")
    ax.plot(ticks, curves["base_p"], label="persistence baseline (u)", linestyle="--")
    ax.plot(ticks, curves["base_a"], label="constant baseline (y)", linestyle="--")
    ax.axvline(shift, color="gray", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_title("continuous mismatch (exponential moving average)")
    ax.set_xlabel("integration step")
    ax.legend(fontsize=7)

    ax = axes[0][1]
    names = ["dialogue", "tool", "correction"]
    x = np.arange(len(names))
    early = [agg["values"][f"{n}_ea_early"]["mean"] for n in names]
    late = [agg["values"][f"{n}_ea_late"]["mean"] for n in names]
    ax.bar(x - 0.18, early, width=0.36, label="early")
    ax.bar(x + 0.18, late, width=0.36, label="late")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title("e_act per stream")
    ax.legend(fontsize=8)

    ax = axes[1][0]
    for key, label in (("k0", "K_0 (10 steps)"), ("k1", "K_1 (100 steps)"), ("k2", "K_2 (1000 steps)")):
        ax.plot(ticks, curves[key], label=label)
    ax.set_title("conduction field norms")
    ax.set_xlabel("integration step")
    ax.legend(fontsize=8)

    ax = axes[1][1]
    ax.plot(ticks, curves["acc"], label="sampling hit rate")
    ax.axhline(1.0 / 11.0, color="gray", linestyle=":", label="chance")
    ax.axvline(shift, color="gray", linewidth=0.8)
    ax.set_ylim(0, 1)
    ax.set_title("sampled-symbol hit rate (t -> result at t+Δ)")
    ax.set_xlabel("integration step")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--steps", type=int, default=8960)
    parser.add_argument("--shift", type=int, default=4480)
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--seed-note", type=str, default="")
    parser.add_argument("--feedback", action="store_true", help="把场自己的采样回灌到回答位输入流（闭环）")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    overrides = parse_overrides(args.override)
    base = dataclasses.replace(FieldConfig(), **overrides)
    cycle_ticks = 14 * base.symbol_ticks
    problems = []
    if args.steps % cycle_ticks != 0:
        problems.append(f"--steps 必须是 {cycle_ticks} 的整数倍")
    if args.shift % cycle_ticks != 0:
        problems.append(f"--shift 必须是 {cycle_ticks} 的整数倍")
    if not 0 < args.shift < args.steps:
        problems.append("--shift 必须落在 (0, steps) 内")
    if args.steps < 2 * base.delay:
        problems.append("--steps 必须 ≥ 2×delay")
    field_lengths = {len(base.tau_i), len(base.lam_i), len(base.eta_i), len(base.alpha_i), len(base.exc_i), len(base.kappa_i)}
    if field_lengths != {base.L}:
        problems.append("L 必须等于 tau_i/lam_i/eta_i/alpha_i/exc_i/kappa_i 的长度")
    if problems:
        raise SystemExit("参数错误: " + "; ".join(problems))

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = pathlib.Path(args.out) if args.out else pathlib.Path("runs") / timestamp
    out.mkdir(parents=True, exist_ok=True)

    runs = []
    keep = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        cfg = dataclasses.replace(base, seed=seed)
        encoding = FixedEncoding(cfg, seed)
        stream = build_stream(cfg, encoding, T=args.steps, t_shift=args.shift)
        trace = simulate(cfg, stream, seed, feedback=args.feedback)
        summary = summarize(trace, cfg)
        runs.append(summary)
        keep.append(seed)
        (out / f"metrics_seed{seed}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        np.savez(
            out / f"weights_seed{seed}.npz",
            K=trace.k_final,
            W=trace.w_final,
            P=trace.p_final,
            Q=trace.q_final,
        )
        passed = sum(summary["flags"].values())
        print(
            f"seed {seed}: ep_drop_early={summary['values']['ep_drop_early']:.3f} "
            f"ea_drop_early={summary['values']['ea_drop_early']:.3f} "
            f"hit_late={summary['values']['emit_acc_late']:.3f} "
            f"flags={passed}/{len(summary['flags'])}",
            flush=True,
        )

    agg = aggregate(runs)
    cfg0 = dataclasses.replace(base, seed=args.seed_start)
    (out / "config.json").write_text(
        json.dumps(dataclasses.asdict(cfg0), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out / "summary.json").write_text(json.dumps(agg, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "run.json").write_text(
        json.dumps(
            {
                "feedback": bool(args.feedback),
                "seeds": keep,
                "steps": args.steps,
                "shift": args.shift,
                "numpy": np.__version__,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )

    tuned_seeds = (0, 2, 4, 5, 8)
    seeds_in_run = list(range(args.seed_start, args.seed_start + args.seeds))
    tuned_here = [seed for seed in seeds_in_run if seed in tuned_seeds]
    clean_here = [seed for seed in seeds_in_run if seed not in tuned_seeds]
    if args.seed_start == 0:
        default_note = "参与调参，不构成无偏估计"
    else:
        # 如实标注哪些种子参与过调参（m=24: 0/4/5；eta_q=2: 0/2/8）。
        default_note = (
            "held-out；其中 seed "
            + "/".join(str(seed) for seed in tuned_here)
            + " 参与过调参；seeds "
            + "/".join(str(seed) for seed in clean_here)
            + " 完全未参与"
            if tuned_here
            else "held-out（未参与调参）"
        )
    seed_note = args.seed_note or default_note
    per_seed_passes = {seed: sum(run["flags"].values()) for seed, run in zip(keep, runs)}
    clean_seeds = clean_here
    clean_total = len(clean_seeds) * len(agg["flags"])
    clean_note = (
        f"；完全未参与调参的 seeds {'/'.join(str(seed) for seed in clean_seeds)}："
        f"{sum(per_seed_passes[seed] for seed in clean_seeds)}/{clean_total}"
        if clean_seeds
        else ""
    )
    report = render_report(
        agg,
        cfg0,
        {
            "timestamp": timestamp,
            "seed_range": f"{args.seed_start}–{args.seed_start + args.seeds - 1}",
            "seed_note": seed_note,
            "seed_start": args.seed_start,
            "clean_note": clean_note,
            "mode": (
                "闭环：对话回答位的输入码由场自己在 Δ 步前采样的 token 回灌；"
                "环境仍给出正确结果作为学习信号"
                if args.feedback
                else "开环：输入流全部由脚本环境给出（教师强制）"
            ),
        },
    )
    (out / "report.md").write_text(report, encoding="utf-8")

    curves = agg["curves"]
    ticks = np.linspace(0, args.steps - 1, len(curves["ep"])).astype(int)
    with open(out / "curves.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tick"] + list(curves.keys()))
        for i in range(len(ticks)):
            writer.writerow([int(ticks[i])] + [f"{curves[key][i]:.6g}" for key in curves])

    if args.no_plots:
        print("(plots skipped)")
    else:
        make_plots(agg, args.steps, args.shift, out / "curves.png")
        print(f"figure: {out / 'curves.png'}")

    total_flags = agg["n_runs"] * len(agg["flags"])
    passed_flags = sum(agg["flags"].values())
    print(
        f"\nseeds={args.seed_start}–{args.seed_start + agg['n_runs'] - 1}  "
        f"judge pass={passed_flags}/{total_flags}  "
        f"ep {agg['values']['ep_early']['mean']:.3e} -> {agg['values']['ep_late']['mean']:.3e}  "
        f"ea {agg['values']['ea_early']['mean']:.3e} -> {agg['values']['ea_late']['mean']:.3e}  "
        f"hit {agg['values']['emit_acc_late']['mean']:.3f}"
    )
    print(f"output: {out.resolve()}")


if __name__ == "__main__":
    main()
