"""命令行入口。

常用（在 D:\\智能涌现 下执行）：
    python -m alife.run smoke          # 冒烟测试，确认引擎能跑
    python -m alife.run calibrate      # 能量标定（预先声明选择规则）
    python -m alife.run stage1         # 阶段 1 正式实验：3 个种子
    python -m alife.run ablate         # 消融实验
    python -m alife.run render         # 出 GIF / 指标图
    python -m alife.run all            # 标定 -> 正式 -> 消融 -> 出图
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import experiment as exp
from .config import Config


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def cmd_smoke(args: argparse.Namespace) -> None:
    res = exp.run_once(Config(steps=args.steps), steps=args.steps)
    s = res["summary"]
    print(
        f"smoke ok: steps={s['steps']} pop={s['final_pop']} "
        f"ledger={s['ledger_relative_error']:.2e} "
        f"perf={s['steps_per_second']:.0f} steps/s"
    )


def cmd_calibrate(args: argparse.Namespace) -> None:
    result = exp.calibrate(args.out, steps=args.steps)
    print(f"{'idx':>3} {'final':>6} {'peak':>6} {'min':>5} {'maxclu':>6} {'steps/s':>8} {'ok_final':>8} {'never_ext':>9} selected")
    for row in result["rows"]:
        print(
            f"{row['index']:>3} {row['final_pop']:>6} {row['peak_pop']:>6} {row['min_pop']:>5} "
            f"{row['max_cluster']:>6} {row['steps_per_second']:>8.0f} "
            f"{str(row['ok_final']):>8} {str(row['never_extinct']):>9} {row['selected']}"
        )
    print("chosen:", result["chosen"])
    if result["chosen"] is None:
        print("警告：没有任何配置满足预先声明的存活区间；请如实报告，不要手工挑种子。", file=sys.stderr)


def _base_overrides(args: argparse.Namespace) -> dict:
    if args.calibration and os.path.exists(args.calibration):
        cal = _load(args.calibration)
        if cal.get("chosen"):
            return dict(cal["chosen"])
        raise SystemExit(
            f"标定文件 {args.calibration} 没有 chosen 配置：先跑 `python -m alife.run calibrate` 或直接指定 --config。"
        )
    if args.config:
        return _load(args.config)
    raise SystemExit("需要 --calibration results/calibration.json 或 --config <json>")


def _apply_engine_knobs(over: dict, args: argparse.Namespace) -> dict:
    """把工程上限（容量/世界尺寸/采样与存帧频率）从 CLI 合并进配置。

    这些只是工程旋钮，不改变任何生命规则；默认值与冻结基线一致（192/1200/6000/100/50）。
    """
    out = dict(over)
    for attr, key in (
        ("grid", "grid"),
        ("nmax", "n_max"),
        ("ninit", "n_init"),
        ("sample_every", "sample_every"),
        ("frame_every", "frame_every"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            out[key] = int(value)
    return out


def cmd_stage1(args: argparse.Namespace) -> None:
    over = _apply_engine_knobs(_base_overrides(args), args)
    summary = exp.experiment(over, args.seeds, args.out, steps=args.steps, record_seed=args.record_seed)
    print(
        f"stage1: seeds_with_candidate={summary['seeds_with_candidate']}/{summary['n_seeds']} "
        f"unique_candidates_median={summary['unique_candidates_median']} "
        f"candidate_events_median={summary['candidate_events_median']} "
        f"final_pop_median={summary['final_pop_median']:.0f}"
    )


def cmd_ablate(args: argparse.Namespace) -> None:
    over = _apply_engine_knobs(_base_overrides(args), args)
    exp.ablation(over, args.seeds, args.out, steps=args.steps)


def cmd_multiworld(args: argparse.Namespace) -> None:
    over = _apply_engine_knobs(_base_overrides(args), args)
    summary = exp.multiworld(
        over,
        args.worlds,
        args.out,
        steps=args.steps,
        base_seed=args.base_seed,
        record_first=args.record_first,
    )
    med = summary["median"]
    print(
        f"multiworld: worlds={summary['worlds']} steps={summary['steps']} "
        f"final_pop_median={med['final_pop']:.0f} max_cluster_median={med['max_cluster']:.0f} "
        f"unique_candidate_median={med['n_candidates_unique']:.0f}"
    )


def cmd_stage2a_calibrate(args: argparse.Namespace) -> None:
    over = _base_overrides(args)
    res = exp.stage2a_calibrate(args.out, over, steps=args.steps, seed=args.seed)
    print(f"{'tau':>7} {'final':>6} {'peak':>6} {'min':>5} {'maxclu':>6} {'gross/abs':>9} {'loss':>6} {'ok_surv':>8} {'ok_flux':>8} selected")
    for row in res["rows"]:
        print(
            f"{row['tau']:>7.3f} {row['final_pop']:>6} {row['peak_pop']:>6} {row['min_pop']:>5} "
            f"{row['max_cluster']:>6} {row['gross_frac']:>9.3f} {row['loss_frac']:>6.2f} "
            f"{str(row['ok_survive']):>8} {str(row['ok_flux']):>8} {row['selected']}"
        )
    print("chosen tau:", res["chosen"])
    if res["chosen"] is None:
        print("警告：没有 τ 同时满足存活与流量规则；按预注册必须停止，不得手工挑 τ。", file=sys.stderr)


def cmd_stage2a(args: argparse.Namespace) -> None:
    over = _apply_engine_knobs(_base_overrides(args), args)
    tau = args.tau
    if tau is None:
        if not os.path.exists(args.stage2a_calibration):
            raise SystemExit(f"缺少 τ 标定文件 {args.stage2a_calibration}，先跑 stage2a-calibrate。")
        cal = _load(args.stage2a_calibration)
        tau = cal.get("chosen")
        if tau is None:
            raise SystemExit("τ 标定没有 chosen（没有候选通过规则）；按预注册不得继续跑正式对照。")
    summary = exp.stage2a_experiment(
        over, args.seeds, args.out, float(tau), steps=args.steps, frozen_dir=args.frozen
    )
    print(f"stage2a tau={summary['tau']} steps={summary['steps']} seeds={summary['seeds']}")
    print(f"freeze_ok={summary['freeze_ok']} (diffs={len(summary['freeze_diffs'])})")
    print(f"directional_effects={summary['n_effects_directional']}/{len(exp.STAGE2A_PRIMARY)}")
    for key, eff in summary["effects"].items():
        b = summary["groups"]["baseline"]["median"][key]
        t = summary["groups"]["transfer"]["median"][key]
        print(f"  {key:>34}: baseline={b:.4g} transfer={t:.4g} direction={eff['direction']} (up {eff['n_up']}/3, down {eff['n_down']}/3)")
    if not summary["freeze_ok"]:
        print("警告：τ=0 基线没有与 stage1-frozen 逐位一致，冻结失效！", file=sys.stderr)


def cmd_render(args: argparse.Namespace) -> None:
    from . import render

    with open(os.path.join(args.dir, "summary.json"), encoding="utf-8") as fh:
        summary = json.load(fh)
    cfg = Config()
    # summary 里保存的是 overrides，不是完整 config；用默认值补全网格等绘图参数。
    for k, v in (summary.get("config") or {}).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    seed_dir = args.dir
    for name in sorted(os.listdir(seed_dir)):
        if name.startswith("seed") and name.endswith("_frames.npz"):
            outs = render.render_frames(os.path.join(seed_dir, name), seed_dir, cfg.to_dict())
            print("rendered:", outs)
        if name.startswith("seed") and name.endswith(".json") and "frames" not in name:
            out_png = os.path.join(seed_dir, name.replace(".json", "_metrics.png"))
            render.plot_metrics(os.path.join(seed_dir, name), out_png)
            print("rendered:", out_png)


def cmd_all(args: argparse.Namespace) -> None:
    exp.calibrate(args.calibration, steps=args.cal_steps)
    over = _apply_engine_knobs(
        _base_overrides(argparse.Namespace(calibration=args.calibration, config=None)), args
    )
    summary = exp.experiment(over, args.seeds, args.out, steps=args.steps, record_seed=args.record_seed)
    exp.ablation(over, args.seeds, os.path.join(args.out, "..", "ablation"), steps=args.steps)
    print("stage1 summary:", json.dumps({k: v for k, v in summary.items() if k not in ("per_seed", "config")}, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m alife.run", description="原始规则人工生命实验场")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("smoke", help="冒烟测试")
    p.add_argument("--steps", type=int, default=300)
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("calibrate", help="能量参数标定")
    p.add_argument("--steps", type=int, default=exp.CALIBRATION_STEPS)
    p.add_argument("--out", default="results/calibration.json")
    p.set_defaults(func=cmd_calibrate)

    def add_engine_knobs(p: argparse.ArgumentParser) -> None:
        """工程上限（不改变生命规则；默认值 = 冻结基线，便于对照）。"""
        p.add_argument("--grid", type=int, default=None, help="世界边长（默认 192）")
        p.add_argument("--ninit", type=int, default=None, help="初始粒子数（默认 1200）")
        p.add_argument("--nmax", type=int, default=None, help="粒子容量上限（默认 6000，可按内存放大）")
        p.add_argument("--sample-every", type=int, default=None, help="采样频率（默认 100 步）")
        p.add_argument("--frame-every", type=int, default=None, help="存帧频率（默认 50 步）")

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
        p.add_argument("--steps", type=int, default=8000, help="默认 8000（与 RULES.md 的正式实验协议一致）")
        p.add_argument("--calibration", default="results/calibration.json")
        p.add_argument("--config", default=None)
        p.add_argument("--record-seed", type=int, default=0)
        add_engine_knobs(p)

    p = sub.add_parser("stage1", help="阶段 1 正式实验")
    add_common(p)
    p.add_argument("--out", default="results/stage1")
    p.set_defaults(func=cmd_stage1)

    p = sub.add_parser("ablate", help="消融实验")
    add_common(p)
    p.add_argument("--out", default="results/ablation")
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser("multiworld", help="多世界：同一套规则 + 独立 seed（互不通信）")
    add_common(p)
    p.add_argument("--worlds", type=int, default=2)
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--record-first", action="store_true", help="只为 world_000 记录帧")
    p.add_argument("--out", default="results/multiworld")
    p.set_defaults(func=cmd_multiworld)

    # ---- Stage 2A：接触能量转移 ----
    p = sub.add_parser("stage2a-calibrate", help="Stage 2A：τ 标定（预注册规则）")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calibration", default="results/calibration.json")
    p.add_argument("--config", default=None)
    p.add_argument("--out", default="results/stage2a/calibration.json")
    p.set_defaults(func=cmd_stage2a_calibrate)

    p = sub.add_parser("stage2a", help="Stage 2A：baseline(tau=0) vs transfer-only")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--stage2a-calibration", default="results/stage2a/calibration.json")
    p.add_argument("--frozen", default="results/stage1")
    p.add_argument("--calibration", default="results/calibration.json")
    p.add_argument("--config", default=None)
    p.add_argument("--out", default="results/stage2a")
    add_engine_knobs(p)
    p.set_defaults(func=cmd_stage2a)

    p = sub.add_parser("render", help="出图")
    p.add_argument("--dir", default="results/stage1")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("all", help="全流程")
    add_common(p)
    p.add_argument("--out", default="results/stage1")
    p.add_argument("--cal-steps", type=int, default=exp.CALIBRATION_STEPS)
    p.set_defaults(func=cmd_all)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
