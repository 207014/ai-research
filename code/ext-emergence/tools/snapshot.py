"""快照工具：跑一小段并输出接触表 PNG / GIF，用于肉眼检查空间结构。

用法（在 D:\\智能涌现 下）：
    python tools/snapshot.py --steps 2500 --out results/snap_boom \
        --frac 1.0 --u 0.004 --regen 0.0006 --maintenance 0.0015
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife import render  # noqa: E402
from alife.config import Config  # noqa: E402
from alife.experiment import run_once  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frame-every", type=int, default=40)
    ap.add_argument("--regen", type=float, default=0.0006)
    ap.add_argument("--maintenance", type=float, default=0.0015)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--u", type=float, default=0.004)
    ap.add_argument("--damage", type=float, default=0.0035)
    ap.add_argument("--shield", type=float, default=1.5)
    ap.add_argument("--nmax", type=int, default=6000)
    args = ap.parse_args()

    cfg = Config(
        seed=args.seed,
        steps=args.steps,
        frame_every=args.frame_every,
        resource_regen=args.regen,
        maintenance=args.maintenance,
        init_resource_frac=args.frac,
        init_u=args.u,
        damage_base=args.damage,
        shield_half=args.shield,
        n_max=args.nmax,
    )
    res = run_once(cfg, steps=args.steps, record_frames=True)
    frames = res["frames"]
    os.makedirs(args.out, exist_ok=True)
    npz = os.path.join(args.out, "frames.npz")
    np.savez_compressed(npz, **render.frames_to_arrays(frames))
    outs = render.render_frames(npz, args.out, cfg.to_dict())
    s = res["summary"]
    print(
        f"pop_final={s['final_pop']} peak={s['peak_pop']} max_cluster={s['max_cluster']} "
        f"mean_frac_ge5={s['mean_frac_ge5']:.3f} ge10={s['mean_frac_ge10']:.3f} "
        f"boundary_med={s['median_boundary_ratio']:.2f} div_dense={s['div_dense_fraction']:.3f}"
    )
    print("outputs:", outs)


if __name__ == "__main__":
    main()
