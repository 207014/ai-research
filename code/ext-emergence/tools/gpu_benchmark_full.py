"""EngineGPU v2 完整主循环尺寸基准（不含 Observer/渲染/host 状态搬运）。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import taichi as ti

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife.config import Config  # noqa: E402
from alife.gpu.engine_gpu import EngineGPU  # noqa: E402


def load_overrides(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        chosen = json.load(fh).get("chosen")
    if not chosen:
        raise SystemExit(f"{path} 没有 chosen")
    return dict(chosen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", type=int, nargs="+", default=[128, 192, 256, 384, 512, 768, 1024])
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--calibration", default="results/calibration.json")
    ap.add_argument("--out", default="results/gpu_benchmark_full.json")
    args = ap.parse_args()
    base = load_overrides(args.calibration)
    rows = []
    for grid in args.grids:
        cfg = Config(**base)
        cfg.grid = int(grid)
        cfg.seed = 0
        eng = EngineGPU(cfg)
        for _ in range(args.warmup):
            eng.step()
        ti.sync()
        rates = []
        for _rep in range(args.reps):
            t0 = time.perf_counter()
            for _ in range(args.steps):
                eng.step()
            ti.sync()
            dt = time.perf_counter() - t0
            rates.append(float(args.steps / max(dt, 1e-12)))
        row = {
            "grid": int(grid),
            "warmup": int(args.warmup),
            "steps_per_rep": int(args.steps),
            "reps": int(args.reps),
            "steps_per_second": rates,
            "median_steps_per_second": float(np.median(rates)),
            "best_steps_per_second": float(max(rates)),
            "alive_after": int(eng.alive_count()),
        }
        rows.append(row)
        print(
            f"grid={grid:4d} median={row['median_steps_per_second']:.1f} "
            f"best={row['best_steps_per_second']:.1f} alive={row['alive_after']}"
        )
    out = {"engine": "gpu-vulkan-v2", "rows": rows}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
