"""整机 GPU vs CPU 对照：跑同一 seed/配置，比较种群轨迹与团簇指标。

用法：
    .\\.venv-gpu\\Scripts\\python.exe tools\\gpu_run_stage1.py --steps 2000 --grid 192 --seed 0
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from scipy.ndimage import label

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife.config import Config  # noqa: E402
from alife.engine import Engine  # noqa: E402
from alife.gpu.engine_gpu import EngineGPU  # noqa: E402


def observe(x, y, marker, G, C):
    if x.size == 0:
        return {"pop": 0, "max_cluster": 0, "assort": 0.0, "n_big": 0}
    ix = np.clip(x.astype(np.int64), 0, G - 1)
    iy = np.clip(y.astype(np.int64), 0, G - 1)
    occ = np.zeros((G, G), dtype=np.int64)
    np.add.at(occ, (iy, ix), 1)
    lab, nlab = label(occ > 0, structure=np.ones((3, 3), dtype=bool))
    labels = lab[iy, ix]
    sizes = np.bincount(labels, minlength=nlab + 1)
    big = int((sizes >= 30).sum()) - (1 if sizes[0] >= 30 else 0)
    # 同标记邻居比例
    cell_marker = np.zeros((C, G, G))
    np.add.at(cell_marker, (marker, iy, ix), 1.0)
    nb = np.zeros_like(cell_marker)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb += np.roll(np.roll(cell_marker, dy, axis=1), dx, axis=2)
    tot = nb.sum(axis=0)[iy, ix]
    same = nb[marker, iy, ix]
    has = tot > 0
    assort = float((same[has] / tot[has]).mean()) if has.any() else 0.0
    return {"pop": int(x.size), "max_cluster": int(sizes.max()), "assort": assort, "n_big": big}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--grid", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample", type=int, default=200)
    args = ap.parse_args()
    cfg = Config(grid=args.grid, seed=args.seed)

    cpu = Engine(cfg)
    gpu = EngineGPU(cfg)
    t0 = time.perf_counter()
    cpu_rows, gpu_rows = [], []
    for t in range(1, args.steps + 1):
        cpu.step()
        gpu.step()
        if t % args.sample == 0:
            p = cpu.parts
            act = p.active()
            cpu_rows.append(observe(p.x[act], p.y[act], p.marker[act], cfg.grid, cfg.markers) | {"t": t})
            gp = gpu.parts
            ga = gp.alive.to_numpy().astype(bool)
            gpu_rows.append(
                observe(
                    gp.pos_x.to_numpy()[ga], gp.pos_y.to_numpy()[ga], gp.marker.to_numpy()[ga],
                    cfg.grid, cfg.markers,
                )
                | {"t": t}
            )
    elapsed = time.perf_counter() - t0

    print(f"steps={args.steps} grid={args.grid} seed={args.seed} wall={elapsed:.1f}s")
    print(" t | CPU pop/big/max/assort | GPU pop/big/max/assort")
    for a, b in zip(cpu_rows, gpu_rows):
        print(
            f"{a['t']:5d} | {a['pop']:5d} {a['n_big']:3d} {a['max_cluster']:4d} {a['assort']:.2f} | "
            f"{b['pop']:5d} {b['n_big']:3d} {b['max_cluster']:4d} {b['assort']:.2f}"
        )
    cpu_pops = np.array([r["pop"] for r in cpu_rows], dtype=float)
    gpu_pops = np.array([r["pop"] for r in gpu_rows], dtype=float)
    rel = np.abs(gpu_pops - cpu_pops) / np.maximum(1.0, cpu_pops)
    print(f"pop rel diff: mean={rel.mean():.3f} max={rel.max():.3f}")
    print(f"CPU div_total={cpu.div_total}; GPU 分裂计数在 kernel 内进行，未单独回传统计")
    print("CPU final resource", round(cpu.fields.total_resource(), 1), "GPU final resource", round(gpu.fields.total_resource(), 1))


if __name__ == "__main__":
    main()
