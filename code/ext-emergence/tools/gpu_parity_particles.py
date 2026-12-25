"""GPU-2 验收：粒子读取局部场 CPU/GPU 逐粒子 parity。

用法：
    .\\.venv-gpu\\Scripts\\python.exe tools\\gpu_parity_particles.py --grid 192 --steps 100 --reps 20

判据（先写死）：
- GPU 用 f32 位置算出的格坐标 (ix,iy) 与 CPU 用"同一 f32 位置"算出的格坐标 100% 相同；
- 同时报告 GPU 格 vs CPU f64 位置的格不一致数（预期 0，但不假设）；
- 存活粒子的 resource/damage 绝对误差 < 1e-6，marker 每个通道 < 1e-6；
- 读场前后 GPU 场校验和不变（证明只读）；
- 死槽不参与比较。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife.config import Config  # noqa: E402
from alife.engine import Engine  # noqa: E402
from alife.gpu.fields import GPUFields  # noqa: E402
from alife.gpu.particles import GPUParticles  # noqa: E402


def cells_from_pos(x: np.ndarray, y: np.ndarray, G: int) -> tuple[np.ndarray, np.ndarray]:
    ix = np.clip(x.astype(np.int64), 0, G - 1)
    iy = np.clip(y.astype(np.int64), 0, G - 1)
    return ix, iy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=192)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = Config(grid=args.grid, seed=args.seed)
    eng = Engine(cfg)
    for _ in range(args.steps):
        eng.step()

    gpu_fields = GPUFields(cfg)
    gpu_fields.load_from_cpu_fields(eng.fields)
    gpu_parts = GPUParticles(cfg)
    gpu_parts.load_from_cpu(eng.parts)

    # 读场前后场校验和（证明只读）
    before = {
        "resource": float(gpu_fields.resource_numpy().astype(np.float64).sum()),
        "marker": float(gpu_fields.marker_numpy().astype(np.float64).sum()),
        "damage": float(gpu_fields.damage.to_numpy().astype(np.float64).sum()),
    }
    t0 = time.perf_counter()
    for _ in range(args.reps):
        gpu_parts.read_fields(gpu_fields)
    import taichi as ti

    ti.sync()
    t_read = (time.perf_counter() - t0) / args.reps
    after = {
        "resource": float(gpu_fields.resource_numpy().astype(np.float64).sum()),
        "marker": float(gpu_fields.marker_numpy().astype(np.float64).sum()),
        "damage": float(gpu_fields.damage.to_numpy().astype(np.float64).sum()),
    }

    loc = gpu_parts.local_numpy()
    alive = eng.parts.alive.astype(bool)
    gpu_alive = loc["alive"].astype(bool)
    n_act = int(alive.sum())

    ix64, iy64 = cells_from_pos(eng.parts.x, eng.parts.y, cfg.grid)
    ix32, iy32 = cells_from_pos(eng.parts.x.astype(np.float32), eng.parts.y.astype(np.float32), cfg.grid)

    idx = np.flatnonzero(alive)
    mism_alive = int(np.sum(gpu_alive[idx] != 1))
    mism32 = int(np.sum((loc["ix"][idx] != ix32[idx]) | (loc["iy"][idx] != iy32[idx])))
    mism64 = int(np.sum((loc["ix"][idx] != ix64[idx]) | (loc["iy"][idx] != iy64[idx])))

    cpu_res = eng.fields.resource[iy32[idx], ix32[idx]]
    cpu_dmg = eng.fields.damage[iy32[idx], ix32[idx]]
    cpu_mk = eng.fields.marker[:, iy32[idx], ix32[idx]].T  # (n_act, C)

    err_res = float(np.abs(loc["resource"][idx] - cpu_res).max()) if n_act else 0.0
    err_dmg = float(np.abs(loc["damage"][idx] - cpu_dmg).max()) if n_act else 0.0
    err_mk = float(np.abs(loc["marker"][idx] - cpu_mk).max()) if n_act else 0.0
    ro_ok = all(abs(before[k] - after[k]) < 1e-9 for k in before)

    ok = mism_alive == 0 and mism32 == 0 and err_res < 1e-6 and err_dmg < 1e-6 and err_mk < 1e-6 and ro_ok
    print(f"grid={args.grid} steps={args.steps} alive={n_act} gpu_capacity={gpu_parts.N}")
    print(f"  alive_flag_mismatch={mism_alive}")
    print(f"  cell_mismatch_vs_f32={mism32} (硬判据必须 0)")
    print(f"  cell_mismatch_vs_f64={mism64} (报告项)")
    print(f"  abs_err resource={err_res:.3e} marker={err_mk:.3e} damage={err_dmg:.3e}")
    print(f"  read_only_checksum_ok={ro_ok}  read_cost={t_read*1000:.3f} ms/call ({args.reps} reps)")
    print("GPU2_PARITY:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
