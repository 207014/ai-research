"""GPU-1 验收脚本：化学场 CPU/GPU parity + 基准（审计后修订版）。

用法：
    .\\.venv-gpu\\Scripts\\python.exe tools\\gpu_parity_fields.py --grid 192 --steps 100 --bench 500 --reps 3
    .\\.venv-gpu\\Scripts\\python.exe tools\\gpu_parity_fields.py --grid 192 --steps 1000 --parity-only

判据（先写死，再跑；不提供阈值 CLI 覆盖）：
- 绝对误差：每个场的 max|GPU−CPU| < 1e-6（GPU f32 舍入级）
- 归一化误差：||GPU−CPU||₂ / ||初始 CPU 场||₂ < 1e-5（避免 marker 衰减后相对误差虚高）
- 资源非负、所有场有限
- 长跑（--steps 1000）同样用绝对误差判据，防止"相对误差线性膨胀"误判
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife.config import Config  # noqa: E402
from alife.world import Fields  # noqa: E402
from alife.gpu.fields import GPUFields  # noqa: E402


def errors(a: np.ndarray, b: np.ndarray, init_norm: float) -> tuple[float, float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    abs_err = float(np.abs(a - b).max())
    rel_init = float(np.linalg.norm(a - b) / max(1e-12, init_norm))
    return abs_err, rel_init


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=192)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--bench", type=int, default=500)
    ap.add_argument("--reps", type=int, default=3, help="基准重复次数，报告 min/median")
    ap.add_argument("--parity-only", action="store_true")
    args = ap.parse_args()

    cfg = Config(grid=args.grid, seed=0)
    cpu = Fields(cfg, np.random.default_rng(12345))
    rng = np.random.default_rng(12346)
    cpu.marker[:] = rng.random((cfg.markers, cfg.grid, cfg.grid)).astype(np.float64)

    gpu = GPUFields(cfg)
    gpu.load_from_cpu_fields(cpu)
    init_norms = {
        "resource": float(np.linalg.norm(cpu.resource)),
        "marker": float(np.linalg.norm(cpu.marker)),
        "grad": 1.0,  # 梯度在最后单独初始化后再算
        "damage(static)": float(np.linalg.norm(cpu.damage)),
    }

    for _ in range(args.steps):
        # 与 engine.step 的顺序一致：先资源再生，再标记扩散+衰减
        delta = cfg.resource_regen * (cpu.target - cpu.resource)
        cpu.resource += delta
        cpu.diffuse_markers(cfg.marker_diffusion, cfg.marker_decay)
        gpu.step_regen()
        gpu.step_diffuse()
    cpu.compute_gradients()
    gpu.compute_gradients()
    init_norms["grad"] = float(np.linalg.norm(cpu.grad)) or 1.0

    checks = {
        "resource": (cpu.resource, gpu.resource_numpy()),
        "marker": (cpu.marker, gpu.marker_numpy()),
        "grad": (cpu.grad, gpu.grad_numpy()),
        "damage(static)": (cpu.damage, gpu.damage.to_numpy()),
    }
    ok = True
    print(f"grid={args.grid} steps={args.steps} dtype=GPU f32 / CPU f64")
    for name, (a, b) in checks.items():
        abs_err, rel_init = errors(a, b, init_norms[name])
        passed = abs_err < 1e-6 and rel_init < 1e-5
        ok = ok and passed
        print(
            f"  {name:14s} abs={abs_err:.3e} rel_initial={rel_init:.3e}  "
            f"{'PASS' if passed else 'FAIL'}"
        )
    assert np.isfinite(cpu.resource).all() and np.isfinite(gpu.resource_numpy()).all()
    assert (gpu.resource_numpy() >= -1e-6).all()
    print("  non-negativity & finiteness: PASS")

    if not args.parity_only:
        # 基准：只含 regen+diffuse（不含梯度 kernel），CPU/GPU 各自多次重复
        def cpu_bench(n: int) -> None:
            for _ in range(n):
                d = cfg.resource_regen * (cpu.target - cpu.resource)
                cpu.resource += d
                cpu.diffuse_markers(cfg.marker_diffusion, cfg.marker_decay)

        cpu_times, gpu_times = [], []
        import taichi as ti

        for _ in range(args.reps):
            t0 = time.perf_counter()
            cpu_bench(args.bench)
            cpu_times.append(time.perf_counter() - t0)
            gpu.step_regen()
            gpu.step_diffuse()
            ti.sync()
            t0 = time.perf_counter()
            for _ in range(args.bench):
                gpu.step_regen()
                gpu.step_diffuse()
            ti.sync()
            gpu_times.append(time.perf_counter() - t0)
        print(
            f"bench {args.bench} steps x {args.reps} reps (regen+diffuse only, no copies, no render):\n"
            f"  CPU: {[round(args.bench/t, 1) for t in cpu_times]} steps/s  "
            f"median={args.bench/np.median(cpu_times):.1f}  best={args.bench/min(cpu_times):.1f}\n"
            f"  GPU: {[round(args.bench/t, 1) for t in gpu_times]} steps/s  "
            f"median={args.bench/np.median(gpu_times):.1f}  best={args.bench/min(gpu_times):.1f}\n"
            f"  speedup(median)={np.median(cpu_times)/np.median(gpu_times):.2f}x  "
            f"speedup(best)={min(cpu_times)/min(gpu_times):.2f}x"
        )

    print("GPU1_PARITY:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
