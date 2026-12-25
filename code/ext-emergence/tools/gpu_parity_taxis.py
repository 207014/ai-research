"""GPU-3/GPU-4 验收：趋化/移动 + 摄取/分泌/成本/损伤，一步 CPU/GPU 结构 parity。

用法：
    .\\.venv-gpu\\Scripts\\python.exe tools\\gpu_parity_taxis.py --grid 192 --steps 100

判据（先写死，不提供 CLI 覆盖）：
- noise=0 一步：vx/vy 绝对误差 < 1e-4；位置（环面差）< 1e-4；能量 < 1e-4；resource < 1e-3；
- clamp：人为把某个粒子 w 拉大，CPU/GPU 速度都必须 ≤ v_max（+1e-5 容差）；
- GPU 确定性：同 seed/step 两次运行位置逐位相等；
- 统计（noise>0）：20 步后无 NaN、速度分布均值/std 合理（std 与 CPU 同配置相对差 <20% 为通过，报实际值）；
- 明确不做：死亡、分裂、账本。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife.config import Config  # noqa: E402
from alife.engine import Engine  # noqa: E402
from alife.gpu.fields import GPUFields  # noqa: E402
from alife.gpu.particles import GPUParticles  # noqa: E402


def wrap_diff(a: np.ndarray, b: np.ndarray, G: float) -> np.ndarray:
    d = np.mod(a - b + G / 2.0, G) - G / 2.0
    return np.abs(d)


def cpu_step_no_death(eng: Engine, rng: np.random.Generator, noise: float) -> dict:
    """复刻 engine.step 的场/粒子相位，但跳过死亡与分裂（GPU-3/4 范围）。"""
    cfg, p, f = eng.cfg, eng.parts, eng.fields
    G = cfg.grid
    # 1) 资源再生
    delta = cfg.resource_regen * (f.target - f.resource)
    f.resource += delta
    act = p.active()
    x = p.x[act]
    y = p.y[act]
    ix = np.clip(x.astype(np.int64), 0, G - 1)
    iy = np.clip(y.astype(np.int64), 0, G - 1)
    cell = iy * G + ix
    # 2) 分泌 + 3) 扩散
    np.add.at(f.marker, (p.marker[act], iy, ix), cfg.emit_rate)
    f.diffuse_markers(cfg.marker_diffusion, cfg.marker_decay)
    # 4) 吸收
    Rloc = f.resource[iy, ix]
    demand = np.minimum(p.u[act] * Rloc, cfg.absorb_cap)
    cell_demand = np.bincount(cell, weights=demand, minlength=G * G)
    Rflat = f.resource.reshape(-1)
    scale = np.ones(G * G)
    nz = cell_demand > 0
    scale[nz] = np.minimum(1.0, Rflat[nz] / (cell_demand[nz] + 1e-12))
    actual = demand * scale[cell]
    np.add.at(Rflat, cell, -actual)
    p.energy[act] += actual
    # 5) 梯度 + 6) 趋化/移动
    f.compute_gradients()
    g = f.grad.reshape(cfg.markers + 1, 2, G * G)[:, :, cell].transpose(2, 0, 1)
    v = np.einsum("nc,nck->nk", p.w[act], g) * cfg.force_scale
    speed = np.linalg.norm(v, axis=1)
    too_fast = speed > cfg.v_max
    v[too_fast] *= (cfg.v_max / speed[too_fast])[:, None]
    if noise > 0:
        v = v + rng.normal(0.0, noise, size=v.shape)
    nx = np.mod(x + v[:, 0], G)
    ny = np.mod(y + v[:, 1], G)
    p.x[act] = nx
    p.y[act] = ny
    # 7) 成本
    cost = cfg.maintenance + cfg.move_cost * (v * v).sum(axis=1) + cfg.emit_cost
    e = p.energy
    pay = np.minimum(cost, e[act])
    e[act] -= pay
    starved = pay < cost
    # 8) 占据/邻域 + 损伤
    ix2 = np.clip(nx.astype(np.int64), 0, G - 1)
    iy2 = np.clip(ny.astype(np.int64), 0, G - 1)
    cell2 = iy2 * G + ix2
    occ = np.bincount(cell2, minlength=G * G).reshape(G, G).astype(float)
    local = occ.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            local += np.roll(np.roll(occ, dy, axis=0), dx, axis=1)
    nb = local[iy2, ix2]
    own = f.marker[p.marker[act], iy2, ix2]
    exposed = (1 - own / (own + cfg.shield_half)) * (1 - nb / (nb + cfg.nb_half))
    dmg = f.damage[iy2, ix2] * exposed
    pay_dmg = np.minimum(dmg, e[act])
    e[act] -= pay_dmg
    hurt = pay_dmg < dmg
    return {
        "pos": np.stack([nx, ny], axis=1),
        "v": v,
        "energy": e[act].copy(),
        "resource": f.resource.copy(),
        "marker": f.marker.copy(),
        "starved": starved,
        "hurt": hurt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=192)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--stats-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = Config(grid=args.grid, seed=args.seed)
    eng = Engine(cfg)
    for _ in range(args.steps):
        eng.step()

    # ---------- noise=0 一步结构 parity ----------
    cfg.noise = 0.0
    gpu_fields = GPUFields(cfg)
    gpu_fields.load_from_cpu_fields(eng.fields)
    gpu_parts = GPUParticles(cfg)
    gpu_parts.load_from_cpu(eng.parts)
    cpu = cpu_step_no_death(eng, np.random.default_rng(0), noise=0.0)
    gpu_parts.step_particle_phase(gpu_fields, step=10_000, noise=0.0)
    g = gpu_parts.state_numpy()
    act = g["alive"].astype(bool)
    idx = np.flatnonzero(act)

    err_v = float(np.abs(g["vx"][idx] - cpu["v"][:, 0]).max()) if idx.size else 0.0
    err_v = max(err_v, float(np.abs(g["vy"][idx] - cpu["v"][:, 1]).max()) if idx.size else 0.0)
    err_pos = float(wrap_diff(g["x"][idx], cpu["pos"][:, 0], cfg.grid).max()) if idx.size else 0.0
    err_pos = max(err_pos, float(wrap_diff(g["y"][idx], cpu["pos"][:, 1], cfg.grid).max()) if idx.size else 0.0)
    err_e = float(np.abs(g["energy"][idx] - cpu["energy"]).max()) if idx.size else 0.0
    err_r = float(np.abs(gpu_fields.resource_numpy() - cpu["resource"]).max())

    # ---------- clamp ----------
    # 把所有存活粒子的 w 拉大（同一份数据同时改 CPU/GPU），一步后速度必须被 clamp
    eng.parts.w[eng.parts.active()] = 100.0
    gpu_parts.w.from_numpy(np.ascontiguousarray(eng.parts.w.astype(np.float32)))
    cpu2 = cpu_step_no_death(eng, np.random.default_rng(0), noise=0.0)
    gpu_parts.step_particle_phase(gpu_fields, step=20_000, noise=0.0)
    g2 = gpu_parts.state_numpy()
    idx2 = np.flatnonzero(g2["alive"].astype(bool))
    cpu_speed = np.linalg.norm(cpu2["v"], axis=1)
    gpu_speed = np.sqrt(g2["vx"][idx2] ** 2 + g2["vy"][idx2] ** 2)
    clamp_ok = bool(
        (cpu_speed <= cfg.v_max + 1e-5).all() and (gpu_speed <= cfg.v_max + 1e-5).all()
    )

    # ---------- GPU 确定性 ----------
    cfg.noise = 0.02
    gf_a = GPUFields(cfg)
    gf_a.load_from_cpu_fields(eng.fields)
    gf_b = GPUFields(cfg)
    gf_b.load_from_cpu_fields(eng.fields)
    p_a = GPUParticles(cfg)
    p_a.load_from_cpu(eng.parts)
    p_b = GPUParticles(cfg)
    p_b.load_from_cpu(eng.parts)
    p_a.step_particle_phase(gf_a, step=777, noise=0.02)
    p_b.step_particle_phase(gf_b, step=777, noise=0.02)
    sa, sb = p_a.state_numpy(), p_b.state_numpy()
    det_ok = bool(
        np.array_equal(sa["x"], sb["x"]) and np.array_equal(sa["y"], sb["y"])
        and np.array_equal(sa["vx"], sb["vx"]) and np.array_equal(sa["vy"], sb["vy"])
    )

    # ---------- 统计等价（noise>0，仅 GPU 侧 sanity + CPU 同配置对照）----------
    cfg.noise = 0.02
    cpu_eng = Engine(Config(grid=args.grid, seed=args.seed))
    for _ in range(args.steps):
        cpu_eng.step()
    cpu_eng.cfg.noise = 0.02
    cpu_speeds = []
    rng = np.random.default_rng(0)
    for _ in range(args.stats_steps):
        st = cpu_step_no_death(cpu_eng, rng, noise=0.02)
        cpu_speeds.append(np.linalg.norm(st["v"], axis=1))
    gpu_speeds = []
    gf3 = GPUFields(cfg)
    gf3.load_from_cpu_fields(cpu_eng.fields)
    p3 = GPUParticles(cfg)
    p3.load_from_cpu(cpu_eng.parts)
    for t in range(args.stats_steps):
        p3.step_particle_phase(gf3, step=10_000_000 + t, noise=0.02)
        s = p3.state_numpy()
        idx3 = np.flatnonzero(s["alive"].astype(bool))
        gpu_speeds.append(np.sqrt(s["vx"][idx3] ** 2 + s["vy"][idx3] ** 2))
    cpu_mean = float(np.mean([x.mean() for x in cpu_speeds]))
    gpu_mean = float(np.mean([x.mean() for x in gpu_speeds]))
    cpu_std = float(np.mean([x.std() for x in cpu_speeds]))
    gpu_std = float(np.mean([x.std() for x in gpu_speeds]))
    finite = bool(np.isfinite(np.concatenate(gpu_speeds)).all())
    rel_mean = abs(gpu_mean - cpu_mean) / max(1e-9, cpu_mean)
    rel_std = abs(gpu_std - cpu_std) / max(1e-9, cpu_std)

    ok = (
        err_v < 1e-4 and err_pos < 1e-4 and err_e < 1e-4 and err_r < 1e-3
        and clamp_ok and det_ok and finite and rel_mean < 0.2 and rel_std < 0.2
    )
    print(f"grid={args.grid} steps={args.steps} alive={idx.size}")
    print(f"  noise0 one-step: err_v={err_v:.3e} err_pos={err_pos:.3e} err_energy={err_e:.3e} err_resource={err_r:.3e}")
    print(f"  clamp_ok={clamp_ok}  gpu_deterministic={det_ok}  finite={finite}")
    print(f"  speed stats: CPU mean/std={cpu_mean:.6f}/{cpu_std:.6f}  GPU mean/std={gpu_mean:.6f}/{gpu_std:.6f}  rel_mean={rel_mean:.3f} rel_std={rel_std:.3f}")
    print("GPU3_4_PARITY:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
