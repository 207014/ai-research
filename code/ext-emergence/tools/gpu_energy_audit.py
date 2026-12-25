"""GPU 能量账本独立审计（审计模式，允许逐阶段回传；不用于 production）。

目的：用 CPU float64 对 GPU f32 实际状态变化重新求和，确认没有未解释的能量来源/去向。
这不是 EngineGPU 的逐步 host 记账；正式引擎保持全 GPU。本脚本只用于 M1 验收。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alife.config import Config  # noqa: E402
from alife.gpu.engine_gpu import EngineGPU  # noqa: E402
from alife.gpu import kernels  # noqa: E402


def _resource(gpu: EngineGPU) -> np.ndarray:
    return gpu.fields.resource.to_numpy().astype(np.float64)


def _energy_alive(gpu: EngineGPU) -> tuple[np.ndarray, np.ndarray]:
    e = gpu.parts.energy.to_numpy().astype(np.float64)
    alive = gpu.parts.alive.to_numpy().astype(bool)
    return e, alive


def _stored(gpu: EngineGPU) -> float:
    r = _resource(gpu)
    e, alive = _energy_alive(gpu)
    return float(r.sum(dtype=np.float64) + e[alive].sum(dtype=np.float64))


def load_config(calibration: str, seed: int, grid: int | None) -> Config:
    with open(calibration, encoding="utf-8") as fh:
        chosen = json.load(fh).get("chosen")
    if not chosen:
        raise SystemExit(f"{calibration} 没有 chosen")
    cfg = Config(**chosen)
    cfg.seed = int(seed)
    if grid is not None:
        cfg.grid = int(grid)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", type=int, default=None)
    ap.add_argument("--calibration", default="results/calibration.json")
    ap.add_argument("--out", default="results/gpu_energy_audit.json")
    args = ap.parse_args()

    cfg = load_config(args.calibration, args.seed, args.grid)
    gpu = EngineGPU(cfg)
    p, gf = gpu.parts, gpu.fields
    initial = _stored(gpu)
    injected = 0.0
    dissipated = 0.0
    phase_residual = {"absorb": 0.0, "division": 0.0}
    max_step_abs_residual = 0.0
    max_absorb_abs_residual = 0.0
    max_division_abs_residual = 0.0
    total_divisions = 0
    total_deaths = 0

    for step in range(args.steps):
        stored_before = _stored(gpu)
        gf.reset_step_buffers()

        # 1) regen：按 GPU 实际 f32 前后值，以 CPU f64 拆分正注入/负耗散。
        r0 = _resource(gpu)
        gf.step_regen()
        r1 = _resource(gpu)
        dr = r1 - r0
        injected_step = float(dr[dr > 0].sum(dtype=np.float64))
        regen_loss = float((-dr[dr < 0]).sum(dtype=np.float64))
        injected += injected_step
        dissipated += regen_loss

        # 2) emit + diffuse（marker 不属于能量账本）
        kernels.emit_marker(
            p.pos_x, p.pos_y, p.alive, p.marker, gf.marker_current(),
            p.N, gf.G, cfg.emit_rate,
        )
        gf.step_diffuse()

        # 3) absorption：内部 resource -> particle 转移，理论净变化 0。
        stored_pre_absorb = _stored(gpu)
        kernels.demand_sum(
            p.pos_x, p.pos_y, p.alive, p.u, gf.resource,
            p.demand, p.cell_ix, p.cell_iy, p.cell_id, gf.cell_demand,
            p.N, gf.G, cfg.absorb_cap,
        )
        kernels.absorb_scale(gf.resource, gf.cell_demand, gf.absorb_scale, gf.G)
        kernels.absorb_apply(
            p.alive, p.demand, p.cell_ix, p.cell_iy, gf.absorb_scale,
            gf.resource, p.energy, p.N,
        )
        stored_post_absorb = _stored(gpu)
        absorb_res = stored_post_absorb - stored_pre_absorb
        phase_residual["absorb"] += absorb_res
        max_absorb_abs_residual = max(max_absorb_abs_residual, abs(absorb_res))

        # 4) gradients + movement（不改变能量）
        gf.compute_gradients()
        kernels.taxis_velocity(
            p.pos_x, p.pos_y, p.alive, p.w, p.pid, gf.grad,
            p.N, gf.G, p.C + 1, cfg.v_max, cfg.force_scale, cfg.noise,
            int(cfg.seed), int(step), p.vx, p.vy,
        )
        kernels.move_particles(p.pos_x, p.pos_y, p.vx, p.vy, p.alive, p.N, float(gf.G))

        # 5) costs：实际粒子能量下降就是耗散；用 f64 重新求和。
        e0, a0 = _energy_alive(gpu)
        kernels.pay_costs(
            p.alive, p.vx, p.vy, p.energy, p.starved, p.N,
            cfg.maintenance, cfg.move_cost, cfg.emit_cost,
        )
        e1, a1 = _energy_alive(gpu)
        cost_loss = float(e0[a0].sum(dtype=np.float64) - e1[a1].sum(dtype=np.float64))
        dissipated += cost_loss

        # 6) damage
        kernels.count_occupancy(p.pos_x, p.pos_y, p.alive, gf.occ, p.N, gf.G)
        kernels.neighbor_count(gf.occ, gf.nb, gf.G)
        e0, a0 = _energy_alive(gpu)
        kernels.damage_apply(
            p.pos_x, p.pos_y, p.alive, p.marker, p.energy,
            gf.marker_current(), gf.damage, gf.nb, p.hurt,
            p.N, gf.G, cfg.shield_half, cfg.nb_half,
        )
        e1, a1 = _energy_alive(gpu)
        damage_loss = float(e0[a0].sum(dtype=np.float64) - e1[a1].sum(dtype=np.float64))
        dissipated += damage_loss

        # 7) death：死亡槽里的剩余能量从“现存能量”消失，按 CPU 规则计耗散。
        e_pre_death, alive_pre_death = _energy_alive(gpu)
        p.apply_death()
        _, alive_post_death = _energy_alive(gpu)
        doomed = alive_pre_death & ~alive_post_death
        death_loss = float(e_pre_death[doomed].sum(dtype=np.float64))
        dissipated += death_loss
        total_deaths += int(doomed.sum())

        # 8) division：显式成本应等于 division_cost * 实际出生数；其余是内部拆分。
        kernels.mark_eligible(p.alive, p.energy, p.theta, gpu.eligible, p.N)
        kernels.rebuild_free(p.alive, gpu.free_list, gpu.free_count, p.N)
        e0, a0 = _energy_alive(gpu)
        pop0 = int(a0.sum())
        kernels.divide_serial(
            p.alive, gpu.eligible, p.energy, p.theta,
            p.w, p.marker, p.u, p.sigma,
            p.pid, p.lineage, p.age, p.pos_x, p.pos_y,
            gpu.free_list, gpu.free_count, gpu.pid_counter,
            gf.nb, gpu.div_dense_counter, int(cfg.dense_div_nb),
            p.N, float(gf.G), p.C, int(cfg.seed), int(step),
            cfg.division_cost, cfg.marker_mut_prob,
            cfg.w_min, cfg.w_max, cfg.u_min, cfg.u_max,
            cfg.theta_min, cfg.theta_max, cfg.sigma_min, cfg.sigma_max,
        )
        kernels.increment_age(p.alive, p.age, p.N)
        e1, a1 = _energy_alive(gpu)
        pop1 = int(a1.sum())
        births = max(0, pop1 - pop0)
        total_divisions += births
        expected_div_loss = float(cfg.division_cost * births)
        actual_div_loss = float(e0[a0].sum(dtype=np.float64) - e1[a1].sum(dtype=np.float64))
        div_res = actual_div_loss - expected_div_loss
        phase_residual["division"] += div_res
        max_division_abs_residual = max(max_division_abs_residual, abs(div_res))
        dissipated += expected_div_loss

        gpu.t += 1
        stored_after = _stored(gpu)
        step_res = stored_before + injected_step - regen_loss - cost_loss - damage_loss - death_loss - expected_div_loss - stored_after
        max_step_abs_residual = max(max_step_abs_residual, abs(step_res))

    final = _stored(gpu)
    residual = initial + injected - dissipated - final
    scale = max(1.0, abs(initial) + injected + dissipated)
    # 总账残差应完全由两类“内部转移的 f32 舍入”解释：
    # absorption 的 stored 变化 A 进入总账时贡献 -A；
    # division 的实际损失比显式 division_cost 多出的 D 贡献 +D。
    explained_roundoff = -phase_residual["absorb"] + phase_residual["division"]
    unexplained = residual - explained_roundoff
    _, final_alive = _energy_alive(gpu)
    result = {
        "steps": int(args.steps),
        "seed": int(args.seed),
        "grid": int(cfg.grid),
        "initial_stored": initial,
        "injected": injected,
        "dissipated": dissipated,
        "final_stored": final,
        "ledger_residual": residual,
        "ledger_relative_residual": abs(residual) / scale,
        "roundoff_explained_residual": explained_roundoff,
        "unexplained_residual": unexplained,
        "unexplained_relative_residual": abs(unexplained) / scale,
        "max_step_abs_residual": max_step_abs_residual,
        "absorb_cumulative_residual": phase_residual["absorb"],
        "max_absorb_abs_residual": max_absorb_abs_residual,
        "division_cumulative_residual": phase_residual["division"],
        "max_division_abs_residual": max_division_abs_residual,
        "divisions": total_divisions,
        "deaths": total_deaths,
        "final_pop": int(final_alive.sum()),
        "note": "CPU f64 recount of actual GPU f32 state changes; audit-only, production EngineGPU has no per-step host ledger",
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
