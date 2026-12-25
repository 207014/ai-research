"""GPU 正式观测桥：只在采样点把状态同步到 CPU，复用冻结的 CPU Observer。

关键约束：
- 不参与动力学；EngineGPU.step() 仍然没有逐步 host 回传；
- 仅在 sample_every（正式 Stage 1 为每 100 步）同步粒子/场；
- 观测定义完全复用 alife.observe.Observer，避免 CPU/GPU 两套统计口径漂移；
- GPU 能量账本不在这里伪造，ledger_relative_error 返回 None，M1 用独立 f64 审计验收。
"""
from __future__ import annotations

import numpy as np


class _PartsView:
    def __init__(self, gpu_engine):
        self.gpu_engine = gpu_engine
        self.C = int(gpu_engine.cfg.markers)
        self.sync()

    def sync(self) -> None:
        p = self.gpu_engine.parts
        self.x = p.pos_x.to_numpy().astype(np.float64, copy=False)
        self.y = p.pos_y.to_numpy().astype(np.float64, copy=False)
        self.energy = p.energy.to_numpy().astype(np.float64, copy=False)
        self.alive = p.alive.to_numpy().astype(bool, copy=False)
        self.w = p.w.to_numpy().astype(np.float64, copy=False)
        self.marker = p.marker.to_numpy().astype(np.int64, copy=False)
        self.u = p.u.to_numpy().astype(np.float64, copy=False)
        self.theta = p.theta.to_numpy().astype(np.float64, copy=False)
        self.sigma = p.sigma.to_numpy().astype(np.float64, copy=False)
        self.age = p.age.to_numpy().astype(np.int64, copy=False)
        self.pid = p.pid.to_numpy().astype(np.int64, copy=False)
        self.lineage = p.lineage.to_numpy().astype(np.int64, copy=False)

    def active(self) -> np.ndarray:
        return np.flatnonzero(self.alive)

    def summary(self) -> dict:
        act = self.active()
        if act.size == 0:
            return {"pop": 0}
        e = self.energy[act]
        counts = np.bincount(self.marker[act], minlength=self.C).astype(np.float64)
        counts /= max(1.0, counts.sum())
        ent = float(-(counts[counts > 0] * np.log(counts[counts > 0])).sum())
        self_w = self.w[act, 1 + self.marker[act]]
        return {
            "pop": int(act.size),
            "energy_mean": float(e.mean()),
            "energy_std": float(e.std()),
            "age_mean": float(self.age[act].mean()),
            "u_mean": float(self.u[act].mean()),
            "theta_mean": float(self.theta[act].mean()),
            "sigma_mean": float(self.sigma[act].mean()),
            "self_w_mean": float(self_w.mean()),
            "self_w_std": float(self_w.std()),
            "w_self_mean": float(self_w.mean()),
            "w_self_frac_pos": float((self_w > 0).mean()),
            "w_res_mean": float(self.w[act, 0].mean()),
            "w_marker_mean": float(self.w[act, 1:].mean()),
            "marker_freq": counts.tolist(),
            "marker_entropy": ent,
            "lineages_alive": int(np.unique(self.lineage[act]).size),
        }


class _FieldsView:
    def __init__(self, gpu_engine):
        self.gpu_engine = gpu_engine
        self.sync()

    def sync(self) -> None:
        f = self.gpu_engine.fields
        self.resource = f.resource.to_numpy().astype(np.float64, copy=False)
        self.marker = f.marker_current().to_numpy().astype(np.float64, copy=False)

    def total_resource(self) -> float:
        return float(self.resource.sum(dtype=np.float64))

    def total_marker(self) -> np.ndarray:
        return self.marker.sum(axis=(1, 2), dtype=np.float64)


class GPUObservationView:
    """让冻结的 Observer 看见一个只读 NumPy 快照，而不是直接依赖 Taichi field。"""

    def __init__(self, gpu_engine):
        self.gpu = gpu_engine
        self.cfg = gpu_engine.cfg
        self.parts = _PartsView(gpu_engine)
        self.fields = _FieldsView(gpu_engine)
        self.t = int(gpu_engine.t)
        self.div_total = 0
        self.div_dense = 0

    def sync(self) -> None:
        self.parts.sync()
        self.fields.sync()
        self.t = int(self.gpu.t)
        self.div_total, self.div_dense = self.gpu.division_counts()

    def flux_summary(self) -> dict:
        # Stage 1 的正式结论不依赖这些 Stage 2A 流量字段；GPU M1 另做能量审计。
        return {
            "available": False,
            "absorbed": 0.0,
            "paid_cost": 0.0,
            "paid_damage": 0.0,
            "transfer_gross": 0.0,
            "transfer_loss": 0.0,
            "transfer_loss_frac": 0.0,
            "transfer_gross_over_absorbed": 0.0,
            "net_energy": 0.0,
            "particle_steps": 0,
            "net_income_per_particle_step": 0.0,
            "injected": 0.0,
            "absorbed_over_injected": 0.0,
        }

    def ledger_relative_error(self):
        # 不能把 f32 统计冒充 CPU f64 能量账本。
        return None
