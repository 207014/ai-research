"""粒子（结构数组 SoA）。粒子不是细胞，只是一组可复制、可突变、有能量收支的参数。

可遗传量只有五个：
    w      对各类标记场的趋化响应系数（长度 = 标记种类数）
    marker 自身分泌的标记种类（亲缘识别物质）
    u      摄取率
    theta  分裂能量阈值
    sigma  突变率
其余量（位置、能量、年龄、pid、lineage）是状态，不是基因。
"""
from __future__ import annotations

import numpy as np

from .config import Config


class Particles:
    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        n = cfg.n_max
        C = cfg.markers
        self.n_max = n
        self.C = C
        self.x = np.zeros(n, dtype=np.float64)
        self.y = np.zeros(n, dtype=np.float64)
        self.energy = np.zeros(n, dtype=np.float64)
        # 响应系数：通道 0 = 资源梯度，通道 1..C = 各标记场梯度
        self.w = np.zeros((n, C + 1), dtype=np.float64)
        self.marker = np.zeros(n, dtype=np.int64)
        self.u = np.zeros(n, dtype=np.float64)
        self.theta = np.zeros(n, dtype=np.float64)
        self.sigma = np.zeros(n, dtype=np.float64)
        self.age = np.zeros(n, dtype=np.int64)
        self.pid = np.zeros(n, dtype=np.int64)
        self.lineage = np.zeros(n, dtype=np.int64)
        self.alive = np.zeros(n, dtype=bool)
        self.next_pid = 0
        self.reset()

    # ---------- 初始化 ----------

    def reset(self) -> None:
        cfg, rng = self.cfg, self.rng
        self.alive[:] = False
        idx = np.arange(cfg.n_init, dtype=np.int64)
        self.alive[idx] = True
        self.x[idx] = rng.random(idx.size) * cfg.grid
        self.y[idx] = rng.random(idx.size) * cfg.grid
        self.energy[idx] = cfg.init_energy
        self.w[idx] = rng.normal(0.0, cfg.init_w_std, (idx.size, self.C + 1))
        self.marker[idx] = rng.integers(0, self.C, idx.size)
        self.u[idx] = cfg.init_u
        self.theta[idx] = cfg.init_theta
        self.sigma[idx] = cfg.init_sigma
        self.age[idx] = 0
        self.pid[idx] = np.arange(idx.size, dtype=np.int64)
        self.lineage[idx] = np.arange(idx.size, dtype=np.int64)
        self.next_pid = int(idx.size)

    # ---------- 复制与突变 ----------

    def inherit_and_mutate(self, parents: np.ndarray, children: np.ndarray) -> None:
        """子粒子复制父代基因组并按 sigma 突变。仅变异，不涉及位置/能量。"""
        cfg, rng = self.cfg, self.rng
        m = int(children.size)
        self.w[children] = self.w[parents]
        self.marker[children] = self.marker[parents]
        self.u[children] = self.u[parents]
        self.theta[children] = self.theta[parents]
        self.sigma[children] = self.sigma[parents]
        self.lineage[children] = self.lineage[parents]

        sig = self.sigma[children]
        dw = rng.normal(0.0, 1.0, (m, self.C + 1)) * sig[:, None]
        self.w[children] = np.clip(self.w[children] + dw, cfg.w_min, cfg.w_max)
        self.u[children] = np.clip(
            self.u[children] * np.exp(rng.normal(0.0, 1.0, m) * sig), cfg.u_min, cfg.u_max
        )
        self.theta[children] = np.clip(
            self.theta[children] * np.exp(rng.normal(0.0, 1.0, m) * sig),
            cfg.theta_min,
            cfg.theta_max,
        )
        self.sigma[children] = np.clip(
            self.sigma[children] * np.exp(rng.normal(0.0, 1.0, m) * sig),
            cfg.sigma_min,
            cfg.sigma_max,
        )
        change = rng.random(m) < cfg.marker_mut_prob
        if change.any():
            self.marker[children[change]] = rng.integers(0, self.C, int(change.sum()))
        self.pid[children] = self.next_pid + np.arange(m, dtype=np.int64)
        self.next_pid += m
        self.age[children] = 0

    # ---------- 状态 ----------

    def active(self) -> np.ndarray:
        return np.flatnonzero(self.alive)

    def summary(self) -> dict:
        act = self.active()
        if act.size == 0:
            return {"pop": 0}
        e = self.energy[act]
        C = self.C
        counts = np.bincount(self.marker[act], minlength=C).astype(np.float64)
        counts /= counts.sum()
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
