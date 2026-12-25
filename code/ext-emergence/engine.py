"""引擎：每步只做一件事——按固定顺序演化场与粒子。

没有全局适应度。粒子唯一必须满足的是"付得起成本"，付不起就死。
能量账目是硬约束：注入 - 耗散 - 现存 ≈ 0（相对误差 < 1e-9，见 tests/test_invariants.py）。

五条原始规则（与 RULES.md 一一对应）：
1. 局部性：粒子只能感知所在格的场与梯度、只能与邻域发生作用；
2. 能量流：资源场注入能量，粒子吸收、支付成本；付不起即死；
3. 复制与突变：能量超过阈值分裂，基因组复制并按突变率变异；
4. 化学场：粒子分泌自身标记，标记扩散+衰减，形成有特征长度的浓度核；
5. 暴露遮蔽：环境损伤只作用于暴露的粒子，邻近粒子与自身标记提供遮蔽。
"""
from __future__ import annotations

import heapq

import numpy as np

from .config import Config
from .particles import Particles
from .world import Fields


class Engine:
    def __init__(self, cfg: Config, rng: np.random.Generator | None = None, record_frames: bool = False):
        if not (0 < cfg.n_init <= cfg.n_max):
            raise ValueError(f"需要 0 < n_init <= n_max，得到 n_init={cfg.n_init} n_max={cfg.n_max}")
        if cfg.grid < 8:
            raise ValueError(f"grid 太小：{cfg.grid}")
        self.cfg = cfg
        seed_fields = cfg.seed * 1000003 + 17
        self.rng = rng if rng is not None else np.random.default_rng(cfg.seed)
        self.fields = Fields(cfg, np.random.default_rng(seed_fields))
        self.parts = Particles(cfg, self.rng)
        # 空槽位池（最小堆）：容量是工程上限，可随内存放大；分配顺序与旧的
        # "np.flatnonzero(~alive) 升序取 k" 完全一致，因此默认配置逐位不变。
        self._free_slots: list[int] = list(range(cfg.n_init, cfg.n_max))
        heapq.heapify(self._free_slots)
        self.t = 0
        self.injected = 0.0
        self.dissipated = 0.0
        self.initial_stored = (
            self.fields.total_resource() + float(self.parts.energy[self.parts.active()].sum())
        )
        self.div_total = 0
        self.div_dense = 0
        # Stage 2A 统计（只读计数，不参与动力学，不改变 RNG 调用顺序）
        self.absorbed = 0.0
        self.paid_cost = 0.0
        self.paid_damage = 0.0
        self.transfer_gross = 0.0
        self.transfer_loss = 0.0
        self.particle_steps = 0
        self.frames: list[dict] = []
        self.record_frames = record_frames

    # ---------- Stage 2A 统计接口 ----------

    def flux_summary(self) -> dict:
        # 净能量收入必须扣掉转移损耗（λT 是真实离开系统的能量），否则会高估转移组的收益
        net = self.absorbed - self.paid_cost - self.paid_damage - self.transfer_loss
        denom = max(1, self.particle_steps)
        gross = self.transfer_gross
        return {
            "absorbed": float(self.absorbed),
            "paid_cost": float(self.paid_cost),
            "paid_damage": float(self.paid_damage),
            "transfer_gross": float(gross),
            "transfer_loss": float(self.transfer_loss),
            "transfer_loss_frac": float(self.transfer_loss / gross) if gross > 0 else 0.0,
            "transfer_gross_over_absorbed": float(gross / self.absorbed) if self.absorbed > 0 else 0.0,
            "net_energy": float(net),
            "particle_steps": int(self.particle_steps),
            "net_income_per_particle_step": float(net / denom),
            "injected": float(self.injected),
            "absorbed_over_injected": float(self.absorbed / self.injected) if self.injected > 0 else 0.0,
        }

    # ---------- 账目 ----------

    def stored_energy(self) -> float:
        return self.fields.total_resource() + float(self.parts.energy[self.parts.active()].sum())

    def ledger_error(self) -> float:
        return abs(self.initial_stored + self.injected - self.dissipated - self.stored_energy())

    def ledger_relative_error(self) -> float:
        scale = max(1.0, abs(self.initial_stored) + self.injected + self.dissipated)
        return self.ledger_error() / scale

    # ---------- 一步演化 ----------

    def step(self) -> None:
        cfg, p, f, rng = self.cfg, self.parts, self.fields, self.rng
        G = cfg.grid

        # 1) 资源再生：向静态目标场恢复。正增量记注入，负增量记耗散。
        delta = cfg.resource_regen * (f.target - f.resource)
        f.resource += delta
        pos = delta > 0.0
        self.injected += float(delta[pos].sum())
        self.dissipated += float(-delta[~pos].sum())

        act = p.active()
        if act.size == 0:
            self.t += 1
            return
        ix = np.clip(p.x[act].astype(np.int64), 0, G - 1)
        iy = np.clip(p.y[act].astype(np.int64), 0, G - 1)
        cell = iy * G + ix

        # 2) 粒子分泌标记，标记场扩散 + 衰减
        np.add.at(f.marker, (p.marker[act], iy, ix), cfg.emit_rate)
        f.diffuse_markers(cfg.marker_diffusion, cfg.marker_decay)

        # 3) 吸收资源：单格供应上限按需求比例分摊，资源不会变成负数
        Rloc = f.resource[iy, ix]
        demand = np.minimum(p.u[act] * Rloc, cfg.absorb_cap)
        cell_demand = np.bincount(cell, weights=demand, minlength=G * G)
        Rflat = f.resource.reshape(-1)
        scale = np.ones(G * G, dtype=np.float64)
        nz = cell_demand > 0.0
        scale[nz] = np.minimum(1.0, Rflat[nz] / (cell_demand[nz] + 1e-12))
        actual = demand * scale[cell]
        np.add.at(Rflat, cell, -actual)
        p.energy[act] += actual
        self.absorbed += float(actual.sum())

        # 4) 趋化：v = sum_f w_f * grad(field_f)，通道 0 是资源，1..C 是标记场
        f.compute_gradients()
        g = f.grad.reshape(cfg.markers + 1, 2, G * G)[:, :, cell]  # (F, 2, N)
        g = g.transpose(2, 0, 1)                                  # (N, F, 2)
        v = np.einsum("nc,nck->nk", p.w[act], g)                  # (N, 2)
        v *= cfg.force_scale
        speed = np.linalg.norm(v, axis=1)
        too_fast = speed > cfg.v_max
        if too_fast.any():
            v[too_fast] *= (cfg.v_max / speed[too_fast])[:, None]
        v += rng.normal(0.0, cfg.noise, size=v.shape)
        p.x[act] = np.mod(p.x[act] + v[:, 0], G)
        p.y[act] = np.mod(p.y[act] + v[:, 1], G)
        ix = np.clip(p.x[act].astype(np.int64), 0, G - 1)
        iy = np.clip(p.y[act].astype(np.int64), 0, G - 1)
        cell = iy * G + ix

        # 5) 占据网格与 3x3 邻域计数：暴露度（接触遮蔽）用
        occ = np.bincount(cell, minlength=G * G).reshape(G, G).astype(np.float64)
        local = occ.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                local = local + np.roll(np.roll(occ, dy, axis=0), dx, axis=1)
        nb = local[iy, ix]

        # 6) 成本：维持 + 运动 + 分泌。只能支付到能量耗尽为止，付不起即死亡。
        e = p.energy
        cost = cfg.maintenance + cfg.move_cost * (v * v).sum(axis=1) + cfg.emit_cost
        pay = np.minimum(cost, e[act])
        e[act] -= pay
        self.dissipated += float(pay.sum())
        self.paid_cost += float(pay.sum())
        starved = pay < cost

        # 7) 损伤：暴露剂量 x 化学遮蔽 x 接触遮蔽（生物膜/遮挡）
        own = f.marker[p.marker[act], iy, ix]
        shield_m = own / (own + cfg.shield_half)
        shield_n = nb / (nb + cfg.nb_half)
        exposed = (1.0 - shield_m) * (1.0 - shield_n)
        dmg = f.damage[iy, ix] * exposed
        pay_dmg = np.minimum(dmg, e[act])
        e[act] -= pay_dmg
        self.dissipated += float(pay_dmg.sum())
        self.paid_damage += float(pay_dmg.sum())
        hurt = pay_dmg < dmg

        # 7.5) Stage 2A：接触能量转移（默认 tau=0，整段跳过；不消耗 RNG，保证旧行为逐位一致）
        if cfg.transfer_tau > 0.0:
            self._transfer_contact(e, act, ix, iy, cell)

        # 8) 死亡：饿死或损伤致死。剩余能量计入耗散。
        doomed = act[starved | hurt]
        if doomed.size:
            self.dissipated += float(e[doomed].sum())
            e[doomed] = 0.0
            p.alive[doomed] = False
            for idx in doomed:
                heapq.heappush(self._free_slots, int(idx))

        # 9) 分裂：能量超过阈值，且有空槽位（空间有限 -> 竞争）
        act2 = p.active()
        can = act2[e[act2] > p.theta[act2]]
        if can.size:
            k = int(min(can.size, len(self._free_slots)))
            if k > 0:
                parents = can[:k]
                children = np.fromiter(
                    (heapq.heappop(self._free_slots) for _ in range(k)),
                    dtype=np.int64,
                    count=k,
                )
                dense = nb[np.searchsorted(act, parents)] >= cfg.dense_div_nb
                self.div_total += int(k)
                self.div_dense += int(dense.sum())

                e[parents] -= cfg.division_cost
                self.dissipated += float(cfg.division_cost * k)
                half = e[parents] * 0.5
                e[parents] = half
                e[children] = half
                p.inherit_and_mutate(parents, children)
                p.x[children] = np.mod(p.x[parents] + rng.normal(0.0, 0.35, k), G)
                p.y[children] = np.mod(p.y[parents] + rng.normal(0.0, 0.35, k), G)
                p.alive[children] = True

        act3 = p.active()
        self.particle_steps += int(act3.size)
        p.age[act3] += 1
        self.t += 1
        if self.record_frames and (self.t % cfg.frame_every == 0):
            self.frames.append(self.snapshot())

    # ---------- Stage 2A：接触能量转移 ----------

    def _transfer_contact(self, e: np.ndarray, act: np.ndarray, ix: np.ndarray, iy: np.ndarray, cell: np.ndarray) -> None:
        """T = tau * max(E_hi - E_lo, 0)；高能者减 T，低能者加 (1-lambda)T，损耗 lambda*T 计入耗散。

        接触定义：两粒子所在格相同或 8 邻接（环面）。每对只处理一次。
        tau=0 时本函数不会被调用，因此旧行为与 stage1-frozen 逐位一致。
        """
        cfg = self.cfg
        G = cfg.grid
        N = int(act.size)
        if N < 2:
            return
        counts = np.bincount(cell, minlength=G * G).astype(np.int64)
        starts = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts)[:-1]))
        order = np.argsort(cell, kind="stable")
        E = e[act]
        ar = np.arange(N, dtype=np.int64)
        ii_parts: list[np.ndarray] = []
        jj_parts: list[np.ndarray] = []
        # 覆盖全部 8 邻接无序对：同格 + 4 个"上半平面"方向
        for dy, dx in ((0, 0), (0, 1), (1, -1), (1, 0), (1, 1)):
            nby = (iy + dy) % G
            nbx = (ix + dx) % G
            nc = nby * G + nbx
            lo = starts[nc]
            cnt = counts[nc]
            if not cnt.any():
                continue
            tot = int(cnt.sum())
            ii = np.repeat(ar, cnt)
            base = np.repeat(lo, cnt)
            cum = np.cumsum(cnt)
            start_off = np.repeat(cum - cnt, cnt)
            jj = order[base + (np.arange(tot, dtype=np.int64) - start_off)]
            if dy == 0 and dx == 0:
                keep = jj > ii
                ii, jj = ii[keep], jj[keep]
            if ii.size:
                ii_parts.append(ii)
                jj_parts.append(jj)
        if not ii_parts:
            return
        ii = np.concatenate(ii_parts)
        jj = np.concatenate(jj_parts)
        d = E[ii] - E[jj]
        hi = np.where(d >= 0.0, ii, jj)
        lo = np.where(d >= 0.0, jj, ii)
        t = cfg.transfer_tau * np.abs(d)
        # 单粒子单步转出上限（数值安全夹；按"高能者"的总转出量等比缩放）
        out_sum = np.bincount(hi, weights=t, minlength=N)
        scale = np.ones(N, dtype=np.float64)
        nz = out_sum > 0.0
        cap = cfg.transfer_max_frac * E
        scale[nz] = np.minimum(1.0, cap[nz] / (out_sum[nz] + 1e-12))
        t *= scale[hi]
        loss = cfg.transfer_lambda * t
        delta = (
            np.bincount(lo, weights=(1.0 - cfg.transfer_lambda) * t, minlength=N)
            - np.bincount(hi, weights=t, minlength=N)
        )
        e[act] = E + delta
        self.transfer_gross += float(t.sum())
        self.transfer_loss += float(loss.sum())
        self.dissipated += float(loss.sum())

    # ---------- 快照（仅用于出图，不参与演化） ----------

    def snapshot(self) -> dict:
        act = self.parts.active()
        return {
            "t": int(self.t),
            "x": self.parts.x[act].astype(np.float32),
            "y": self.parts.y[act].astype(np.float32),
            "marker": self.parts.marker[act].astype(np.int16),
            "energy": self.parts.energy[act].astype(np.float32),
            # 场存档用 float32：只影响存档精度与体积，不参与动力学（独立复审已验证：改 dtype 前后逐位一致）
            "resource": self.fields.resource.astype(np.float32),
            "marker_field": self.fields.marker.astype(np.float32),
            "damage": self.fields.damage.astype(np.float32),
        }
