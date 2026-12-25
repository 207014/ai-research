"""连续时间传导场：状态、失配场、连续形变。

状态与传导场
------------
    s(t)   ∈ R^n
    K_i(t) ∈ R^{n×m}, i = 1..L
    W(t)   ∈ R^{n×n}
    P(t)   ∈ R^{m×n}
    Q(t)   ∈ R^{V×n}

状态动力学（固定步长 dt 的欧拉积分）
------------------------------------
    tau_s ds/dt = -s + tanh( Σ_i K_i u + W s + b )
    û = P s

失配场（连续向量，不是标量误差）
--------------------------------
    e_pred = u(t) - P s(t - Δ)
    e_act  = y(t) - Q s(t - Δ)
    e_s    = R e_pred          （R 固定随机，n×m，把输入空间的失配力场
                                 嵌入状态空间；与固定输入编码同性质，不学习）

传导场连续形变（连续比例、无阈值、无分支）
------------------------------------------
    tau_i dK_i/dt = -lam_i K_i
                    + eta_i ( (exc_i s_d + kappa_i e_s) ⊗ u_d - alpha_i K_i (u_d·u_d) )
    tau_w dW/dt   = -lam_w W
                    + eta_w ( (exc_w s_d + kappa_w e_s) ⊗ s_d - alpha_w W (s_d·s_d) )
    tau_p dP/dt   = -lam_p P + eta_p ( e_pred ⊗ s_d ) / (|s_d|² + eps)
    tau_q dQ/dt   = -lam_q Q + eta_q ( e_act  ⊗ s_d ) / (|s_d|² + eps)

说明：v1 规格里 K/W 只由失配驱动（e_pred ⊗ u 等），但那样在预测变好之后
失配趋于零，K/W 只剩衰减，场会自己忘掉已经学到的传导结构，预测随即变差，
形成振荡。这里把"激励流驱动的本构形变"（exc · s_d ⊗ u_d，Oja 型）与"失配力场"
（kappa · e_s ⊗ u_d）合成同一个连续力场：(exc_i s_d + kappa_i e_s) ⊗ u_d。
exc_i、exc_w 是连续常数（不是 1，由调参得到）。
失配为零时形变不归零，而是由激励流继续维持介质形状；失配越大，形变方向
越被失配场扭转。两者都是连续比例项，没有 if、没有阈值。

本模块不含任何 if / while / 条件表达式 / 布尔短运算；
可用 tests/test_no_conditionals.py 直接验证。
"""

import numpy as np


class Field:
    def __init__(self, cfg, seed):
        rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.n = cfg.n
        self.m = cfg.m
        self.V = cfg.V
        self.L = cfg.L

        # 冷启动：全部随机小值，s = 0
        self.s = np.zeros(cfg.n)
        self.K = cfg.init_scale * rng.standard_normal((cfg.L, cfg.n, cfg.m))
        self.W = cfg.init_scale * rng.standard_normal((cfg.n, cfg.n))
        self.P = cfg.init_scale * rng.standard_normal((cfg.m, cfg.n))
        self.Q = cfg.init_scale * rng.standard_normal((cfg.V, cfg.n))
        self.b = cfg.bias_scale * rng.standard_normal(cfg.n)

        # 固定的随机几何映射 R：输入空间失配 -> 状态空间应力
        self.R = cfg.proj_scale * rng.standard_normal((cfg.n, cfg.m)) / np.sqrt(cfg.m)

        # 预先算好的连续系数（全部是常数）
        self.alpha_s = cfg.dt / cfg.tau_s
        k_rate = cfg.dt / np.asarray(cfg.tau_i, dtype=np.float64)
        self.k_decay = (k_rate * np.asarray(cfg.lam_i))[:, None, None]
        self.k_force = (k_rate * np.asarray(cfg.eta_i))[:, None, None]
        self.k_oja = (k_rate * np.asarray(cfg.eta_i) * np.asarray(cfg.alpha_i))[:, None, None]
        self.k_exc = np.asarray(cfg.exc_i, dtype=np.float64)[:, None]
        self.k_kappa = np.asarray(cfg.kappa_i, dtype=np.float64)[:, None]

        self.w_rate = cfg.dt / cfg.tau_w
        self.w_decay = self.w_rate * cfg.lam_w
        self.w_force = self.w_rate * cfg.eta_w
        self.w_oja = self.w_rate * cfg.eta_w * cfg.alpha_w

        self.p_decay = cfg.dt / cfg.tau_p * cfg.lam_p
        self.p_force = cfg.dt / cfg.tau_p * cfg.eta_p
        self.q_decay = cfg.dt / cfg.tau_q * cfg.lam_q
        self.q_force = cfg.dt / cfg.tau_q * cfg.eta_q

        # ---- 结构可塑性（默认关闭；关闭时 a≡1、conj=0、更新量恒为 0）----
        struct_rng = np.random.default_rng(seed + 7717)
        self.struct_scale = float(cfg.structure_strength)
        self.a = np.ones(cfg.n)
        self.a[cfg.n_init:] = 0.0
        self.raw = np.zeros(cfg.n)
        self.raw_prev = np.zeros(cfg.n)
        index = np.arange(cfg.n)
        # 合取 parents：固定拓扑的候选图（结构质量决定这些候选是否存在）
        self.parent1 = (index * 7 + 3) % cfg.n
        self.parent2 = (index * 13 + 5) % cfg.n
        self.conj = cfg.conj_coef * self.struct_scale * struct_rng.choice(np.array([-1.0, 1.0]), cfg.n)
        self.conj_mask = np.zeros(cfg.n)
        self.conj_mask[cfg.n_init:] = 1.0
        # 结构驱动：节点 raw 与结果流各分量的中心化协方差（避免常数/偏置特征靠均值长质量）
        self.struct_corr = np.zeros((cfg.n, cfg.V))
        self.struct_mean = np.zeros(cfg.n)
        self.struct_mean_y = np.zeros(cfg.V)
        self.struct_var = np.zeros(cfg.n)
        self.struct_var_err = 0.0

    # ------------------------------------------------------------------
    # 状态
    # ------------------------------------------------------------------
    def propagate(self, u):
        """一步欧拉：s <- s + dt/tau_s * (-s + a * tanh(结构驱动))。

        结构项：tanh( Σ_i K_i u + W s + b + conj·raw_prev[p1]·raw_prev[p2] )。
        默认关闭时 conj=0、a≡1，退化为原来的 s <- s + dt/tau_s*(-s + tanh(...))。
        """
        drive = (
            np.einsum("lnm,m->n", self.K, u)
            + self.W @ self.s
            + self.b
            + self.conj_mask * self.conj * self.raw_prev[self.parent1] * self.raw_prev[self.parent2]
        )
        self.raw = np.tanh(drive)
        self.s = self.s + self.alpha_s * (self.a * self.raw - self.s)
        self.raw_prev = self.raw
        return self.s

    # ------------------------------------------------------------------
    # 失配场
    # ------------------------------------------------------------------
    def mismatches(self, u, y, s_delayed):
        e_pred = u - self.P @ s_delayed
        e_act = y - self.Q @ s_delayed
        return e_pred, e_act

    # ------------------------------------------------------------------
    # 连续形变
    # ------------------------------------------------------------------
    def deform(self, e_pred, e_act, u_delayed, s_delayed):
        e_state = self.R @ e_pred
        target_signal = e_act + self.Q @ s_delayed  # 结果流 y（读出的监督目标）
        uu = float(u_delayed @ u_delayed)
        ss = float(s_delayed @ s_delayed)

        k_growth = self.k_exc * s_delayed[None, :] + self.k_kappa * e_state[None, :]  # (L, n)
        self.K = (
            self.K
            - self.k_decay * self.K
            + self.k_force * np.einsum("ln,m->lnm", k_growth, u_delayed)
            - self.k_oja * (uu * self.K)
        )

        w_growth = self.cfg.exc_w * s_delayed + self.cfg.kappa_w * e_state
        self.W = (
            self.W
            - self.w_decay * self.W
            + self.w_force * np.outer(w_growth, s_delayed)
            - self.w_oja * (ss * self.W)
        )

        # 解码传导的形变按局部状态能量归一化：连续函数 1/(|s_d|^2 + eps)，
        # 没有阈值。若不归一化，|s| 较大时最小二乘步长会过冲，P/Q 无法收敛。
        inv_state_energy = 1.0 / (ss + self.cfg.readout_eps)
        self.P = (
            self.P
            - self.p_decay * self.P
            + self.p_force * inv_state_energy * np.outer(e_pred, s_delayed)
        )
        self.Q = (
            self.Q
            - self.q_decay * self.Q
            + self.q_force * inv_state_energy * np.outer(e_act, s_delayed)
        )

        # 结构质量：与结果流的中心化协方差驱动，从 0 连续生长（默认关闭时增量为 0）
        beta = self.cfg.struct_beta
        self.struct_corr = self.struct_corr + beta * (np.outer(self.raw, target_signal) - self.struct_corr)
        self.struct_mean = self.struct_mean + beta * (self.raw - self.struct_mean)
        self.struct_mean_y = self.struct_mean_y + beta * (target_signal - self.struct_mean_y)
        self.struct_var = self.struct_var + beta * (self.raw * self.raw - self.struct_var)
        self.struct_var_err = self.struct_var_err + beta * (float(target_signal @ target_signal) - self.struct_var_err)
        cov = self.struct_corr - np.outer(self.struct_mean, self.struct_mean_y)
        var_phi = np.maximum(self.struct_var - self.struct_mean * self.struct_mean, 0.0)
        var_y = max(self.struct_var_err - float(self.struct_mean_y @ self.struct_mean_y), 0.0)
        driver = np.sum(cov * cov, axis=1) / np.maximum(var_phi * var_y, 1e-12) / max(self.V, 1)
        driver = driver * driver  # 尖锐化：只有接近饱和的相关才能把结构质量锁住，避免小样本偶然相关
        growth = (
            -self.cfg.struct_lam * self.a
            + self.cfg.struct_eta * driver * (1.0 - self.a)
            + self.cfg.struct_mu * self.struct_var * (1.0 - self.a)
        )
        self.a = np.clip(self.a + self.cfg.dt * self.struct_scale * growth, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 连续读出：softmax(Q s) 采样
    # ------------------------------------------------------------------
    def logits(self):
        return self.Q @ self.s

    def probabilities(self):
        logits = self.logits() / self.cfg.temperature
        shifted = np.exp(logits - logits.max())
        return shifted / shifted.sum()

    def sample(self, rng):
        cumulative = np.cumsum(self.probabilities())
        return int(np.searchsorted(cumulative, rng.random() * cumulative[-1]))
