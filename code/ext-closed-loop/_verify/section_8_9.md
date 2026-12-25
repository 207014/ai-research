
### 8.9 物理层与进化层（§8.6 的另一半）`[冻结]+[图纸定义]`

§8.6 只覆盖"神经 + 信用"层。要让捕获/断裂/遗传/选择真正发生，还必须实现下面五块；缺任何一块，§1.6 的 I4/I5 与 §4.4 的捕获/断裂都不会出现。**§8.6 + §8.9 合起来才是 canonical。**

**8.9.1 普通凝聚对力（cohesive）**——与冻结界一致（`mechanochemistry.py:42-83`：`r0=1, delta=1/4, E=1, r_c=5/4`，最大拉伸力 6、压缩刚度 96）：

```python
def cohesive_force(x, cfg):
    n = x.shape[0]
    F = np.zeros_like(x)
    r = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    for i in range(n):
        for j in range(n):
            if i == j or r[i, j] >= cfg.rc:
                continue
            dr = r[i, j] - cfg.r0
            if dr < 0.0:
                f = 96.0 * dr                                  # 压缩刚度 96 = 6E/delta^2
            else:
                s = (cfg.rc - r[i, j]) / (cfg.rc - cfg.r0)
                f = 6.0 * (s * s * (3.0 - 2.0 * s))            # 拉伸上限 6 = 3E/(2delta)
            F[i] -= f * (x[i] - x[j]) / r[i, j]
    return F
```

功率恒等（必须断言）：`Σ_i F_i·v_i + dU/dt = 0`，残差 ≤1e-9（§9.1 第 5 项）。`[图纸定义]` 的 smoothstep 形状与冻结的"拉伸 6 / 压缩 96 / cutoff 5/4"一致；若要逐位复刻 `mechanochemistry.py`，直接调它的解析梯度，接口不变。

**8.9.2 nematic 对力**（`local_structure.py:187-208` 的粗粒化）：

```python
def nematic_force(x, S, e, k, cfg):
    F = np.zeros_like(x)
    n = x.shape[0]
    for i in range(n):
        for j in range(n):
            if i == j or k[i, j] == 0.0:
                continue
            nij = (x[i] - x[j]) / np.linalg.norm(x[i] - x[j])
            amp = cfg.active_scale * phi(e[i], cfg.e_half) * k[i, j] * (nij @ S[i] @ nij)
            F[i] += amp * nij
    return F
```

**8.9.3 polar/nematic/genome/motor 的结构 credit（inverse-covariance probe）**——只在 probe 事件内估计，`G ← (1-β_A)G + β_A·Y`，`β_A=credit_gain=0.05`：

```text
polar:   Y_m=(12/a_p)(u-1/2)R,  Y_p=(3d/a_p) u v R        （40.46q）
nematic: Y_S=(3d(d+2)/2)*traceless(raw)+(12d)*iso(raw)     （local_structure.py:531-542）
genome:  Y_g=d_g*s*e_k*(12/a_g)(u-1/2)R                    （40.51c）
motor:   Y_s=(12/a_c)(u-1/2)R,  Y_a=(3/a_c)u*sigma*R       （40.58j）
```

锥流（与 §3.3 同构；`μ+=mu_syn=1/100`、`μ-=removal_mobility=1/100`）：

```text
B_polar = mu_plus*phi*G_plus - mu_minus*phi*G_minus
polar_persistent <- lorentz_project(polar_persistent + dt*B_polar)
S                <- psd_tangent_project(S + dt*B_S)
z                <- box_project(z + dt*B_g, h)
M                <- L1_cone_flow(M + dt*B_M)
```

**8.9.4 motor/command 与 corollary**：`M` 的每个 entry 存 `(s,a)`；`c=y/(1+||y||)` 只由 `M H` 产生；command 与 probe 是同一 Lorentz 锥内两笔可辨识 temporary inventory（§4.2），command principal 每拍原子借记、下一拍退回（§8.6 已实现）。

**8.9.5 genome 解码器（生产实现必须用）**：

```python
def decode_genome(z, cfg):
    z = np.clip(z, -1.0, 1.0)
    return dict(
        tau_h=cfg.tau_h * np.exp(z[:, 0]),
        e_half=cfg.e_half * np.exp(z[:, 1]),
        alpha_act=cfg.active_scale * np.exp(z[:, 2]),
        nu_probe=cfg.probe_attempt_rate * np.exp(z[:, 3]),
        tau_probe=cfg.tau_probe * np.exp(z[:, 4]),
        beta_A=cfg.credit_gain * np.exp(z[:, 5]),
        mu_plus=cfg.mu_syn * np.exp(z[:, 6]),
        mu_minus=cfg.removal_mobility * np.exp(z[:, 7]),
    )
```

`|z_k|≤1 ⇒ θ∈[θ0/e, eθ0]`；`beta_A<3/20<1`（附录 D 第 8 项已核）。`z` 只出现在这些正标量里，不进 additive bias/logit/descriptor/sensory（no-answer，§5.4）。§8.6 为可读性用标量常数；生产版把 `phi(e)` 换成 `phi(e, e_half_i)`、`beta` 换成 `exp(-dt/tau_h_i)`。

**8.9.6 变异与选择**：变异＝box-cone mutation probe（§5.2）；选择不写代码，它是真实后果（`THEORY.md:16635-16659`）：`x_dot_ell=x_ell(r_ell-r̄)`，`r_ell` 由材料增长/资源结余产生，**动力学从不读取 `r_ell`**。实现只在诊断里算 `x_ell` 与 `r_ell`，不得把它接回学习。
