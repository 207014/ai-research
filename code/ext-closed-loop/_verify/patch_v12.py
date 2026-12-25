"""把复核修正一次性打进图纸，生成 v1.2 权威版。

不训练、不试跑；只做文本替换 + 断言每个替换恰好命中一次。
输出：D:\\闭环\\CLOSED_LOOP_BLUEPRINT_v1.2.md
"""
import pathlib
import sys

SRC = pathlib.Path(r"D:\闭环\CLOSED_LOOP_BLUEPRINT.md")
DST = pathlib.Path(r"D:\闭环\CLOSED_LOOP_BLUEPRINT_v1.2.md")

text = SRC.read_text(encoding="utf-8")
reps = []
miss = []


def rep(old, new, tag):
    global text
    n = text.count(old)
    if n != 1:
        miss.append((tag, n))
        return
    text = text.replace(old, new, 1)
    reps.append(tag)


# ---------- R1 §1.5 账本 ----------
rep(
"""e_dot = - P_think - P_move - P_store - P_repair - P_copy + P_source
D_dot = + P_think + P_move + P_store + P_repair + P_copy
P_think,i = m_a phi(e_i) (1/d) ||H_i||^2
P_store  = kappa_s * mu * phi(e) * v_s        （新增组织材料的本金占用）
P_plast  = kappa_s * mu * phi(e) * |v_a|      （有符号重排的不可逆功，同时记 D）
P_move   = drag * ||v_i||^2                    （过阻尼移动）
P_copy   = kappa_s * c_i * T_h                 （程序复制）""",
"""e_dot = - P_think - P_move - P_store - P_repair - P_copy - P_plast + P_source
D_dot = + P_think + P_move + P_plast + P_diss
P_think,i = m_a phi(e_i) (1/d) ||H_i||^2
P_store   = kappa_s * mu * phi(e) * v_s       （→ 进入 κ_s·s，不记 D）
P_repair  = kappa_s * lambda_org * phi(e) * s_tot   （e 的 repair 借记；耗散端在 P_diss）
P_copy    = kappa_s * c_i * T_h               （→ 进入 κ_s·h，不记 D）
P_plast   = kappa_s * mu * phi(e) * |v_a|     （有符号重排不可逆功，e 与 D 各记一笔）
P_diss    = kappa_s * lambda_org * s_tot      （全周转被动耗散，D 的唯一 turnover 项）
P_move    = drag * ||v_i||^2
s_tot     = tr(S) + polar_m + h + Σ_所有 (s,a) 的 s

`P_store/P_copy` 把 e 变成组织材料（κ_s·s / κ_s·h），只出现在 e_dot，不记 D_dot；
`P_repair` 是 `P_diss` 里由资源支付的部分。验算：
d(e + κ_s s_tot + D) = (-κλφ s_tot) + κ_s(-λ[1-φ]s_tot) + (κλ s_tot) = 0""",
"R1 ledger")

# ---------- R2 §2.1 ----------
rep(
"""u_i^-[r] = A0_i H_i
         + Σ_{j≠i} k_ij AN_ij H_j
         + AC_i : (H_i ⊗ c_i)
         + b_i""",
"""N_i = Σ_{j≠i} k_ij H_j          （邻域和，无 self）
u_i^-[r] = A0_i H_i
         + AN_i N_i
         + AC_i : (H_i ⊗ c_i)
         + b_i""",
"R2 u formula")

# ---------- R3 §2.2 ----------
rep(
"""u_i^post = A0_i H_i^- + Σ_j k_ij AN_ij H_j^- + AC_i:(H_i^- ⊗ c_i) + B0 o_i^+
H_i^+[r] = beta_r H_i^-[r] + (1-beta_r) phi(e_i) tanh(u_i^post[r])
B0 = [I_4; 0_4]   （4×8，满列秩，非任务掩码）""",
"""N_i^- = Σ_j k_ij H_j^-
u_i^post = A0_i H_i^- + AN_i N_i^- + AC_i:(H_i^- ⊗ c_i) + B0 o_i^+
H_i^+[r] = beta_r H_i^-[r] + (1-beta_r) phi(e_i) tanh(u_i^post[r])
B0 = [I_4; 0_4]（理论写作 8×4；实现存 (m_o,d)=(4,8)，o@B0 等价于 B0^T o）""",
"R3 posterior")

# ---------- R4 §2.3 ----------
rep(
"""tau_H dH_i/dt = -H_i + tanh(A0_i H_i + Σ_j k_ij AN_ij H_j + AC_i:(H_i⊗c_i) + B0 o_i)""",
"""tau_H dH_i/dt = -H_i + tanh(A0_i H_i + AN_i N_i + AC_i:(H_i⊗c_i) + B0 o_i)""",
"R4 ode")

rep(
"""- 若 `||A0_i||_F + Σ_j k_ij||AN_ij||_F + ||AC_i||_F * ||c_i|| < 1`""",
"""- 若 `||A0_i||_F + ||AN_i||_F * max_j k_ij + ||AC_i||_F * ||c_i|| < 1`""",
"R4b bound")

# ---------- R5 §3.2 credit ----------
rep(
"""g_A0[i,r,s] = - delta_i[r] * H_i[s]
g_AN[i,j,r,s]= - delta_i[r] * k_ij * H_j[s]
g_AC[i,r,s,q]= - delta_i[r] * H_i[s] * c_i[q]""",
"""g_A0[i,r,s] = - delta_i[r] * H_i[s]
g_AN[i,r,s]  = - delta_i[r] * N_i[s]                （N_i=Σ_j k_ij H_j）
g_AC[i,r,s,q]= - delta_i[r] * H_i[s] * c_i[q]
g_conj[i,a,(k,l)] = - r_i[a] * tau_i[k] * o_i[l]     （P 的合取列，|g|≤|r|，不进 H）""",
"R5 credit")

# ---------- R6 §3.5 ----------
rep(
"""`H_i^-` 依赖 `A0_i, AN_ij, AC_i, H_j, c_i`""",
"""`H_i^-` 依赖 `A0_i, AN_i, AC_i, H_j, c_i`""",
"R6a")

rep(
"""逐系数下降 Σ_i L_i  ⇔  F_total 不增（在固定接触核与固定 e 下）""",
"""逐系数的 descent credit 使 L_i 下降；F_total 是记账/验收对象，不是被反传的 loss""",
"R6b")

# ---------- R7 §5.1 ----------
rep(
"""T_h = h_i + Σ_j k_ij h_j
T_z = z_i + Σ_j k_ij z_j
c_i = phi(e_i)(1-h_i)
h_dot = c_i T_h - lambda_org h_i
z_dot = c_i T_z - lambda_org z_i""",
"""T_h = Σ_{j≠i} k_ij h_j            （template 不含 self）
T_z = Σ_{j≠i} k_ij z_j
c_i = nu_g phi(e_i)(1-h_i)
h_dot = c_i T_h - lambda_org[1-phi(e_i)] h_i
z_dot = c_i T_z - lambda_org[1-phi(e_i)] z_i""",
"R7 heredity text")

# ---------- R8 §7.1 顺序 ----------
rep(
""" 1  感知采样      o_i(t) ← 物理量（§8.2 sensor；外部真值禁止注入）
 2  预测相        H^- = βH + (1-β)φ(e)tanh(u)，u = A0H + AN·N + AC:(H⊗c) + Q:(H⊗H)
 3  后验相        H^+ = βH^- + (1-β)φ(e)tanh(u + B0 o)
 4  局部 credit   计算 r, δ, g_P, g_A0, g_AN, g_AC, g_Q（§3.2；用 H^-/N_i^-）
 5  动作          y = M H^+ + ξ；c = y/(1+||y||)；从 e 原子扣 command 本金
 6  probe 出生    无偏 (u,v) 采样；原子扣 probe 本金；到期只退本身本金
 7  力学          t = φ(e)·p_eff；v = (t + 凝聚合力)/drag；x += v·dt；付 drag||v||²
 8  资源输运      邻域浓度差交易 + 有限 source/outflow（§1.5；账本逐笔）
 9  周转          S/polar/(h,z)/(s,a)/H 的 -λ_org[1-φ] 与 repair 分账
10  遗传          h_dot=c T_h-λ[1-φ]h；z 同式；复制付 κ_s c T_h
11  塑性          每条 (s,a) 走 L_1 切锥流；store/plastic 分账（§3.3）
12  结算断言      e≥0（否则整步拒绝，不 clip）；cube/锥/账本残差断言
13  捕获/断裂诊断  只读连通分量；无 grow()/split()；每 N tick 原子 checkpoint""",
""" 1  感知采样      o_i(t) ← 物理量（§8.2 sensor；外部真值禁止注入）
 2  预测相        H^- = βH + (1-β)φ(e)tanh(u)，u = A0H + AN·N + AC:(H⊗c)
 3  后验相        H^+ = βH^- + (1-β)φ(e)tanh(u + B0 o)
 4  局部 credit   r, δ, g_P（含 τ⊗o 列）, g_A0, g_AN, g_AC（§3.2；用 H^-/N_i^-）
 5  动作          y = M H^+ + ξ；c = y/(1+||y||)；从 e 原子扣 command 本金
 6  probe 出生    Bernoulli(attempt·φ(e)·dt)；原子扣 probe 本金；到期只退本金
 7  资源输运      源/流失 + 邻域浓度差交易（§1.5；账本逐笔）——必须先于力学
 8  力学          t = φ(e)·p_eff + F_coh + F_nem；v = 合力/drag；x += v·dt；付 drag||v||²
 9  周转          S/polar/synapse 的 -λ_org[1-φ]dt 与 repair 分账（h,z 在遗传项内）
10  遗传          h_dot=c T_h-λ[1-φ]h；z 同式；复制付 κ_s c T_h，自身周转付 κ_s λφ h
11  塑性          每条 (s,a) 走 L_1 切锥流；store/plastic 分账（§3.3）
12  结算断言      e≥0（否则整步拒绝，不 clip）；cube/锥/账本残差断言
13  捕获/断裂诊断  只读连通分量；无 grow()/split()；每 N tick 原子 checkpoint""",
"R8 steps")

rep(
"""资源输运放在力学之后，是因为同一 tick 内的机械功率必须用同一份 `e` 结算，避免"先交易后用力"造成跨步借贷。""",
"""资源输运放在力学**之前**：力学 `t=φ(e)·p_eff` 必须读本 tick 已落账的 `e`，否则会用过期资源做功（与 CNO §14 的 transport→movement 同向）。本世界没有多物种化学转换，故不设独立 conversion 步；源/流失即外部泵。""",
"R8b order note")

# ---------- R10 §8.3 predict AC ----------
rep(
"""         + np.einsum("nrsq,nq->nr", ACa, c))""",
"""         + np.einsum("nrsq,ns,nq->nr", ACa, H, c))""",
"R10 predict AC")

# ---------- §8.4 修正注 ----------
rep(
"""### 8.4 合取项（补上"一阶视野"缺口）`[图纸定义-扩展]`""",
"""### 8.4 合取项（补上"一阶视野"缺口）`[图纸定义-扩展]`

> **v1.1 修正（以本条为准）**：`Q:(H⊗H)` 的信用 `g_Q∝|H|²` 会随 `H~5e-3` 塌掉（与线性信用差 200:1，见 §11.1），因此 `Q` **降级为诊断项**，canonical 合取基改为 `τ⊗o`：`τ ← τ + (dt/τ_obs)(o−τ)`，`B=τ⊗o`（16 列），`P` 输入为 `[H^-; B]`，`g_conj = -r·(τ_k o_l)`，`|g_conj|≤|r|`。以下 Q 的推导只用于解释"为什么一阶视野不够"，不再作为学习通道。""",
"R11 conj note")

# ---------- R12 §8.6 代码 ----------
rep(
"""             + np.einsum("nrsq,nq->nr", ACa, self.c))""",
"""             + np.einsum("nrsq,ns,nq->nr", ACa, self.H, self.c))""",
"R12a AC forward")

rep(
"""        birth = (self.rng.random(cfg.n_mat) < cfg.probe_attempt_rate * cfg.dt) & np.isinf(self.probe_age)""",
"""        ph = phi(self.e, cfg.e_half)
        birth = (self.rng.random(cfg.n_mat) < cfg.probe_attempt_rate * ph * cfg.dt) & np.isinf(self.probe_age)""",
"R12b probe birth")

rep(
"""        # 9 周转（§11.4 J4：精确指数积分 + 成对记账；逐笔恒等式精确为 0）
        ph = phi(self.e, cfg.e_half)
        lam = cfg.lambda_org
        s_org = self.S.sum(axis=(1, 2)) + self.polar_m + self.h + self.A0[0].sum(axis=(1, 2))
        decay = np.exp(-lam * (1 - ph) * cfg.dt)
        self.S *= decay[:, None, None]
        self.polar_m *= decay; self.polar_p *= decay[:, None]
        self.h *= decay; self.z *= decay[:, None]
        s_org_after = (self.S.sum(axis=(1, 2)) + self.polar_m + self.h
                       + self.A0[0].sum(axis=(1, 2)))
        lost_org = cfg.kappa_s * (s_org - s_org_after)   # 有序态减少 ⇔ D 增加（成对）
        repair = cfg.kappa_s * lam * ph * s_org          # 速率；e→D 成对""",
"""        # 9 周转（§11.4 J4：精确指数积分 + 成对记账）
        ph = phi(self.e, cfg.e_half)
        lam = cfg.lambda_org
        fams = (self.A0, self.AN, self.AC, self.P, self.M)
        s_org = (self.S.sum(axis=(1, 2)) + self.polar_m + self.h
                 + sum(f[0].sum(axis=tuple(range(1, f[0].ndim))) for f in fams))
        decay = np.exp(-lam * (1 - ph) * cfg.dt)
        self.S *= decay[:, None, None]
        self.polar_m *= decay; self.polar_p *= decay[:, None]
        self.h *= decay; self.z *= decay[:, None]
        for fam in fams:
            fam[0][:] = fam[0] * decay.reshape((-1,) + (1,) * (fam[0].ndim - 1))
            fam[1][:] = fam[1] * decay.reshape((-1,) + (1,) * (fam[1].ndim - 1))
        s_org_after = (self.S.sum(axis=(1, 2)) + self.polar_m + self.h
                       + sum(f[0].sum(axis=tuple(range(1, f[0].ndim))) for f in fams))
        lost_org = cfg.kappa_s * (s_org - s_org_after)
        repair = cfg.kappa_s * lam * ph * s_org""",
"R12c turnover")

rep(
"""        for name, (s, a) in (("P", self.P), ("A0", self.A0), ("AN", self.AN),
                             ("AC", self.AC), ("Q", self.Q)):""",
"""        for name, (s, a) in (("P", self.P), ("A0", self.A0), ("AN", self.AN),
                             ("AC", self.AC)):""",
"R12e plastic loop")

rep(
"""        think = cfg.m_a * ph * np.mean(self.H ** 2, axis=1)
        e_debits = (think + move + repair + e_store + plast) * cfg.dt - e_copy
        # D 收到：思维/移动/修复/塑性耗散（速率×dt）+ 有序态净损失（精确量）+ 复制成本
        d_inc = (think + move + repair + plast) * cfg.dt + lost_org - e_copy""",
"""        think = cfg.m_a * ph * np.mean(self.H ** 2, axis=1)
        e_debits = ((think + move + repair + e_store + plast) * cfg.dt
                    - e_copy * cfg.dt)
        # D 收到：思维/移动/修复/塑性耗散（速率×dt）+ 有序态净损失（精确量）
        # 复制成本不进 D：它变成 κ_s·h，与 e_copy 成对守恒
        d_inc = (think + move + repair + plast) * cfg.dt + lost_org""",
"R12f settle")

rep(
"""        self.assert_invariants()
        return L.mean()""",
"""        self.assert_invariants()
        return L""",
"R12g return L")

rep(
"""    def assert_invariants(self):
        assert np.max(np.abs(self.H)) <= 1.0 + 1e-9
        assert np.all(self.e >= -1e-12)
        assert np.all(self.polar_m + 1e-12 >= np.linalg.norm(self.polar_p, axis=1))
        # §11.1 J1：合取基宽度由构造保证，且其幅度 ≤1（与 |H| 无关）
        assert self.P[0].shape[1] == self.cfg.d + self.cfg.m_o ** 2
        assert np.max(np.abs(self.tau)) <= 1.0 + 1e-9
        # §11.3 J3：收益基线必须慢于 probe 寿命 10 倍以上
        assert self.cfg.tau_reward_baseline >= 10.0 * self.cfg.tau_probe
        # §11.2 J2：痕迹寿命必须覆盖任务声明的跨拍深度
        assert self.cfg.tau_obs >= self.cfg.dt * 64.0 / math.log(1.0 / 0.3)
        assert np.all(self.h >= -1e-12) and np.all(np.abs(self.z) <= self.h[:, None] + 1e-12)""",
"""    def assert_invariants(self):
        assert np.max(np.abs(self.H)) <= 1.0 + 1e-9
        assert np.all(self.e >= -1e-12)
        assert np.all(self.polar_m + 1e-12 >= np.linalg.norm(self.polar_p, axis=1))
        assert np.all(np.linalg.eigvalsh(self.S) >= -1e-9)
        for fam in (self.A0, self.AN, self.AC, self.P, self.M):
            assert np.all(fam[0] + 1e-9 >= np.abs(fam[1]))   # L1: s>=|a|
        # §11.1 J1：合取基宽度由构造保证，且其幅度 ≤1（与 |H| 无关）
        assert self.P[0].shape[1] == self.cfg.d + self.cfg.m_o ** 2
        assert np.max(np.abs(self.tau)) <= 1.0 + 1e-9
        # §11.3 J3：收益基线必须慢于 probe 寿命 10 倍以上
        assert self.cfg.tau_reward_baseline >= 10.0 * self.cfg.tau_probe
        # §11.2 J2：痕迹寿命必须覆盖任务声明的跨拍深度
        assert self.cfg.tau_obs >= self.cfg.dt * 64.0 / math.log(1.0 / 0.3)
        assert np.all(self.h >= -1e-12) and np.all(np.abs(self.z) <= self.h[:, None] + 1e-12)""",
"R12h assert")

# ---------- R13 heredity 函数 ----------
rep(
"""def heredity(h, z, e, k, cfg):
    Th = k @ h                                  # 不含 self
    Tz = k @ z
    ph = phi(e, cfg.e_half)
    copy = cfg.nu_g * ph * (1.0 - h)
    dh = copy * Th - cfg.lambda_org * (1.0 - ph) * h
    dz = copy[:, None] * Tz - cfg.lambda_org * (1.0 - ph)[:, None] * z
    e_copy = -cfg.kappa_s * copy * Th
    return dh, dz, e_copy""",
"""def heredity(h, z, e, k, cfg):
    \"\"\"40.50c-e 的复制项；自身周转统一在 §8.6 第 9 步处理，避免双重衰减。\"\"\"
    Th = k @ h                                  # K 对角为 0 ⇒ 不含 self
    Tz = k @ z
    ph = phi(e, cfg.e_half)
    copy = cfg.nu_g * ph * (1.0 - h)
    dh = copy * Th
    dz = copy[:, None] * Tz
    e_copy = -cfg.kappa_s * copy * Th
    return dh, dz, e_copy""",
"R13 heredity fn")

# ---------- R14 §8.8 规则 ----------
rep(
"""1. 输出（事件）先 fsync，再更新状态，再写 checkpoint；恢复时对已有 seq 只重放状态、不重复输出。
2. 启动不读"最新文件名"，按内容校验全部 slot；坏 slot 写 CHECKPOINT_REJECTED 并带 reason。
3. 有效 slot 之间 event_seq 严格递增（识别"旧状态贴更大代数"）。
4. 覆盖最旧 slot：写 .slot.tmp → 双 fsync → 重读校验 → 旧目录原子挪 .slot.old → 换入新目录 → 删旧目录。
5. 新主体必须有 genesis_intent.json 授权；缺 slot 一律 fail-closed（退出 41），不伪造默认状态。
6. 科学 digest 只含真实状态（不含空 allocation/尾部空 storage）。""",
"""1. meta 九条内容校验：schema/generation/event_seq/payload_bytes/payload_sha256/
   organism_id/committed/previous_sha256（+ slot 自身 digest），缺一即拒。
2. 启动不读"最新文件名"，按内容校验全部 slot；坏 slot 写 CHECKPOINT_REJECTED 并带 reason。
3. 有效 slot 之间 event_seq 严格递增（识别"旧状态贴更大代数"）。
4. 覆盖最旧 slot：写 .slot.tmp → 双 fsync → 重读校验 → 旧目录原子挪 .slot.old → 换入新目录 → 删旧目录。
5. genesis：必须有 genesis_intent.json 授权；缺 slot 一律 fail-closed（退出 41），不伪造默认状态。
6. exactly-once：输出先 fsync，再更新状态，再写 checkpoint；恢复时对已有 seq 只重放状态、不重复输出。
7. fail-closed 退出码：无有效 checkpoint→41；结果不确定/ digest 不一致→44。
8. 科学 digest 只含真实状态（不含空 allocation/尾部空 storage）。""",
"R14 rules")

# ---------- R15 §9.2 注 ----------
rep(
"""只有三组对照同时满足才称"闭环逆熵行为"；否则只登记机制层。`[冻结]`：`e_t` 是**代理度量**，不是热力学熵（`research_findings.md:49-66`）。""",
"""只有三组对照同时满足才称"闭环逆熵行为"；否则只登记机制层。无动作组定义 `a_t=0`（不施加 polar 命令），随机动作组用同一幅值分布的均匀随机方向；学习组用本图纸 §8.6。`[冻结]`：`e_t` 是**代理度量**，不是热力学熵（`research_findings.md:49-66`）；它与 `D:\\逆熵` 的 CE/top-1/输出熵是不同层的读数，不能互相替代。""",
"R15 metric note")

# ---------- R18 插入 §8.9 ----------
SEC89 = r"""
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
                f = 96.0 * dr                      # 压缩：刚度 96（=6E/delta^2）
            else:
                s = (cfg.rc - r[i, j]) / (cfg.rc - cfg.r0)   # 1→0
                f = 6.0 * (s * s * (3 - 2 * s))            # 拉伸上限 6（=3E/(2delta)）
            F[i] -= f * (x[i] - x[j]) / r[i, j]
    return F
```

功率恒等（实现后必须断言）：`Σ_i F_i·v_i + Σ_{pairs} dU/dt = 0`，残差 ≤1e-9（§9.1 第 5 项）。`[图纸定义]` 的 smoothstep 形式与冻结的"拉伸上界 6 / 压缩 96 / cutoff 5/4"一致；若要与 `mechanochemistry.py` 的精确形状逐位一致，直接调用其 potential 的解析梯度，接口不变。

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

**8.9.3 polar/nematic 的结构 credit（finite-lifetime inverse-covariance probe）**——只在 probe 事件内估计，`G ← (1-β_A)G + β_A·Y`，`β_A=credit_gain=0.05`：

```text
polar:  Y_m=(12/a_p)(u-1/2)R,  Y_p=(3d/a_p) u v R          （40.46q）
nematic:Y_S=(3d(d+2)/2)·traceless(raw)+(12d)·iso(raw)       （local_structure.py:531-542）
genome: Y_g=d_g·s·e_k·(12/a_g)(u-1/2)R                     （40.51c）
motor:  Y_s=(12/a_c)(u-1/2)R,  Y_a=(3/a_c)uσR              （40.58j）
```

锥流（与 §3.3 同构，B 由 `G_+` 与 `G_-` 给出）：

```text
B_polar = mu_plus φ G_+ - mu_minus φ G_-        （μ+=growth_mobility=1/100，μ-=removal_mobility=1/100）
polar/persistent ← lorentz_project(polar + dt·B_polar)
S ← psd_tangent_project(S + dt·B_S)
genome z ← box_project(z + dt·B_g)
M ← L_1 cone flow(dt·B_M)
```

**8.9.4 motor 的 (s,a) 学习与参数化**：`M` 的每个 entry 同样存 `(s,a)`，用 8.9.3 的 `Y_s/Y_a` 走 `L_1` 切锥；`c` 只由 `M H` 产生，command 的 principal 每拍原子借记并退回（§8.6 已实现）。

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

`|z_k|≤1` ⇒ 每个常数落在 `[θ0/e, eθ0]`；`beta_A<3/20<1`（附录 D 第 8 项已核）。`z` **只**出现在这些正标量里，不进任何 additive bias/logit/descriptor/sensory 边（no-answer，§5.4）。§8.6 为可读性用标量常数；生产版把 `phi(e)` 换成 `phi(e, e_half_i)`、`beta` 换成 `exp(-dt/tau_h_i)`。

**8.9.6 变异与选择**：变异＝box-cone mutation probe（§5.2）；选择不写代码，它是 `x_ell` 的真实后果（`THEORY.md:16635-16659`）：`x_dot_ell = x_ell (r_ell - r̄)`，`r_ell` 由材料增长/资源结余产生，**动力学从不读取 `r_ell`**。实现只需在诊断里算 `x_ell` 与 `r_ell`，不得把它接回学习。
"""
rep(
"""---

## 9. 验收判据与失败模式""",
"---\n" + SEC89 + "\n---\n\n## 9. 验收判据与失败模式",
"R18 §8.9")

# ---------- R17 附录 E 增补 ----------
rep(
"""| G8 | 通用性无任何正证据（乘法 9.28% vs 加法 71.96%） | §6.4 只给必要条件，不声明 通用智能 |""",
"""| G8 | 通用性无任何正证据（乘法 9.28% vs 加法 71.96%） | §6.4 只给必要条件，不声明 通用智能 |
| G13 | 源实现 `digital_neural_life.py:887` 的 `Th = h + contact@h` 含 self term（§40.50c 要求 `Σ_{j≠i}`） | 图纸 §5.1 已写 `Σ_{j≠i}`；源码需改 |
| G14 | §8.6 只覆盖神经+信用层；cohesive/nematic 力、polar/nematic credit、M/genome probe 在 §8.9 | §8.9 补齐；未接物理层前不得宣称捕获/断裂可发生 |""",
"R17 gaps")

if miss:
    print("MISS:", miss)
    sys.exit(1)

DST.write_text(text, encoding="utf-8")
print(f"OK: {len(reps)} replacements -> {DST}")
