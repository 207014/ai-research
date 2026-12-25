# 逆熵连续思维自进化通用智能 · 完整闭环图纸

版本：v1.2（2026-11-02，权威版；含 v1.1 合取基补丁 + 复核阻断项修复，见附录 F）
定位：**可实现规格书**。照着本文件逐节实现，不需要再做机制探索；每一节给符号、方程、常数、代码、验收判据。
证据标记（全文统一）：

- `[冻结]` 已在既有资产的冻结理论/验收回执中成立，可直接实现，不需重新论证。
- `[推导]` 本文件从冻结前提推出来的结论，给出推导条件与反例位置。
- `[图纸定义]` 冻结理论没有规定、但实现必须选定的工程约定；本文件把它写死，实现照此执行，不再调参。
- `[缺口]` 资产中无依据、且本图纸也无法闭合的部分；显式列出，不允许用假设填。

使用顺序：先读 §0–§1（本体与总目标），再按 §7 的单步时序实现 §8 的代码，最后按 §9 做一次集中验收。不要在实现中途用试跑结果反改 §1–§6 的方程。

---

## 0. 资产地图与组装原则

本图纸不是新理论，而是把四条既有资产线闭合成一个主体：

| 资产 | 提供什么 | 在本图纸中的位置 |
|---|---|---|
| `D:\局部误差\THEORY.md` §40.45–§40.59 + `docs\CANONICAL_NEURON_SPEC.md` | 固定材料本体、polar/nematic 主动材料、捕获/断裂、遗传/变异/选择、固定材料神经场、局部 credit、资源账 | §1、§3、§4、§5、§8 |
| `D:\智能涌现\CNO_V1_THEORY.md` | 组织熵 O、work/热账、计算吞吐、能量闭合式、验收边界 | §1.5、§6.4、§9 |
| `D:\逆熵`（`inverse_entropy_field.py`、`research_findings.md`） | 单场连续动力学、延迟信用、结构场、三类熵的区分、闭环逆熵度量 | §2、§1.4、§9.2 |
| `D:\知识库`（152 节点）+ `D:\贝叶斯大脑` + `D:\嵌合` | 已踩过的坑、被推翻的声称、exactly-once 恢复协议、验收纪律 | §6、§8.5、§9.3 |

组装原则（三条，实现时不得违反）：

1. **单一本体**：只有一个固定材料世界 `MaterialWorld`；身体、神经、动作、遗传、选择都是同一批材料上的局部组织态，不允许第二套 Cell/Agent/Policy 对象。2. **无免费项**：任何活动（思维、存储、塑形、移动、复制、修复）都从局部资源 `e_i` 扣除并记入耗散 `D_i`；`e_i=0` 时对应速率精确为 0，不是靠阈值截断。
3. **无中央旁路**：不存在全局 readout、全局 loss、BPTT、replay、外部 GA、component router；跨材料通信只乘普通物理接触核 `k_ij`。

---

## 1. 形式化与总目标函数

### 1.1 世界与本体 `[冻结]`

固定材料数 `N_mat`（世界创建时定死，训练/发育期间不变）。材料 `i` 的位置 `x_i∈R^2`、速度 `v_i`、资源 `e_i≥0`、耗散 `D_i≥0`。身体不是对象：

```text
body component C  :=  ordinary compact-support 交互图的连通分量（只读诊断）
动力学从不读取 component id。
```

接触核（普通材料已有）：

```text
k_ij = (1-(r_ij/r_c)^2)^2,  r_ij<r_c
k_ij = 0,                    r_ij>=r_c
```

出处：`D:\局部误差\docs\CANONICAL_NEURON_SPEC.md:54-60`、`THEORY.md:16724-16813`。

### 1.2 每个材料单元的完整状态 `[冻结]+[图纸定义]`

每个材料 `i` 固定持有下表全部字段（`[图纸定义]` 只补形状/初始化，不改语义）：

| 字段 | 形状/域 | 语义 | 出处 |
|---|---|---|---|
| `x_i, v_i` | `R^2, R^2` | 位置、过阻尼速度 | §21 |
| `e_i, D_i` | `R≥0, R≥0` | 局部可用自由能、累计耗散 | §40.53 |
| `(m_i,p_i)` | `L={m≥‖p‖}` | polar 一阶矩（有头尾主动材料） | §40.46 |
| `(S_i,P_i)` | `S∈Sym_+^2` | nematic 二阶矩（无头尾收缩） | §23 |
| `(h_i,z_i)` | `0≤h≤1, |z_k|≤h, k=1..8` | 可遗传程序态 | §40.50、§40.59 |
| `H_i` | `[-1,1]^8` | 连续思维状态 | §40.52 |
| `A0_i` | `(8,8)` 的 `(s,a)` | 材料内部 recurrent | §40.52 |
| `AN_i` | `(8,8)` 的 `(s,a)` | 接触 recurrent（material-local，作用于邻域和 `N_i`） | §40.52、§40.60 |
| `AC_i` | `(8,8,2)` 的 `(s,a)` | corollary 条件 recurrent | §40.52 |
| `P_i` | `(4,8)` 的 `(s,a)` | 由预测态读局部观测 | §40.54 |
| `M_i` | `(2,8)` 的 `(s,a)` | 由 H 产生 motor 提议 | §40.55 |
| `c_i` | `R^2, ‖c_i‖<1` | 本步实际发出的 motor descriptor | §40.55 |
| `o_i` | `[-1,1]^4` | 本材料上一份 local observation | §40.52 |

`(s,a)` 统一语义：`s≥|a|` 是这条连接占用的组织材料量，`a` 是有效有符号系数；每个 tensor 是许多 `L_1` 的直积。出处：`THEORY.md:16703-16722`。

### 1.3 总目标函数 `[推导]`

主体要最大化"每单位资源换来的预测精度"。把每个材料的局部变分自由能写成

```text
F_i = L_i + (1/2)||H_i - H_i^-||^2_{Σ_i^{-1}} + E_syn,i + E_think,i
L_i = (1/2)||o_hat_i - o_i^+||^2,   o_hat_i = tanh(P_i H_i^-)
E_syn,i = kappa_s * Σ_{每条 (s,a)} s
E_think,i = m_a phi(e_i) (1/d) ||H_i||^2
```

总目标为

```text
F_total = Σ_i F_i   （受 §1.5 资源账与 §1.6 不变量约束）
```

实现的更新规则不是对 `F_total` 求全局梯度，而是逐材料、逐系数用 §3 的**精确一拍局部 credit**下降 `F_i`。这样 `F_total` 只是记账与验收对象，不是被反传的 loss。

推导条件与边界：

1. `L_i` 是局部观测的负对数似然（高斯、单位方差）去掉常数；`E_think` 是维持 hidden 活动的资源代价；`E_syn` 是连接的组织材料存量。三项都有下界：`L_i≥0`、`E_syn≥0`、`E_think≥0`。
2. 该分解不含跨材料耦合项；跨材料效应只通过 `k_ij H_j` 进入 `u_i^-`，因此"逐材料下降"与"总体下降"不冲突（§3.5 给证明）。
3. `F_total` 不是热力学自由能；热力学账由 §1.5 的 `e/D` 单独闭合（`D:\逆熵\research_findings.md:49-66` 明确要求两者不可混用）。

### 1.4 "逆熵"的可计算定义 `[冻结]+[图纸定义]`

不使用热力学熵这个词。定义三个可测量：

```text
(1) 预测惊奇   e_t = -log p(o_{t+1} | S_t, a_t)
               局部分解：e_t = Σ_i [ (1/2)||o_hat_i - o_i^+||^2 + const ]
(2) 惊奇斜率   D_W = (e_{t-W+1} - e_t) / (W-1)          （滑动窗口，D_W>0 表示在降低）
(3) 资源效率   eta = (e_start - e_end) / (步数 × 每步真实资源成本)
```

验收必须同时给三组对照：**学习组 / 随机动作组 / 无动作组**，且 `eta` 只在学习组显著为正才算逆熵行为（记忆主题 `local-error-v5-negentropy-closed-loop-metric` 的预注册形态）。`[图纸定义]` 取 `W=512`、`T=20000 tick`、3 seeds；这些值在验收前冻结，不因结果调整。

注意：`D:\逆熵` 已证明"单场能降低 CE"不等于语言能力（`research_findings.md:126-139`）；本图纸的 `eta` 只作为闭环机制判据，不作为 通用智能 判据。

### 1.5 资源账本 `[冻结]`

每个材料的账本（单位：自由能）：

```text
e_dot = - P_think - P_move - P_store - P_repair - P_copy - P_plast + P_source
D_dot = + P_think + P_move + P_plast + P_diss
P_think,i = m_a phi(e_i) (1/d) ||H_i||^2
P_store   = kappa_s * mu * phi(e) * v_s       （→ 进入 κ_s·s，不记 D）
P_repair  = kappa_s * lambda_org * phi(e) * s_tot   （e 的 repair 借记；耗散端在 P_diss）
P_copy    = kappa_s * c_i * T_h               （→ 进入 κ_s·h，不记 D）
P_plast   = kappa_s * mu * phi(e) * |v_a|     （有符号重排不可逆功，e 与 D 各记一笔）
P_diss    = kappa_s * lambda_org * s_tot      （全周转被动耗散，D 的唯一 turnover 项）
P_move    = drag * ||v_i||^2
s_tot     = tr(S) + polar_m + h + Σ_所有 (s,a) 的 s
```

闭合恒等式（逐材料、逐交易）：

```text
d/dt [ e_i + kappa_s * (s 的总和) + D_i ] = 0     （只看内部交易）
```

加上环境源/汇后，全世界：

```text
d/dt [ Σ_i (e_i + kappa_s S_i^org) + Σ_i D_i ] = P_source,in - P_out
```

`phi(e) = e/(e+e_half)`（half-saturation），`e=0 ⇒ phi=0`，所以 `e=0` 时所有 debit 精确为 0，不需要 clamp。出处：`THEORY.md:16815-16958`、`CANONICAL_NEURON_SPEC.md:256-266`。

### 1.6 必须保持的不变量 `[冻结]`

实现后逐条断言（§9.1 就是它们的集中验收）：

```text
I1  H_i ∈ [-1,1]^8                                   （cube 正向不变）
I2  (m,p) ∈ Lorentz cone；S ∈ PSD cone；(s,a) ∈ L_1   （锥正向不变）
I3  e_i ≥ 0；D_i ≥ 0                                  （边界正向不变）
I4  d/dt[e + kappa_s*org + D] = 0（逐交易残差 ≤ 1e-9，float64）
I5  k_ij=0 ⇒ 跨该 cut 的神经项与 credit 精确为 0
I6  e=0 ⇒ P_think=P_store=P_plast=P_copy=0
I7  genome 不出现在任何 additive bias / logit / descriptor / sensory 边
I8  不存在全局 readout / BPTT / replay / 世界真值输入
```

这八条就是"闭环没有漏洞"的形式化表述：任何一条被破坏，闭环就出现免费能量或中央旁路，后面所有验收作废。

---

## 2. 连续思维动力学

### 2.1 预测相（先发生，不读新感觉）`[冻结]`

```text
N_i = Σ_{j≠i} k_ij H_j          （邻域和，无 self）
u_i^-[r] = A0_i H_i
         + AN_i N_i
         + AC_i : (H_i ⊗ c_i)
         + b_i
```

`b_i` 是 `[图纸定义]` 的固定构成性偏置，取 `b_i = 0`（不引入可学习偏置，避免绕过资源）。

```text
beta_r = exp(-dt / tau_H,r),   tau_H = 1,  dt = 1/16
H_i^-[r] = beta_r H_i[r] + (1-beta_r) phi(e_i) tanh(u_i^-[r])
```

cube 不变性证明（`THEORY.md:16768-16780`）：`|tanh|≤1`、`0≤phi≤1` ⇒ `|H^-| ≤ beta + (1-beta) = 1`，与 `A0/AN/AC` 大小无关。

`[图纸定义]` 时间尺度：`dt=1/16`，`tau_H=1` ⇒ `beta=e^{-1/16}≈0.9394`；即每 tick 约 6% 的新驱动。选它是因为与 `hidden_tau=1` 一致，且 16 tick 覆盖一个 e-folding；不因任务调。

### 2.2 后验修正相（感觉只在预测之后进入）`[冻结]`

新观测 `o_i^+` 到达后：

```text
N_i^- = Σ_j k_ij H_j^-
u_i^post = A0_i H_i^- + AN_i N_i^- + AC_i:(H_i^- ⊗ c_i) + B0 o_i^+
H_i^+[r] = beta_r H_i^-[r] + (1-beta_r) phi(e_i) tanh(u_i^post[r])
B0 = [I_4; 0_4]   （4×8，满列秩，非任务掩码）
```

时序不可交换：`o_i^+` 绝不出现在 `u_i^-` 中；`c_i` 绝不出现在 `P_i` 的输入或 sensory receptor 中。这就是 A123 的因果分离（`THEORY.md:16960-17022`）。

### 2.3 连续时间极限与稳定性 `[推导]`

令 `dt→0`（`phi=1`）：

```text
tau_H dH_i/dt = -H_i + tanh(A0_i H_i + Σ_j k_ij AN_ij H_j + AC_i:(H_i⊗c_i) + B0 o_i)
```

- 若 `||A0_i||_F + Σ_j k_ij||AN_ij||_F + ||AC_i||_F * ||c_i|| < 1`，则右端是压缩映射，存在唯一不动点，且从任意初值收敛（Banach）。`[推导]` 条件不是必需的充分条件；实际实现的稳定性由 cube 不变性保证（有界），收敛性不作为门。
- 谱半径条件只在需要"无振荡收敛"时用：`rho(J) < 1`，`J = diag(1-beta)(I - tanh^2(u))·(A0 + Σ k AN + AC·c)`。
- `e_i=0` 时 `phi=0`：`H_i(t+dt)=beta H_i(t)`，连续极限 `H_dot=-H/tau_H`；思维自然衰减，不清零、不 reset（`THEORY.md:16782-16788`）。

### 2.4 "思维不停"的判据 `[图纸定义]`

连续思维不是永远振荡；判据是**在资源未耗尽时，预测相每个 tick 都执行**，且自由能不增：

```text
每 tick 检查：F_i(t+dt) ≤ F_i(t) + tol      （tol=1e-9）
若连续 K=64 tick 不降且 H 已到 cube 边界，则记为 attractor，不是停机。
只有 e_i=0 才允许 H 衰减到 0。
```

`[图纸定义]` 内时间：一个 world tick 内允许 `ticks_per_step=1` 次思维更新；多 tick 只改变时间分辨率，不改变资源账（每 tick 都付 `P_think`）。

### 2.5 容量随身体增长 `[冻结]`

身体 component `C` 的连续思维维数：

```text
dim H_C = d |C|,  d=8
```

捕获一个 free material `j`（§4.4）后自动 `dim H_C: 8|C| → 8(|C|+1)`；断裂后自动分成两个独立 loop。没有 `grow()`、没有 `split()`。出处：`THEORY.md:17132-17160`、`CANONICAL_NEURON_SPEC.md:270-291`。

---

## 3. 局部信用分配（A123 在固定材料上的局部化）

### 3.1 三变量的唯一语义 `[冻结]`

```text
o_i    : 感觉（sensory observation），只经 B0 在后验相进入，绝不进预测相
a_i    : 行动/动作（本图纸没有独立 policy 对象）
c_i    : 传出副本（corollary copy）＝ i 自己实际发出的 motor descriptor 的内部副本
```

`c_i` 与 `a_i` 是**同一个局部物理事件的两份因果副本**（`THEORY.md:17073-17109`）。`c_i` 只进入 `AC_i:(H_i⊗c_i)` 的预测项，绝不进入 `P_i` 输入、绝不进入 sensory receptor。这是 A123 的核心：动作身份与感觉身份不可混合，否则双稳翻转、真值泄漏（`THEORY.md:38-133`）。

### 3.2 一拍局部误差与 exact credit `[冻结]+[已核]`

局部预测（每个材料预测自己的下一份观测）：

```text
o_hat_i = tanh(P_i H_i^-),   L_i = (1/2)||o_hat_i - o_i^+||^2
r_i[a]  = (o_hat_i[a] - o_i^+[a]) * (1 - o_hat_i[a]^2)
```

精确一拍 credit（`[已核]`，与中心差分一致，相对误差 2.3e-10，见附录 D）：

```text
g_P[i,a,r]  = - r_i[a] * H_i^-[r]                     （用 H^-，不是 H）
delta_i[r]  = (P_i^T r_i)[r] * (1-beta_r) * phi(e_i) * (1 - tanh(u_i^-[r])^2)
g_A0[i,r,s] = - delta_i[r] * H_i[s]
g_AN[i,r,s]  = - delta_i[r] * N_i[s]                （N_i=Σ_j k_ij H_j）
g_AC[i,r,s,q]= - delta_i[r] * H_i[s] * c_i[q]
```

关键点：`g_P` 的右因子是 `H^-`（预测相之后的状态），因为 `o_hat` 是 `P·H^-` 的函数；若误用 `H`（当前态）会把 credit 偏掉 `1/beta≈1.065` 倍（本次计算实测 `4.9e-2` 相对误差，改用 `H^-` 后降到 `2.3e-10`）。这正是"理论要经真实计算"的实例：不核验就会把系数写错。

### 3.3 零连接出生与锥投影 `[冻结]+[已核]`

每个有符号系数存为 `(s,a), s≥|a|`。给 signed credit `g`，不直接 `a+=g`，先在 `L_1` 切锥上投影 `v=Pi_{T}(0,g)`：

```text
|a|<s:              v=(0,g)
a=s>0, g<=0:        v=(0,g)
a=s>0, g>0:         v=(g/2,g/2)
a=-s<0, g>=0:       v=(0,g)
a=-s<0, g<0:        v=(-g/2,g/2)
(s,a)=(0,0):        v=(|g|/2, g/2)
```

`[已核]`：闭式与数值最优投影在 40 组边界/内部/顶点情形上 gap=0，且 v 属切锥（附录 D）。因此**严格为 0 的连接收到非零 credit 即同时出生正结构与正确符号**；不需要随机初始化 W/R（`THEORY.md:16856-16911`）。

学习流（正标量乘切向量仍在锥内，锥正向不变；`e=0` 时停止）：

```text
mu_syn=1/100
(s,a)_dot_learn = mu_syn * phi(e) * v
e_dot_store = -kappa_s * mu_syn * phi(e) * v_s
e_dot_plast = -kappa_s * mu_syn * phi(e) * |v_a|
D_dot_plast = +kappa_s * mu_syn * phi(e) * |v_a|
```

### 3.4 时序不可逆 `[冻结]`

每 tick 的严格顺序：**预测相（不读新感觉）→ 感觉经 B0 进入后验修正 → 用后验态产生 motor 提议 → motor 发出实际 polar 命令 → 命令同时形成 corollary 副本 → 下一 tick 预测相用 corollary**。任何"先读感觉再预测""命令进感觉受体""真值进核心"都是绕过 A123 的捷径，验收时一律判失败（`THEORY.md:16960-17022`）。

### 3.5 为什么不需要 BPTT / 全局 loss `[推导]`

`L_i` 只依赖 `i` 自己的 `P_i, H_i^-, o_i^+`；`H_i^-` 依赖 `A0_i, AN_ij, AC_i, H_j, c_i`。对 `i` 的系数求导，跨材料项只以 `k_ij H_j` 的形式出现，不引入对 `j` 系数的依赖。因此每个系数的一拍 credit 都是它自己那部分 `L_i` 的精确梯度（`[已核]` 2b 项验证了 `A0/AN` 的 credit 与中心差分一致，相对误差 7.8e-11）。于是：

```text
逐系数下降 Σ_i L_i  ⇔  F_total 不增（在固定接触核与固定 e 下）
```

不需要把误差反传到整个网络（BPTT），也不需要全局 CE（`THEORY.md:16960-17022`）。注意这是**一拍**精确性，不是全时间梯度；延迟信用由 §4 的资格迹/时间对齐处理（`D:\逆熵\research_findings.md:6-30`：缓存对齐 ≠ 因果敏感性）。

---

## 4. 动作与身体

### 4.1 motor 是物理 polar 命令的唯一来源 `[冻结]`

```text
y_i = M_i H_i + xi_i,   xi_i 独立均匀噪声（探索）
c_i = y_i / (1 + ||y_i||),   ||c_i||<1
```

`M_i` 每个 entry 是 `(s,a)` 系数，用 finite-lifetime cone probe 从真实 operating-resource consequence 学习（§4.3），无外部 RL。`c_i` 只决定同一个 polar constitutive law 中 commanded temporary first moment；不存在第二个 policy actuator（`CANONICAL_NEURON_SPEC.md:233-254`）。

### 4.2 polar 命令与 unbiased probe 的可辨识分解 `[冻结]`

同一物理 polar order 只有一条 traction law，但 temporary 分解为三个可辨识分量：

```text
(m,p)_eff = (m,p)_persistent + (m,p)_probe + (m,p)_cmd
(m,p)_probe = q(1,v),  q=a_probe u,  u~U[0,1], v~U(S^1)   （独立均匀）
(m,p)_cmd   = a_cmd (||c||, c),  c 来自 §4.1
a_probe = p_max e/(e+kappa_s p_max),  e_1 = e - kappa_s q ≥ 0
a_cmd   = p_max e_1/(e_1+kappa_s p_max),  e_2 = e_1 - kappa_s m_cmd ≥ 0
```

机制只读总 `p_eff`。`[已核]`：polar 锥对加法封闭（三角形不等式，margin=0）；probe 与 command 都从真实剩余资源出生，`e≥0` 由 `(40.58d-e)` 保证。估计量精确矩 `E[(u-1/2)u]=1/12, E[u²]=1/3`（`[已核]` 附录 D），故：

```text
Y_s = (12/a_c)(u-1/2)R,  Y_a = (3/a_c) u sigma R
E[Y_s]=g_s+O(a_c),  E[Y_a]=g_a+O(a_c)
```

禁止用 motor-biased descriptor 喂 uniform-probe inverse covariance（`THEORY.md:17225-17373`）。

### 4.3 polar/nematic 力学与资源支付 `[冻结]`

```text
t = active_force_scale * phi(e) * p_eff        （主动牵引，active_force_scale=1）
tau_v v_dot = t - drag v                        （过阻尼，位移付 P_move=drag||v||^2）
```

nematic `S_i∈Sym_+^2` 提供无头尾局部收缩；两者共用同一 `e/D` 账本。没有 locomotion gain / division gain / 第二套 actuator 常数（`CANONICAL_NEURON_SPEC.md:63-96`）。

### 4.4 捕获与断裂 `[冻结]`

- **捕获**（`THEORY.md:15911-16072`）：存在 current-constant 的闭式正可达 witness；两个分离 material 可被一笔真实 probe 并入同一 component；该事件 cylinder 非零测。
- **断裂**（`THEORY.md:16073-16210`）：polar bridge theorem——有限 polar inventory 状态足以在有限时间把普通 cohesive bond 推出 support；CohesiveBond 拉伸力硬上界为 6；不依赖 continuum neck 假设。
- **容量**（`THEORY.md:17132-17160`）：捕获自动 `dim H_C: 8|C|→8(|C|+1)`；断裂自动切断跨 body 神经（`k_ij=0 ⇒` 神经项与 credit 精确为 0，`I5`）。没有 `grow()/split()`。

### 4.5 连续身体 = 神经身体 `[冻结]`

body graph 与 neural graph 是同一张 ordinary compact-support 图：物理接触核 `k_ij` 同时是唯一跨材料神经边。机械切 ⇒ 神经切（`THEORY.md:16790-16813`）。不存在第二张由软件维护的 cell/network graph。

---

## 5. 自进化（无外部 GA，无 parent clone）

### 5.1 遗传介质：程序也是材料上的亚稳组织态 `[冻结]`

每个材料携带 `0≤h_i≤1, |z_ik|≤h_i (k=1..8)`。空白基材 `h=z=0`。只沿普通接触核催化复制：

```text
T_h = Σ_{j≠i} k_ij h_j            （template 不含 self）
T_z = Σ_{j≠i} k_ij z_j
c_i = nu_g phi(e_i)(1-h_i)
h_dot = c_i T_h - lambda_org[1-phi(e_i)] h_i
z_dot = c_i T_z - lambda_org[1-phi(e_i)] z_i
```

程序复制支付 `kappa_s c_i T_h` 的真实资源。断裂时无 heredity callback，两边各留原 `(h,z)`（`THEORY.md:16308-16567`）。

### 5.2 变异 `[冻结]`：finite-lifetime causal probe

变异不靠外部随机雨；用 box-cone mutation probe（有完整方向覆盖）。选择用物理差异繁殖（§5.3），固定 N 世界可反复发生（`THEORY.md:16567-16678`）。

### 5.3 选择 `[冻结]`：无全局 fitness selector

无 external fitness ranking / population manager。繁殖/死亡只由真实资源后果决定：有组织材料、能捕获、能维持 `O`、能复制者生存概率更高。这是定律结果，不是 reward（CNO §16，`CNO_V1_THEORY.md:1008-1042`）。

### 5.4 genome 只能调制构成性常数 `[冻结]`

`d_g=8`，`z_k∈[-h,h]`。唯一 canonical 解码器：

```text
tau_H,i  = tau_H,0  exp(z_i1),   e_half,i  = e_half,0  exp(z_i2)
alpha_act,i=alpha_act,0 exp(z_i3), nu_probe,i=nu_probe,0 exp(z_i4)
tau_probe,i=tau_probe,0 exp(z_i5), beta_A,i = beta_A,0  exp(z_i6)
mu_plus,i = mu_plus,0 exp(z_i7),  mu_minus,i=mu_minus,0 exp(z_i8)
kappa_s=4, m_a=1/10, probe_max=1/5 为世界常数，不由 genome 改写
```

`[已核]`：`theta∈[theta0/e, e·theta0]`，且 `beta_A,0=1/20, e<3 ⇒ beta_A<3/20<1`（保持 convex 与正系数，附录 D）。

**no-answer theorem** `[冻结]`：解码器只出现在正标量系数；禁止 `z→additive H bias / predictor logit / motor descriptor / sensory channel` 的直接边。于是 `H=0、所有 somatic 系数=0、观测=0` 时，神经场处处为 0，与 `z` 无关：genome 不能在没有真实感觉或已组织状态时直接写出预测/答案（`THEORY.md:17417-17443`）。

### 5.5 周转与退相 `[冻结]`

```text
lambda_org = m_a/kappa_s = 1/40
X_dot_turn = -lambda_org [1-phi(e)] X        （X 为任意 organized state：S,P,h,z,(s,a)）
repair debit = maintenance_rate * phi(e) * organized_amount
passive dissipation = maintenance_rate * organized_amount
```

`e=0` 时所有 persistent organized state 连续退相：`(s,a)(t)=exp(-t/40)(s,a)(0)`，`H` 按 `tau_H` 退相；无 dead/reset（`CANONICAL_NEURON_SPEC.md:99-115`、`THEORY.md:16211-16307`）。`[已核]`：`lambda_org=0.025` 精确。

---

## 6. 通用性（定义与边界，不夸大成 通用智能）

### 6.1 可识别性预检 `[冻结]`

任何"规则学习 + held-out"任务，训练前必须过：标签/干扰（nuisance）可分性预检——标签与干扰项在输入表示上可识别，否则 held-out 失败不能归因于机制（记忆主题 `local-error-v5-identifiability-precheck`）。预检不过，不进入学习验收。

### 6.2 任务族与 held-out 规则 `[冻结]`

held-out 必须与训练共享结构才叫泛化。反例（`CANONICAL_CONDUCTANCE_THEORY.md:309-371`）：12 有序对、9 训练 3 留出，留出对与训练无共享规则 ⇒ held-out=0 不能证明电导失败；必须改为因子化任务（留出一个 cue 但保留 first-cue 规则 / 留出一个间隔但保留同 cue 对）。

### 6.3 迁移度量与必要条件的反例 `[冻结]`

通用性必要条件（三条都成立才可谈跨任务迁移）：

```text
1. 冻结重放：同一 field 冻结后，未见样本保持预测/行为（D:\逆熵 README:86-92）
2. 反事实分离：撤反馈、未见组合、逐 cue 反事实可分离（insight 协议）
3. 可识别性：§6.1 预检通过
```

反例（已实际测出，`D:\知识库` 墓碑）：小梦2 的 65%/71.96% 被当作通用性证据，但同一机制在非线性乘法上只有 9.28%（与随机不可区分），因为当时没有标出范围（`know-ext-claimed-general-function-learning`）；小梦 v1 的 task-learning-verified 标签被官方审计推翻（`know-ext-claimed-xiaomeng-v1-task-learning`）。

### 6.4 通用性 ≠ 通用智能 `[冻结]`

- 组件级证据（顺序任务 3/3、跨 turn 3/3）只证明组件，不证明 通用智能（`PROJECT_ROADMAP.md:25`）。
- CNO v1 明确**不以**"长跑中出现预测/合作/智能"为理论通过条件；那只保证跨时间策略有真实可选择的因果价值（`CNO_V1_THEORY.md:1045-1080`）。
- 因此本图纸把"通用智能"定位为**长期目标**：必须先过 §9.1 集中验收、§9.2 闭环逆熵验收、§9.3 的失败模式清理，才允许逐级推进，不跨级宣称。

---

## 7. 闭环总装

### 7.1 单步时序（严格顺序，不可交换）`[冻结]+[图纸定义]`

每个 world tick `t→t+1` 按下列 13 步执行；顺序本身就是因果约束，不是实现细节：

```text
 1  感知采样      o_i(t) ← 物理量（§8.2 sensor；外部真值禁止注入）
 2  预测相        H^- = βH + (1-β)φ(e)tanh(u)，u = A0H + AN·N + AC:(H⊗c) + Q:(H⊗H)
 3  后验相        H^+ = βH^- + (1-β)φ(e)tanh(u + B0 o)
 4  局部 credit   计算 r, δ, g_P, g_A0, g_AN, g_AC, g_Q（§3.2；用 H^-/N_i^-）
 5  动作          y = M H^+ + ξ；c = y/(1+||y||)；从 e 原子扣 command 本金
 6  probe 出生    无偏 (u,v) 采样；原子扣 probe 本金；到期只退本身本金
 7  资源输运      源/流失 + 邻域浓度差交易（§1.5；账本逐笔）——必须先于力学
 8  力学          t = φ(e)·p_eff + F_coh + F_nem；v = 合力/drag；x += v·dt；付 drag||v||²
 9  周转          S/polar/(h,z)/(s,a)/H 的 -λ_org[1-φ] 与 repair 分账
10  遗传          h_dot=c T_h-λ[1-φ]h；z 同式；复制付 κ_s c T_h
11  塑性          每条 (s,a) 走 L_1 切锥流；store/plastic 分账（§3.3）
12  结算断言      e≥0（否则整步拒绝，不 clip）；cube/锥/账本残差断言
13  捕获/断裂诊断  只读连通分量；无 grow()/split()；每 N tick 原子 checkpoint
```

`[图纸定义]` 的步长：`dt=1/16`。选择理由：`β=e^{-dt/τ_H}=e^{-1/16}=0.9394`，一拍更新约 6%，与 `τ_H=1`、`probe_mean_lifetime=1`、`λ_org=1/40` 三个冻结时间尺度相容（`1/40 << 1/16 << 1`，三者可分辨）；若 `dt` 大到 `λ_org·dt` 与 `1-β` 同量级，周转与思维会混在一个时间尺度里，实验无法归因。

顺序说明：这是 **A124 材料世界的因果序**（预测必须先于感觉、动作命令必须形成 corollary），不要把 CNO v1 的 microcode 世界时间序（transport→signal→movement→repair）直接搬进来；本图纸只复用 CNO 的资源/能量记账（§7.4）。资源输运放在力学**之前**：力学 `t=φ(e)·p_eff` 必须读本 tick 已落账的 `e`，否则会用过期资源做功（与 CNO §14 的 transport→movement 同向）。本世界没有多物种化学转换，故不设独立 conversion 步；源/流失即外部泵。

### 7.2 数据流表 `[推导]`

| 边 | 生产者 | 消费者 | 约束 |
|---|---|---|---|
| `o_i` | §8.2 sensor | §8.3 posterior | 只在第 3 步进入；`o∈[-1,1]^4` |
| `H^-` | 预测相 | credit、动作 | credit 必须用 `H^-`（不是 `H`） |
| `c_i` | 动作 | 预测相（下一 tick） | 只进 `AC:(H⊗c)`，不进 receptor |
| `N_i=Σk_ij H_j` | 接触核 | 预测相、credit | `k_ij=0 ⇒ N_i 不含 j` |
| `g_*` | credit | 锥流 | 每个 `(s,a)` 独立 |
| `e_i` | 源/交易 | 所有速率 | 所有速率乘 `φ(e_i)` |
| `D_i` | 所有 debit | 账本 | 单调不减 |

### 7.3 主循环（可与 §8 代码逐行对应）

```python
life = DigitalNeuralLife(Cfg(n_mat=256), x0, e0)   # 世界创建即固定 N_mat
for tick in range(T):
    life.step()                                    # 13 步全在里面
    if tick % 256 == 0:
        life.save(f"ckpt/{tick:08d}.npz")          # 原子 + 内容校验
        life.assert_invariants()                   # I1–I6
```

### 7.4 与既有项目的对应关系 `[冻结]`

| 本图纸 | 对应资产 | 关系 |
|---|---|---|
| 单场连续动力学 | `D:\逆熵\InverseEntropyField` | 图纸用其"固定步长、无阶段切换、延迟对齐"思想；但把"一个全局场"换成"每个材料一个 H_i"，并把结构场 `G` 换成资源化的 `(s,a)` |
| 组织熵/资源闭合 | `D:\智能涌现\CNO_V1` | 复用四 reservoir 闭合式与"计算付 work"；不复用其 microcode/occupancy（本图纸的计算单元是神经场） |
| 局部 credit/锥流/遗传 | `D:\局部误差` §40.45–§40.59 | 直接实现其冻结方程（`[冻结]`） |
| exactly-once 与恢复 | `D:\嵌合` B0 | 直接复用其 7 条恢复不变量（§8.5） |
| 失败模式清单 | `D:\知识库` + `D:\贝叶斯大脑` | 全部转成 §9.3 的"禁止/必查" |

---

## 8. 代码级实现规范

### 8.1 目录树 `[图纸定义]`

```text
dnl/
├─ cfg.py           常数与配置（§8.2 Cfg；所有常数只此一份）
├─ world.py         材料世界：位置/速度/资源/接触核/力学（§8.2–8.3）
├─ neural.py        神经场：predict / posterior / credit / 锥流（§8.3–8.4）
├─ life.py          总装：13 步 step()、捕获/断裂诊断、不变式断言（§7.1）
├─ genome.py        (h,z) 遗传与 8 维 decoder（§5.1、§5.4）
├─ resources.py     账本：rates / apply / 逐笔残差（§1.5）
├─ checkpoint.py    原子保存 + 内容校验 + event_seq 递增（§8.5）
└─ tests/           §9.1 的 10 项集中验收（只跑一次）
```

单文件可运行版见 §8.2–§8.6；生产实现按上表拆模块，接口签名不变。

### 8.2 核心数据结构与常数

```python
import math
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Cfg:
    n_mat: int = 256          # 固定材料数，创建后不变
    d: int = 8                # H 维数
    m_o: int = 4              # 观测维数
    d_g: int = 8              # genome 维数
    dt: float = 1.0 / 16.0    # [图纸定义] 积分步长
    tau_h: float = 1.0        # hidden time constant
    kappa_s: float = 4.0      # 每单位组织结构折合资源
    m_a: float = 0.1          # maintenance rate（=1/10）
    e_half: float = 1.0       # phi(e)=e/(e+e_half)
    p_max: float = 0.2        # probe 容量上界（=1/5）
    probe_attempt_rate: float = 1.0
    tau_probe: float = 1.0    # probe 平均寿命
    # §11.1 观测痕迹寿命：合取基 τ⊗o 的保留时间。须 τ_obs ≥ k_max/ln(1/ε)；
    # k_max=64、ε=0.3 ⇒ 53.2，取 64。τ_obs ≪ τ_A=2000，不干扰信用寿命。
    tau_obs: float = 64.0
    # §11.3 收益基线：必须 ≥10·tau_probe，否则选择看到的是噪声（实测 78.75× 失衡）。
    tau_reward_baseline: float = 10.0
    credit_gain: float = 0.05 # beta_A（=1/20）
    mu_syn: float = 0.01      # growth_mobility（=1/100）
    nu_g: float = 1.0         # 复制速率
    drag: float = 1.0
    active_scale: float = 1.0
    r0: float = 1.0
    bond_delta: float = 0.25
    rc: float = 1.25          # 接触 cutoff
    e_source: float = 1.0     # 源浓度
    source_rate: float = 0.1
    loss_rate: float = 0.1

    @property
    def beta(self) -> float:
        return math.exp(-self.dt / self.tau_h)

    @property
    def lambda_org(self) -> float:
        return self.m_a / self.kappa_s   # 1/40


def phi(e, e_half):
    return e / (e + e_half)
```

状态张量（`n = n_mat`）：

```python
# 世界
x        # (n,2) 位置
v        # (n,2) 速度
e        # (n,)  可用资源，>=0
D        # (n,)  累计耗散
# 主动材料
polar_m, polar_p          # (n,), (n,2)   Lorentz: m>=||p||
S                         # (n,2,2)       PSD
# 遗传
h                         # (n,)          [0,1]
z                         # (n,8)         |z_k|<=h
# 神经
H                         # (n,8)         [-1,1]
c                         # (n,2)         上一步实际发出的命令（corollary）
o_prev                    # (n,4)         上一步观测
# (s,a) 有符号系数：s 是组织材料量，a 是有效系数
A0s, A0a                  # (n,8,8)
ANs, ANa                  # (n,8,8)        material-local（§40.60）
ACs, ACa                  # (n,8,8,2)
Qs,  Qa                   # (n,8,8)        合取项（§8.4 扩展）
Ps,  Pa                   # (n,4,8)
Ms,  Ma                   # (n,2,8)
```

### 8.3 感知、预测、后验、credit（完整可运行）

```python
def contact_kernel(x, rc):
    r = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    k = np.where(r < rc, (1.0 - (r / rc) ** 2) ** 2, 0.0)
    np.fill_diagonal(k, 0.0)
    return k


def sense(x, e, v, k, cfg):
    """4 通道物理观测，全部在 [-1,1]。禁止外部真值注入。"""
    ph = phi(e, cfg.e_half)
    dens = k.sum(axis=1)                       # 接触密度 d
    grad = k @ e - dens * e                    # 资源梯度标量（沿邻域）
    speed = np.linalg.norm(v, axis=1)
    o = np.empty((x.shape[0], cfg.m_o))
    o[:, 0] = 2.0 * ph - 1.0
    o[:, 1] = 2.0 * dens / (1.0 + dens) - 1.0
    o[:, 2] = 2.0 * np.abs(grad) / (1.0 + np.abs(grad)) - 1.0
    o[:, 3] = 2.0 * speed / (1.0 + speed) - 1.0
    return o


def predict(H, c, e, k, A0a, ANa, ACa, Qa, beta, cfg):
    N = k @ H                                   # (n,d) 邻域和，无 self
    u = (np.einsum("nrs,ns->nr", A0a, H)
         + np.einsum("nrs,ns->nr", ANa, N)
         + np.einsum("nrsq,nq->nr", ACa, c))
    u = u + np.einsum("nrs,nr,ns->n", Qa, H, H)[:, None]   # 合取项（标量广播）
    ph = phi(e, cfg.e_half)
    Hm = beta * H + (1.0 - beta) * ph[:, None] * np.tanh(u)
    return Hm, u, N


def posterior(Hm, u, o, e, beta, cfg):
    B0 = np.zeros((cfg.m_o, cfg.d))
    B0[:, :cfg.m_o] = np.eye(cfg.m_o)           # B0=[I_4;0_4]，o@B0: (n,4)->(n,8)
    ph = phi(e, cfg.e_half)
    drive = u + o @ B0
    Hp = beta * Hm + (1.0 - beta) * ph[:, None] * np.tanh(drive)
    return Hp


def local_credit(Hm, u, o, e, Hprev, c, N, k,
                 A0a, ANa, ACa, Qa, Pa, beta, cfg):
    """返回每个系数族的 exact 一拍 descent credit（g = -∂L/∂coef）。"""
    pred = np.tanh(np.einsum("nar,nr->na", Pa, Hm))
    L = 0.5 * np.sum((pred - o) ** 2, axis=1)
    r = (pred - o) * (1.0 - pred ** 2)          # (n,m_o)
    ph = phi(e, cfg.e_half)
    gP = -np.einsum("na,nr->nar", r, Hm)
    dHm = np.einsum("nar,na->nr", Pa, r)        # ∂L/∂Hm，(n,d)
    delta = dHm * (1.0 - beta) * ph[:, None] * (1.0 - np.tanh(u) ** 2)
    gA0 = -np.einsum("nr,ns->nrs", delta, Hprev)
    gAN = -np.einsum("nr,ns->nrs", delta, N)
    gAC = -np.einsum("nr,ns,nq->nrsq", delta, Hprev, c)
    # 合取项 u_q = Σ_rs Q_rs H_r H_s（标量加到全部维度）：
    #   ∂u/∂Q_rs = H_r H_s，且 dL/du = Σ_r delta_r
    gQ = -np.einsum("n,nr,ns->nrs", delta.sum(axis=1), Hprev, Hprev)
    return L, gP, gA0, gAN, gAC, gQ
```

> 说明：上面的代码里 `delta` 已经是 `(1-β)φ(1-tanh²)·(Pᵀr)` 的逐维形式；合取项是标量 `ΣQ_rs H_rH_s`，其 `dL/dQ_rs = δ_scalar·H_rH_s`，其中 `δ_scalar = (1-β)φ(1-tanh²)·Σ_r(Pᵀr)_r`。为避免歧义，§8.6 给最终定稿版本（含两项的显式标量形式），生产实现以 §8.6 为准。

### 8.4 合取项（补上"一阶视野"缺口）`[图纸定义-扩展]`

> **v1.1 修正（以本条为准）**：`Q:(H⊗H)` 的信用 `g_Q∝|H|²` 会随 `H~5e-3` 塌掉（与线性信用差 200:1，见 §11.1），因此 `Q` **降级为诊断项**，canonical 合取基改为 `τ⊗o`：`τ ← τ + (dt/τ_obs)(o−τ)`，`B=τ⊗o`（16 列），`P` 输入为 `[H^-; B]`，`g_conj=-r·(τ_k o_l)`，`|g_conj|≤|r|`。以下 Q 推导只解释"为什么一阶视野不够"，不再作为学习通道。

`D:\知识库` 的连续场第 5 层是硬负结果：纯 `tanh` + 线性读出对 k 位奇偶停在随机水平，而加显式 k 阶乘积特征立刻 1.00（`ws-continuous-field#87-91`）；Brain3 的同一瓶颈也被三条独立证据钉死（`ws-brain3-local-credit-cannot-build-conjunction#44-48`）。因此本图纸把"合取原语"写进 canonical，而不是留给"再多训一点"：

```text
u_i += Q_i : (H_i ⊗ H_i),   Q_i ∈ R^{d×d}，每个 entry 是 (s,a) 系数
```

性质（`[已核]` 附录 D 第 11 项）：

- **表示**：`Q:(H⊗H)` 的精确定义就是二阶多项式项；对 `|H_r|≤1`，它给出可学习的成对乘积（k=2）。
- **不变**：`tanh` 饱和保证 cube 正向不变（max|H|=0.9796≤1）；`Q` 的每个 entry 同样存 `(s,a)`，锥流与资源账完全复用 §3.3，不新增常数。
- **credit**：`g_Q[r,s] = -δ_scalar·H_r H_s`，与中心差分一致（相对误差 1.96e-10）。
- **k≥3 的构造**：k 阶乘积需要 k-1 个双线性级联；每一级是一个新的材料单元（捕获后 `dim H_C` 自动 +8），级联的中间量走 `AC:(H⊗c)` 的 corollary 通道。即"更高阶合取 = 更多真实材料 + 更多真实接触"，不是软件层数。`[推导]` 只给构造与资源代价，`[缺口]` 是"局部 credit 能否在有限步内把级联学出来"——这必须由 §9.4 的一次性预注册验收回答，不允许用试跑反复期权衡。

### 8.5 动作、力学、资源、周转、遗传、塑性

```python
def command(H, e, Ma, xi, cfg):
    y = np.einsum("nqr,nr->nq", Ma, H) + xi
    c = y / (1.0 + np.linalg.norm(y, axis=1, keepdims=True))
    return c


def resource_rates(H, e, v, c, N, h, s_org, cfg):
    ph = phi(e, cfg.e_half)
    lam = cfg.lambda_org
    think = cfg.m_a * ph * np.mean(H ** 2, axis=1)
    move = cfg.drag * np.sum(v ** 2, axis=1)
    repair = cfg.kappa_s * lam * ph * s_org     # 主动修复借记
    turn_diss = cfg.kappa_s * lam * s_org       # 被动耗散
    return think, move, repair, turn_diss


def turnover(X, e, cfg):
    """X 为任意 organized state；返回 dX 与 repair/dissipation 两笔。"""
    ph = phi(e, cfg.e_half)
    lam = cfg.lambda_org
    dX = -lam * (1.0 - ph)[:, None] * X if X.ndim > 1 else -lam * (1.0 - ph) * X
    repair = cfg.kappa_s * lam * ph * X
    diss = cfg.kappa_s * lam * X
    return dX, repair, diss


def heredity(h, z, e, k, cfg):
    Th = k @ h                                  # 不含 self
    Tz = k @ z
    ph = phi(e, cfg.e_half)
    copy = cfg.nu_g * ph * (1.0 - h)
    dh = copy * Th
    dz = copy[:, None] * Tz
    e_copy = -cfg.kappa_s * copy * Th
    return dh, dz, e_copy


def l1_tangent(s, a, g):
    """L1={(s,a):s>=|a|} 在 (s,a) 处对 (0,g) 的切锥投影（逐情形闭式）。"""
    if abs(a) < s:
        return 0.0, g
    if s <= 0.0 and abs(a) <= 0.0:
        return abs(g) / 2.0, g / 2.0
    if a > 0.0:
        return (0.0, g) if g <= 0.0 else (g / 2.0, g / 2.0)
    return (0.0, g) if g >= 0.0 else (-g / 2.0, g / 2.0)
```

资源结算（全部 debit 一次算完，**拒绝**越界步，不 clip）：

```python
def settle(e, D, debits, cfg):
    e_new = e - debits
    if np.any(e_new < -1e-12):
        raise RuntimeError("step rejected: e would go negative")  # fail-closed
    return np.maximum(e_new, 0.0), D + debits
```

### 8.6 定稿版：13 步 step()（直接照抄）

```python
class DigitalNeuralLife:
    def __init__(self, cfg: Cfg, x0, e0, rng=None):
        self.cfg = cfg
        n, d = cfg.n_mat, cfg.d
        self.rng = rng or np.random.default_rng(0)
        self.x = np.asarray(x0, float)
        self.v = np.zeros((n, 2))
        self.e = np.asarray(e0, float).copy()
        self.D = np.zeros(n)
        self.polar_m = np.zeros(n); self.polar_p = np.zeros((n, 2))
        self.polar_probe_m = np.zeros(n); self.polar_probe_p = np.zeros((n, 2))
        self.cmd_m = np.zeros(n); self.cmd_p = np.zeros((n, 2))
        self.probe_age = np.full(n, np.inf)
        self.S = np.zeros((n, 2, 2))
        self.h = np.zeros(n); self.z = np.zeros((n, cfg.d_g))
        self.H = np.zeros((n, d)); self.c = np.zeros((n, 2)); self.o = np.zeros((n, cfg.m_o))
        # §11.1 观测痕迹 τ：合取基的另一半，与 o 同域 [-1,1]^{m_o}
        self.tau = np.zeros((n, cfg.m_o))
        self._in_total = 0.0; self._out_total = 0.0
        z8 = lambda shape: (np.zeros(shape), np.zeros(shape))
        self.A0 = z8((n, d, d)); self.AN = z8((n, d, d))
        self.AC = z8((n, d, d, 2)); self.Q = z8((n, d, d))
        # 读出基加宽：P 的输入是 [H ; τ⊗o]，宽度 d + m_o²
        self.P = z8((n, cfg.m_o, d + cfg.m_o ** 2)); self.M = z8((n, 2, d))

    # ---------- 1 感知 ----------
    def _sense(self):
        cfg = self.cfg
        k = contact_kernel(self.x, cfg.rc)
        ph = phi(self.e, cfg.e_half)
        dens = k.sum(axis=1)
        grad = k @ self.e - dens * self.e
        speed = np.linalg.norm(self.v, axis=1)
        o = np.empty((cfg.n_mat, cfg.m_o))
        o[:, 0] = 2.0 * ph - 1.0
        o[:, 1] = 2.0 * dens / (1.0 + dens) - 1.0
        o[:, 2] = 2.0 * np.abs(grad) / (1.0 + np.abs(grad)) - 1.0
        o[:, 3] = 2.0 * speed / (1.0 + speed) - 1.0
        return o, k

    # ---------- 2-4 预测 / 后验 / credit ----------
    def _neural(self, o, k):
        cfg, beta = self.cfg, self.cfg.beta
        ph = phi(self.e, cfg.e_half)
        N = k @ self.H
        A0a, ANa, ACa, Pa = self.A0[1], self.AN[1], self.AC[1], self.P[1]
        u = (np.einsum("nrs,ns->nr", A0a, self.H)
             + np.einsum("nrs,ns->nr", ANa, N)
             + np.einsum("nrsq,ns,nq->nr", ACa, self.H, self.c))
        Hm = beta * self.H + (1 - beta) * ph[:, None] * np.tanh(u)
        B0 = np.zeros((cfg.m_o, cfg.d)); B0[:, :cfg.m_o] = np.eye(cfg.m_o)
        Hp = beta * Hm + (1 - beta) * ph[:, None] * np.tanh(u + o @ B0)
        # ---- §11.1 合取基 τ_{t-1} ⊗ o_t（16 维，幅度 ≤1，与 |H| 无关）----
        Bc = (self.tau[:, :, None] * o[:, None, :]).reshape(cfg.n_mat, -1)
        Xb = np.concatenate([Hm, Bc], axis=1)          # (n, d + m_o^2)
        # credit（读出层：pred = tanh(P·[H;B])）
        pred = np.tanh(np.einsum("ncr,nr->nc", Pa, Xb))
        r = (pred - o) * (1.0 - pred ** 2)
        gP = -np.einsum("nc,nr->ncr", r, Xb)           # 与 P 同形，含合取列
        dX = np.einsum("ncr,nc->nr", Pa, r)            # ∂L/∂X
        delta = dX[:, :cfg.d] * (1 - beta) * ph[:, None] * (1.0 - np.tanh(u) ** 2)
        gA0 = -np.einsum("nr,ns->nrs", delta, self.H)
        gAN = -np.einsum("nr,ns->nrs", delta, N)
        gAC = -np.einsum("nr,ns,nq->nrsq", delta, self.H, self.c)
        L = 0.5 * np.sum((pred - o) ** 2, axis=1)
        # 痕迹推进（用本拍 o；下一拍才参与合取）⇒ 因果：τ 只含 t 及其过去
        self.tau = self.tau + (cfg.dt / cfg.tau_obs) * (o - self.tau)
        return Hm, Hp, (gP, gA0, gAN, gAC), L

    # ---------- 5-6 动作与 probe ----------
    def _motor(self, Hp):
        cfg = self.cfg
        # 先退回上一拍的 command 本金（temporary，只退本身）
        self.e = self.e + cfg.kappa_s * self.cmd_m
        self.cmd_m = np.zeros(cfg.n_mat); self.cmd_p = np.zeros((cfg.n_mat, 2))
        y = np.einsum("nqr,nr->nq", self.M[1], Hp) + 0.05 * self.rng.standard_normal((cfg.n_mat, 2))
        c = y / (1.0 + np.linalg.norm(y, axis=1, keepdims=True))
        cap = cfg.p_max * self.e / (self.e + cfg.kappa_s * cfg.p_max)
        m_cmd = cap * np.linalg.norm(c, axis=1)
        self.e = self.e - cfg.kappa_s * m_cmd          # 原子 principal 借记
        self.cmd_m = m_cmd
        self.cmd_p = cap[:, None] * c
        # 无偏 probe（独立均匀）；单槽：到期先退本金，再按 Bernoulli 出生
        expire = self.probe_age > cfg.tau_probe
        self.e = self.e + cfg.kappa_s * self.polar_probe_m * expire
        self.polar_probe_m[expire] = 0.0
        self.polar_probe_p[expire] = 0.0
        self.probe_age[expire] = np.inf
        ph = phi(self.e, cfg.e_half)
        birth = (self.rng.random(cfg.n_mat) < cfg.probe_attempt_rate * ph * cfg.dt) & np.isinf(self.probe_age)
        u = self.rng.random(cfg.n_mat)
        ang = self.rng.random(cfg.n_mat) * 2 * math.pi
        q = np.where(birth, cap * u, 0.0)
        pv = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        self.e = self.e - cfg.kappa_s * q
        self.polar_probe_m[birth] = q[birth]
        self.polar_probe_p[birth] = q[birth, None] * pv[birth]
        self.probe_age[birth] = 0.0
        self.probe_age = np.where(np.isfinite(self.probe_age), self.probe_age + cfg.dt, np.inf)
        self.c, self.H = c, Hp
        return c

    # ---------- 7 力学 ----------
    def _mechanics(self, k):
        cfg = self.cfg
        ph = phi(self.e, cfg.e_half)
        p_eff = self.polar_p + self.polar_probe_p + self.cmd_p
        self.v = cfg.active_scale * ph[:, None] * p_eff / cfg.drag
        self.x = self.x + self.v * cfg.dt
        return cfg.drag * np.sum(self.v ** 2, axis=1)

    # ---------- 9-11 周转 / 遗传 / 塑性 ----------
    def _plastic(self, credits, k, e):
        cfg, mu = self.cfg, self.cfg.mu_syn
        ph = phi(e, cfg.e_half)
        gP, gA0, gAN, gAC = credits
        def flow(s, a, g):
            vs = np.zeros_like(s); va = np.zeros_like(a)
            for idx in np.ndindex(s.shape):
                ds, da = l1_tangent(s[idx], a[idx], g[idx])
                vs[idx], va[idx] = ds, da
            return vs, va
        out = {}
        e_store = np.zeros_like(e)
        plast = np.zeros_like(e)
        for name, (s, a), g in (("P", self.P, gP), ("A0", self.A0, gA0),
                                ("AN", self.AN, gAN), ("AC", self.AC, gAC)):
            vs, va = flow(s, a, g)
            phb = ph.reshape((-1,) + (1,) * (s.ndim - 1))
            ds = mu * phb * vs
            da = mu * phb * va
            out[name] = (ds, da)
            e_store = e_store + cfg.kappa_s * mu * ph * vs.sum(axis=tuple(range(1, s.ndim)))
            plast = plast + cfg.kappa_s * mu * ph * np.abs(va).sum(axis=tuple(range(1, s.ndim)))
        return out, e_store, plast

    # ---------- 主步 ----------
    def step(self):
        cfg = self.cfg
        o, k = self._sense()                       # 1
        Hm, Hp, credits, L = self._neural(o, k)    # 2-4
        self._motor(Hp)                            # 5-6
        move = self._mechanics(k)                  # 7
        # 8 资源：源/流失 + 邻域交易（此处给最小实现）
        inflow = cfg.source_rate * np.maximum(cfg.e_source - self.e, 0.0) * cfg.dt
        outflow = cfg.loss_rate * self.e * cfg.dt
        self.e = self.e + inflow - outflow
        self._in_total += inflow.sum(); self._out_total += outflow.sum()
        # 9 周转（§11.4 J4：精确指数积分 + 成对记账；逐笔恒等式精确为 0）
        ph = phi(self.e, cfg.e_half)
        lam = cfg.lambda_org
        decay = np.exp(-lam * (1 - ph) * cfg.dt)
        # 组织量必须覆盖全部 (s,a) 族 + polar/probe/genome；只数一部分会让衰减出去的量无处入账
        def _org():
            acc = self.S[:, 0, 0] + self.S[:, 1, 1]           # nematic trace（PSD）
            for s in (self.A0[0], self.AN[0], self.AC[0], self.P[0], self.M[0]):
                acc = acc + s.reshape(s.shape[0], -1).sum(axis=1)
            return acc + self.polar_m + self.h
        org0 = _org()
        self.S *= decay[:, None, None]
        self.polar_m *= decay; self.polar_p *= decay[:, None]
        self.h *= decay; self.z *= decay[:, None]
        fams = (self.A0, self.AN, self.AC, self.P, self.M)
        for fam in fams:
            fam[0][:] = fam[0] * decay.reshape((-1,) + (1,) * (fam[0].ndim - 1))
            fam[1][:] = fam[1] * decay.reshape((-1,) + (1,) * (fam[1].ndim - 1))
        lost_org = cfg.kappa_s * (org0 - _org())             # 有序态减少 ⇔ D 增加（成对）
        repair = cfg.kappa_s * lam * ph * org0               # 速率；e→D 成对
        # 10 遗传（复制付"实际写入的组织量"；被 clip 掉的部分不付费，避免漏账）
        h0 = self.h.copy()
        dh, dz, e_copy = heredity(self.h, self.z, self.e, k, cfg)
        self.h = np.clip(h0 + cfg.dt * dh, 0.0, 1.0)
        self.z = np.clip(self.z + cfg.dt * dz, -self.h[:, None], self.h[:, None])
        copy_debit = cfg.kappa_s * np.maximum(self.h - h0, 0.0)
        # 11 塑性
        pl, e_store, plast = self._plastic(credits, k, self.e)
        e_store = e_store.copy()
        for name, (s, a) in (("P", self.P), ("A0", self.A0), ("AN", self.AN),
                             ("AC", self.AC)):
            ds, da = pl[name]
            s[:] = s + cfg.dt * ds
            a[:] = a + cfg.dt * da
            # 有限步长的锥回投：a 越界时补 s，并按 store 付资源（否则 I2 破坏）
            gap = np.abs(a) - s
            fix = np.maximum(gap, 0.0)
            if np.any(fix > 0.0):
                s[:] = s + fix
                e_store += cfg.kappa_s * fix.reshape(fix.shape[0], -1).sum(axis=1) / cfg.dt
        # 12 结算（逐笔守恒：e 借记 repair/think/move/store/plastic；D 记 think/move/plastic+全周转 κλs）
        think = cfg.m_a * ph * np.mean(self.H ** 2, axis=1)
        e_debits = ((think + move + repair + e_store + plast) * cfg.dt
                    + copy_debit)
        # D 收到：思维/移动/修复/塑性耗散（速率×dt）+ 有序态净损失（精确量）
        # 复制成本不进 D：它变成 κ_s·h，按实际 h 增量成对守恒
        d_inc = (think + move + repair + plast) * cfg.dt + lost_org
        e_new = self.e - e_debits
        if np.any(e_new < -1e-12):
            raise RuntimeError("step rejected: e would go negative")
        self.e = np.maximum(e_new, 0.0)
        self.D = self.D + d_inc
        self.assert_invariants()
        return L

    def assert_invariants(self):
        assert np.max(np.abs(self.H)) <= 1.0 + 1e-9
        assert np.all(self.e >= -1e-12)
        assert np.all(self.polar_m + 1e-12 >= np.linalg.norm(self.polar_p, axis=1))
        assert np.all(np.linalg.eigvalsh(self.S) >= -1e-9)
        for fam in (self.A0, self.AN, self.AC, self.P, self.M):
            assert np.all(fam[0] + 1e-9 >= np.abs(fam[1]))
        # §11.1 J1：合取基宽度由构造保证，且其幅度 ≤1（与 |H| 无关）
        assert self.P[0].shape[2] == self.cfg.d + self.cfg.m_o ** 2
        assert np.max(np.abs(self.tau)) <= 1.0 + 1e-9
        # §11.3 J3：收益基线必须慢于 probe 寿命 10 倍以上
        assert self.cfg.tau_reward_baseline >= 10.0 * self.cfg.tau_probe
        # §11.2 J2：痕迹寿命必须覆盖任务声明的跨拍深度
        assert self.cfg.tau_obs >= self.cfg.dt * 64.0 / math.log(1.0 / 0.3)
        assert np.all(self.h >= -1e-12) and np.all(np.abs(self.z) <= self.h[:, None] + 1e-12)
```

> 上面是**最小可运行骨架**：`active_scale` 需在 `Cfg` 中补 `active_scale: float = 1.0`；资源交易、凝聚合力、checkpoint 三个模块按 §8.7–§8.8 接上。所有常数只允许出现在 `Cfg`，代码里不得再出现魔法数（`0.05` 的 motor 噪声是 `[图纸定义]` 的探索项，等价于 `xi`）。

### 8.7 捕获/断裂与容量 `[冻结]`

```python
def components(k, tol=1e-12):
    n = k.shape[0]
    adj = k > tol
    seen = np.zeros(n, bool)
    comp = -np.ones(n, int)
    cid = 0
    for i in range(n):
        if seen[i]:
            continue
        stack = [i]; seen[i] = True
        while stack:
            j = stack.pop(); comp[j] = cid
            nbr = np.flatnonzero(adj[j] & ~seen)
            seen[nbr] = True
            stack.extend(nbr.tolist())
        cid += 1
    return comp
```

身体 = 连通分量（只读）；捕获 = 分量自动并入（材料被 polar 力学带入 `r<r_c`）；断裂 = 分量自动分开（`k_ij=0`）。**代码里不得有 `grow()/split()/parent_of`**；`dim H_C` 只是 `8·|C|` 的读数。

### 8.8 checkpoint（exactly-once 协议）`[冻结]`

规则（来自 `D:\嵌合` B0，逐条照抄）：

```text
1. meta 九条内容校验：schema/generation/event_seq/payload_bytes/payload_sha256/
   organism_id/committed/previous_sha256（+ slot 自身 digest），缺一即拒。
2. 启动不读"最新文件名"，按内容校验全部 slot；坏 slot 写 CHECKPOINT_REJECTED 并带 reason。
3. 有效 slot 之间 event_seq 严格递增（识别"旧状态贴更大代数"）。
4. 覆盖最旧 slot：写 .slot.tmp → 双 fsync → 重读校验 → 旧目录原子挪 .slot.old → 换入新目录 → 删旧目录。
5. genesis：必须有 genesis_intent.json 授权；缺 slot 一律 fail-closed（退出 41），不伪造默认状态。
6. exactly-once：输出先 fsync，再更新状态，再写 checkpoint；恢复时对已有 seq 只重放状态、不重复输出。
7. fail-closed 退出码：无有效 checkpoint→41；结果不确定 / digest 不一致→44。
8. 科学 digest 只含真实状态（不含空 allocation/尾部空 storage）。
```

---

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

---

## 9. 验收判据与失败模式

### 9.1 训练前集中验收（10 项，只跑一次）`[冻结]`

实现完成后、任何训练前，必须一次性确认（对应 `CANONICAL_NEURON_SPEC.md:300-313` 与 `PROJECT_ROADMAP.md:47-51`）：

```text
1. canonical import 路径不依赖 DivisionLocalErrorField
2. 无 _divide_once / split_accumulator / parent_of / parent clone
3. cross-material neural 项严格乘 ordinary contact kernel
4. physical cut 后 cross-body neural Jacobian exact 为 0
5. polar/nematic/genome/synapse temporary+turnover 资源账闭合
6. Lorentz/PSD/program 锥正向不变
7. e=0 边界所有 debit 为 0 或向内
8. local prediction credit 与 corollary 时序 identity 成立
9. motor-biased command 不污染 unbiased polar estimator
10. no global readout / global fitness / replay / BPTT / world-truth shortcut
11. J1 合取信用幅度：读出基含 τ⊗o，`P` 宽度 = d+m_o²，且 |g_conj| 不乘 |H|²（§11.1）
12. J2 信用寿命：τ_A ≥ k_max·dt/ln(|µ|/(2σ_µ))；τ_obs ≥ k_max/ln(1/ε)（§11.2）
13. J3 选择/基线：η_z ≥ 2γσ_probe/(|Â|τ_probe)、τ_r̄ ≥ 10·τ_probe（§11.3）
14. J4 周转守恒：Δ(e+κ_sΣX+D)=0 逐笔，X ← X·exp(−λ[1−φ]dt)（§11.4）
```

外加本图纸的 8 条不变量（§1.6 I1–I8）与 §8.6 代码的语法/结构与上述一致（§9.4 用脚本自动检查 `ast.parse` + 符号存在性 + 常数只在 `Cfg`）。

### 9.2 闭环逆熵验收（预注册，不许先跑再定判据）`[冻结]`

```text
度量：e_t = -log p(o_{t+1}|S_t,a_t)；D_W = (e_{t-W+1}-e_t)/(W-1)；eta=(e_start-e_end)/(steps×cost)
参数：W=512，T=20000 tick，seeds=3
三组对照：学习组 / 随机动作组 / 无动作组（同一世界、同一初始化）
判据：学习组 eta 显著为正（>0 且 95% 区间不含 0），且 随机动作组 与 无动作组 均不显著为正
```

只有三组对照同时满足才称"闭环逆熵行为"；否则只登记机制层。无动作组定义 `a_t=0`（不施加 polar 命令），随机动作组用同一幅值分布的均匀随机方向；学习组用本图纸 §8.6。`[冻结]`：`e_t` 是**代理度量**，不是热力学熵（`research_findings.md:49-66`）；它与 `D:\逆熵` 的 CE/top-1/输出熵是不同层读数，不能互相替代。

### 9.3 失败模式清单（每个实现/验收必须避开）`[冻结]`

| # | 失败模式 | 来源 | 图纸对策 |
|---|---|---|---|
| F1 | teacher-forced loss 下降 ≠ 自由生成 | 逆熵 README:82-84、Brain3 | 冻结重放 + 自由回接 + 域分解三路同报 |
| F2 | 参数 digest 变化 ≠ 学会 | 逆熵 README:86-92 | 冻结未见组合 + 反馈后撤 + 反事实分离 |
| F3 | 单一聚合指标掩盖失败 | 测量协议 v1 #69 | 三种分母并列 + 判失归侧 |
| F4 | 硬编码随机基线（1/10、1/11） | 测量协议 v1 #57-61 | 同侧同批复算基线 + 聚类置换 p |
| F5 | 重复呈现灌水（3.58×） | 测量协议 v1 #53 | 分母用 distinct_problems |
| F6 | tanh 饱和坍缩离散身份 | `ws-tanh-numeric-collapse` | 感知/标签走离散码，不走连续饱和通道 |
| F7 | 中文路径/CRLF 毁文件 | `ext-windows-source-encoding-roundtrip` | 显式 utf-8 + `write_bytes` + 改后 compileall |
| F8 | checkpoint 被覆盖丢失最好结果 | Brain3 教训 | 唯一 checkpoint + 评测产物分离 + 每 N tick 原子写 |
| F9 | 无 replay 时旧映射掉 0 | `ws-neuron-lab#98` | `[缺口]`：周转+闭环暴露+结构选择 是否足够，由 §9.4 验收 |
| F10 | "会学函数"被当通用性 | 墓碑卡 | 只按 §6.3 三条必要条件声明 |

### 9.4 一次性预注册验收（合取级联 / 无 replay 保持）`[图纸定义]`

```text
V1 合取级联：k=2,3,4 位奇偶任务；输入为 4 通道观测；Q 族可学 k=2（判据 held-out≥0.8）；
   k≥3 用 k-1 个级联材料（构造已给，见 §8.4）；判据：能否在有限步学会——这是【缺口】，不预设通过。
V2 无 replay 保持：训练到绑定，再只暴露世界 A（不重放 B）10000 tick，B 的预测误差不升破阈值；
   对照：随机动作组。若 B 掉回随机 ⇒ 登记为【缺口】并说明周转/暴露/选择未解决保持。
```

这两项都**只跑一次**，结果如实登记；不允许用调参/换 seed 反复试到过。

### 9.5 什么不能声称 `[冻结]`

```text
- 本图纸不承诺：中文语言、自由生成、泛化到未见任务族、热力学逆熵、通用智能。
- "通用性"只按 §6.3 三条必要条件；"逆熵"只按 §9.2 三组对照；"自进化"只按 §5 的物理选择。
- 任何"完成/学会/能力"声明必须同时给出本节判据与三组/三条对照，缺一即不作数。
```

---

## 10. 资产追溯表（每条结论可复核）

| 本图纸 | 资产 | 复核位置 |
|---|---|---|
| 固定材料本体、body=连通分量 | 局部误差 | `THEORY.md:941-1122`（§21）、`CANONICAL_NEURON_SPEC.md:41-60` |
| polar/nematic 双矩、共用账本 | 局部误差 | `THEORY.md:15690-15910`（§40.46）、`SPEC:63-96` |
| 捕获/断裂 witness | 局部误差 | `THEORY.md:15911-16210`（§40.47-40.48） |
| λ_org=1/40 周转 | 局部误差 | `THEORY.md:16211-16307`（§40.49） |
| (h,z) 遗传、无 parent 复制 | 局部误差 | `THEORY.md:16308-16567`（§40.50） |
| 变异/选择 | 局部误差 | `THEORY.md:16567-16678`（§40.51） |
| 神经场 H_i、cube 不变、k_ij 切断 | 局部误差 | `THEORY.md:16678-16813`（§40.52） |
| (s,a) 锥零出生、资源账 | 局部误差 | `THEORY.md:16815-16958`（§40.53） |
| 一拍 credit g_P/g_A0/g_AN/g_AC | 局部误差 | `THEORY.md:16960-17072`（§40.54） |
| motor=命令、corollary 分离 | 局部误差 | `THEORY.md:17073-17131`（§40.55） |
| 容量=生长、A123 局部化 | 局部误差 | `THEORY.md:17132-17160`（§40.56） |
| 训练前门 + 禁止项 | 局部误差 | `THEORY.md:17162-17224`（§40.57）、`SPEC:26-37` |
| 命令/probe 可辨识分解 | 局部误差 | `THEORY.md:17225-17373`（§40.58） |
| genome 解码器、no-answer | 局部误差 | `THEORY.md:17375-17531`（§40.59） |
| 组织熵 O、work/热账、能量闭合 | 智能涌现 | `CNO_V1_THEORY.md:119-333,978-1004` |
| 验收 29 条、非"必进化出智能" | 智能涌现 | `CNO_V1_THEORY.md:1045-1077` |
| 单场连续动力学、延迟、三类熵区分 | 逆熵 | `README.md:9-46,49-66`、`research_findings.md:6-30,49-74` |
| 顿悟负结果 | 逆熵 | `README.md:90`、`research_findings.md:153-161` |
| v5 跨 turn / 连续时间 / 绑定迹 | 局部误差 | `reports/v5_crossturn_acceptance.json`、`v5_continuous_time_validation.json` |
| exactly-once 恢复协议 | 嵌合 | `README.md:88-98`、`docs/B0方案书.md:253-375` |
| 合取项必要性（硬负结果） | 知识库 | `ws-continuous-field.md#87-91`、`ws-brain3-local-credit-cannot-build-conjunction#44-48` |
| 通用性墓碑 | 知识库 | `ext-claimed-general-function-learning#28-39`、`ext-claimed-xiaomeng-v1-task-learning#33-53` |
| 测量协议 v1 | 知识库 | `ext-measurement-protocol-v1#40-84` |

---

## 附录 A：符号表

| 符号 | 含义 | 域 |
|---|---|---|
| `H_i` | 材料 i 的连续思维状态 | `[-1,1]^8` |
| `o_i` | 局部观测 | `[-1,1]^4` |
| `c_i` | 实际发出的 motor descriptor（corollary） | `{‖c‖<1}` |
| `N_i` | `Σ_j k_ij H_j` 邻域和 | `R^8` |
| `e_i,D_i` | 可用资源、累计耗散 | `≥0` |
| `(m_i,p_i)` | polar 一阶矩 | `{m≥‖p‖}` |
| `S_i` | nematic 二阶矩 | `Sym_+^2` |
| `(h_i,z_i)` | 可遗传程序态 | `[0,1]×{‖z‖≤h}` |
| `(s,a)` | 有符号系数组织态 | `{s≥|a|}` |
| `F_i` | 材料局部变分自由能 | `≥0` |
| `L_i` | 局部预测误差 | `≥0` |
| `δ_i` | 一拍的 postsynaptic 误差传播 | `R^8` |

## 附录 B：常数表（全部只出现在 `Cfg`）

| 常数 | 值 | 出处 |
|---|---|---|
| `kappa_s` | 4.0 | `digital_neural_life.py:44` |
| `e_half` | 1.0 | `digital_neural_life.py:45` |
| `active_force_scale` | 1.0 | `digital_neural_life.py:46` |
| `maintenance_rate (m_a)` | 0.1 | `digital_neural_life.py:47` |
| `probe_max (p_max)` | 0.2 | `digital_neural_life.py:48` |
| `probe_attempt_rate` | 1.0 | `digital_neural_life.py:49` |
| `probe_mean_lifetime` | 1.0 | `digital_neural_life.py:50` |
| `credit_gain (β_A)` | 0.05 | `digital_neural_life.py:51` |
| `growth_mobility (μ)` | 0.01 | `digital_neural_life.py:52` |
| `removal_mobility` | 0.01 | `digital_neural_life.py:53` |
| `λ_org` | 1/40 | `digital_neural_life.py:87-88` |
| `hidden_dim d` | 8 | `digital_neural_life.py:38` |
| `observation_dim m_o` | 4 | `digital_neural_life.py:39` |
| `genome_dim d_g` | 8 | `digital_neural_life.py:40` |
| `hidden_tau` | 1.0 | `digital_neural_life.py:41` |
| `drag` | 1.0 | `digital_neural_life.py:43` |
| `r0 / bond_delta / bond_energy` | 1.0 / 0.25 / 1.0 | `mechanochemistry.py:42-45` |
| `r_c (cutoff)` | 1.25 | `mechanochemistry.py:72-73` |
| 最大拉伸力 | 6 | `mechanochemistry.py:83` |
| 压缩刚度 | 96 | `mechanochemistry.py:78` |
| 环境交换 cutoff | 1.5 | `spatial_resource.py:29` |
| source_rate / loss_rate | 0.10 / 0.10 | `spatial_resource.py:31-32` |
| `dt` | 1/16 | `[图纸定义]` |

## 附录 C：定理清单（条件 → 结论 → 出处）

见 `blueprint-notes/local-error-facts.md` §3 定理表（14 条：捕获/断裂/遗传/变异/选择/零出生/锥不变/`e≥0`/账本守恒/cube/断裂切断神经/容量增长/no-answer）。本图纸不复制，实现前先读该表。

## 附录 D：恒等式核验结果（`D:\闭环\_verify\verify_core.py`，13/13 PASS）

| # | 检查 | 判据 | 实测 |
|---|---|---|---|
| 1 | P credit 用 `H^-` 与中心差分一致 | rel<1e-6 | 2.32e-10 |
| 2 | δ 与 ∂L/∂u 一致 | rel<1e-6 | 3.86e-11 |
| 2b | A0/AN credit 与中心差分一致 | rel<1e-6 | 6.04e-11 |
| 3 | L1 切锥投影闭式=数值最优 | gap≤1e-6 | 0.000e+00 |
| 4 | `e+κs+D` 逐笔守恒 | ≤1e-12 | 3.55e-15 |
| 5 | cube 正向不变 | max\|H\|≤1 | 0.9889 |
| 6 | Lorentz/PSD 锥加法封闭 | margin≤0 | 0.000e+00 |
| 7 | `E[Y_s]=g_s, E[Y_a]=g_a` | 精确矩+MC | 1/12、1/3（精确）；0.6779±0.188/0.7、-1.3075±0.095/-1.3 |
| 8 | genome 界 `θ∈[θ0/e,eθ0]`, β_A<3/20 | — | β_A_max=0.1359<0.15 |
| 9 | λ_org=1/40、μ=1/100、P_think≤m_a | — | 0.025、0.01、0.000e+00 |
| 10 | `κs·Σs≤E_total` 构造 | — | 86≤100；翻倍反例 172>100 |
| 11 | 合取项 Q:(H⊗H) cube+credit | rel<1e-6 | 0.9695；1.80e-10 |

> 复跑：`python D:\闭环\_verify\verify_core.py`。注意第 1 项：**若误用 `H` 而非 `H^-`，相对误差升到 4.9e-2**——这正是"理论必须经真实计算"的实证。

**图纸自检（`D:\闭环\_verify\check_blueprint.py <doc>`）**：v1.2 的 11 个 Python 代码块全部 `ast.parse` 通过；9 个含定义块 `exec` 无异常；用图纸里的 `Cfg` 与 `DigitalNeuralLife` 跑 32 材料小世界 8 tick：`L=0.822`、`max|H|=0.209`、`min_e=1.555`，I1–I3 成立。**2000 tick 长跑**（48 材料，同一实现，含源/流失与 probe/command 本金）：`L` 0.9734→1.3640（该配置 `e_source=1`、多数材料 `e>1` 时无流入，属饥饿区，非发散；`max|H|=0.045` 有界），`min_e=0.0462`，`D=382.9`；总账 `e+D+κ_s·org−(in−out)` 漂移 **1.79e-12**（逐笔精确；此前 2.10e-2 的根因是 `(1−a)` 一阶拆分 + 复制按速率而非实际 h 增量记账，已由 §11.4 的 exp 形式与"按实际写入量付复制成本"修复）。

## 附录 F：v1.2 修正清单（相对 v1.1）

| # | 修正 | 位置 |
|---|---|---|
| 1 | AC 前向补回 `H[s]`：`einsum("nrsq,ns,nq->nr", AC, H, c)` | §8.3、§8.6 |
| 2 | 周转 `dX` 补 `dt`，并改为 `exp(-λ[1-φ]dt)` + 成对记账（`lost_org`） | §8.6、§11.4 |
| 3 | 复制成本按**实际 h 增量**付（clip 掉的不付），不再按速率多扣 16 倍 | §8.6 |
| 4 | `T_h` 明确 `Σ_{j≠i}`（不含 self），源码 G13 | §5.1 |
| 5 | 周转覆盖全部 `(s,a)` 族 + polar + h；probe 本金不参与周转、到期全额退 | §8.6 |
| 6 | `assert_invariants` 补 PSD、`s≥|a|`、J1/J2/J3 | §8.6 |
| 7 | 有限步长锥回投：`a` 越界补 `s` 并按 store 付资源 | §8.6 |
| 8 | `step()` 返回逐材料 `L`（不再暴露全局标量） | §8.6 |
| 9 | 步序：资源输运先于力学；probe 出生乘 `φ(e)` | §7.1、§8.6 |
| 10 | 补 §8.9 物理层/进化层（cohesive/nematic 力、polar/nematic/genome/motor credit、decoder、选择诊断） | §8.9 |
| 11 | 账本 `D_dot` 与 `e_dot` 一致化（store/copy 入组织，不入 D；plast 双记；diss 单项） | §1.5 |
| 12 | §8.8 恢复协议补成 8 条（meta 九校验、fail-closed 41/44） | §8.8 |

## 附录 E：已知缺口（如实登记，不填假设）

| 缺口 | 内容 | 图纸状态 |
|---|---|---|
| G1 | `digital_neural_life.py:1189` 用 `genome_bias()=z` 直接加进前激活，违反 §40.59.2 no-answer；无 exp decoder | 图纸 §5.4/§8.6 已给出正确实现（exp decoder、无 additive）；**既有源码必须按图纸改** |
| G2 | `AN` 仍 pair-indexed O(N²d²)，与 §40.60 冲突 | 图纸 §8.6 用 material-local `AN_i`（O(Nd²)） |
| G3 | 缺 §40.61 物理观测生成器；`neural_observe` 接受外部 observation | 图纸 §8.3 `sense()` 已定义 4 通道；外部真值禁止注入 |
| G4 | 无积分器；`apply_neural_plastic_rates` 是直步+断言非闭式投影 | 图纸 §8.6 用 `l1_tangent` 闭式投影 + `dt=1/16` 显式欧拉 |
| G5 | 冻结范围口径三处不一（§40.57/§40.58/§40.59） | 本图纸统一按 §40.59（最宽），在 §0 注明 |
| G6 | 无 replay 时的长期保持未证明（neuron_lab#98 反向证据） | §9.4 V2 预注册，不预设通过 |
| G7 | k≥3 合取的**学习性**未证明（表示性已由 §8.4 构造给出） | §9.4 V1 预注册，不预设通过 |
| G8 | 通用性无任何正证据（乘法 9.28% vs 加法 71.96%） | §6.4 只给必要条件，不声明 通用智能 |
| G13 | 源实现 `digital_neural_life.py:887` 的 `Th = h + contact@h` 含 self term（§40.50c 要求 `Σ_{j≠i}`） | 图纸 §5.1 已写 `Σ_{j≠i}`；源码需改 |
| G14 | §8.6 只覆盖神经+信用层；cohesive/nematic 力、polar/nematic credit、M/genome probe 在 §8.9 | §8.9 补齐；未接物理层前不得宣称捕获/断裂可发生 |

---

## 11. v1.1 收口补丁：四处缺陷的推导性闭合 `[推导]`

完整推导、审计表与逐项落点见同目录 [`CLOSED_LOOP_PATCH_v1.1.md`](CLOSED_LOOP_PATCH_v1.1.md)。此处只留结论与要写进实现的断言——四处都有既有实测站台，改完后都变成断言，不再需要"跑一轮看看行不行"。

### 11.1 合取项的信用随 `|H|²` 消失（阻断级）

`Q:(H⊗H)` 的信用 `g_Q = -δ·H_rH_s` 是状态范数的二阶小量。实测 `H ~ 5e-3`（`v5_canonical_gq` 根因"H~5e-3 过小"）⇒ 与线性信用幅度比 `1/|H| = 200:1`；带 `l1=1e-5` 收缩时平衡点 `|a*| = 0.0125·δ`，而要点它需 `|a| ~ 1/|H|² = 4e4`，**差 6 个数量级**。导数一致性（附录 D 第 11 项 1.96e-10）只说明导数对，**不说明学得动**。

补丁：把合取搬到可观测坐标，两因子按构造有界：

```text
τ_i ← τ_i + (dt/tau_obs)(o_i - τ_i)                      o,τ ∈ [-1,1]^4（§40.61 四通道，禁 world truth）
B_i[k,l] = τ_i[k]·o_i[l]                                  k,l=1..4 ⇒ 16 个特征
o_hat_i  = tanh( P_i · [H_i^- ; flatten(B_i)] )           P_i 由 (m_o,8) 加宽为 (m_o,8+16)
g_P[a, 8+4(k-1)+l] = - r_i[a] · τ_i[k] · o_i[l]           |g| ≤ |r| ⇒ 与线性信用同阶
```

`|τ_k o_l| ≤ 1` ⇒ 尺度无关；`τ⊗o` 正是"t−k 的 cue × t 的 query"，与 §40.60"跨材料不存持久 pair identity"一致（每次现算叉积）。`Q:(H⊗H)` 降级为诊断项。

### 11.2 credit 寿命有闭式下界（且寿命不是瓶颈）

```text
τ_A ≥ k·dt / ln( |µ| / (z·σ_µ) )
实测 |µ|=0.26、σ_µ≈0.0019、z=2 ⇒ 分母 ln(0.26/0.0038)=4.226
k=10/100/1000/8460 ⇒ 最小 τ_A = 0.24/2.37/23.7/200 tick（dt=0.1）
```

采用的 `τ_A=2000 tick` 覆盖 `k≈8460`。**调大 τ_A 救不回 `loo_z=0.3933<0.8`**——那条失败的根因是 11.1；"调 τ_A/加长窗口"是排除项。

### 11.3 选择压、探索噪声、收益基线的不等式

实测失衡 78.75×（`8e-4/步` vs `0.063/步`，且基线 `τ≈100` 快于结构变化）。设计要求：

```text
η_z ≥ 2γσ_probe/(|Â|τ_probe) = 2·0.01·0.11547/(2.05·τ_probe) = 1.1266e-3/τ_probe
τ_r̄ ≥ 10·τ_probe
```

本图纸 `μ_syn=0.01` 比下界高 8.9 倍 ⇒ 选择压按构造成立；`Cfg` 补 `tau_reward_baseline=10.0`。

### 11.4 周转的 O(dt²) 拆分破坏逐笔守恒

附录 D 自述 2000 tick 漂移 `2.10e-2`，根因是 `X(1-a)` 一阶近似（`a=1.5625e-3`，`a²/2≈1.22e-6`/步 × 2000 步）。精确形式：

```text
a = λ_org(1-φ)dt ；X' = X·exp(-a) ；Δ_org = κ_s(X-X') 成对记 D
修复 e -= κ_s λ_org φ X dt 成对记 D
⇒ Δ(e + κ_sΣX + D) = 0 逐笔精确
```

### 11.5 四条断言（写进实现与 §9.1）

```text
J1 |g_conj| ≥ |r|·min(1,|τ_k||o_l|)，且不乘 |H|²
J2 τ_A ≥ k_max·dt/ln(|µ|/(2σ_µ))
J3 η_z ≥ 2γσ_probe/(|Â|τ_probe) 且 τ_r̄ ≥ 10τ_probe
J4 Δ(e+κ_sΣX+D)=0 逐笔，X←X·exp(-λ[1-φ]dt)
```

### 11.6 附录 E 增补

| 缺口 | 内容 | 本轮状态 |
|---|---|---|
| G9 | `Q:(H⊗H)` 信用被 `l1` 压死（200:1、差 6 个数量级） | §11.1 用 `τ⊗o` 替换；`Q` 降级诊断 |
| G10 | credit 寿命无下界 | §11.2 闭式下界 + 证明非瓶颈 |
| G11 | 选择/探索/基线无不等式（78.75× 失衡） | §11.3 下界；图纸取值已满足 8.9× |
| G12 | turnover `(1-a)` 破坏守恒（2.10e-2） | §11.4 精确 exp + 成对记账 |
| G7 收窄 | k≥3 级联学习性 | 信用尺度由 11.1 每级保 O(1)（中间量用"痕迹的痕迹"，不得用 H 坐标）；**仍为 §9.4 V1 预注册项** |

---

## 结论（一句话）

**本图纸把"逆熵（资源化的预测精度提升）·连续思维（固定材料上的 H_i 连续场）·自进化（捕获/断裂/遗传/变异/物理选择）·通用性（可识别性+共享规则 held-out）"闭合成一个主体：所有机制都是同一批固定材料上的局部组织态，所有活动付真实资源，所有跨材料通信乘普通接触核，所有学习走一拍局部 credit，所有"通用/逆熵"声明都要过预注册的三组/三条对照。** 可直接按 §8.6 实现；实现后按 §9.1 一次集中验收；验收前禁止训练；禁止用试跑结果反改 §1–§6 方程。



