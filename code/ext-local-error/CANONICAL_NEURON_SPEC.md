# CANONICAL_NEURON_SPEC：固定数字材料上的单一数字神经生命

日期：2026-11-02  
状态：**THEORY §40.45–§40.58 已冻结；统一实现进行中；禁止训练**

---

## 1. 唯一 canonical 实现

```text
brain3/digital_neural_life.py
DigitalNeuralLife
```

低层物理原语继续复用：

```text
brain3/material_world.py          固定 N_mat 普通材料/凝聚力
brain3/local_structure.py        nematic S/P 与 causal structure credit
brain3/spatial_resource.py       局部资源输运、有限 source/outflow
brain3/mechanochemistry.py       普通 finite-range cohesive pair potential
```

`brain3/local_error_division.py / DivisionLocalErrorField` 只保留为历史实验与旧证据，**不再是 canonical 路径**。

canonical 禁止：

```text
_divide_once
split_accumulator
parent_of
copy(parent.W/R/G/Q/...)
global mean/ensemble neural readout feeding dynamics
component controller/router
external population fitness manager
replay/BPTT/world-truth shortcut
```

---

## 2. 一个固定材料本体，不存在软件 Cell

全局材料数 `N_mat` 固定。每个 material unit `i` 持有同一类局部状态：

```text
x_i, e_i
nematic: S_i, P_i, G_S,i
polar:   m_i, p_i, temporary probe/command, G_m,i, G_p,i
heredity: h_i, z_i
neural: H_i
somatic organized coefficients: A0_i, AN_ij, AC_i, P_i, M_i
```

身体只定义为 ordinary compact-support interaction graph 的只读 connected component。
动力学从不读取 component id。

增长：自由 material 被真实 polar mechanics 带入 ordinary contact support。  
分裂：ordinary pair support 自然断开。  
两者都没有软件事件 API。

---

## 3. 同一种 active material 的两个空间矩

### 3.1 polar first moment

```text
(m_i,p_i) in L = {m>=||p||}
```

提供有头尾的环境动量交换、主动移动和捕获。

### 3.2 nematic second moment

```text
S_i >= 0
```

提供无头尾局部收缩/形态组织。

二者共用现有：

```text
kappa_s=4
active_force_scale=1
maintenance_rate=0.1
probe_max=0.2
probe_attempt_rate=1
probe_mean_lifetime=1
growth_mobility=0.01
removal_mobility=0.01
credit_gain=0.05
```

没有 locomotion gain、division gain 或第二套 actuator 常数。

---

## 4. organized state 的统一周转

```text
lambda_org = maintenance_rate/kappa_s = 1/40
X_dot_turn = -lambda_org [1-phi(e)] X
```

旧 maintenance 解释为 passive breakdown 的主动 repair work：

```text
repair debit = maintenance_rate * phi(e) * organized_amount
passive turnover dissipation = maintenance_rate * organized_amount
```

因此 `e=0` 时所有 persistent organized state 连续退相；无 dead/reset。

---

## 5. 遗传不是 parent-copy

每材料携带：

```text
0<=h_i<=1
|z_ik|<=h_i
```

blank substrate：`h=z=0`。

只沿普通接触核催化复制：

```text
T_h = h_i + sum_j k_ij h_j
T_z = z_i + sum_j k_ij z_j
c_i = phi(e_i)(1-h_i)

h_dot = c_i T_h - lambda_org h_i
z_dot = c_i T_z - lambda_org z_i
```

程序复制支付 `kappa_s c_i T_h` 的真实资源库存。断裂时不存在 heredity callback；两边只保留各自 material 上原有 `(h,z)`。

`z` 不是任务答案；它作为局部发育/神经 constitutive bias 进入同一 material 的神经场。

---

## 6. 神经体就是材料场

每材料固定携带：

```text
H_i in [-1,1]^d
```

默认：

```text
d=8
observation_dim=4
hidden_tau=1
```

所有跨 material 神经通信必须乘 ordinary physical contact kernel `k_ij`。

predictive transition：

```text
u_i^- = A0_i H_i
        + sum_j k_ij AN_ij H_j
        + AC_i:(H_i tensor c_i)
        + genome_bias(z_i)

beta = exp(-dt/hidden_tau)
H_i^- = beta H_i + (1-beta) phi(e_i) tanh(u_i^-)
```

local observation 只在 prediction 后进入 posterior correction。

物理 cut 后跨 component `k_ij=0`，因此 mechanical cut 同时 exact 切断 neural communication。

---

## 7. somatic connection 是有材料量的局部组织态

每个有符号 coefficient 不裸存为 `a`，而是

```text
(s,a), s>=|a|
```

`a` 是有效连接，`s` 是对应 organized material amount。

零连接不是自锁点。对 local signed credit `g`：

```text
v = projection_to_tangent_cone((0,g))
```

在 apex `(s,a)=(0,0)`：

```text
v=(|g|/2, g/2)
```

所以非零局部 credit 会从严格零同时出生结构量与正确符号连接。

所有 coefficient growth/repair/plastic rearrangement 都结算到 local `e/D` ledger；资源耗尽后按 `1/40` 周转退相。

---

## 8. A123 因果结构局部化

每材料只预测自己的下一份 local observation：

```text
o_hat_i = tanh(P_i H_i^-)
L_i = 1/2 ||o_hat_i-o_i^+||^2
```

exact 一拍局部 credit：

```text
g_P   = -r_i tensor H_i^-
g_A0  = -delta_i tensor H_i
g_AN  = -delta_i tensor (k_ij H_j)
g_AC  = -delta_i tensor H_i tensor c_i
```

其中 `c_i` 是 material 自己实际发出的 motor descriptor 的 corollary copy；action 不进入 sensory receptor，也不直接进入 prediction logits。

没有 global CE loss、BPTT、replay 或全体 ensemble readout。

---

## 9. motor 与 physical polar order 是同一执行通道

```text
y_i = M_i H_i + xi_i
c_i = y_i/(1+||y_i||)
```

`c_i` 只决定同一个 polar constitutive law 中的 commanded temporary first moment；不存在第二个 policy actuator。

为保持 causal identifiability，temporary polar order 分为：

```text
persistent polar
+ unbiased structural probe
+ commanded polar amount
```

mechanics 只读取总 `p_eff`。unbiased probe 保持独立均匀 descriptor；command 不污染 inverse-covariance structural credit。

`M` 自己也存为 `(s,a)`，用 finite-lifetime signed cone probe 从真实 local operating-resource consequence 学习；无外部 RL。

---

## 10. 神经计算付真实资源

```text
P_think,i = maintenance_rate * phi(e_i) * mean(H_i^2)
e_dot_think = -P_think,i
D_dot_think = +P_think,i
```

`e=0` 时 cognition 只剩 hidden leak，不能免费永动思考。

神经 storage/repair/plasticity/temporary probes 同样进入 local resource/dissipation ledger。

---

## 11. capacity growth 与身体 growth 是同一件事

若一个 component `C` 含 `|C|` 个 material：

```text
dim H_C = d |C|
```

自由 material 被捕获后：

```text
physical graph 自动增加一个节点
-> local heredity 获得 program
-> constitutive receptor 激活 H
-> local prediction credit 从零出生 P/A/M
-> neural state dimension 自动增加 d
```

没有 `grow()`。

普通 scission 反向把同一 contact/neural graph 切成两个独立 perception-action loop；没有 `split()`。

---

## 12. 当前实现状态与训练门禁

理论冻结位置：`THEORY.md §40.45–§40.58`。

canonical 实现目标：`brain3/digital_neural_life.py / DigitalNeuralLife`。

训练授权前最后一次集中验收必须同时确认：

```text
1. canonical import path 不依赖 DivisionLocalErrorField
2. 无 _divide_once/split_accumulator/parent_of/parent clone
3. cross-material neural terms严格乘 ordinary contact kernel
4. physical cut 后 cross-body neural Jacobian exact 为0
5. polar/nematic/genome/synapse temporary+turnover 资源账闭合
6. Lorentz/PSD/program cones 正向不变
7. e=0 边界所有 debit 为0或向内
8. local prediction credit 与 corollary 时序 identity 成立
9. motor-biased command 不污染 unbiased polar estimator
10. no global readout / global fitness / replay / BPTT / world-truth shortcut
```

**这些集中验收通过以前，禁止 morphology run、division run、evolution training 和 通用智能 training。**
