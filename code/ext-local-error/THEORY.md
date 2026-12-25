# A123 理论：感觉、运动命令、传出副本必须因果分离

## 0. 结论

A123 不是给旧动作输入换名字。当前实现把动作同时当作感觉输入、状态驱动、预测条件和交互特征，因果语义错误；同时训练循环在世界已经从 `w_t` 到 `w_{t+1}` 后仍用旧观测 `o_t` 更新状态，发育期又把完整世界态 `w` 直接作为感觉输入，泄漏隐藏位 `z`。

canonical 必须改成受控状态空间模型：

```text
world hidden state w_t
        │
        ├── sensory observation o_t = O(w_t) ───────→ posterior state S_t
        │
motor command a_t ──→ world transition T(w_t,a_t)
        │
        └── corollary copy c_t ──→ predictive transition S_t -> S^-_{t+1}
                                      │
                                      └── predict o_{t+1}

actual o_{t+1} ──→ prediction error ──→ local plasticity
actual o_{t+1} ───────────────────────→ sensory correction S^-_{t+1}->S_{t+1}
```

世界真值 `w_t`、隐藏位 `z_t` 永远不进入模型。模型只维持 belief。

## 1. 世界定义

```text
w_t ∈ Z_8
a_t ∈ {-1,0,+1}
w_{t+1} = (w_t + a_t) mod 8
o_t = b_t = floor(w_t / 2) ∈ {0,1,2,3}
z_t = w_t mod 2
```

`z_t` 是环境隐藏变量，不是模型输入。模型内部只能有 `hat z_t`，它由历史感觉与自身动作形成。

## 2. 当前代码的三个确定错误

### 2.1 时序错位

当前训练循环：

```python
b = w // 2
w2 = (w + a) % K
learn(... target=oh(w2//2), observation=oh(b))
advance_observation(oh(b), act(a))
w = w2
```

世界已经进入 `w2`，状态却再次接收 `o_t=oh(b)`。因此下一轮的 `H_prev` 与世界相差一拍。该问题由源码直接推出，不再运行实验验证。

### 2.2 隐藏真值泄漏

当前发育期：

```python
advance_observation(oh(w_dev, 8), ...)
```

输入的是完整 `w∈{0..7}`，而任务阶段声称只能看到 `b=w//2`。这直接泄漏 `z=w mod 2`。

A123 后感觉空间固定为 4 维：

```text
input_dim = 4
o_t = one_hot(b_t, 4)
```

发育、训练、评估全部使用同一个观察函数 `O(w)=w//2`。

### 2.3 动作身份混合

当前构造器：

```text
m_in = input_dim + action_dim
```

所以 `w_syn/E_syn/g_syn/u_syn/input_gate/syn_c_in/syn_s_in/elig_W` 都把动作当普通感觉维度。同时动作还进入 `A/Q_int/M_int` 读出。

一个变量同时承担“外部动作、感觉输入、状态驱动、预测条件、交互特征”，不构成闭合感知-行动系统。

## 3. 三个变量的唯一语义

```text
o_t : 外界给模型的感觉，只进入 sensory pathway
a_t : 模型发出的运动命令，只作用于 world
c_t : a_t 的内部副本，只进入 predictive transition
```

A123 暂不学习 policy。验收器产生预注册动作 `a_t`，一份交给世界，一份复制成 `c_t`。核心模型不接收环境的 `a_t`，只接收内部 `c_t`。

## 4. 为什么 corollary 不能是普通加法输入

隐藏位写成符号 belief：

```text
s_t = +h*  <=> hat z = 0
s_t = -h*  <=> hat z = 1
```

八状态世界中：

```text
a=0  => z_{t+1}=z_t
a=±1 => z_{t+1}=1-z_t
```

所以：

```text
s_{t+1} = k(a_t) s_t
k(0)=+1
k(±1)=-1
```

这是乘法，不是加法。

考虑单维单调动力学：

```text
h' = tanh(r h + u(c))
```

记忆要求 `r>0`。非零动作要同时满足：

```text
h=+h* -> h'<0  => u < -r h*
h=-h* -> h'>0  => u > +r h*
```

两式互斥。

结论：固定 additive corollary drive 数学上不能对称翻转双稳 belief。把动作继续做成 `w_syn` 普通输入，从结构上就是错误的隐藏状态转移。

## 5. 最小充分结构：corollary-conditioned recurrence

副本必须调制当前状态的转移：

```text
R_eff(c_t) = R + Σ_q c_t[q] R_cor[q]
```

每细胞/每维：

```text
u^-_{n,r} = Σ_k R[n,r,k] H_t[n,k]
            + Σ_k,q R_cor[n,r,k,q] H_t[n,k] c_t[q]
            + bias

H^-_{t+1} = beta H_t + (1-beta) gate tanh(u^-)
```

`R_cor` 是传出副本通路的可塑连接。通路存在是解剖语法；权重内容不是手写答案。

对单维隐藏位：

```text
h' = tanh((r + r_cor[c]) h)
alpha = atanh(h*) / h* > 0
```

存在：

```text
r + r_cor[stay]  = +alpha
r + r_cor[left]  = -alpha
r + r_cor[right] = -alpha
```

于是 stay 保持符号，move 精确翻转符号。

更一般地，把完整 8 态 belief 用 one-hot `e_w∈R^8` 表示，三种动作各对应一个 8×8 置换矩阵 `T_q`：

```text
e_{w_{t+1}} = (Σ_q c_t[q] T_q) e_{w_t}
```

该映射正是 `H×c` 双线性项。当前 `state_dim=8` 在表示维度上足够容纳这一族转移；不需要手写置换矩阵，`R_cor` 负责学习它。

## 6. 预测与状态更新的唯一时序

`S_t` 表示已经融合 `o_t` 的 posterior。每个世界步严格按：

```text
1. a_t 发出；c_t = copy(a_t)
2. predictive transition: S_t --c_t--> S^-_{t+1}
3. prediction: p_hat(o_{t+1}) = P(S^-_{t+1})
4. world: w_{t+1}=T(w_t,a_t), o_{t+1}=O(w_{t+1})
5. epsilon_t = p_hat - o_{t+1}
6. 用 epsilon_t 更新预测器与 R_cor
7. sensory correction: S_{t+1}=U(S^-_{t+1},o_{t+1})
```

状态更新绝不再次注入 `o_t`。预测阶段没有新感觉；感觉只在第 7 步进入。

## 7. 读出不能再绕过状态转移

旧 `A/Q_int/M_int` 让动作直接进入最终 logits。这样内部状态没有学会动作后果，读出也能靠任务特征绕过去。

A123 canonical 预测改为：

```text
p_hat(o_{t+1}) = softmax(P(H^-_{t+1}))
```

只允许通用 observation predictor `G` 从 predicted state 读出。

唯一因果路径是：

```text
corollary -> state transition -> observation prediction
```

`A/Q_int/M_int`、`begin_toggle()`、`toggle_drive`、`z_gate` 都不参与 A123 canonical。

## 8. R_cor 的局部误差规则

令：

```text
u = R H + R_cor:(H⊗c) + b
h^- = beta H + (1-beta) gate tanh(u)
logits_m = (1/N) Σ_n,r G[n,r,m] h^-[n,r]
p = softmax(logits)
L = -log p[target]
e_m = p_m - y_m
```

一拍精确梯度：

```text
dL/dh^-[n,r] = (1/N) Σ_m G[n,r,m] e_m

delta[n,r] = dL/dh^-[n,r]
             * (1-beta[r]) * gate[n]
             * (1 - tanh(u[n,r])^2)

dL/dR_cor[n,r,k,q]
  = delta[n,r] * H_t[n,k] * c_t[q]
```

局部更新：

```text
ΔR_cor[n,r,k,q]
  = -eta_cor * delta[n,r] * H_t[n,k] * c_t[q]
```

这是三因子规则：`presynaptic H × motor-copy c × postsynaptic sensory-prediction error`。没有 BPTT，没有 replay，没有世界真值 `z`，没有任务标签 credit。

### 8.1 零连接不再自锁

旧共现生长需要动作先改变 H，才会产生更大共现，因此存在“弱连接→弱影响→弱共现→更弱”的死锁。

新规则在 `R_cor=0` 时仍有：

```text
dL/dR_cor = delta * H * c
```

只要 `H`、`c`、prediction error、`G` 对应方向非零，梯度立即非零。更新不依赖 `R_cor` 先产生大状态变化，原自锁被结构上消除。

## 9. 当前八状态世界的一拍可识别性

该世界的隐藏位在非零动作后由一拍感觉结果直接可辨认。

对 `a=+1`：

```text
b_{t+1}=b_t  => z_t=0
b_{t+1}!=b_t => z_t=1
```

对 `a=-1`：

```text
b_{t+1}!=b_t => z_t=0
b_{t+1}=b_t  => z_t=1
```

随后 `z_{t+1}=1-z_t`。因此 A123 当前八状态 gate 不需要资格迹来证明动作副本 credit 可达；资格迹保留给后续真正存在延迟因果的世界。

仅给 `(b_t,a_t)`、没有 belief `z_t` 时：

```text
a=0  : entropy = 0
a=±1 : entropy = ln 2
```

动作均匀：

```text
H(b_{t+1}|b_t,a_t) = (2/3) ln2 = 0.4620981204 nat
```

携带正确 belief 后：

```text
H(b_{t+1}|b_t,hat z_t,a_t)=0
```

## 10. A123 因果验收：24 个反事实身份

旧“固定 H，要求 left/stay/right 全不同”不成立。真实八状态世界里部分动作本来产生相同观测，例如：

```text
w=0: left->3, stay->0, right->0
w=1: left->0, stay->0, right->1
```

正确目标是完整 24 个 `(w,c)`：

```text
target(w,a) = O((w+a) mod 8)
```

验收器可以知道 `w`，模型不能知道 `w`。

对同一个冻结 internal-state snapshot，克隆三份分别查询 `c=left/stay/right`。只比较预测与世界反事实后果；查询不得改变原 snapshot。

完成条件：

```text
1. sensory purity:
   sensory API 不存在 action 参数；w_syn/g_syn 末维仅 input_dim=4

2. truth isolation:
   发育/训练/评估传给 core 的 observation 全部是 one_hot(w//2,4)

3. corollary purity:
   c 只进入 R_cor predictive transition；不进入 sensory w_syn

4. no shortcut:
   A/Q_int/M_int/begin_toggle 不参与 canonical A123

5. local credit identity:
   源码 R_cor 更新式与第 8 节精确梯度逐项一致

6. counterfactual identity:
   对已经形成可读 belief 的冻结 snapshot，24 个 (w,c) 按真实 target 判定；真实后果相同允许预测相同，真实后果不同必须对应各自目标

7. temporal closure:
   每一步最终 posterior 融合的是 o_{t+1}，不存在再次写入 o_t
```

第 1-5、7 条由源码/单元测试判定，不重复跑训练验证。第 6 条是 A123 唯一行为级因果验收；不跑 50000。

## 11. 与长期目标的关系

长期目标是逆熵连续思维自进化通用智能，不是八状态预测。

闭环逆熵误差：

```text
e_t = -log p(o_{t+1} | S_t, self-action)
```

只有在 self-action 与外界感觉被因果区分后才有定义意义。动作作为普通输入时，模型没有“我做了什么”与“世界给了什么”的区分。

A123 建立：

```text
连续 posterior state
→ 自身动作副本
→ 内部未来状态
→ 未来感觉预测
→ 外界实际感觉
→ 局部误差塑形
```

后续 motor policy 只改变 `a_t` 的来源；A123 的 corollary 路径与学习方程不重写。

## 12. 理论闸门判定

```text
变量因果身份：闭合
旧时序 bug：源码证明
隐藏真值泄漏：源码证明
普通 additive action 输入：数学证明不足
H×c 双线性 transition：对 1-bit 与 8-state transition 均有构造性充分证明
局部学习式：由 CE 精确一拍梯度推出
零连接自锁：新梯度在 R_cor=0 时不依赖 R_cor，已排除
当前世界一拍可识别：解析证明
反事实验收身份：24 项精确定义
policy：本 gate 不进入
50000 ΔE：本 gate 不运行
```

判定：**A123 理论通过，允许实现。**

# A124 理论：数字生命形态、主动结构与微观拓扑断裂

## 13. 本节身份

A124 的目标不是给 `Cell` 对象增加 `split()`，而是把生长、结构维持、主动形变和最终拓扑断裂都写成同一本局部资源账。细胞/数字神经元仍然只能是动力学事后识别出的连通生命体，不能由对象计数、质量阈值或任务 loss 触发繁殖。

本节只记录已通过或已解析淘汰的理论。没有通过的项不得进入 canonical 实现。

## 14. 已通过：3A/3B 的闭合结论

当前已证边界：

```text
资源获取/维护：逐笔守恒
体量：e <-> kappa_m m，不能免费生物量
学习：方向来自局部资格迹，强度来自净资源改善，不用 task loss
结构出生：临时 probe -> 未来真实资源后果 -> 有限寿命局部因果迹 -> 固化
结构固化：kappa_s ds + de = 0，结构大小由边际代谢平衡决定
```

全历史结构 credit 已解析淘汰：其有效记忆时间随年龄 `tau_A_eff ~ t`，导致年龄病。有限寿命 trace 后得到有界随机稳态；3B 的单向 probe 一阶偏差已由两尺度实验验证为 `O(probe_amp)`。

## 15. 已淘汰：把连续颈一直勒到 a=0

### 15.1 有界局部功率定理

若颈部半径为 `a`，持续主动应力给出几何律

```text
da/dt ~ -K tau / a
```

则局部机械功率密度满足

```text
p_mech ~ tau |da/dt| / a ~ K tau^2 / a^2.
```

若数字生命的局部化学功率有有限上界 `p_max`，热力学要求 `p_mech <= p_max`，于是最终只能进入

```text
|da/dt| <= (p_max/tau) a,
```

即指数缩颈。有限时间内不能由连续主动应力把 `a` 真正送到 0。该结论与参数大小无关，持续主动应力路线作为“连续到零”的 scission 机制淘汰。

### 15.2 预储梯度能不能救连续到零：不能

设主动结构环在非线性阶段满足：`s` 有界，轴向宽度 `w -> w_* > 0`，颈部体积 `V_neck ~ C_v a^2 w`。已有梯度储能

```text
E_grad = (kappa_b/2) int |grad s|^2 dV
```

在 `|grad s| ~ s/w` 下有

```text
E_grad(a) = C_g kappa_b s^2 a^2 / w + o(a^2) = C a^2 + o(a^2).
```

因此它能提供的保守广义力是

```text
F_grad = -dE_grad/da = -2 C a + o(a).
```

若颈部有效 mobility 在 `a -> 0` 时有限且非零，

```text
da/dt = M(a) F_grad = -C' a + o(a),
```

仍然只是指数趋零。`E_grad ~ a^2` 的总能量数量级足够，并不等于它能提供 `1/a` 的奇异驱动力；“总能量够”不能替代实际力学。若要靠 mobility 发散救回有限时间断裂，必须另行从微观物理推出，不能作为参数补丁。

结论：**预储 `E_grad` 不能把连续颈从正半径推到 0。**

## 16. 根修：连续理论只负责到微观尺度 a0

### 16.1 为什么 a0 不是人为 split 阈值

`kappa_b` 来自局部近邻结构的粗粒化时，本身已经假设存在微观间距 `a0`。连续梯度展开只有在结构变化尺度远大于 `a0` 时才合法。因此把同一个连续 PDE 强行外推到 `a=0` 是越出模型适用域，不是更“纯粹”。

有限功率区即使只有

```text
da/dt = -c a,
```

从任意 `a_p > a0 > 0` 到微观尺度仍只需

```text
T(a_p -> a0) = (1/c) log(a_p/a0) < infinity.
```

所以有界代谢功率只否定“连续变量有限时间到 0”，并不否定数字生命在有限时间到达自己的微观结构尺度。

### 16.2 kappa_b 的量纲必须统一

若离散近邻结构能定义为

```text
E_nn = (J_c^bond/2) sum_{i,alpha} (s_{i+alpha} - s_i)^2,
```

`J_c^bond` 是“每条连接的能量”，`d` 维、格距 `a0` 的连续极限为

```text
E_nn -> (J_c^bond a0^(2-d) / 2) int |grad s|^2 dV.
```

因此

```text
kappa_b = J_c^bond a0^(2-d).
```

三维时 `kappa_b = J_c^bond/a0`。旧写法 `kappa_b = J_c a0^2` 只有在 `J_c` 明确定义成“单位体积的连接能密度”时才成立。canonical 必须只保留一种定义，禁止混用。

## 17. 微观局部键：有限能量、无 split() 的 scission 候选

为了让拓扑变化发生在同一套局部物理里，微观结构单元之间使用有限作用程的局部黏结势，而不是全局 `if neck < a0: split()`。

令平衡距离 `r0`、作用宽度 `Delta`、`r_c = r0 + Delta`。为了后续空间身体不需要显式创建/删除 bond 对象，势能零点必须放在“彼此已分离”的状态。拉伸支定义

```text
x = (r-r0)/Delta,  0 <= x <= 1
U_b(r) = -E_b + E_b (3 x^2 - 2 x^3)
```

并在 `r >= r_c` 后保持 `U_b = 0`、相互作用力为 0；`r=r0` 时 `U_b=-E_b`。于是

```text
f_b(r) = dU_b/dr = (6 E_b/Delta) x(1-x)
f_c = max f_b = 3 E_b/(2 Delta).
```

这是有限结合能、有限作用距离的**隐式 pair potential**；所有材料单元使用同一个势，不存在“创建 bond / 删除 bond”的状态机。`r_c` 是微观相互作用的有限支撑半径，不是按细胞大小设置的分裂门槛。势能整体平移不改变 §17–18 的力、临界载荷或 scission 推导，但它使结合/分离的能量账在空间表示中有唯一物理零点。

局部过阻尼键动力学写成

```text
gamma_b dr/dt = f_load - f_b(r).
```

若真实局部载荷满足

```text
f_load > f_c,
```

则束缚平衡消失，并有

```text
dr/dt >= (f_load-f_c)/gamma_b > 0.
```

所以键在有限时间跨过有限作用宽度 `Delta`；到 `r_c` 时相互作用自身变为 0。最后一条跨颈局部键失去作用时，连通分量数量变化只是局部键动力学的结果，不存在 `split()`。

### 17.1 局部能量恒等式

同一方程逐点给出

```text
f_load dr/dt = dU_b/dt + gamma_b (dr/dt)^2.
```

即主动结构提供的机械功只去两个地方：增加有限的键储能，或进入非负机械耗散。单键从完全结合到完全脱离最多需要有限自由能 `E_b`，不存在 `a -> 0` 时的功率密度奇点。

当颈半径已经到 `a = O(a0)` 时，横截面上的承载键数量是 `O(1)`，因此最后 scission 的总结合能代价也是有限的 `O(E_b)`，而不是发散量。

## 18. 主动收缩如何真实加载微观键

不能把环向主动应力直接乘一个任意面积，就宣称“跨颈键被拉断”。环向收缩首先产生径向缩颈；跨颈轴向键是否被拉伸，必须由局部材料运动学推出。

### 18.1 运动学：指数缩颈仍会产生有限轴向拉伸率

取轴对称细颈。局部径向速度近似

```text
u_r(r) = (a_dot/a) r.
```

若局部身体比体积增长率为 `g`，连续性给

```text
div u = 2 a_dot/a + partial_z u_z = g.
```

所以轴向 Hencky 应变率为

```text
epsilon_dot_z = partial_z u_z = g - 2 a_dot/a.
```

在有界功率区，连续主动收缩已经证明只能取

```text
a_dot = -c a,   c > 0 finite.
```

于是

```text
epsilon_dot_z = g + 2c.
```

这条结论非常关键：**径向半径虽然只能指数趋零，但轴向材料可以以有限正速率持续拉伸。**

若微观跨颈键随材料近似仿射变形，伸长比 `lambda=r/r0` 满足

```text
lambda_dot/lambda = epsilon_dot_z = g + 2c.
```

只要在最后收缩阶段存在局部下界

```text
g + 2c >= epsilon_min > 0,
```

则

```text
lambda(t) >= lambda(0) exp(epsilon_min t).
```

有限作用程键达到 `lambda_c = r_c/r0 > 1` 所需时间满足

```text
t_b <= log(lambda_c/lambda(0)) / epsilon_min < infinity.
```

因此拓扑断裂不需要连续半径 `a` 到 0；有限功率的指数缩颈本身已经能在有限时间把微观键拉到其有限作用程之外。

### 18.2 力学：不是“到了距离就自动断”，而是束缚平衡真实消失

仅有运动学还不够。若键很强，它会反作用并阻止上述伸长。因此必须把主动机械驱动与键阻力放进同一个局部方程。

令参考体积中的轴向承载键密度为 `nu_b`，键长 `r=r0 lambda`，键自由能密度

```text
psi_b(lambda) = nu_b U_b(r0 lambda).
```

若最终阶段局部体积变化比轴向拉伸慢，可先取 `g=0` 的 scission-scale 极限；径向主动收缩应力幅值记为 `tau`。由 `a^2 lambda = const`，主动收缩对 `lambda` 的广义功率密度为

```text
p_active = (tau/2) lambda_dot/lambda.
```

因此主动广义驱动力密度为

```text
Q_active = tau/(2 lambda).
```

键的保守阻力为

```text
Q_bond = d psi_b/d lambda = nu_b r0 f_b(r0 lambda).
```

最小过阻尼局部动力学是

```text
lambda_dot = L_lambda [ tau/(2 lambda)
                        - nu_b r0 f_b(r0 lambda) ],
L_lambda > 0.
```

它没有任何 `neck < threshold` 或 `split()`；只有主动材料与普通局部键的力平衡。

定义材料临界主动应力

```text
tau_c = max_{1 <= lambda <= lambda_c}
        2 lambda nu_b r0 f_b(r0 lambda).
```

若 `tau > tau_c`，则整个有限区间内括号严格为正，束缚平衡不存在，`lambda` 必在有限时间跨过 `lambda_c`。若 `tau < tau_c`，系统允许停在束缚平衡；这不是失败，而是普通材料应该具有的有限抗拉强度。

对 §17 的 smoothstep 键，令

```text
delta = Delta/r0,
lambda = 1 + delta x,  0 <= x <= 1.
```

需要克服的主动应力函数为

```text
tau_req(x) = 12 nu_b E_b (r0/Delta)
             (1 + delta x) x(1-x).
```

最大点满足

```text
1 + 2(delta-1)x - 3 delta x^2 = 0,
```

故

```text
x_* = [delta - 1 + sqrt(delta^2 + delta + 1)] / (3 delta),
```

并在 `delta -> 0` 时连续趋向 `x_*=1/2`。于是

```text
tau_c = 12 nu_b E_b (r0/Delta)
        (1 + delta x_*) x_*(1-x_*).
```

`tau_c` 是同一种局部材料的抗拉强度，不是分裂专用门槛。

### 18.3 能量账：主动功、键储能、机械耗散必须逐点闭合

把上面的动力学乘以广义阻力，可得局部机械功率恒等式

```text
p_active
= d psi_b/dt
  + (lambda_dot^2 / L_lambda).
```

因此主动功只去两个地方：增加有限键储能，或变成非负机械耗散。达到 `lambda_c` 时每单位参考体积的最大键能增加为 `nu_b E_b`，没有任何奇异能量需求。

这里禁止直接规定 `tau(e,s)=zeta*s*phi(e)`。那会把 `zeta` 变成隐藏的分裂旋钮。主动应力必须从更低层的通用局部结构单元自己长出来。

### 18.4 这一门已经证明什么、还缺什么

已经证明：

```text
有限功率指数缩颈
-> 由连续性产生有限轴向拉伸率
-> 普通有限作用程键被拉伸
-> 若通用主动应力超过同一材料的抗拉强度 tau_c
-> 束缚平衡消失
-> 键在有限时间自然离开作用程
-> 最后一组跨颈键消失时拓扑断裂
```

这条链不需要 `a->0`，不需要颈部半径阈值，也不需要 `split()`。

尚未通过的是主动应力本身的 constitutive law。下一节给出不含 `zeta` 的微观根修。

### 18.5 根修：主动应力不是原语，主动键才是原语

每条通用主动结构键有两个局部自由度：

```text
r : 当前键长
q : 无量纲主动收缩坐标
```

该键的自由能定义为

```text
Psi_a(r,q)
  = (k_a/2) [r-r0 + ell_a q]^2
    + (alpha_q/2) q^2
    + (beta_q/4) q^4,

k_a>0, ell_a>0, alpha_q>=0, beta_q>0.
```

`q>0` 时该键的首选长度从 `r0` 缩短为 `r0-ell_a q`；这是一个通用局部执行器，不知道“颈部”“分裂”“子细胞”这些概念。四次项只负责让单键内部状态有有限能量尺度，不是 hard cap。

局部资源 `e>=0` 每推进单位 `q` 提供固定化学自由能 `epsilon_a>0`。最小热力学一致动力学取

```text
r_dot = M_r [F_ext - partial_r Psi_a],
q_dot = M_q e [epsilon_a - partial_q Psi_a],
e_dot = -epsilon_a q_dot,

M_r>0, M_q>0.
```

资源因子 `e` 不是门槛：它使 `e=0` 成为正向不变边界；没有资源时主动坐标自然停止，而不是允许先做功再补账。

定义耗散

```text
D_dot_a
  = r_dot^2/M_r
    + q_dot^2/(M_q e)       (e>0),
```

在 `e=0` 时由极限定义第二项为 0。由两条动力学逐项代入可得精确恒等式

```text
d/dt [e + Psi_a + D_a] = F_ext r_dot.
```

所以单个主动键没有免费能量。多个键组成身体时，内部作用力成对抵消；加上普通黏结键 `U_b` 后，全局机械/化学总账仍然闭合。

### 18.6 连续主动应力从键力粗粒化，不再有 zeta

主动键的轴向力由自由能直接给出：

```text
f_a = partial_r Psi_a
    = k_a [r-r0 + ell_a q].
```

在被身体约束、`r≈r0` 时，单键产生的收缩力为

```text
f_contract ≈ k_a ell_a q.
```

若局部环向主动键数密度为 `n_theta`，粗粒化 virial 应力给

```text
tau = n_theta r0 k_a ell_a q
```

（一般情形是实际键方向 `n_b tensor n_b` 的局部和）。因此旧符号 `zeta*s` 只是这一微观网络的事后粗粒化结果，不再是基本参数。

在 `r=r0` 附近，主动坐标满足

```text
q_dot = M_q e [epsilon_a
                - A_q q
                - beta_q q^3],

A_q = alpha_q + k_a ell_a^2 > 0.
```

若资源不是限制因素，存在唯一正根

```text
beta_q q_*^3 + A_q q_* = epsilon_a.
```

这给出了材料自身能产生的有限最大活化尺度；不是人为 `q_max`。

同时由 `e_dot=-epsilon_a q_dot` 有精确关系

```text
e(q) = e0 - epsilon_a (q-q0).
```

所以有限资源会在不使用 clipping 的情况下自然限制可达活化量。

### 18.7 主动材料能否真实跨过黏结强度：闭合存在条件

由 §18.2 的普通材料抗拉强度 `tau_c`，定义所需主动坐标

```text
q_c = tau_c / (n_theta r0 k_a ell_a).
```

若同时满足

```text
q0 < q_c < q_*,
e0 > epsilon_a (q_c-q0),
```

则在闭区间 `[q0,q_c]` 上存在

```text
e >= e_min > 0,
epsilon_a - partial_q Psi_a >= A_min > 0.
```

因此

```text
q_dot >= M_q e_min A_min > 0,
```

并有有限时间上界

```text
t_c <= (q_c-q0)/(M_q e_min A_min) < infinity.
```

即：**局部资源足够时，通用主动键在有限时间自然建立超过同一材料抗拉强度的应力；资源不足时则永远达不到 `q_c`，没有免费 scission。**

这里的两个不等式是材料能力/资源可达性的解析条件，不是运行时 `if`。实现中禁止检测 `q>q_c` 后调用分裂；程序只积分键的局部方程，普通黏结键在自身有限作用程之外自然失去力。

### 18.8 与数字神经生命主线的关系

同一主动键原语可以参与：

```text
局部收缩 / 伸展
形态维持
内部搬运产生的牵引
结构重排
颈部收缩后的微观 scission
```

它不是“生殖模块”。分裂只是当大量局部结构、资源和几何状态共同把一组普通黏结键推过其有限作用程时，事后出现的拓扑结果。

## 19. 主动有限波长项 B 也必须追根

当前记录中的色散关系

```text
lambda(q) = -A + B q^2 - kappa_b q^4
```

只有在 `+B q^2` 来自局部材料物理时才允许保留。最小合法来源是局部结构自由能与守恒运输：

```text
F_s = int [ f(s) + (kappa/2)|grad s|^2 ] dV
mu_s = f'(s) - kappa laplacian(s)
partial_t s = div(M_s grad mu_s) + q_s(e,s)
```

在均匀态 `s0` 附近，若 `partial_s q_s|0 = -A < 0`，且局部黏结使 `f''(s0) < 0`，线性化得到

```text
lambda(q) = -A - M_s f''(s0) q^2 - M_s kappa q^4
          = -A + B q^2 - kappa_b q^4,

B = -M_s f''(s0) > 0,
kappa_b = M_s kappa > 0.
```

所以 `B` 不能作为“想要收缩环所以加的负扩散参数”；它必须是局部结构自聚集自由能负曲率的粗粒化结果。结构 turnover、主动机械功和 `F_s` 的变化仍必须进入同一本资源/耗散账。

## 20. A124 当前理论判定

```text
3A/3B：通过
全历史结构 credit：淘汰
固定对象 split：淘汰
被动表面资源失稳：作为大身体分裂机制淘汰
固定体积强制消费内部扩散：解析淘汰
平滑 rho_t=rho F：不能有限时间真空断裂，淘汰为 scission 表示
持续主动应力连续勒到 a=0：有界功率下解析淘汰
E_grad~a^2 预储能救连续到0：解析淘汰
连续缩到 a0 + 微观有限能量局部键：理论候选成立
运动学缩颈 -> 微观键轴向伸长：解析通过
有限作用程键的有限时间 scission 与局部能量账：解析通过
主动应力从通用资源驱动主动键自由能粗粒化产生：解析通过
局部资源不足时主动键停止、资源充足时有限时间跨过材料 tau_c：解析通过
```

判定：**A124 的微观 scission 理论链已闭合到可实现的通用材料原语；仍禁止实现 `split()`。下一 gate 只允许实现并验证“主动键 + 普通有限作用程黏结键”的局部能量恒等式、非负性和解析临界条件；通过后再进入空间身体，不直接写分裂逻辑。**

## 21. 空间身体表示：固定世界自由度，个体数不是状态变量

### 21.1 为什么不再让 e 直接“变出粒子”

3A 的 `e <-> kappa_m m` 已经证明了一个必要原则：身体物质不能免费增加。但进入真正空间微观层以后，把化学自由能 `e` 直接变成新的空间粒子会重新改变状态维数，并且把“能量”和“物质”混成同一个对象。

因此微观 canonical 改成更强的守恒表述：世界预先含有固定数量 `N_mat` 个**完全同类**数字物质单元，单元质量 `m0` 固定。它们可以是自由材料，也可以属于某个连通生命体；“自由/结合”不是类型字段，只是当前局部相互作用图的拓扑状态。

```text
M_total = N_mat * m0 = const.
```

3A 的结论不废弃，而是被微观化：粗粒化 `m` 表示一个连通体当前捕获的材料质量；未来空间 canonical 不再同时运行 `VolumeLedger` 的 `e<->m` 转换，否则会把同一身体质量记两遍。

### 21.2 固定状态空间

最低层材料状态取

```text
X = {x_i, e_i, theta_i}_{i=1..N_mat}
    + 局部结构自由度,
```

其中：

```text
x_i     : 材料单元位置
e_i>=0  : 该单元携带/可访问的局部自由资源
theta_i : 神经、慢变量、发育状态等局部内部状态的占位集合
```

`N_mat` 从世界建立时固定，因此全局微观状态空间维数固定。系统内部从不保存 `n_cells`，也没有 `Cell` 对象列表。

### 21.3 身体 = 隐式有限程 pair potential 的连通分量

所有材料单元对使用 §17 的同一个有限程 cohesive pair potential `U_b(r)`。定义纯诊断相互作用图

```text
G(t) = (V, E(t)),
V = {1,...,N_mat},
E(t) = {(i,j): |x_i-x_j| < r_c}.
```

因为 canonical 已采用

```text
U_b(r_c)=0,
U_b'(r_c)=0,
U_b(r>=r_c)=0,
```

所以一对粒子跨过 `r_c` 时，底层位置 ODE 的势能和力都连续；只有我们**事后**画出的相互作用图增加/删除一条边。

定义：一个数字身体只是 `G(t)` 的一个连通分量。连通分量识别只允许用于诊断/统计，不得反馈到动力学；局部方程不知道“这是第几个细胞”。

由此立即得到：固定状态空间并不意味着固定细胞数。`N_mat` 固定，但 `G(t)` 的连通分量数可以随局部距离连续变化而改变。

### 21.4 生长不是 spawn：自由材料的局部捕获

对孤立材料单元 `j` 与某身体边缘单元 `i`，一旦外界运输/已有主动运动把距离送入

```text
r0 < r_ij < r_c,
```

有

```text
dU_b/dr > 0,
```

所以保守力把两者拉向 `r0`；`r<r0` 时匹配的压缩支又把它们推回 `r0`。`r0` 是稳定局部结合尺度。

在过阻尼材料中，单纯 cohesive 运动满足

```text
dU_b/dt = -gamma |r_dot|^2 <= 0,
D_dot_mech = gamma |r_dot|^2,
```

所以从分离态 `U=0` 捕获到结合态 `U=-E_b` 时，释放的有限结合能进入机械耗散，不会凭空产生可用资源。

若 `j` 原来是自由单元/另一个自由小团，边 `(i,j)` 进入有限作用程后，图连通分量自动合并：

```text
M_body' = M_body + M_free,
M_free_pool' = M_free_pool - M_free.
```

这就是微观意义上的身体增长；没有创建任何材料，也没有 `spawn_material()`。

能否主动把远处材料送入 `r_c` 是后续运输/探索问题，不在本表示门里手写。

### 21.5 分裂不是 split：普通局部相互作用图失连

若一个连通身体存在一个跨颈 cut set `C_cut`。主动结构做功使这些普通 cohesive pair 逐渐被拉开。对每条边，其力学完全由 §17–18 的普通材料定律决定；当所有跨 cut 的 pair 都连续越过各自有限作用程 `r_c` 后：

```text
U_b = 0,
force = 0,
```

图 `G(t)` 从一个连通分量变成两个。

底层程序没有任何时刻执行：

```text
if neck < threshold: split()
```

拓扑变化只是 pair potential 支撑集变化的图论后果。`r_c` 是每个微观材料单元都遵守的相互作用长度，不依赖身体大小、细胞身份或分裂目的。

### 21.6 继承不复制 parent state

设分裂前连通分量为 `C`，断裂后成为 `C1` 与 `C2`，且

```text
C1 union C2 = C,
C1 intersection C2 = empty.
```

每个材料单元自己的 `e_i, theta_i` 以及仍在各自局部邻域内的结构状态都保持原值。因此广延量自动分解：

```text
M(C) = M(C1) + M(C2),
E_local(C) = E_local(C1) + E_local(C2) + 已结算的跨cut能量/耗散.
```

任何局部慢变量、神经状态、发育痕迹都随材料单元自然落入一侧。不存在：

```text
child1.state = copy(parent.state)
child2.state = copy(parent.state)
```

这给出了真正的空间继承，也自然允许两个子体因为分裂前左右两侧历史不同而不完全相同。

### 21.7 微观总账

闭合世界的最小机械/化学总量写成

```text
E_total
  = sum_i e_i
    + sum_{i<j} U_b(r_ij)
    + sum_active Psi_a
    + D.
```

`U_b` 允许为负，因为零点在完全分离态；只有总量差有物理意义。普通 cohesive 内力成对出现，ActiveBond 已有逐点功率恒等式。若无外部输入，则所有内部机械功相消后只把自由资源/势能转入其他储能或 `D`：

```text
dE_total/dt = 0.
```

若环境开放，则只在右侧加入真实边界资源/机械通量，禁止按“细胞数量”注入。

材料质量则独立严格守恒：

```text
M_total = N_mat m0 = const
```

（开放世界另记真实材料边界通量）。这比把化学自由能直接解释成新质量更清楚，也消除了未来 canonical 对 `VolumeLedger` 的依赖。

### 21.8 表示层定理

在上述定义下：

```text
1. 微观状态空间维数固定；
2. 个体数不是状态变量，而是隐式局部相互作用图的连通分量数；
3. 自由材料并入连通分量就是增长，总材料不变；
4. 有限程普通键失连可以让一个分量自然变两个；
5. 分裂不复制状态，局部状态按粒子集合自动继承；
6. 结合/断裂的势能和主动功都有同一本机械/化学账；
7. 动力学从不读取 connected-component id，因此不存在隐藏的 cell-level controller.
```

判定：**空间身体表示理论通过。允许实现固定数量数字物质单元 + 隐式 finite-range pair potential + 只读连通分量诊断；仍禁止任何 `Cell` 类、`split()`、颈部检测、按连通分量施加动力学。**

## 22. 空间主动结构从零出生：当前理论门

### 22.1 直接把 ActiveBond 挂到空间 pair：解析淘汰

`ActiveBond` 是“一单位已经存在的主动材料”的本构原语，不是结构出生机制。其自由能为

```text
Psi_a(r,q)
  = (k_a/2)(r-r0+ell_a q)^2
    + (alpha_q/2)q^2
    + (beta_q/4)q^4.
```

即使 `q=0`，仍有

```text
partial_r Psi_a(r,0) = k_a(r-r0).
```

所以只要该 ActiveBond 被“放在某个 pair 上”，它在未激活时也已经是一根真实机械弹簧。由此两种省事实现全部不合法：

```text
1. 给所有邻接 pair 预置 ActiveBond：等价于预先造好完整主动骨架，只等 q 开机；违反 3B 的 s=0 真结构出生。
2. 运行时只给选中的 pair 创建 ActiveBond：重新引入 create-bond 事件，结构拓扑由外部程序决定。
```

该结论由自由能公式直接得到，不运行实验确认。

### 22.2 直接保存跨 pair 的持久结构量也有继承问题

即使引入连续 `s_ij>=0` 并让主动能乘 `s_ij`，若 `s_ij` 是一个跨两材料单元共享的持久状态，则当两个材料单元最终落入不同连通分量时会出现二选一：

```text
保留 s_ij：两个已经分离的个体仍共享一条隐藏状态，违反局部继承；
清除 s_ij：需要在“分离事件”上显式重置，重新出现拓扑触发器。
```

用有限作用程把该状态的“力”乘到0也不能消除隐藏记忆：pair 重新接近后仍能读到旧 `s_ij`。因此**跨 pair 的持久共享状态不能作为 canonical 的结构记忆本体**，除非能进一步从局部材料运输证明其状态在失去接触前已连续转移回各自端点；目前没有该证明。

### 22.3 因此结构记忆必须属于材料单元本身

空间 canonical 的主动结构慢变量必须随材料单元局部携带，这样身体增长、分裂和继承时不需要复制/重置跨个体状态。可以采用张量、局部取向分布或等价的固定维数内部坐标；具体参数化尚未选定，但必须满足以下不变量：

```text
1. 每个材料单元携带固定维数结构状态 S_i；全局状态维数从世界建立时固定。
2. S_i=0 时，对所有邻居的主动机械力、主动储能、主动耗能严格为0。
3. S_i 可由临时局部 probe 从0测试；probe 不永久改身体，撤回后账本闭合。
4. 方向/形态选择只能来自 3B 已通过的有限寿命因果 credit，即真实未来净资源后果；不能按“颈部/赤道/分裂方向”写规则。
5. 持久结构固化必须从本地 e 支付；解体必须把可回收部分还给本地 e 或明确进入 D。
6. 主动力只能通过当前局部材料接触施加，且 pair force 必须反对称；connected-component id 永远不可读。
7. 分裂后每个 S_i 原地跟随其材料单元进入某个子分量，继承自动成立。
```

### 22.4 3B 空间化所需的唯一因果对象

3B 已经证明“从0出生”不能靠一阶 signed noise，而要靠临时结构变化本身的中心化量。空间版本必须保持同一数学对象：

```text
temporary local probe P_i
zeta_i = Delta S_i - E[Delta S_i | current local state]
```

在 probe 后让真实局部力学/资源流运行，再用未来局部净资源后果 `r_i^future` 更新有限寿命统计：

```text
tau_A N_dot_i = -N_i + <zeta_i, r_i^future>
tau_A V_dot_i = -V_i + ||zeta_i||^2
Ahat_i = N_i / V_i.
```

这里只写抽象内积；在结构状态的具体参数化没定之前，禁止提前写矩阵/方向更新公式。全历史累计 estimator 已在 3B 解析淘汰，空间结构不得复活。

### 22.5 当前未过的唯一问题

还需要找到一个**材料单元局部、固定维数、可从严格0出生、能表达方向而不预置功能槽位**的结构状态参数化，并证明：

```text
S=0 -> 主动力严格0；
临时probe可从0给出可识别因果响应；
固化/解体逐笔资源守恒；
局部结构产生的pair力严格反对称；
分裂后无跨分量幽灵状态；
同一结构原语同时可用于普通形态维持/搬运/收缩，不是division-only模块。
```

在这六条闭合前，**禁止把 `ActiveBond` 接入 `MaterialWorld`，禁止形态实验，禁止分裂实验。**

## 23. 空间主动结构的 canonical 参数化：材料单元局部结构张量

### 23.1 选择 `S_i in Sym_+(d)`，不是方向槽位

每个材料单元 `i` 携带一个对称半正定张量

```text
S_i in Sym_+(d).
```

物理含义：`tr(S_i)` 是该材料单元持有的主动结构量，特征向量/特征值只描述这些结构在物理空间中的取向与强度。没有“肌肉槽”“分裂槽”“轴向槽”。在任意刚体旋转 `R` 下必须协变：

```text
x_i -> R x_i,
S_i -> R S_i R^T.
```

下面所有律只使用 `r_ij`、`n_ij^T S_i n_ij`、`tr(S_i)` 和谱正/负部分，因此旋转后得到的只是同一物理状态的坐标变换。张量分量是空间坐标，不是手写功能身份。

结构库存记为

```text
E_struct,i = kappa_s tr(S_i),
kappa_s > 0.
```

所以 `S_i=0` 真正表示该单元没有这种主动结构；不存在负结构量。

### 23.2 当前接触上的主动作用：没有 pair 持久状态

令

```text
r_ij = |x_j-x_i|,
n_ij = (x_j-x_i)/r_ij.
```

取一个所有材料都相同的光滑有限程接触核

```text
w(r) = [1-(r/r_c)^2]^2,   0 < r < r_c,
w(r) = 0,                 r >= r_c.
```

它在 `r_c` 处函数值和一阶导数都为0；`r_c` 仍只是普通材料微观作用程，不读取身体/细胞身份。

资源可用率沿用已通过的无阈值形式

```text
phi(e) = e/(e+e_h),
phi(0)=0.
```

临时 probe 存在时定义有效结构

```text
T_i = S_i + P_i,
P_i >= 0,
```

平时 `P_i=0`。材料单元 `i` 在当前接触 `(i,j)` 上可提供的收缩力幅值为

```text
f_{i|j}
  = alpha_a phi(e_i) w(r_ij)
    [n_ij^T T_i n_ij],
alpha_a > 0.
```

pair 的总主动力定义为

```text
F^a_{i<-j} = (f_{i|j}+f_{j|i}) n_ij,
F^a_{j<-i} = -F^a_{i<-j}.
```

因此：

```text
S_i=S_j=P_i=P_j=0 -> F^a_ij = 0;
e_i=e_j=0         -> F^a_ij = 0;
F^a_{i<-j}+F^a_{j<-i}=0 exactly.
```

这里没有 ActiveBond 对象，也没有任何跨 pair 的慢变量。`S_i` 只是在当前真实接触上把局部化学资源转成机械牵引；pair 分开后作用核自动为0，但 `S_i` 仍跟随材料单元自身。

### 23.3 主动力的机械功必须逐点由资源支付

位置采用当前已经通过的过阻尼材料力学：

```text
gamma v_i = F^b_i + F^a_i,
F^b_i = -partial_{x_i} U_b,
gamma > 0.
```

对唯一 pair `(i,j)` 定义

```text
r_dot_ij = n_ij . (v_j-v_i).
```

contractile pair 在 `r_dot_ij<0` 时对材料做正机械功。把这笔功按两个端点真实贡献拆回各自资源：

```text
e_dot_i^work = sum_j f_{i|j} r_dot_ij.
```

于是对每个 pair

```text
e_dot_i^work + e_dot_j^work
  = (f_{i|j}+f_{j|i}) r_dot_ij
  = -P^a_ij.
```

同时保留主动结构的持续维持成本，而不是只在运动时付钱：

```text
m_i = c_a phi(e_i) tr(T_i) >= 0,
e_dot_i^maint = -m_i,
D_dot^maint   = sum_i m_i.
```

由过阻尼力平衡

```text
U_dot_b + gamma sum_i |v_i|^2 = P_a,
```

再加上 `sum e_dot^work=-P_a`，得到机械段精确总账

```text
d/dt [ U_b + sum_i e_i + D ] = 0,

D_dot
  = gamma sum_i |v_i|^2
    + sum_i m_i >= 0,
```

这里的 `e_i` 还未包含结构库存交易；下一节加入后总账仍逐项相消。

重要：主动 pair 力不是保守势能，不能免费维持。它是局部 transducer；实际机械功从 `e_i` 扣，静态张力另由 `m_i` 支付。这样避免了上一轮“只交维护费却无限做机械功”的错误。

### 23.4 临时 probe：正结构也能从严格0识别所有方向

probe 也必须属于材料单元，不能创建 pair 状态。对单元 `i` 随机取

```text
v ~ uniform(S^(d-1)),
p ~ Uniform(0,a_i),
P_i = p v v^T.
```

`P_i` 是真实的临时 rank-1 结构，所以始终半正定。probe 最大幅度由当前资源平滑决定：

```text
a_i(e_i)
  = a_p e_i / (e_i + kappa_s a_p).
```

于是对 `e_i>0`

```text
kappa_s a_i < e_i.
```

因为 `tr(P_i)=p<=a_i`，probe 延伸交易

```text
e_i -> e_i - kappa_s p,
P_i : 0 -> p v v^T
```

永远不会透支。撤回时做完全相反的交易

```text
P_i -> 0,
e_i -> e_i + kappa_s p.
```

所以纯延伸/撤回严格保持

```text
e_i + kappa_s tr(P_i) = const.
```

probe 存在期间产生的真实机械功和维持费仍按 §23.3 支付，因此探索不是免费能量源。

现在证明这种“只能增加正结构”的 probe 仍能识别任意对称方向。条件均值为

```text
E[P_i | local state]
  = (a_i/(2d)) I.
```

定义中心化物理扰动

```text
zeta_i = P_i - (a_i/(2d)) I.
```

任取非零对称矩阵 `H`，写成

```text
H = mu I + H_0,
tr(H_0)=0.
```

利用球面四阶矩和 `p` 与 `v` 独立，有精确式

```text
E[(H:zeta_i)^2]
  = (a_i^2/12) mu^2
    + [2 a_i^2/(3 d(d+2))] ||H_0||_F^2
  > 0
```

对所有 `H != 0` 成立。因此 probe covariance 在整个 `Sym(d)` 上正定：没有任何方向槽是不可识别的。

设 probe 完整撤回后的未来真实净资源后果满足局部展开

```text
R_i(P_i)
  = R_i(0) + G_i:P_i + O(||P_i||^2),
```

其中 `G_i` 就是当前局部结构的真实边际资源张量。令

```text
u = p/a_i,
zeta_tilde = u v v^T - I/(2d).
```

其条件 covariance 算子 `C_0` 与状态、方向均无关，且

```text
C_0(H_0)   = [2/(3d(d+2))] H_0,
C_0(mu I)  = [1/(12d)] mu I.
```

因此单次无偏到一阶的局部因果样本可以写成

```text
Y_i
  = (1/a_i) C_0^{-1}[ zeta_tilde R_i ],
```

并有

```text
E[Y_i | local state]
  = G_i + O(a_i).
```

有限 probe 的偏差仍是一阶 `O(a_i)`，与 3B 已经验证过的有限单向 probe 偏差同源；不是新的经验假设。

长期 credit 继续使用有限寿命局部 trace：

```text
tau_A Ghat_dot_i = Y_i - Ghat_i.
```

禁止恢复 all-history 累计。

### 23.5 持久固化：PSD 锥上的真正约束流，不做事后 clip

`Ghat_i` 是对称边际资源张量。谱分解写成

```text
Ghat_i = G_{i,+} - G_{i,-},
G_{i,+} >= 0,
G_{i,-} >= 0,
G_{i,+} G_{i,-}=0.
```

增加结构需要自由资源，去掉已有结构不需要先付自由资源。因此定义未约束的局部请求速率

```text
B_i
  = M_+ phi(e_i) G_{i,+}
    - M_- G_{i,-},
M_+, M_- > 0.
```

结构不能为负不是数值 clip，而是物理状态空间 `K=Sym_+(d)`。实际连续动力学定义为该闭凸锥上的 projected dynamical system：

```text
S_dot_i = Pi_{T_K(S_i)}(B_i),
```

等价于局部最大耗散/最小改动变分式

```text
S_dot_i
  = argmax_{V in T_K(S_i)}
      [ B_i:V - (1/2)||V||_F^2 ].
```

因此这不是“先算坏了再 clamp 回去”，而是从一开始就只允许真实结构空间中的切向速度。

三个边界性质立即得到：

```text
S_i = 0:
  S_dot_i = M_+ phi(e_i) G_{i,+} >= 0.
  只要存在正边际方向且 e_i>0，就能从严格0出生。

Ghat_i = 0:
  S_dot_i = 0.
  中性结构没有永久随机游走。

Ghat_i < 0 on an existing structural direction:
  该方向以有限负速率回缩；到 PSD 边界后切锥自动阻止“负结构”。
```

在 `d=1` 时这正是标量非负结构的约束流：负边际使 `s` 线性降到0，而不是指数尾巴永远留下幽灵结构。

### 23.6 固化/解体逐笔守恒与 e>=0

持久结构库存交易定义为

```text
e_dot_i^struct = -kappa_s tr(S_dot_i).
```

于是恒等地

```text
d/dt [e_i + kappa_s tr(S_i)]_struct = 0.
```

资源边界也不需要 clip。若 `e_i=0`，则 `phi(e_i)=0`，所以

```text
B_i = -M_- G_{i,-} <= 0.
```

在 `S_i` 的值域/零空间分块中，PSD 锥切空间只会删除零空间里的非法负分量；因此

```text
tr[Pi_{T_K(S_i)}(B_i)] <= 0.
```

故

```text
e_i=0 -> e_dot_i^struct >= 0.
```

再结合 §23.3 的 `phi(0)=0`：主动做功项与维持项在 `e=0` 都为0；§23.4 的 probe 幅度也在 `e=0` 为0。于是完整结构子系统的 `e_i>=0` 是正向不变集。

### 23.7 总账

在 probe 存在时，把它也作为临时结构库存记入总账：

```text
E_total
  = U_b
    + sum_i [ e_i
              + kappa_s tr(S_i)
              + kappa_s tr(P_i) ]
    + D.
```

机械段：§23.3 给出主动力功与资源功逐 pair 抵消，drag/maintenance 进入 `D`。

probe 延伸/撤回：§23.4 给出 `e <-> kappa_s tr(P)` 原子交易。

持久结构改变：§23.6 给出 `e <-> kappa_s tr(S)` 原子交易。

因此闭合世界中

```text
dE_total/dt = 0
```

是交易结构本身的恒等式，不依赖实验漂移来“证明”。

### 23.8 分裂继承没有幽灵状态

每个持久变量

```text
S_i, Ghat_i, e_i
```

都属于材料单元 `i`。probe `P_i` 也是该单元自己的临时变量。没有 `s_ij`、没有 ActiveBond id、没有“父细胞状态”。

若普通 cohesive interaction graph 后来从一个分量变成两个，所有这些变量只随自己的材料单元落到一侧。不存在需要在拓扑变化事件上清零/复制的跨分量状态，因此 §22.2 的幽灵继承问题被结构上消除。

### 23.9 不是 division-only：粗粒化就是普通局部 active stress

该结构律只读取当前局部接触、资源和 `S_i`，完全不知道颈部、赤道、身体大小或连通分量编号。

在局部邻居方向近似各向同性的粗粒化极限，利用

```text
< n_a n_b n_c n_d >
 = (delta_ab delta_cd
    + delta_ac delta_bd
    + delta_ad delta_bc)
   / [d(d+2)],
```

有

```text
< (n^T S_i n) n n >
  = [ tr(S_i) I + 2 S_i ] / [d(d+2)].
```

所以宏观主动应力只是

```text
sigma_i^a
  proportional to
  -phi(e_i) [ tr(S_i) I + 2 S_i ],
```

负号表示 contractile。`S_i ~ I` 给各向同性收缩；rank-1 `S_i` 给纤维式定向牵引；空间中不同 `S_i` 排列可以产生压缩、拉拽、形态维持、局部搬运和未来可能的收缩环。没有任何一项只在“分裂”时启用。

### 23.10 六条硬门判定

```text
1. 零态无力：通过。
   S=P=0 -> 所有主动 pair 力、主动维持成本均严格0。

2. zero-birth probe：通过。
   P=p vv^T >=0；中心化 covariance 在 Sym(d) 上严格正定；G 可从0识别，有限 probe 偏差 O(a)。

3. 固化/解体守恒：通过。
   e_dot_struct=-kappa_s tr(S_dot)；probe 也用同一库存交易；e>=0 正向不变。

4. pair 力反对称：通过。
   当前接触上 F_ij=-F_ji，主动机械功逐 endpoint 从资源支付。

5. 无幽灵继承：通过。
   所有慢状态均属于材料单元，不存在跨 pair 持久变量。

6. 非 division-only：通过。
   粗粒化得到普通 contractile active stress；方程不读取颈部/细胞/拓扑身份。
```

判定：**空间主动结构状态参数化理论通过。允许实现材料单元局部 `S_i/P_i/Ghat_i`、局部 active pair transducer、probe 原子库存交易和 PSD 锥 projected structure flow；只允许做公式/守恒/旋转协变/零态/继承级验收。理论仍未证明这些局部结构会在完整身体中自发形成分裂环，因此禁止形态/分裂实验。**

## 24. 空间资源输运：从公共钱包改成真实局部竞争

### 24.1 为什么旧全局 `E` 不能接入空间身体

早期 `MetabolicLedger` 的标量环境资源 `E(t)` 只用于证明资源账可以闭合。进入空间身体以后继续使用单个 `E` 会让任意两个相距很远的材料单元瞬时从同一个钱包取资源；它不能表达扩散距离、局部耗竭、遮挡或捕获竞争。

因此空间 canonical 中：

```text
旧全局 E：只保留为早期守恒证明，不接入 MaterialWorld。
新环境：固定数量、固定位置的空间资源节点。
```

### 24.2 固定环境图与状态

设固定环境节点 `a=1..N_env`，位置 `y_a`、控制体积 `V_a>0`，节点储存的可用资源量为

```text
C_a >= 0,
c_a = C_a / V_a.
```

材料单元 `i=1..N_mat` 的自由资源量仍为

```text
e_i >= 0,
u_i = e_i / V_m,
```

其中 `V_m>0` 是单个数字物质单元的固定微观体积尺度。`C_a` 和 `e_i` 都是资源量；只有 `c_a,u_i` 是浓度，因此不存在以前“环境浓度直接减细胞库存”的量纲错误。

环境图边的对称导通率记为

```text
G_ab = G_ba >= 0.
```

局部性不是调用者约定，而是 canonical 约束。给定固定微观扩散长度 `ell_env>0`，必须有

```text
|y_a-y_b| >= ell_env -> G_ab = 0.
```

因此环境图不能通过一个稠密 `G` 偷偷恢复远距离公共钱包；实现必须拒绝超出 `ell_env` 的非零导通边。

环境扩散通量定义成

```text
J_env(a->b) = G_ab (c_a-c_b)
            = -J_env(b->a).
```

这是一笔纯局部反对称交易。

### 24.3 环境与移动材料之间也是局部浓度差交易

令 `W_x(r)>=0` 是所有材料共同使用的光滑有限程交换核；其支撑尺度只是微观输运长度，不读取细胞身份。环境节点 `a` 与材料单元 `i` 的被动交换定义为

```text
J_x(a->i)
  = P_x V_a W_x(|x_i-y_a|) (c_a-u_i),
P_x > 0.
```

`V_a` 是环境积分的控制体积权重，不是可省略的数值系数。连续极限对应

```text
J_i = P_x integral W_x(|x_i-y|)[c(y)-u_i] dy.
```

如果离散式漏掉 `V_a`，把同一物理区域细分成更多环境节点会凭空增加总交换导通率，等价于数值网格复制资源通道。加入 `V_a` 后，保持浓度不变的网格细化只是同一空间积分的 Riemann 逼近，不改变物理摄取能力。

正值表示环境向材料输运，负值表示材料向环境回流。交易逐笔写成

```text
C_dot_a += -J_x(a->i),
e_dot_i += +J_x(a->i).
```

所以无论材料怎样移动、邻居集合怎样变化，交换本身永远严格守恒。

### 24.4 身体内部资源输运同样不读“身体编号”

当前相互作用范围内的两个材料单元用同一个局部核 `W_m(r)>=0` 交换资源：

```text
J_m(i->j)
  = P_m W_m(r_ij) (u_i-u_j)
  = -J_m(j->i).
```

这只是材料内部的被动资源扩散。程序不先判断 `i,j` 是否“属于同一细胞”；若距离超出局部支撑，`W_m=0`，交易自然消失。

### 24.5 有限源与真实未捕获损失

保留一个有限源库存

```text
S_env >= 0.
```

固定环境入口权重 `sigma_a>=0, sum sigma_a=1`，源向环境的局部注入为

```text
I_a = k_src sigma_a S_env,
S_dot_env = -sum_a I_a.
```

环境还必须允许未被生命捕获的资源真实离开可用池。固定出口权重 `ell_a>=0`，定义

```text
L_a = k_loss ell_a C_a,
D_dot_out = sum_a L_a.
```

`D_out` 是已经流出/失效的资源池，不再返回。它不是惩罚项，而是真实环境出口。

于是环境节点方程为

```text
C_dot_a
  = sum_b J_env(b->a)
    + I_a - L_a
    - sum_i J_x(a->i).
```

材料自由资源的纯输运部分为

```text
e_dot_i|transport
  = sum_a J_x(a->i)
    + sum_j J_m(j->i).
```

主动机械功、结构维持、神经活动、可塑性等已通过的本地成本再作为真正的 `e_i` 交易叠加；不能混进扩散通量伪装成 transport。

### 24.6 运输账严格守恒

环境扩散边和材料内部扩散边都成对反对称；环境-材料交换也逐笔一减一加；源注入从 `S_env` 真扣；出口损失进入 `D_out`。因此仅看输运子系统：

```text
d/dt [ S_env + sum_a C_a + sum_i e_i + D_out ] = 0
```

是代数恒等式。

接上 §23 的结构库存与机械账以后，闭合世界完整资源/机械总账可写成

```text
E_total
  = S_env
    + sum_a C_a
    + sum_i [e_i
             + kappa_s tr(S_i)
             + kappa_s tr(P_i)]
    + U_b
    + D_out
    + D_internal.
```

其中 `D_internal` 收集 drag、主动结构维持和其他已定义不可逆成本。每个子交易都已分别闭合，因此

```text
dE_total/dt = 0
```

不需要靠数值误差“证明”。

### 24.7 非负性是方程边界性质，不需要 clip

逐个检查边界。

源库存：

```text
S_env=0 -> I_a=0 -> S_dot_env=0.
```

环境节点若 `C_a=0`，则 `c_a=0`。此时：

```text
sum_b J_env(b->a) >= 0,
I_a >= 0,
L_a = 0,
-J_x(a->i) = P_x W_x u_i >= 0.
```

所以

```text
C_a=0 -> C_dot_a >= 0.
```

材料单元若 `e_i=0`，则 `u_i=0`。纯输运给

```text
sum_a J_x(a->i) >= 0,
sum_j J_m(j->i) >= 0.
```

同时 §23 已证明：`phi(0)=0` 使主动做功/维持不再从该端点扣资源；结构增长停止，结构解体只会返还资源；probe 幅度也为0。因此完整系统满足

```text
e_i=0 -> e_dot_i >= 0.
```

所以 `S_env,C_a,e_i>=0` 全部是正向不变集。

### 24.8 为什么 `loss` 是形态选择所必需，而不是人为奖励

以前已经解析证明：若环境只有固定总输入、没有任何未捕获出口，长期稳态必有

```text
J_life = Q_in,
```

于是形态只能重新分配资源，不能增加总捕获；分裂/增表面积没有真正的资源优势。

现在用最小一节点极限可以精确看到 `loss` 的作用。设某时间窗源注入近似常数 `I`，内部浓度足够低。对一个环境控制体积，所有当前材料接触对该节点资源量 `C` 的总一阶捕获率记为 `K>=0`。由上节正确的体积加权交换，若各接触核值为 `W_i`，则

```text
K = P_x sum_i W_i,
```

控制体积 `V_a` 在 `C=V_a c` 中正好抵消，因此 `K` 不依赖该节点代表的体积大小。环境节点满足

```text
C_dot = I - (lambda + K) C,
```

其中 `lambda>0` 是真实流失率。稳态：

```text
C* = I/(lambda+K),
J_capture(K) = K C*
             = I K/(lambda+K),
J_loss(K) = I lambda/(lambda+K).
```

因此

```text
dJ_capture/dK = I lambda/(lambda+K)^2 > 0,
0 <= J_capture < I,
lim_{K->infinity} J_capture = I.
```

结论：增加真实接触/改善输运只能提高“资源在流失前被捕获的比例”，但永远不能复制一个新的 `I`；所以不会重现“每个碎片都拥有自己的 c_infinity”导致的无限资源漏洞。

更重要的是令 `lambda=0`：

```text
J_capture = I
```

与 `K` 无关，精确退回旧的“无出口则形态无总捕获优势”定理。这说明 `loss` 不是为分裂加的奖励，而是让空间捕获竞争在物理上有意义的必要环境边界条件。

### 24.9 结构 credit 的真实局部观测量：必须保留内部运输

第一次空间实现曾把材料内部扩散 `J_m` 从单元 credit 中完全排除，理由是“它只重新分配资源”。这个做法解析上不完整：若某个结构的真实功能是把别处已经捕获的资源运输到本地，那么外部捕获发生在 `j`、内部扩散把收益送到 `i`；若 `i` 的 credit 永远看不到 `J_m(j->i)`，这种运输结构原则上无法被本地因果学习选中。这与“同一通用结构原语可承担内部运输”矛盾。

正确对象不是“外部捕获率”，而是材料单元自身的**实际运营自由资源率**，只剔除可逆结构库存本金：

```text
r_i^op
  = sum_a J_x(a->i)
    + sum_j J_m(j->i)
    + e_dot_i^active_work
    - m_i^structure
    - C_i^neural
    - C_i^plasticity
    - ... other irreversible local operating costs.
```

约定：

```text
e <-> kappa_s tr(P/S) 不进入 r_i^op，因为它只是可逆库存本金；
J_m 必须进入，因为对本地单元它是真实获得/失去的可用资源；
真实主动机械功进入，因为它确实花/回收化学自由能；
真实维持/学习成本进入，因为它们确实消耗可用资源。
```

这不会把内部搬运伪造成全局新增资源，因为反对称性保证

```text
sum_i sum_j J_m(j->i) = 0.
```

因此全体材料求和自动得到

```text
sum_i r_i^op
  = total environment capture
    + total active-work resource exchange
    - total irreversible local costs,
```

内部搬运严格消失。也就是说：**局部 credit 能看见运输价值，整体资源账仍绝不把运输算成资源创造。** 不需要 component id 或身体级 reward。

一次临时 probe 的因果结果定义成

```text
R_i^future = integral_window r_i^op(t) dt,
```

probe 在窗口末已完全撤回。于是 §23 的 `G_i = partial R_i^future / partial S_i` 来自该材料单元真实得到/失去的可用资源；跨邻居收益只能通过真实 `J_m` 传播，不能通过外部奖励信号瞬移。

### 24.10 本门判定

```text
固定维数空间环境：通过；
环境扩散局部守恒：通过；
环境<->材料浓度差交易：通过；
材料内部扩散：通过；
有限源/真实出口总账：通过；
S_env,C_a,e_i 非负性：通过；
无公共钱包：通过；
有 loss 时形态可提高有限捕获比例、无 loss 时优势严格消失：解析通过；
空间结构 credit 的真实运营资源观测量：定义闭合；内部运输局部保留、全局严格相消。
```

判定：**空间资源输运理论通过。允许实现固定 `SpatialResourceField`、局部环境扩散、环境-材料交换、材料内部资源扩散、source/outflow 原子账和 `r_i^op` 观测；只做守恒/非负边界/局部性/解析一节点捕获公式级验收。仍禁止形态、分裂和训练实验。**

## 25. 从真实微观方程到结构自组织：一阶因果响应门

### 25.1 先审材料客观性：静态旋转协变还不够

§23 已验证：若把位置与 `S_i` 同时做固定旋转 `R`，主动力随之旋转。这只证明“换坐标不改变公式”。但一个真正随材料携带的取向张量还必须满足：身体在时间中发生刚体转动时，结构方向也跟随材料转动。

对当前局部邻域定义

```text
d_ij = x_j-x_i,
Delta v_ij = v_j-v_i,
```

并用任一固定、各向同性、有限程权重 `w_o(r)>=0` 构造局部最小二乘速度梯度：

```text
M_i = sum_j w_o(r_ij) d_ij d_ij^T,
N_i = sum_j w_o(r_ij) Delta v_ij d_ij^T,
L_i = N_i M_i^+,
Omega_i = (L_i-L_i^T)/2.
```

`M_i^+` 是 Moore-Penrose 伪逆，不是物理阈值。若局部邻域张成整个 `d` 维空间，则在叠加刚体运动

```text
x' = Q(t)x+c(t)
```

下有

```text
L'_i = Q L_i Q^T + Q_dot Q^T,
Omega'_i = Q Omega_i Q^T + Q_dot Q^T.
```

因此结构的客观运输必须写成

```text
S_dot_i
  = Omega_i S_i - S_i Omega_i
    + V_i^struct,
```

其中 `V_i^struct` 才是 §23.5 的真正结构增减流。纯刚体转动时 `V_i^struct=0`，解为

```text
S_i(t)=Q(t)S_i(0)Q(t)^T.
```

同一个 corotation 也必须作用于活动中的 `P_i`、有限记忆 `Ghat_i` 和等待归因的 probe descriptor。交换子满足

```text
tr(Omega S-S Omega)=0,
```

且纯旋转不改变特征值，所以不改变 PSD 性和结构库存 `kappa_s tr(S)`，不产生资源交易。

若 `M_i` 降秩，只能从当前邻域观测其张成子空间内的局部自旋；正交补方向在该瞬间也不参与任何当前 pair 力。进入真正非线性形态实验前必须实现这个客观运输；禁止让结构方向偷偷锚定世界坐标。

重要边界：本节下面只分析**机械静止的 `S=0` 基态**。此时 `Omega=0`；probe 引起的自旋是 `O(P)`，再乘 `P` 才影响结构方向，所以客观运输对 zero-birth 的一阶响应只贡献 `O(P^2)`。因此可以先完成一阶出生判定，再实现非线性 corotation；这不是忽略该问题。

### 25.2 真正的 probe 响应必须包含“库存本金占用”初始条件

把一次 probe 时间窗内的慢变量 `S,Ghat` 冻结，只看快状态

```text
z = (x, C, e, S_env),
```

`D_out/D_internal` 不反馈动力学，所以不必放进 `z`。把所有材料单元的 probe 对称张量向量化成参数 `p`。

真实 probe 不是“给力但不占资源”。开始时做原子库存交易

```text
e_i -> e_i-kappa_s tr(P_i).
```

所以相对无 probe 轨迹，一阶初值不是 0，而是

```text
delta z(0)=Q p,
```

其中 `Q` 只有材料自由资源 `e` 的行非零，并且只读取每个 `P_i` 的 trace。

probe 持有期间完整快系统写成

```text
z_dot = F(z,p),
r_i^op = h_i(z,p).
```

沿任意无 probe 基准轨迹 `z_0(t)` 线性化：

```text
delta z_dot = A(t) delta z + B(t) p,
A(t)=partial_z F|_0,
B(t)=partial_p F|_0,

delta r_i
  = c_i(t)^T delta z + d_i(t)^T p,
c_i=partial_z h_i|_0,
d_i=partial_p h_i|_0.
```

令状态转移矩阵 `Phi(t,s)` 满足

```text
partial_t Phi(t,s)=A(t)Phi(t,s),
Phi(s,s)=I.
```

则精确一阶响应为

```text
delta z(t)
  = Phi(t,0)Qp
    + integral_0^t Phi(t,s)B(s)p ds.
```

probe 窗口的真实因果结果

```text
R_i(T)=integral_0^T r_i^op(t)dt
```

对 `p` 的一阶梯度因此是

```text
g_i(T)
 = integral_0^T d_i(t)dt
   + Q^T integral_0^T Phi(t,0)^T c_i(t)dt
   + integral_0^T integral_0^t
       B(s)^T Phi(t,s)^T c_i(t) ds dt.
```

把 `g_i` 对应单元自身 `P_i` 的 block 重新 reshape 成对称矩阵，就是 §23 estimator 在无限样本/零 probe 极限下应该恢复的真实 `G_i(T)`。这条式子直接来自当前微观 ODE，没有 task loss、fitness 或分裂目标。

### 25.3 静止定常基态的闭式

若在一个固定接触拓扑内部取机械/资源定常基态，使 `A,B,c_i,d_i` 在窗口内常数，则

```text
K_T = integral_0^T exp(A t) dt,
H_T = integral_0^T (T-u) exp(Au) du,
```

并有

```text
g_i(T)
  = T d_i
    + Q^T K_T^T c_i
    + B^T H_T^T c_i.
```

若 `A` 可逆：

```text
K_T = A^-1 [exp(AT)-I],
H_T = A^-2 [exp(AT)-I-AT].
```

不可逆/有守恒零模时继续用积分定义，不允许为了套逆矩阵给 `A` 加正则项。

这给出一个严格 gate：对具体离散身体/环境，不需要跑长期自组织，就能从当前 ODE 的 Jacobian 直接算出 zero-birth 的一阶真实边际结构张量。

### 25.4 短时间阶数定理：方向收益不可能瞬时出现

在机械静止基态 `v=0`，对一个 infinitesimal probe：

```text
1. 主动 pair force = O(P);
2. 它产生的速度 = O(P);
3. 位置改变 = O(P t);
4. 由位置改变引起的环境捕获/内部输运改变 = O(P t);
5. 时间积分后的几何/输运收益 = O(P T^2).
```

主动机械功本身是 `force * velocity = O(P^2)`，所以在静止基态没有一阶直接项。

但是有两个 `O(PT)` 的直接效应：

```text
A. 维持成本：-c_a phi(e_i) tr(P_i);
B. probe 本金占用降低自由 e_i，从而立刻改变所有依赖 u_i=e_i/V_m 的局部交换通量。
```

在均匀浓度附近，本金占用对本地运营资源率的一阶恢复系数包含正确的空间积分权重：

```text
(kappa_s/V_m)
[ P_x sum_a V_a W_ai
  + P_m sum_j W_ij ].
```

二者都只依赖 `tr(P_i)`，因此在结构张量空间中都是**各向同性的一阶项**。于是

```text
G_i(T)
  = T g_iso,i I
    + O(T^2) directional terms
```

在机械静止、当前环境/邻域不直接读取 probe 方向的前提下成立。

结论：任意短 probe 窗口只能看到结构库存/维持的各向同性收益或成本；靠真实形变改变资源后果的方向选择至少需要一个有限因果传播时间。把 probe window 调到极短再要求“立刻学会方向”在理论上不可能。

注意：本金占用导致更低内部自由浓度，从而提高被动摄取，是真实物理后果，不允许从 credit 中手工减掉；若它导致各向同性结构作为资源缓冲库被选择，那是模型真实预测，必须由维护/其他代谢后果自己平衡，不能加反作弊惩罚。

### 25.5 各向同性 bulk 定理：一阶不可能凭空选分裂方向

设某材料单元及其因果窗口内的局部身体/环境统计在旋转群下完全不变，且 `S=0`。对任意旋转 `R`，物理等价性要求

```text
R_i(P)=R_i(R P R^T).
```

在 `P=0` 求导：

```text
G_i = R G_i R^T
```

对所有旋转 `R` 成立。唯一满足该条件的对称二阶张量是

```text
G_i = g_i I.
```

因此：

```text
traceless directional credit = 0
```

在完美各向同性 bulk 的一阶理论中是严格结论。

所以真正方向结构只能来自：

```text
真实有限身体边界；
真实资源/source/outflow 空间梯度；
已有形状各向异性；
邻居已有结构；
或者二阶及以上的自发对称破缺。
```

随机 probe 本身不能被事后解释成“系统自己知道了赤道”；在对称环境中它的期望方向 credit 必须为0。

### 25.6 时间价值定理：不存在无时间尺度的“结构收益”

§24.9 定义的结构 credit 本质上是在问：临时结构存在以后，未来一段时间内本地真实运营资源 `r_i^op` 是否改善。此前把这个问题改成“probe 撤回后把全部因果尾巴积分到无穷”回答的是另一个问题：**临时借用一块结构并最终全部归还，整笔 pulse 的净积分是多少。** 该 closed-cycle 恒等式数学上成立，但不能替代持久结构的时间价值定义。

更根本的是：在非定常生命系统里，“结构有益还是有害”若没有时间权重，数学上本来就没有唯一答案。

令某一结构方向 `H` 的一阶运营资源响应率为

```text
k_H(t) = d/d epsilon r_i^op(t; S_i+epsilon H) |_{epsilon=0}.
```

任意局部因果评价都等价于某个未来权重核 `w(t)>=0`：

```text
V_w(H) = integral_0^infinity w(t) k_H(t) dt.
```

若 `k_H(t)` 随时间变号，则存在两个合法非负权重核给出相反的 `V_w(H)`。因此“不指定任何时间性状，却要求唯一判断结构值不值得长”在数学上不可能。

当前 D6 对称静止体已经给出一个具体反例，而不是抽象担忧：

```text
T -> 0:
  G_open(T)/T -> +4.1826509328221 I

长期稳定 operating-rate 极限:
  G_rate -> -0.0036199095022624 I.
```

同一结构方向短期为正、长期为负。连续性保证中间必有 break-even 时间。因此任意手选 `T=10/100/1000` 都会把一个**时间偏好**偷偷塞进结构学习；不能再把 probe window 当无害数值参数。

这也说明 `credit_tau` 不能被错误解释成“系统存在一个唯一自然松弛时间”。多模态机械/资源系统有多个本征时间，外加守恒/刚体零模；一般不存在唯一 `tau=1/|lambda|` 可从 Jacobian 中无歧义抽出。

### 25.7 根修：probe 寿命本身是局部材料性状，不是外部窗口

最小局部、Markov、无中央时钟的时间价值机制是：每个材料单元自己的临时 probe 是一个**亚稳态局部结构**，其寿命是独立的一阶随机反应：

```text
T_p ~ Exponential(rate = rho_p),
rho_p = 1/tau_p > 0.
```

`tau_p` 是数字材料的微观 probe 平均寿命。它与 `kappa_s`、active-force scale、mobility 一样属于材料性状；它不读取任务、身体大小、颈部或分裂状态。未来进入进化时允许它遗传/变异；当前 gate 禁止为了某个验收结果调它。

probe 存活期间：

```text
P_i 保持该次随机 rank-1 结构；
e_i 中对应 kappa_s tr(P_i) 库存持续被占用；
主动机械功与结构维持照常真实付费；
累计本地 r_i^op。
```

probe 自己发生死亡反应时：

```text
P_i -> 0,
e_i <- e_i + kappa_s tr(P_i),
```

即完全相反的库存交易。没有 `if time>T` 的中央调度，也没有全体材料同步开始/结束。

对任意给定 probe 初态，其随机寿命的生存函数是

```text
Pr(T_p > t) = exp(-t/tau_p).
```

所以一笔 probe 的期望累计真实后果自动等于

```text
E[ integral_0^T_p r_i^op(t) dt ]
  = integral_0^infinity exp(-t/tau_p) r_i^op(t) dt.
```

除以正数 `tau_p` 只改单位、不改结构边际的符号与特征方向。于是 canonical 时间权重不是人为矩形窗口，而是该临时结构自身的真实生存概率：

```text
w_p(t) = (1/tau_p) exp(-t/tau_p).
```

这不是“用 discount 修结果”；`w_p` 由一个明确可模拟的局部寿命反应产生，probe 真的会按同一 hazard 消失。

#### 25.7.1 定常线性基态的精确 resolvent

仍取

```text
delta z_dot = A delta z + B p,
delta z(0) = Qp,
delta r = C delta z + Dp,
```

并令

```text
rho = 1/tau_p,
R_rho = (rho I - A)^-1.
```

只要 `rho>0` 且快系统没有 `Re(lambda)>=rho` 的爆炸模，`R_rho` 就是普通真逆；守恒零模不需要正则化。对随机寿命平均、再除以 `tau_p` 后，精确结构边际为

```text
G_tau
  = D
    + C R_rho B
    + rho C R_rho Q.
```

三个项分别是：probe 的直接运营效应、probe 持续施加造成的状态后果、以及开始时真实库存占用 `Q` 的后果。任何一项都不能手工删掉。

两个极限严格连回前面的结果：

```text
tau_p -> 0:
  G_tau -> D + C Q
  （短时开窗极限）

tau_p -> infinity，稳定可观测子空间上:
  G_tau -> D - C A_s^-1 B
  （长期 operating-rate 极限）.
```

因此随机寿命理论不是另起炉灶，而是把此前互相冲突的“短窗正收益”和“长期负收益”放进同一条连续物理曲线。

#### 25.7.2 非定常有限源也有精确式，不需要假造稳态

沿真实无 probe 轨迹 `z_0(t)`，令

```text
w(t)=rho exp(-rho t),
Phi(t,s) 为 A(t) 的状态转移矩阵。
```

对每个本地输出，定义伴随量

```text
lambda(s)
  = integral_s^infinity
      w(t) Phi(t,s)^T c(t) dt.
```

则它满足

```text
-lambda_dot
  = A(t)^T lambda + w(t)c(t),
lambda(infinity)=0.
```

随机寿命平均的一阶边际精确为

```text
G_tau
  = integral_0^infinity w(t) D(t) dt
    + lambda(0)^T Q
    + integral_0^infinity lambda(t)^T B(t) dt.
```

因此有限 `S_env`、真实 source/outflow 和移动身体不要求伪造 stationary Poisson；时间权重来自 probe 自身寿命，非定常因果响应仍可严格定义。

### 25.8 因果寿命与估计器记忆必须严格分离

异步 probe 完成事件的间隔本身依赖局部资源状态，因为出生 hazard 是 `nu_probe phi(e_i)`。因此不能继续用

```text
beta_n = 1-exp(-Delta t_n/credit_tau)
```

作为每个样本的 EMA 增益：`Delta t_n` 与局部资源、进而与样本 `Y_n` 相关时，这会按事件间隔重新加权样本，改变被估计的 target。那等于在真实 `tau_p` 之外又偷偷加入第二套时间偏好。

canonical 异步估计器改成**每完成一笔 probe 使用固定有限事件增益**：

若单次 probe 样本 `Y_n` 在固定局部统计下满足

```text
E[Y_n] = G_tau,
```

任意固定 `0<beta_A<=1` 的有限记忆更新

```text
Ghat_{n+1}
  = (1-beta_A) Ghat_n + beta_A Y_n
```

都有

```text
E[Ghat_{n+1}] - G_tau
  = (1-beta_A)[E[Ghat_n]-G_tau].
```

所以唯一均值固定点始终是

```text
E[Ghat] = G_tau,
```

与 `beta_A` 无关。对独立同分布样本还有

```text
Var(Ghat)
  = beta_A/(2-beta_A) Var(Y),
```

说明固定有限事件增益只控制噪声/追踪速度，不改变 stationary target。全历史 `beta_n~1/n` 会重新产生已经淘汰的年龄病，因此必须保持有限非零增益。

结论：

```text
probe_mean_lifetime tau_p:
  是真实时间价值性状，会影响“短期/长期结构”选择，未来必须允许进化；禁止按测试调参。

credit memory/gain:
  是估计器有限记忆，只影响适应速度和方差；固定点不变。
```

因此实现中删除 `credit_tau` 与 `_credit_elapsed`；改为材料性状 `credit_gain=beta_A`。它不参与一笔 probe 的未来价值定义，也不读取事件间隔。

### 25.9 closed-cycle Poisson 只保留为诊断极限

此前实现的 `probe打开 -> 撤回 -> 全部尾巴` closed-cycle Poisson 恒等式本身没有数学错误。`reports/a124_linear_response_acceptance.json` 已验证：Poisson 残差 `6.66e-16`，矩阵指数 pulse 身份误差 `1.12e-13`。

但它回答的是“完整临时 pulse 最终归还以后总净积分”，不是 canonical 的随机寿命局部时间价值。它只允许作为：

```text
线性响应实现身份检查；
tau_p -> infinity 的 operating-rate 诊断；
证明不同时间尺度可能给出相反符号的反例。
```

禁止再把它单独当成 `S=0` 的唯一出生判据。

### 25.10 probe 必须逐材料单元异步：当前同步实现解析淘汰

当前 `LocalStructureField.begin_probe()` 一次给全部 `n_material` 同时生成 `P_i`，并且 `_active_probe` / `_pending_probe` 是全场唯一事务槽。这等价于存在一个中央时钟广播“现在所有材料一起探索”，违反 §23–24 的局部物理要求；源码即可判死，不需要实验。

canonical 必须改成每个材料单元独立的局部连续时间 Markov 反应：

```text
inactive i -> active probe i
  hazard = nu_probe * phi(e_i)

active probe i -> inactive i
  hazard = 1/tau_p.
```

`nu_probe>0` 是通用局部探索尝试率；`phi(0)=0` 自动保证零资源时不能凭空创建 probe。死亡 hazard 与 probe 方向/结果无关，因而不会用“表现不好就提前撤回”污染因果估计。

每个单元分别保存：

```text
active_i,
P_i,
probe descriptor_i,
accumulated operating surplus_i.
```

不存在全局 active flag、全局 pending slot 或同时 retraction。

### 25.11 zero-birth 的新唯一一阶判据

对给定材料性状 `tau_p`，§23 的单向随机 probe covariance 仍保持正定；随机寿命又与方向/幅度独立。因此 probe 死亡时用

```text
R_i = (1/tau_p) integral_0^T_p r_i^op(t) dt
```

代回 §23.4 的 covariance inverse，仍有

```text
E[Y_i | local state]
  = G_tau,i + O(probe_amp).
```

所以严格一阶出生判据为

```text
lambda_max(G_tau,i) > 0.
```

三种情况仍区分：

```text
G_tau negative definite:
  零结构稳定。

G_tau = gI, g>0:
  只允许各向同性基础结构出生。

G_tau 有正的 anisotropic eigendirection:
  才证明当前真实物理提供方向选择。
```

### 25.12 旧的 `-A+Bq^2-kappa q^4` 不能直接搬回来

§19 的色散关系只证明了一类 active material 可以有有限波长窗口。现在 spatial canonical 已经具体化成：

```text
cohesive particle mechanics
+ local tensor structure
+ finite-resource probe credit
+ spatial environment diffusion/exchange/outflow
+ material internal transport.
```

因此真正的结构空间耦合必须从上面的因果响应算子重新求。

对一个已存在的小结构基态 `S_0`，定义真实 block operator

```text
K_ij = partial G_i / partial S_j |_{S_0}.
```

只有把 `K` 与有限记忆 credit、PSD 结构流一起线性化之后，才有资格谈空间波数、有限波长和高频稳定性。任何直接把旧 `B`、`kappa_b` 填回新模型的做法都属于补丁。

### 25.13 当前 gate

本节已经给出：

```text
probe 的精确一阶因果响应公式与库存初值项 Q；
静止基态短时间阶数与各向同性 bulk 不可能定理；
时间价值不可能定理：因果响应变号时，不存在无时间性状的唯一“有益/有害”；
局部随机寿命 probe：Exponential(tau_p) 自动产生指数未来权重；
定常 resolvent 精确式 G_tau = D + C(rho I-A)^-1 B + rho C(rho I-A)^-1 Q；
非定常有限源的精确伴随式；
credit finite-memory 固定点与其记忆增益无关；
closed-cycle Poisson 降级为诊断极限，不再是 canonical 出生 target；
全场同步 probe 由源码解析淘汰，必须改成逐材料异步局部 hazard；
S=0 的唯一一阶出生判据改为 lambda_max(G_tau)>0；
旧 phenomenological spectrum 不可迁移。
```

但**当前代码仍是全场同步 probe + 外部 `credit(future_net_resource, dt)`，尚未实现上面的逐材料异步随机寿命反应；因此还没有合法的 runtime `G_tau` 样本。也尚未证明当前 canonical 在某个真实有限身体/资源几何下存在正 anisotropic `G_tau`，更没有资格求 `K_ij = partial G_tau,i / partial S_j` 的空间谱。**

下一步只允许实现：逐材料 probe active state、局部 birth/death hazard、probe 生命周期内的 `r_i^op` 累计、死亡时 covariance credit 样本、以及与 `tau_p` 对应的只读 exponential-resolvent inspector。先做局部性/守恒/随机寿命公式/估计固定点身份验收；通过后才允许只读寻找真实有限身体中的正 `G_tau`。在正 anisotropic `G_tau` 和后续空间谱过门前，继续禁止自组织、分裂和训练实验。

## 26. 非定常真实资源场中的方向出生存在性

### 26.1 指数寿命边际的短寿命展开

对真实无 probe 基准轨迹 `z_0(t)`，在 `t=0` 打开一个 infinitesimal probe `p`。活着期间线性响应写成

```text
delta z_dot = A(t) delta z + B(t) p,
delta z(0)  = Q p,
delta r(t)  = C(t) delta z(t) + D(t) p.
```

令单位 probe 的瞬时运营收益响应为

```text
g(t) = partial delta r(t) / partial p.
```

则

```text
g(0) = L_0 = D_0 + C_0 Q.
```

沿无 probe 基准轨迹求一次时间导数，`Q` 是同一物理库存交易的常数线性映射，因此

```text
g_dot(0)
  = M_0
  = (dL/dz)_0 F_0
    + C_0 (A_0 Q + B_0).
```

这正是 §25 已用 nested AD 验证的开窗积分二阶系数的两倍：

```text
G_open(T)
  = T L_0 + (T^2/2) M_0 + O(T^3).
```

指数寿命 `T_p~Exp(1/tau_p)` 的 normalized canonical target 是

```text
G_tau
  = integral_0^infinity
      (1/tau_p) exp(-t/tau_p) g(t) dt.
```

利用指数分布矩

```text
E[t]   = tau_p,
E[t^2] = 2 tau_p^2,
```

得到严格局部渐近

```text
G_tau
  = L_0 + tau_p M_0 + O(tau_p^2).
```

因此方向出生不需要先做长时间形态实验；只要 `L_0` 与 `M_0` 已由真实微观方程求出，就能先做存在性判定。

### 26.2 有限身体 + 真实非定常资源梯度的构造性证明

取已经用于 §25 旋转协变身份检查的有限 D6 身体；环境资源是合法的非负有限库存状态，并具有 `+x` 浓度梯度。该梯度没有被外部稳态控制器维持，后续按同一 `SpatialResourceField` 方程自然演化，因此这是**真实非定常状态**，不是伪造 stationary boundary。

对右侧边界材料单元，当前源码 Jacobian/精确 nested-AD 恒等式给出

```text
L_0
  = 1.43158442897124 I,

M_0
  = [[-1.18163460514414,  O(1e-13)],
     [ O(1e-13),        -1.18229858451463]].
```

于是

```text
lambda_x(L_0)=lambda_y(L_0)=1.43158442897124 > 0,

m_x-m_y
  = 0.000663979370495449 > 0.
```

`G_tau` 对 `tau_p` 在 `tau_p=0+` 连续，且本征值在标量矩阵附近可由上述对角扰动直接展开：

```text
lambda_x(G_tau)
  = 1.43158442897124
    -1.18163460514414 tau_p
    +O(tau_p^2),

lambda_y(G_tau)
  = 1.43158442897124
    -1.18229858451463 tau_p
    +O(tau_p^2),

lambda_x-lambda_y
  = 0.000663979370495449 tau_p
    +O(tau_p^2).
```

因此存在 `epsilon>0`，使所有

```text
0 < tau_p < epsilon
```

同时满足

```text
lambda_x(G_tau)>0,
lambda_y(G_tau)>0,
lambda_x(G_tau) != lambda_y(G_tau).
```

即：**当前真实微观局部物理已经构造性证明存在正的 anisotropic zero-birth direction。** 这不是手写“分裂方向”：右边界的方向差来自真实资源梯度与有限身体边界；中心单元同一阶计算仍各向同性到 `~1e-13`。

对左侧边界，同一 `+x` 梯度给出相反的径向/切向排序；反转资源梯度会交换左右响应，整体旋转会按 `G' = R G R^T` 旋转。§25 的身份验收已把这两个协变误差压到 `~1e-13`，因此方向信号不是坐标轴伪影。

### 26.3 这证明了什么、没证明什么

已证明：

```text
1. 从 S=0 出发，真实有限身体/真实资源场可以给出正的方向结构边际；
2. 方向来自环境/身体几何，不来自预置功能槽；
3. 存在性不依赖挑一个“漂亮 tau_p”数值：由 tau_p=0+ 的解析连续性直接得到一个开区间；
4. tau_p 仍是材料性状，未来允许进化，禁止为某次验收调参。
```

尚未证明：

```text
1. 当前默认 tau_p=1 在该非定常轨迹上的完整 G_tau 是否仍保持正 anisotropic；
2. 多个局部方向结构之间是否会空间协同形成有限尺度模式；
3. 是否形成环、颈缩或分裂。
```

因此下一步只允许实现 §25.7.2 的**非定常只读指数寿命响应 inspector**，在固定、未调参的材料 phenotype 上求完整 `G_tau`；仍禁止形态/分裂/训练。

## 27. 非定常 `G_tau` 的无物理截断计算

### 27.1 当前 S=0 gate 的基准轨迹为什么可控

本 gate 只研究从 `S=0` 出生的 infinitesimal probe，不允许持久结构更新。对 §26 的有限 D6 身体，所有 ordinary cohesive 接触都位于其平衡距离 `r0`。因此无 probe 基准满足

```text
x_dot = -grad_x U_b / gamma = 0.
```

而且在 `S=P=0` 时 mechanical rate 不读取资源，所以基准位置随后保持严格不变。

固定位置后，环境扩散、环境<->材料交换、材料内部扩散、有限源衰减和 outflow 全部对资源库存是线性的。把

```text
y = [C_env, e_material, S_env]
```

合并后，有常系数系统

```text
y_dot = M_r y.
```

其被动交换部分是浓度差驱动的守恒 Laplacian；source 块只有 `-k_src S_env`，outflow 只增加耗散。结合非负正向不变与总可用资源有限，可得基准 `y(t)` 全程有界；有 outflow 时相应可达资源模衰减，无 outflow 时只留下守恒的均匀浓度模。

机械线性块在 ordinary pair 势的局部最小点是

```text
A_x = -(1/gamma) Hessian(U_b) <= 0.
```

零特征值只对应刚体运动/框架中性方向，梯度系统的 Hessian 对称，故这些零模半单纯。资源线性块在体积加权内积下同样是耗散图算子加 source/loss 块，不存在正实部模。

完整 `S=0` tangent 的块结构因此是

```text
[delta x]_dot = A_x delta x + B_x(t)p
[delta y]_dot = A_yx(t) delta x + A_r delta y + B_y(t)p.
```

其中 `A_yx(t), B_x(t), B_y(t), C(t), D(t)` 只由有界资源状态、`phi(e)=e/(e+e_h)` 和有限程光滑核组成，所以有界。半单纯零模至多使受迫 tangent 多项式增长；不会产生比 `exp(alpha t)` 更快的增长，更不会凭空出现正反馈爆炸。

因此对固定 `tau_p>0`，canonical integrand

```text
rho exp(-rho t) g(t),  rho=1/tau_p
```

绝对可积。这里的收敛来自真实 probe death hazard，不需要人为指定“积分到多少个 tau”。

### 27.2 旧 Gauss-Laguerre 阶数加倍证书：淘汰

令 `x=t/tau_p` 后，

```text
G_tau = integral_0^infinity exp(-x) g(tau_p x) dx
```

本身是正确恒等式，Gauss-Laguerre 也可作为数值工具；但旧判据

```text
||G^(2n)-G^(n)|| small
```

只能说明两个近似彼此接近，**不能给出它们到真值的严格上界**。因此它不能作为本项目的理论验收证书。旧 §27.2/§27.3 中“阶数加倍通过即可允许实现”的判定撤销。

### 27.2a 解析尾项上界

在本 gate 的 `S=P=0`、机械平衡基准上，把资源库存写成

```text
y = [C_env, e_material, S_env].
```

固定几何后有线性正系统

```text
y_dot = M_r y.
```

按资源量坐标，`M_r` 是 Metzler 且列和不正；守恒交换列和为0，outflow 只使列和更负。因此其正半群在 `l1` 范数下满足

```text
||exp(M_r t)||_1 <= 1.
```

机械块在 ordinary pair 势的稳定平衡点满足

```text
A_x = -(1/gamma) Hessian(U_b),
A_x <= 0,
||exp(A_x t)||_2 <= 1.
```

若 Hessian 存在负曲率，则该基态本身机械不稳定，本 gate 直接失败，不允许用数值积分掩盖。

probe tangent 具有三角结构

```text
delta_x_dot = A_x delta_x + B_x(t) p
delta_y_dot = A_yx(t) delta_x + M_r delta_y + B_y(t) p.
```

由于总可用资源有限、`0<=phi(e)<=1`、有限程核及其导数有界，存在从当前物理参数直接计算出的有限常数

```text
||B_x(t)|| <= b_x,
||B_y(t)|| <= b_y,
||A_yx(t)|| <= k,
||C_x(t)|| <= c_x,
||C_y(t)|| <= c_y,
||D(t)|| <= d.
```

probe 初始交易只进入资源库存，所以 `delta_x(0)=0`，`delta_y(0)=Qp`。对单位 probe 方向可直接积分得到

```text
||delta_x(t)|| <= b_x t,
||delta_y(t)|| <= q + b_y t + (1/2) k b_x t^2,
q = ||Q||.
```

因此瞬时一阶运营边际

```text
g(t) = C_x(t)delta_x(t) + C_y(t)delta_y(t) + D(t)
```

满足严格多项式上界

```text
||g(t)|| <= a0 + a1 t + a2 t^2,
a0 = d + c_y q,
a1 = c_x b_x + c_y b_y,
a2 = (1/2)c_y k b_x.
```

令 `rho=1/tau_p`。任意分析截点 `T` 之后的真实指数寿命尾项满足

```text
R_tail(T) = integral_T^infinity rho exp(-rho t) g(t) dt
```

以及解析误差界

```text
||R_tail(T)|| <= exp(-rho T) [
    a0
  + a1 (T + 1/rho)
  + a2 (T^2 + 2T/rho + 2/rho^2)
].
```

这里 `T` 不进入生命动力学，不改变 probe 寿命，也不是人为 future window；它只是由所需证明精度和已知物理上界反解出的分析截点。

### 27.3 前向 tangent 是 canonical 数学对象；旧黑箱数值方案撤销

沿真实无 probe baseline：

```text
z_dot = F(z,0),
X_dot = A(t)X + B(t),
X(0) = Q.
```

任意时刻的瞬时一阶运营响应为

```text
g(t) = C(t)X(t) + D(t).
```

`X(t)` 是后续任何严格算法都必须包络的 canonical tangent 真值。旧的 `solve_ivp + dense output + Gauss-Laguerre 阶数加倍` 方案只是一种未经验证的近似器，已由 §27.2 淘汰，不再属于 canonical 计算链。

### 27.4 当前边界

本节现在只证明了两件事：

```text
1. 非定常 G_tau 的无限时间积分绝对存在；
2. 无限尾项有上面的显式解析上界，不需要拍脑袋选“几倍 tau”。
```

但**有限区间 `[0,T]` 上的数值传播误差还没有严格证书**。普通自适应 ODE solver 的 `rtol/atol` 与 Gauss-Laguerre 阶数加倍都不是到真值的数学上界，不能满足本项目“理论先过”的门禁。

因此旧判定撤销：

**§27 尚未通过完整计算门。当前禁止实现/运行非定常 `G_tau` inspector，禁止 `K_ij`、形态、分裂和训练。下一理论 gate 只允许推导有限区间 tangent 的严格误差证书；证书闭合后才能实现。**

## 28. 非定常 `G_tau` 的严格有限区间证书

### 28.1 tangent 与 credit 合成同一个线性时变系统

固定物理 probe 寿命 `tau_p`，令 `rho=1/tau_p`。沿无 probe 基准轨迹，全部 probe 坐标的一阶敏感度满足

```text
X_dot = A(t) X + B(t),
X(0) = Q.
```

定义已经累计的归一化寿命 credit

```text
H_dot = rho exp(-rho t) [C(t) X + D(t)],
H(0) = 0.
```

把 `V=[X;H]` 纵向拼接，则严格得到仿射线性时变系统

```text
V_dot = Abar(t) V + bbar(t),

Abar(t) = [[A(t), 0],
           [rho exp(-rho t) C(t), 0]],

bbar(t) = [B(t),
           rho exp(-rho t) D(t)].
```

因此有限区间真值就是 `H(T)`；无限区间剩余量由 §27.2a 的解析 tail bound 单独控制。这里没有额外 future window。

### 28.2 可计算的全局系数界

本 gate 的基准资源满足 `y_dot=M_r y` 且总可用库存有限。`phi(e)=e/(e+e_h)` 满足

```text
0 <= phi <= 1,
0 <= phi' <= 1/e_h,
|phi''| <= 2/e_h^2.
```

finite-range contact kernel 及其在当前非碰撞几何上的一阶导数有有限最大值。结合资源 `l1` 收缩与机械稳定块，可从当前物理常数直接构造有限常数

```text
M_A >= sup_[0,T] ||Abar(t)||,
M_b >= sup_[0,T] ||bbar(t)||,
L_A >= sup_[0,T] ||d Abar(t)/dt||,
L_b >= sup_[0,T] ||d bbar(t)/dt||.
```

这些界只能由 `M_r`、总资源、`e_h`、当前固定几何、kernel/force 常数和 `tau_p` 推出；禁止从想要的结果反调。

于是 exact `V` 有 Gronwall 上界

```text
W(t) = exp(M_A t) ||V(0)|| + M_b Phi(M_A,t),

Phi(M,t) = (exp(M t)-1)/M,   M>0,
Phi(0,t) = t,

||V(t)|| <= W(t).
```

### 28.3 中点冻结一步的严格模型误差

把 `[0,T]` 分成长度 `h` 的区间。在第 `k` 段中点 `m_k` 冻结

```text
A_k = Abar(m_k),
b_k = bbar(m_k).
```

从同一个精确段首状态出发，冻结系统的段末值记为 `U_{k+1}`。真实系统与冻结系统之差满足 variation-of-constants。由于

```text
||Abar(t)-A_k|| <= (h/2) L_A,
||bbar(t)-b_k|| <= (h/2) L_b,
```

而真实状态 `||V(t)||<=W(t_{k+1})`，得到单步严格误差

```text
ell_k <= Phi(M_A,h) * (h/2)
         * [L_A W(t_{k+1}) + L_b].
```

若进入本段时已有证书半径 `r_k`，冻结流最多放大为 `exp(M_A h) r_k`，所以

```text
r_{k+1} <= exp(M_A h) r_k + ell_k + eta_k.
```

`eta_k` 是本段“冻结系统本身的数值线性代数误差”上界；下一节给出构造，不允许把 solver tolerance 当成它。

### 28.4 冻结系统不用黑箱 ODE solver

冻结仿射系统一步可以写成一个增广矩阵指数。令

```text
K_k = [[A_k, b_k],
       [  0,   0 ]].
```

则

```text
[V_{k+1};1] = exp(h K_k) [V_k;1].
```

矩阵指数使用有限 Taylor/缩放计算时，其截断余项有解析范数界

```text
exp(Z) = sum_{j=0}^m Z^j/j! + R_m,

||R_m|| <= exp(||Z||) ||Z||^(m+1)/(m+1)!.
```

因此 `eta_k` 必须由

```text
Taylor remainder
+ outward-rounded arithmetic enclosure
```

组成。实现可提高内部精度或 Taylor 阶数来缩小 `eta_k`，但不能改变任何生命物理参数。普通 `solve_ivp` 的 `rtol/atol`、两次结果相近、Gauss-Laguerre 阶数加倍都不能替代这个上界。

基准资源 `y(t)=exp(M_r t)y(0)` 的取值同样使用上述矩阵指数余项证书，因此 `Abar(m_k),bbar(m_k)` 的输入状态也有 enclosure，而不是把浮点 `matrix_exp` 当真值。

### 28.5 完整 `G_tau` 真值球

令有限区间传播得到中心值 `G_hat_T`，其 propagation certificate 为 `r_N`。§27.2a 给无限尾项界 `R_tail(T)`。则完整非定常寿命边际严格满足

```text
||G_tau - G_hat_T|| <= epsilon_total
                     = r_N + R_tail(T).
```

`T`、`h`、内部算术精度、Taylor 阶数都只是证明控制量；它们不进入 `LocalStructureConfig`，不进入生命动力学，也不允许作为物理调参。

对每个材料单元，将本地对称 tensor 中心值记为 `Ghat_i`。由 Weyl 不等式：

```text
|lambda_j(G_i)-lambda_j(Ghat_i)| <= epsilon_total.
```

因此只有满足

```text
lambda_max(Ghat_i) - epsilon_total > 0
```

才证明“存在正结构出生方向”；只有满足

```text
(lambda_max-lambda_min)(Ghat_i) - 2 epsilon_total > 0
```

才证明方向选择确实各向异性。误差球碰到 0 时结论只能是“未证”，禁止把中心值符号当成通过，也禁止改物理参数救证书。

### 28.6 理论判定

上面的传播误差、矩阵指数余项、无限 tail 与最终本征值判据组成一条闭合证明链：

```text
physical equations
-> exact baseline/tangent definition
-> finite-interval validated enclosure
-> analytic infinite tail
-> G_tau truth ball
-> eigenvalue sign/gap theorem.
```

它不依赖经验收敛、不依赖人工 future window、不扫描 `tau_p`、不运行形态。

判定：**非定常 `G_tau` 的“怎样严格计算”理论门通过。现在只允许实现 validated read-only inspector，并先做公式/包络身份验收；在得到默认 phenotype 的真值球以前，仍禁止 `K_ij`、形态、分裂和训练。**

### 28.7 补严：当前方程的显式块界、系数包络与精确证书算术

§28.2–28.6 的一般证明还必须把三个实现层细节钉死：统一范数、当前源码系数的显式上界、以及中点系数本身的包络误差。否则“存在 Lipschitz 常数 / outward rounding”仍然太松。

#### 28.7.1 统一范数

对机械/资源扰动使用乘积范数

```text
||(delta x, delta y)||_* = ||delta x||_2 + ||delta y||_1.
```

probe 张量使用 §25 的正交 `Sym(d)` 坐标的 Euclidean 范数；输出结构 tensor 用 Frobenius 范数。因为该基底 Frobenius 正交，坐标 `l2` 与 tensor Frobenius 范数完全相同，并且

```text
||H||_2 <= ||H||_F.
```

所以最终 Frobenius truth ball 可以直接用于 Weyl 本征值界，不存在隐藏的范数换算。

所有 `k_M,k_R,k_F,...` 都定义成上述输入/输出范数之间的 subordinate operator norm；以后公式中的 `||.||` 默认指与块相容的这些范数。

#### 28.7.2 当前 canonical 的一阶块结构是显式的

令资源库存

```text
y = [C_env, e_material, S_env],
e = E y.
```

在 `S=P=0`、固定机械平衡几何 `x=x0`：

```text
F_x(x0,y,0) = 0,
partial_y F_x|0 = 0,
A_x = partial_x F_x|0
    = -(1/gamma) Hessian(U_b).

F_y(x0,y,0) = M_r y.
```

位置改变资源交换核时，资源速率对位置的 Jacobian 对 `y` 是线性的；记固定几何算子为

```text
A_yx(t) = M_x[y(t)].
```

同理，本地 operating-surplus 对位置的 Jacobian为

```text
C_x(t) = R_x[y(t)],
```

而对资源的 Jacobian `C_y` 在固定几何下为常矩阵。

probe 对机械速度的一阶直接作用只来自 endpoint active force：

```text
B_x(t) = F_p[phi(e(t))].
```

`resource_work_rate = active_force * relative_velocity` 在静止零结构基态中是 `O(P^2)`，所以不进入一阶 `B_y` 或 `D`。一阶直接资源项只剩结构维持成本，故

```text
B_y(t) = -c_a T_p[phi(e(t))],
D(t)   = -c_a T_r[phi(e(t))].
```

这里 `M_x,R_x,F_p,T_p,T_r` 都是由当前固定几何、finite-range kernel、drag、交换导通率和 probe 对称基底唯一确定的有限线性算子，不是额外模型参数。

定义

```text
k_M = ||M_x||,
k_R = ||R_x||,
k_F = ||F_p||,
k_P = ||T_p||,
k_D = ||T_r||,
c_y = ||C_y||,
E0  = ||y(0)||_1,
m1  = ||M_r||_1.
```

正系统给出

```text
||y(t)||_1 <= E0,
||y_dot(t)||_1 <= m1 E0.
```

再由

```text
0 <= phi <= 1,
|phi_dot| <= |e_dot|/e_h,
```

直接得到

```text
||A_yx||     <= k_M E0,
||A_yx_dot|| <= k_M m1 E0,

||C_x||      <= k_R E0,
||C_x_dot||  <= k_R m1 E0,

||B_x||      <= k_F,
||B_x_dot||  <= k_F m1 E0/e_h,

||B_y||      <= c_a k_P,
||B_y_dot||  <= c_a k_P m1 E0/e_h,

||D||        <= c_a k_D,
||D_dot||    <= c_a k_D m1 E0/e_h.
```

因此 §28.2 中的抽象常数可以取成显式真上界，例如

```text
M_A = ||A_x|| + ||M_r|| + k_M E0
      + rho (k_R E0 + c_y),

M_b = k_F + c_a k_P + rho c_a k_D,

L_A = k_M m1 E0
      + rho [k_R m1 E0
             + rho (k_R E0 + c_y)],

L_b = (k_F + c_a k_P) m1 E0/e_h
      + rho c_a k_D [m1 E0/e_h + rho].
```

使用三角不等式会使这些界偏松，但绝不会低估。§27.2a 的尾项常数也不再抽象：

```text
b_x = k_F,
b_y = c_a k_P,
k   = k_M E0,
c_x = k_R E0,
c_y = ||C_y||,
d   = c_a k_D.
```

#### 28.7.3 中点资源不是精确浮点数：包络误差必须结算

设 validated baseline 在第 `k` 段中点给出

```text
y(m_k) in Ball(yhat_k, r^y_k).
```

由上一小节的线性/`phi` Lipschitz 结构，必须同时构造

```text
||Abar(m_k)-Ahat_k|| <= delta_A,k,
||bbar(m_k)-bhat_k|| <= delta_b,k.
```

`delta_A,k,delta_b,k` 只允许由 `r^y_k`、`k_M,k_R,k_F,k_P,k_D`、`1/e_h` 与证明算术的包络误差推出。于是 §28.3 的实际单步模型误差必须用完整式

```text
ell_k <= Phi(M_A,h) * {
          [(h/2)L_A + delta_A,k] W(t_{k+1})
          + (h/2)L_b + delta_b,k
        }.
```

旧的 `delta_A=delta_b=0` 形式只适用于“精确中点系数”的数学理想情况，不能直接作为浮点实现证书。

#### 28.7.4 证明层不用相信浮点 directed rounding：使用精确有理区间

canonical 中已经存储的所有 IEEE-754 参数首先按其**精确二进制有理数**解释；证明层不改变这些参数的值。validated inspector 使用端点为任意精度有理数的区间：

```text
[a,b] + [c,d] = [a+c, b+d],
[a,b] * [c,d] = exact rational min/max of endpoint products,
division only when denominator interval excludes 0.
```

因此加减乘除本身没有舍入误差。当前资源 kernel

```text
w = [1-r^2/r_c^2]^2
```

在固定支撑分支内只含有理四则运算；`phi=e/(e+e_h)` 也一样。少量来自 pair distance/direction 的平方根用有理上下界包络：对 `q>0` 构造 `l^2<=q<=u^2`，用二分或有理 Newton 单调缩紧，直到所需证明宽度；这个宽度进入系数区间，不能丢弃。

矩阵指数也不调用“高精度应该够”的黑箱。对有理区间矩阵 `Z`，中心 Taylor 多项式的有理运算是精确的；余项用 1-范数的有理上界 `z>=||Z||_1`。取 `m` 使 `z/(m+2)<1`，标量正项级数给

```text
sum_{j=m+1}^infinity z^j/j!
 <= [z^(m+1)/(m+1)!]
    / [1 - z/(m+2)].
```

因此得到完全有理的矩阵指数余项包络，不需要调用浮点 `exp(z)`。缩放平方若使用，也必须在同一有理区间算术中传播。

这使 §28.4 的 `eta_k` 变成一个真正可审计的确定上界，而不是“选更高精度后相信误差很小”。提高有理位数、Taylor 阶数、分段数只缩小**证明区间**，不改变生命方程或 phenotype。

#### 28.7.5 最终 tensor 证书

validated propagation 可以逐 probe 正交基列进行。若每个本地 `Sym(d)` 坐标分量最终都有中心误差包络，先合成为坐标 `l2` 半径 `epsilon_i`；正交基保证

```text
||G_i-Ghat_i||_F <= epsilon_i,
||G_i-Ghat_i||_2 <= epsilon_i.
```

再加 §27.2a 对相同本地 block 的 tail 半径，才得到用于 Weyl 的 `epsilon_total,i`。不能拿单个标量分量误差直接冒充整个 tensor 的谱范数误差。

到这里，证明对象、物理系数上界、基准状态包络、时间冻结误差、线性代数余项、无限尾项和本征值真值球都已经一一结算。还必须满足下一节的“严格机械基态 + 实际坐标基底”条件，§28 的理论通过才正式生效。

### 28.8 严格机械基态与实际对称基底：禁止把浮点近似当恒等式

#### 28.8.1 cohesive 平衡的机械稳定性可解析证明，不需要数值谱

当前普通 pair potential 在 `r=r0` 满足

```text
U_b'(r0)=0,
U_b''(r0)=6 E_b/Delta^2 > 0.
```

若一个无 probe 基准的每条当前 cohesive edge 都严格位于 `r0`，任意位置扰动 `delta x` 的二阶能量是

```text
delta^2 U_b
 = sum_(i,j in E)
   [6 E_b/Delta^2]
   [ n_ij . (delta x_j-delta x_i) ]^2
 >= 0.
```

因此

```text
Hessian(U_b) >= 0,
A_x = -(1/gamma) Hessian(U_b) <= 0.
```

这个结论对任意接触图成立，不要求先算特征值。`A_x` 是实对称矩阵，所以所有零模自动半单纯；它们可以是刚体运动或框架 floppy modes，但不会形成 Jordan 链。

#### 28.8.2 旧 D6 fixture 不能用于严格 fixed-geometry certificate

旧 `symmetric_stationary_system()` 用 `math.cos/sin` 构造六边形。源码验收已经记录

```text
||F_0|| = 6.695823303907118e-14 != 0.
```

对普通 float 测试这只是舍入残差；但本 gate 把 IEEE-754 状态视为**精确物理输入**，所以不能把它手工置零。若直接套 §27–28 的固定几何证明，就等于忽略真实的非零机械基准运动。

因此：

```text
旧 D6 结果继续只保留为 §25–26 的导数/协变诊断证据；
禁止把它当 validated nonstationary G_tau 的严格基准。
```

这不是把 `1e-14` 设阈值为0，而是拒绝使用不满足定理前提的状态。

#### 28.8.3 validated zero-birth gate 的机械 fixture 在计算前固定

为了只检验当前理论允许的“严格机械平衡 + 非定常资源”情形，validated gate 预注册一个完全由可精确表示坐标构成的 D4 cross：

```text
x_0 = (0,0)
x_1 = (1,0)
x_2 = (-1,0)
x_3 = (0,1)
x_4 = (0,-1)

r0 = 1.
```

cohesive cutoff 继续使用当前有限程材料常数，并要求

```text
1 < r_c < sqrt(2).
```

于是唯一当前 cohesive edges 是中心到四个臂，且每条边的平方距离严格为1；所有邻臂平方距离严格为2并在作用程外。因此

```text
F_x = 0 exactly
```

是由有理距离平方和 pair law 直接证明的，不依赖浮点 `sin/cos`。

该 cross 有额外 floppy 零模并不违规：§28.8.1 已证明它们半单纯；§27 的多项式 tangent 界本来就允许中性机械模。

环境节点、资源量、source/outflow 也必须在第一次 validated 计算前固定，并按 §28.7.4 把其实际 IEEE 数值解释为精确有理数。**第一次 truth-ball 结果出来以后禁止换 fixture、扫描 `tau_p` 或改 phenotype。**若默认 `tau_p=1` 的 truth ball 不能证明正 anisotropy，结论就是当前 gate 未证，返回理论，而不是换一个更好看的场景。

#### 28.8.4 实际 `Sym(d)` 基底不能假装精确正交归一

当前 `symmetric_basis()` 的非对角系数来自浮点

```text
s = float(2^(-1/2)).
```

证明层把该 float 当精确二进制有理数后，一条非对角基向量的 Frobenius 范数平方是

```text
g_off = 2 s^2,
```

它非常接近1，但一般不**严格**等于1。不同基向量仍因支撑位置不同而严格正交，因此实际 Gram 矩阵是显式对角矩阵

```text
G_B = diag(1,...,1,g_off,...,g_off).
```

令

```text
g_min = min diag(G_B),
g_max = max diag(G_B).
```

则对坐标误差 `dc` 对应的真实对称 tensor `dS`：

```text
g_min ||dc||_2^2
 <= ||dS||_F^2
 <= g_max ||dc||_2^2.
```

所以 validated inspector 必须用 `sqrt(g_max)` 的有理上界把坐标 error ball 转成 Frobenius/spectral truth ball；禁止继续把两者写成精确相等。若以后把证明内部基底改成未归一的有理基，也必须显式带同一个 Gram 变换，不能靠坐标约定偷掉尺度。

#### 28.8.5 最终判定

§27–28.8 现在给出的是一个完整、可实现、可审计的 **validated read-only zero-birth certificate**：

```text
严格机械平衡状态
-> 资源线性正系统
-> tangent/credit 线性时变方程
-> 显式物理系数真上界
-> 有理区间有限时间传播
-> 解析无限尾项
-> 实际坐标 Gram 范数换算
-> G_tau tensor truth ball
-> Weyl 正本征值/各向异性判据.
```

判定：**理论门通过。下一步只允许实现该 validated read-only certificate，并在预注册 D4 cross + 固定资源 fixture + 默认 `probe_mean_lifetime=1` 上得到第一份真值球。仍禁止 `K_ij`、形态、分裂和训练。**

### 28.9 第一份 validated truth-ball fixture：结果计算前冻结

本节只固定第一次严格证书的**输入物理状态**，不包含任何 `G_tau` 结果。写入后禁止因为证书符号不好看而修改；若失败只能回理论。

#### 28.9.1 材料与 phenotype

机械几何使用 §28.8.3 已预注册的 D4 cross：

```text
material 0: ( 0,  0)
material 1: ( 1,  0)
material 2: (-1,  0)
material 3: ( 0,  1)
material 4: ( 0, -1)
```

并固定

```text
e_material(0) = [1,1,1,1,1].
```

不复制一套“验收专用生命参数”。材料全部使用当前 canonical 默认值：

```text
CohesiveBondConfig():
  r0=1
  delta=1/4
  bond_energy=1

MaterialWorldConfig():
  mass_per_unit=1
  drag=1

LocalStructureConfig():
  kappa_s=4
  e_half=1
  active_force_scale=1
  maintenance_rate=1/10
  probe_max=1/5
  probe_attempt_rate=1
  probe_mean_lifetime=1
  credit_gain=1/20
  growth_mobility=1/100
  removal_mobility=1/100.
```

这些十进制 Python float 在证明层仍按其实际 IEEE-754 二进制有理值解释；上面的分数只记录其意图值。尤其**禁止扫描或修改 `probe_mean_lifetime`**。

#### 28.9.2 环境几何与资源库存

四个环境控制体按顺序固定为

```text
env 0 = (-1/2,-1/2)   # left-bottom
env 1 = (-1/2, 1/2)   # left-top
env 2 = ( 1/2, 1/2)   # right-top
env 3 = ( 1/2,-1/2)   # right-bottom
```

每个控制体体积

```text
V_a = 1/4.
```

初始环境浓度只给一个真实的左到右资源梯度：

```text
c_env(0) = [9/8, 9/8, 7/8, 7/8],
```

所以资源量严格为

```text
C_env(0) = [9/32, 9/32, 7/32, 7/32].
```

有限源库存与 outflow 初值固定：

```text
S_env(0) = 2,
D_out(0) = 0.
```

#### 28.9.3 环境图、源和流失

环境扩散只沿正方形四条边：

```text
0--1
|  |
3--2
```

每条无向边 conductance 固定为

```text
G_edge = 1/4,
```

其余非对角项与对角项严格为0。

source/outflow 只定义真实边界物理：

```text
raw source_weights = [1,1,0,0]
                    -> canonical normalized [1/2,1/2,0,0],

loss_weights       = [0,0,1,1].
```

资源参数固定为

```text
SpatialResourceConfig:
  material_volume                 = 1
  environment_diffusion_cutoff    = 5/4
  environment_exchange_conductance= 3/4
  environment_exchange_cutoff     = 5/4
  material_exchange_conductance   = 1/2
  source_rate                     = 1/8
  loss_rate                       = 1/8.
```

这些数不是为了制造正方向而从结果反推；它们在任何 `G_tau` 计算前冻结，且全部具有简单精确有理表示。

#### 28.9.4 局部性与资源生成元可以先解析确认

环境正方形边长为1、对角线平方距离为2，而 diffusion cutoff 平方为 `25/16`，所以预置环境 conductance 恰好只连接局部四条边。

环境节点与最近材料单元的平方距离为 `1/2`；与远侧臂的平方距离为 `5/2`。因此 exchange cutoff `5/4` 只让每个环境节点接触中心和相邻两个臂，不会跨身体远距离瞬移资源。

材料内部资源扩散使用 cohesive cutoff `5/4`：只存在中心--四臂边；臂--臂平方距离至少为2，因此不直接交换。

当前 compact kernel

```text
w(r) = (1-r^2/r_c^2)^2
```

在该 fixture 上的两个非零关键值可在计算前精确写出：

```text
w_env-material(r^2=1/2)
 = (1 - (1/2)/(25/16))^2
 = (17/25)^2
 = 289/625,

w_material-material(r^2=1)
 = (1 - 1/(25/16))^2
 = (9/25)^2
 = 81/625.
```

于是环境--材料交换的 amount-flux 前因子是

```text
(3/4)(1/4)(289/625) = 867/10000,
```

材料中心--臂内部交换前因子是

```text
(1/2)(81/625) = 81/1250.
```

环境扩散边由于 `G=1/4` 且 `V=1/4`，每条边的 amount flux 简化为相邻环境资源量之差。source 总库存按 `1/8` 衰减并等分注入左侧；右侧每个环境节点按其资源量的 `1/8` 进入真实 outflow。

因此该 fixture 的资源基线在结果计算前就已经确定为一个有限维 Metzler 线性系统：所有内部交换列和严格相消，只有右侧 outflow 给负列和；§27–28 的正系统/总库存界适用。

#### 28.9.5 对称性预注册

机械几何有 D4 对称，但资源条件只保留关于 x 轴的镜面对称，并显式打破左右对称。故在任何计算前就能规定：

```text
中心材料的 G_tau 必须满足 y-reflection covariance，
所以其 xy 非对角项真值必须为0；
但 G_xx 与 G_yy 没有对称性理由必须相等。
```

左/右臂也不得被预先命名成“感知/分裂”单元；它们只是几何位置不同的同类材料。最终只读 `G_tau` 的本征结构，不把任何方向预先解释成功能。

判定：**第一份 validated fixture 现在正式冻结。下一步只能实现 §27–28.9 的证明器并先验收“区间一定包住已有精确恒等式”；之后只允许对这一份 fixture、默认 `tau_p=1` 计算一次 truth ball。**

### 28.10 validated propagation 的收敛定理：禁止用“多跑几个步长”代替证明

#### 28.10.1 经验步长收敛不是理论门

对 `h, h/2, h/4,...` 重复运行并看到结果接近，只能说明几个数值近似彼此接近，不能证明它们包住真值。§28 的 validated inspector 已经有逐步真值球，因此其正确验收对象应是**真值球半径的解析收敛阶**，而不是经验 Richardson 检查。

设有限区间 `[0,T]` 上所有物理系数界已经由 §28.7 给出。对第 `k` 段，证明器的半径递推可以统一写成

```text
r_{k+1}
 <= p_k r_k + ell_k + eta_k,

p_k <= 1 + alpha h + beta h^2,
ell_k <= C_model h^2.
```

这里 `ell_k=O(h^2)` 直接来自 §28.3：时间冻结系数误差是 `O(h)`，variation-of-constants 的 `Phi(...,h)` 再给一个 `O(h)`。`alpha,beta,C_model` 在固定有限 `T` 上都由当前物理系数真上界和已认证 tube bound 决定，与步数无关。

取一个预注册的证明最大步长 `h0>0`，则对 `0<h<=h0`

```text
p_k
 <= 1 + (alpha + beta h0) h
 <= exp(L h),

L = alpha + beta h0.
```

#### 28.10.2 数值证明误差必须随 h 缩放，而不是固定 tolerance

`eta_k` 包含：

```text
1. 冻结增广矩阵指数的 Taylor 余项；
2. 证明中心的有理/dyadic 投影误差；
3. exp/sqrt 等辅助区间宽度造成的中心不确定度。
```

这些都不是生命物理量，因此证明器必须按当前 `h` 自动提高**证明精度**，直到逐段满足

```text
eta_k <= C_num h^2.
```

同理，资源 baseline 的 l1-contractive 传播若每段证明误差满足

```text
eta^y_k <= C_y h^2,
```

则

```text
r^y_k <= C_y T h = O(h).
```

所以中点系数包络中的 `delta_A,k, delta_b,k` 仍是 `O(h)`，不会破坏 `ell_k=O(h^2)`。

固定 `rtol/atol`、固定绝对 Taylor tolerance、固定舍入位数然后无限减小 `h` 都不是完整收敛证明；证明精度必须是 `h` 的从属算法控制量。它只能缩小证书，不进入 phenotype。

#### 28.10.3 有限区间全局真值球是一阶收敛

若 `r_0=0`，将上式迭代 `N=T/h` 步：

```text
r_N
 <= (C_model + C_num) h^2
    sum_{j=0}^{N-1} exp(L j h)

 <= (C_model + C_num)
    [(exp(LT)-1)/L] h,       L>0.
```

`L=0` 时取极限即

```text
r_N <= (C_model+C_num) T h.
```

因此

```text
boxed: r_N = O(h) -> 0.
```

这才是 validated finite-interval propagation 的正式收敛门。无需、也禁止把“0.02/0.01/0.005/0.0025 四次运行都变小”当成替代证明。

结合 §27.2a

```text
R_tail(T) <= exp(-rho T) * polynomial(T),
```

可先令 `T` 增大使无限尾项任意小，再令 `h` 减小并同步提高证明算术精度使 `r_N` 任意小。因此完整

```text
epsilon_total = r_N + R_tail(T)
```

在当前定理前提下可以系统收紧；不存在物理 horizon 或 solver tolerance。

#### 28.10.4 dyadic proof centre：控制大整数复杂度而不改真值

证明层的 interval 中心没有物理意义，只是数值表示。若精确有理中心 `c` 被投影成 dyadic

```text
c_hat = round_dyadic(c,b),
delta_round = |c-c_hat|,
```

则只要把

```text
radius_new = radius_old + delta_round
```

逐笔结算，真值 enclosure 完全不变。

因此 `exp(-rho t)` 的中点、`phi(e)` 的中心、baseline/tangent 每步中心都允许转换为有限位 dyadic；位数由 §28.10.2 的 `O(h^2)` 证明预算自动决定。这样 Taylor 连乘只处理受控的二进制分母，不允许非二进制 Fraction 分母在每步矩阵幂中无界膨胀。

这是**证明器复杂度根修**，不是近似物理：被丢掉的中心精度全部进入严格半径。

判定：**§28 validated propagation 的数学收敛性通过。后续不再运行多步长经验收敛扫描；只允许实现“随 h 缩放的证明误差预算 + dyadic proof centre”，验收其 enclosure 身份后，对 §28.9 冻结 fixture 做唯一一次默认 `tau_p=1` truth-ball 计算。**

### 28.11 冻结 D4 证明器的严格对称降维与断点恢复

这两项只减少证明层重复算术，不改变 §28.9 的物理输入、`G_tau` 定义、误差球或 Weyl 判据。

#### 28.11.1 y-reflection 是冻结 fixture 的精确对称

令空间镜像

```text
R = diag(1,-1).
```

材料编号的置换为

```text
pi_m = (0)(1)(2)(3 4),
```

即中心、右臂、左臂固定，上臂和下臂互换。环境节点置换为

```text
pi_e = (0 1)(2 3).
```

冻结输入满足

```text
R x_i = x_{pi_m(i)},
R y_a = y_{pi_e(a)},
P_y y0 = y0.
```

由于所有空间 kernel 只依赖平方距离，cohesive 势是径向势，source 左侧两点权重相同、outflow 右侧两点权重相同，因此诱导的 signed/permutation operators `P_x,P_y,P_h` 精确满足

```text
P_y M = M P_y,
P_x A_x = A_x P_x,
P_h C_y = C_y P_y.
```

位置导数张量满足，对材料坐标 `k=(i,c)`，令 `k'=(pi_m(i),c)`，`s_x=+1,s_y=-1`：

```text
P_y M_x[k] = s_c M_x[k'] P_y.
```

因此只要资源 baseline 在镜像子空间内，`A_yx(y)`、`C_x(y)` 和整个增广 `Abar(t)` 都与镜像共变。初值在该子空间内，而 dyadic rounding 对相等有理数给出相同中心与相同半径，所以 validated centre 也不会数值破坏该对称。

#### 28.11.2 五个 xy probe 列严格为零

实际 `Sym(2)` 第三个基向量为

```text
E_xy = [[0,s],[s,0]].
```

D4 fixture 中所有 cohesive 接触法向都严格平行 x 或 y 轴，所以对任意接触法向 `n`：

```text
n^T E_xy n = 2 s n_x n_y = 0.
```

同时

```text
tr(E_xy)=0.
```

故该方向既没有 active mechanical forcing，也没有 probe inventory debit / maintenance direct term：

```text
Q_xy = 0,
B_xy = 0,
D_xy = 0.
```

于是五个材料单元的 xy 响应列真值恒等为0，不需要时间传播。

#### 28.11.3 上/下臂只需传播一侧

`E_xx,E_yy` 在镜像下保持不变：

```text
R E_xx R^T = E_xx,
R E_yy R^T = E_yy.
```

因此上臂 probe `j=9,10` 与下臂 `j=12,13` 满足

```text
Q_12 = P_v Q_9,      b_12(t) = P_v b_9(t),
Q_13 = P_v Q_10,     b_13(t) = P_v b_10(t),
Abar P_v = P_v Abar.
```

线性初值问题唯一性立即给出

```text
v_12(t)=P_v v_9(t),
v_13(t)=P_v v_10(t).
```

目标输出也按 `P_h` 交换上/下材料，因此各自 owner 的 credit coordinate 完全相等；所有使用的范数在 signed permutation 下不变，所以 finite radius 与 tail radius 也完全相等。

故 15 个 probe 坐标中：

```text
5 个 xy：严格零，不传播；
2 个下臂 xx/yy：由上臂镜像精确得到；
真正独立传播列 = 8。
```

这不是近似降阶，也不改变真值球。

#### 28.11.4 checkpoint/resume 的逐有理数等价性

validated propagation 在每个 segment 边界的完整状态是

```text
(k, y_centre, y_radius, max_y_radius,
    {v_centre_j}, {v_radius_j}).
```

下一段是该状态与冻结 controls 的确定性 Markov 映射。若 checkpoint 将每个 `Fraction` 按精确 `(numerator,denominator)` 保存，恢复时先验证 schema 与全部 proof controls 完全一致，则恢复后的下一步输入与不中断运行逐项相同。因此由归纳法：

```text
resume trajectory == uninterrupted trajectory
```

逐 Fraction 成立。

checkpoint 频率只决定最多丢失多少已经计算但尚未落盘的工程工作，不进入物理、误差预算或判据。

判定：**D4 镜像降维与精确 checkpoint/resume 均可作为证明器工程根修。它们不能用于改变冻结 fixture、`tau_p`、`T`、`h` 或任何生命参数。**

### 28.12 每个 probe 列只传播自己的因果可达子空间

§28.11 消除了列之间的群对称重复；还可以从线性方程本身消除**单列内部永远不可达的零坐标**。这仍是精确代数降维，不是近似截断。

#### 28.12.1 tangent 状态的固定结构支撑图

在冻结 D4 gate 中，状态 tangent 写成

```text
delta z = [delta x; delta y].
```

其时间变系数矩阵始终具有

```text
A(t) = [[A_x,        0],
        [A_yx(t),    M]].
```

并且

```text
A_yx[:,k](t) = M_x[k] y(t).
```

因此定义一个与时间无关的有向结构图 `E_A`：

```text
x_c -> x_r     iff (A_x)_{r,c} != 0,
y_c -> y_r     iff M_{r,c} != 0,
x_k -> y_r     iff row r of M_x[k] contains any nonzero coefficient.
```

对 probe 列 `j`，seed 集合只包含：

```text
1. Q_j 的非零坐标；
2. B_x,j(t) 可能非零的机械坐标；
3. B_y,j(t) 可能非零的资源坐标.
```

令 `R_j` 为这些 seed 在 `E_A` 下的可达闭包。由于任意时刻 `supp A(t)` 都是 `E_A` 的子图，且 `supp b_j(t)` 永远包含于 seed 集合，所以坐标子空间

```text
V_j = {delta z : delta z_k=0 for k not in R_j}
```

对非齐次线性 ODE 前向不变：

```text
delta z_j(0) in V_j
=> delta z_j(t) in V_j for all t>=0.
```

证明只需对不可达坐标逐行看 ODE：其所有入边都来自不可达坐标，初值与直接 forcing 又都为0，因此导数恒为0；由解唯一性得到恒零。

#### 28.12.2 credit 不需要背着全部输出积分器

完整证明器曾为每个 probe 列同时积分五个

```text
H_k_dot = rho exp(-rho t) [C_k delta z + D_{k,j}],
k=0..4.
```

但列 `j` 的最终 `G_tau` 只读取其 owner `i=owner(j)` 的 `H_i`。所有 `H_k` 都是纯积分器：

```text
partial H_dot / partial H = 0,
partial delta z_dot / partial H = 0.
```

所以删掉 `k!=i` 的四个积分器既不改变 `delta z_j(t)`，也不改变 `H_i(t)`。每列的最小闭合证明状态就是

```text
[ delta z_j restricted to R_j ; H_owner(j) ].
```

原 §28 的全局 `A/C` 范数、tube bound、Taylor remainder 上界继续可用，因为限制到不变子空间后的 operator norm 不会超过完整空间所用的真上界。使用原上界只会让证书更保守，不会漏真值。

#### 28.12.3 冻结 D4 的精确维数结果

按上述结构图直接得到：

```text
xy probes:
  R_j = empty                         （§28.11 已证恒零）

只产生资源效应的轴向 probes:
  |R_j| = 9                           （source tangent 不可达）

产生机械位移的轴向 probes:
  |R_j| = 12 = 3 mechanical + 9 resource.
```

`S_env` tangent 不在任何 `R_j` 中：probe 不直接改变源库存，而 source 的线性方程也没有从 body/environment 返回 source 的入边，所以

```text
delta S_env(t) = 0
```

严格成立。

相比旧的每列

```text
20 tangent coordinates + 5 H coordinates,
```

真正需要做 Fraction Taylor 乘法的只有

```text
9 or 12 tangent coordinates + 1 owner-H coordinate.
```

判定：**因果支撑降维通过。证明器允许只在 `R_j + owner-H` 上执行 Taylor action；被删除坐标由线性 ODE 唯一性严格证明恒零。该降维不能改变任何物理参数、proof controls 或最终 truth-ball 判据。**

### 28.13 直接证明方向和/差：禁止“两个大球相减”浪费证书

§28.11 已经解析证明冻结 D4 fixture 的五个 `xy` probe 列恒等为0，因此每个材料单元的真实一阶边际张量严格是

```text
G_i = diag(g_x,i, g_y,i).
```

方向性与最大本征值只依赖两个标量

```text
s_i = g_x,i + g_y,i,
d_i = g_x,i - g_y,i.
```

旧做法分别给 `g_x,g_y` 做两个独立 truth ball，再事后相减，会把两边共有的库存、维护、基线误差重复算两次。线性响应本身允许更严格的直接证书。

#### 28.13.1 任意同-owner probe 线性组合仍满足同一个切线方程

对同一个材料单元的 probe 坐标 `a,b`：

```text
v_dot_a = Abar(t) v_a + b_a(t),    v_a(0)=Q_a,
v_dot_b = Abar(t) v_b + b_b(t),    v_b(0)=Q_b.
```

对任意固定实系数 `alpha,beta`，定义

```text
v_c = alpha v_a + beta v_b.
```

直接代入得到

```text
v_dot_c = Abar(t) v_c + [alpha b_a(t)+beta b_b(t)],
v_c(0)  = alpha Q_a + beta Q_b.
```

因此由线性 ODE 唯一性，`v_c` 就是两个响应的精确线性组合，不是近似。最终 owner-credit 也满足

```text
H_c(T) = alpha H_a(T) + beta H_b(T),
G_c    = alpha G_a + beta G_b.
```

这里 `c` 只是**证明空间里的虚拟切线方向**，不要求生命真的长一个非 PSD 的持久结构；物理 probe 仍保持原 canonical PSD 探索。

#### 28.13.2 对 D4 直接使用 sum / difference 两个虚拟方向

取

```text
p_+ = E_xx + E_yy,
p_- = E_xx - E_yy.
```

则 owner-credit 真值严格为

```text
G[p_+] = s = g_x + g_y,
G[p_-] = d = g_x - g_y.
```

`E_xx` 与 `E_yy` 都有 trace=1，所以差方向满足

```text
trace(p_-)=0.
```

于是对 `p_-`：

```text
Q_-  = Q_xx-Q_yy = 0,
B_y,-= 0,
D_-  = 0.
```

即结构库存 debit、维护项和 direct operating term全部**精确相消**。方向差只剩

```text
B_x,-(t) = phi(e_owner(t)) [Bx_unit,xx - Bx_unit,yy]
```

经过真实机械位移、空间资源输运后对 owner operating surplus 造成的后果。

这正是“方向本身是否有价值”的量，不混入两个方向共同拥有的各向同性成本/收益。

#### 28.13.3 原有 tail / tube 定理对虚拟方向原样成立

对任一同-owner 线性组合，只需重新定义该组合自己的低层量：

```text
B_x,c      = alpha B_x,a + beta B_x,b,
trace_c    = alpha trace_a + beta trace_b,
kF_c       = ||B_x,c||_2,
kP_c=kD_c  = |trace_c|,
q_c        = kappa_s |trace_c|,
by_c=d0_c  = c_a |trace_c|.
```

§27--28 的所有 bound 推导只使用这些 forcing 的范数/绝对值以及同一个 `Abar(t)` 真上界，所以原来的 `Lb,a0,a1,a2`、segment tube、Taylor remainder、无限 tail 公式继续成立。

尤其 difference 方向有

```text
q_-=by_-=d0_-=0,
```

因此不再为已经数学相消的公共库存/维护项支付证明半径。

#### 28.13.4 直接标量区间给出严格本征值判据

设 validated proof 直接得到

```text
s in [s_c-r_s, s_c+r_s],
d in [d_c-r_d, d_c+r_d].
```

由于 `G_xy=0` 精确成立，两个本征值就是 `g_x,g_y`，所以

```text
lambda_max = (s + |d|)/2,
anisotropy_gap = |d|.
```

区间下界可以直接写成

```text
anisotropy_lower = |d_c| - r_d,

lambda_max_lower
 = [s_c-r_s + max(0, |d_c|-r_d)] / 2.
```

因此预注册严格通过条件是

```text
anisotropy_lower > 0
and
lambda_max_lower > 0.
```

这不需要再构造 Frobenius tensor ball，也不需要把两个相关误差当成独立最坏情况相加。

判定：**直接 sum/difference contrast certificate 理论通过。它证明的是与原 `G_tau` 完全相同的两个线性组合，不改变 fixture、`tau_p`、`T`、`h` 或生命动力学。D4 当前 gate 的方向性应优先由该直接标量证书判定；旧 tensor/Weyl ball 保留为更一般的交叉表示，但不再要求用更松的证明方式浪费计算。**

### 28.14 checkpoint anytime certificate：已证明到哪里，就从哪里严格包住全部无穷未来

固定跑满 `T=20` 不是物理要求；真实目标一直是

```text
G_tau = integral_0^infinity rho exp(-rho t) g(t) dt.
```

`T` 只是证明层把有限传播和解析 tail 分开的算术位置。既然 checkpoint 已经给出某个时刻 `t0` 的严格 tangent/credit 球，就可以直接从该真状态推出**剩余全部无穷未来**的上界；若严格符号已经决定，就没有数学理由继续做重复 Fraction 传播。

#### 28.14.1 从 checkpoint 真状态出发的未来 tube

对任一 direct contrast probe `c`，在 `t0` 的 validated state 记为

```text
||delta x(t0)||_2 <= X0,
||delta y(t0)||_1 <= Y0.
```

这里可以从 proof centre/radius 安全取

```text
X0 = ||x_centre||_2 + r_v,
Y0 = ||y_centre||_1 + r_v.
```

机械块 `A_x=-H/drag` 且 `H` PSD，所以其半群在 l2 下非扩张；资源块 `M` 的正半群在 l1 下非扩张。全局低层真上界已有

```text
||B_x,c(t)||_2 <= kF_c,
||A_yx(t)||_(2->1) <= k,
||B_y,c(t)||_1 <= by_c.
```

令 `u=t-t0>=0`，variation of constants 直接给出

```text
X(u) <= X0 + kF_c u,

Y(u) <= Y0
       + (k X0 + by_c) u
       + (1/2) k kF_c u^2.
```

这不是从 `t=0` 重新最坏化，而是从已经认证的 checkpoint 真状态继续包络。

#### 28.14.2 剩余无穷 credit 的闭式绝对上界

owner operating-credit 的瞬时一阶响应满足

```text
|g_c(t)|
 <= d0_c + cx X(u) + cy Y(u).
```

定义

```text
P0 = d0_c + cx X0 + cy Y0,
P1 = cx kF_c + cy (k X0 + by_c),
P2 = (1/2) cy k kF_c.
```

因为寿命核为 `rho exp[-rho(t0+u)]`，并使用

```text
integral_0^infinity rho exp(-rho u) du     = 1,
integral_0^infinity rho exp(-rho u) u du   = 1/rho,
integral_0^infinity rho exp(-rho u) u^2 du = 2/rho^2,
```

得到从 checkpoint 到全部无穷未来的严格余项

```text
R_future(t0)
 <= exp(-rho t0)
    [P0 + P1/rho + 2 P2/rho^2].
```

当 `t0=0, X0=0, Y0=q_c` 时，恰好退化为 §27 的

```text
exp(-rho T) * [a0 + a1(T+1/rho) + ...]
```

在起点 `T=0` 的同一多项式族，因此这是旧 tail theorem 的状态化推广，不是新目标函数。

#### 28.14.3 checkpoint 直接给完整无限时真值区间

设 checkpoint 中 owner-H proof centre 为 `h_c`，统一 validated 半径为 `r_v`。由于 mixed-norm 球蕴含单个 H 分量误差不超过 `r_v`，完整无限时真值满足

```text
G_c(infinity)
 in [h_c-(r_v+R_future),
     h_c+(r_v+R_future)].
```

定义

```text
r_c^any = r_v + R_future.
```

对 sum/difference 两个直接 contrast：

```text
anisotropy_lower_any
 = |d_c| - r_d^any,

lambda_max_lower_any
 = [s_c-r_s^any
    + max(0, |d_c|-r_d^any)] / 2.
```

所以在任何 checkpoint，只要某个材料满足

```text
anisotropy_lower_any > 0
and
lambda_max_lower_any > 0,
```

就已经严格证明最终无限时 `G_tau` 存在正 anisotropic 方向；后续 segment 无论怎样变化都不可能推翻该结论，proof 可以立即结束。

反过来，若要严格提前证明“无正出生方向”，还可使用

```text
|d|_upper = |d_c| + r_d^any,
s_upper   = s_c + r_s^any,
lambda_max_upper = (s_upper + |d|_upper)/2.
```

只有所有材料都满足 `lambda_max_upper<0` 才可提前判严格负；否则继续证明，绝不把 unresolved 当失败。

#### 28.14.4 纪律

anytime 判据必须在读取 checkpoint 的 `H` centre/margin **之前**冻结。它只能：

```text
1. 用已经认证的状态；
2. 加上从当前时刻到 infinity 的解析最坏余项；
3. 提前结束已经数学决定的证明。
```

它不能改变 `tau_p`、fixture、物理参数、`h`，也不能依据 partial result 选择新方向或新环境。

判定：**checkpoint anytime certificate 理论通过。它与完整 `T=20 + tail` 证明同一个无限时 `G_tau`；若严格 margin 提前闭合，继续算到2000段只是重复证明算术，应停止。**

### 28.15 D4 可达机械子空间有严格谱隙：未来位移不能线性无限积累

§28.14 为了完全通用，只使用 `A_x` 半群非扩张，所以写成

```text
X(u) <= X0 + kF u.
```

对冻结 D4 这过于保守。当前 probe forcing 是内部成对法向力，不会激发机械零模；在它真正可达的机械子空间上，cohesive Hessian 有严格正谱隙。

#### 28.15.1 Hessian 与 probe forcing 具有同一个 range

把四条中心--臂 cohesive contact 的单位法向 incidence columns 组成矩阵 `D`。在 `r=r0` 的冻结平衡点，单 bond 二阶刚度为

```text
k_b = 6 E_b / Delta^2.
```

因此

```text
H = k_b D D^T,
A_x = -H/drag.
```

任意局部结构 probe 的机械 forcing 都是这些 contact 法向张力的线性组合；proof-space sum/difference contrast 仍只是这些 forcing 的线性组合。所以

```text
B_x,c(t) in Range(D) = Range(H) = Ker(H)^perp.
```

probe 的初始机械 tangent 为0；`A_x` 对 `Range(H)` 不变，因此真实机械 tangent 始终留在 `Ker(H)^perp`。刚体平移和 D4 其他 floppy 零模都不会被该 forcing 激发。

#### 28.15.2 exact-rational spectrum 给出 alpha=96

冻结 `A_x` 是对称有理矩阵，其特征多项式精确因式分解为

```text
det(lambda I-A_x)
 = lambda^6 (lambda+96)^2 (lambda+288)^2.
```

所以在 `Ker(H)^perp` 上

```text
||exp(A_x u)||_2 <= exp(-alpha u),
alpha = 96.
```

这不是浮点拟合。

#### 28.15.3 checkpoint 后机械真状态指数稳定

若 checkpoint 时刻 `t0` 有

```text
||delta x(t0)||_2 <= X0,
```

且 `0<=phi(e)<=1`、单位 forcing 范数为 `kF`，variation of constants 给出

```text
X(u)
 <= exp(-alpha u) X0
    + integral_0^u exp[-alpha(u-s)] kF ds

 = Xss + (X0-Xss) exp(-alpha u),

Xss = kF/alpha.
```

因此 mechanical tangent 永远有界。

#### 28.15.4 资源 tangent 最多线性增长，不再二次增长

继续使用已经通过的 resource l1-contractive semigroup：

```text
||A_yx||_(2->1) <= k,
||B_y||_1 <= by.
```

则

```text
Y(u)
 <= Y0 + integral_0^u [k X(s)+by] ds

 = Y0
   + (k Xss + by) u
   + k (X0-Xss) [1-exp(-alpha u)]/alpha.
```

即使 `X0<Xss` 仍成立，因为它是上一节严格 `X(s)` 上界的积分。

#### 28.15.5 剩余到 infinity 的闭式 credit bound

仍有

```text
|g(t0+u)| <= d0 + cx X(u) + cy Y(u).
```

寿命核为 `rho exp[-rho(t0+u)]`，并使用

```text
E_exp[exp(-alpha u)]   = rho/(rho+alpha),
E_exp[u]                = 1/rho,
E_exp[1-exp(-alpha u)] = alpha/(rho+alpha),
```

得到

```text
R_future_gap(t0)
 <= exp(-rho t0) * [
      d0
    + cx * (Xss + (X0-Xss) rho/(rho+alpha))
    + cy * (
        Y0
        + (k Xss + by)/rho
        + k (X0-Xss)/(rho+alpha)
      )
    ].
```

当前冻结 gate 中 `alpha=96`。这个 bound 删除了 §28.14 中由 `kF u` 假设产生的所有 `u^2` 未来增长项，没有引入任何新生命参数。

#### 28.15.6 适用边界

该谱隙收紧只对当前冻结 D4 gate 成立。未来真实形态变化后不能机械套用 `alpha=96`；必须重新从当时局部 mechanical operator 与 forcing range 证明相应谱隙。证明不了就退回 §28.14 通用界。

判定：**D4 mechanical-gap future certificate 理论通过。当前 direct-contrast checkpoint 优先使用 §28.15 闭式余项；它与 §28.14 证明同一个无限时 `G_tau`，只利用已冻结机械方程的严格谱隙缩小证明球。**

### 28.16 中心方向差的解析符号定理：`G_xx-G_yy > 0` 不再依赖微小数值 margin

§28.15 后，中心材料的 positive-eigenvalue 下界已经严格为正，但 direct difference 的数值量很小，继续用统一 truth-ball 夹其绝对值会浪费证明精度。冻结 D4 还允许进一步把**符号**解析证明出来。

#### 28.16.1 中心 difference 是单一 `-96` 机械模态

令中心材料的 proof-space difference forcing 为

```text
b_- = Bx_unit,xx - Bx_unit,yy.
```

对冻结 exact-rational `A_x` 逐项相乘得到

```text
A_x b_- = -96 b_-.
```

同时 §28.13 已证

```text
Q_-=0,  B_y,-=0,  D_-=0.
```

因此机械 tangent 必然具有

```text
delta x(t)=a(t)b_-,
```

且标量幅度满足

```text
a_dot = -96 a + phi(e_0(t)),
a(0)=0.
```

baseline 是正 Metzler 系统、`e_0(0)>0`，所以任意有限 `t` 有 `e_0(t)>0`，从而

```text
a(t)=integral_0^t exp[-96(t-s)] phi(e_0(s)) ds > 0,
t>0.
```

#### 28.16.2 difference credit 等于 owner 资源速率 tangent 的寿命积分

定义

```text
N = sum_k (b_-)_k M_x[k].
```

资源 tangent `z=delta y` 满足

```text
z_dot = M z + a(t) N y(t),
z(0)=0.
```

因为 difference 没有 maintenance/direct 项，owner operating-surplus tangent 正好是 owner resource-rate tangent：

```text
delta r_0^op = e_0^T z_dot.
```

故

```text
G_- = integral_0^infinity rho exp(-rho t) e_0^T z_dot dt.
```

`z(0)=0`，而稳定资源系统与指数寿命核使无穷远边界项为0。分部积分得到

```text
G_-
 = rho^2 integral_0^infinity exp(-rho t) e_0^T z(t) dt.
```

再对 `z` 做 Laplace resolvent。令

```text
l = (rho I-M)^(-T)e_0,
p^T = l^T N.
```

则

```text
G_-
 = rho^2 integral_0^infinity
   exp(-rho t) a(t) [p^T y(t)] dt.
```

所以只需证明标量 `q(t)=p^T y(t)` 对所有 `t>=0` 严格为正。

#### 28.16.3 baseline 精确降为7维，`q` 的 Laplace 变换是稳定有理函数

冻结资源条件保持 `y -> -y` 镜像，因此 baseline 精确落在7维不变子空间。对该 reduced system，直接由冻结有理矩阵消元得到

```text
Q(s)=Laplace[q](s)
 = C (5000 s+5291) P4(s)
   / [(8s+1) P5(s)],
C>0,
```

其中

```text
P4(s)=
 1600000000 s^4
 +7315360000 s^3
 +9736749184 s^2
 +3763784412 s
 +129147453,

P5(s)=
 1250000000000000 s^5
 +6610250000000000 s^4
 +9998257450000000 s^3
 +5073833760000000 s^2
 +726010776206298 s
 +6617692471563.
```

对 `P5` 做 Sturm exact-rational root isolation：5 个根均为简单负实根；再加显式极点 `s=-1/8`，所以 `q(t)` 是6个实衰减指数的线性组合。

#### 28.16.4 负残数被更慢的正残数严格支配

用 Sturm 有理隔离区间，并对

```text
R_i = Numerator(r_i) / Denominator'(r_i)
```

做纯有理 Horner interval evaluation，可严格得到下面足够的粗界（这些界故意比实际区间更宽，便于人工审计）：

```text
slow positive pole:
  0 < beta_0 < 1/100,
  R_0 > 3024 / 10^9,

exact pole:
  beta_1 = 1/8,
  R_1 > 18642 / 10^9,

first negative residue:
  beta_n1 > 1/5,
  |R_n1| < 19171 / 10^9,

second negative residue:
  beta_n2 > 1,
  |R_n2| < 27 / 10^9.
```

其余两个残数严格为正，可直接丢掉而不削弱下界。

因此

```text
R_0 + R_1
 > (3024+18642)/10^9
 = 21666/10^9,

|R_n1|+|R_n2|
 < (19171+27)/10^9
 = 19198/10^9.
```

严格幅度余量为

```text
21666/10^9 - 19198/10^9
 = 2468/10^9
 > 0.
```

又因为

```text
beta_0 < beta_1 < beta_n1 < beta_n2,
```

对任意 `t>=0`：

```text
R_0 exp(-beta_0 t)+R_1 exp(-beta_1 t)
 >= (R_0+R_1) exp(-beta_n1 t),

|R_n1| exp(-beta_n1 t)+|R_n2| exp(-beta_n2 t)
 <= (|R_n1|+|R_n2|) exp(-beta_n1 t).
```

所以

```text
q(t)
 > (2468/10^9) exp(-beta_n1 t)
 > 0
```

严格成立；被忽略的两个正残数只会进一步增大 `q`。

#### 28.16.5 中心 anisotropy 严格为正

对所有 `t>0`：

```text
rho^2 exp(-rho t) > 0,
a(t)>0,
q(t)>0.
```

因此

```text
boxed: G_- = G_xx-G_yy > 0.
```

这已经严格证明中心材料的方向性不是浮点误差、不是有限窗口选择、也不是 proof-radius 偶然。它只使用冻结 D4 物理、exact rational linear algebra、Sturm 根隔离和指数排序。

判定：**中心材料 `G_xx-G_yy>0` 的 anisotropy 理论门通过。当前 A124 zero-birth gate 只剩把已经 validated 为正的中心 `lambda_max(G_tau)` 下界固定成正式证据；不再需要继续数值夹 direction difference 的微小绝对值。**

### 28.17 A124 空间主动结构从零方向出生门正式关闭

§28.16 已经独立解析证明冻结 D4 fixture 的中心材料满足

```text
G_xx - G_yy > 0.
```

因此方向差不是浮点噪声、不是有限窗口效应，也不依赖 numerical truth-ball 对微小 difference 的夹逼。

同一套在任何结果读取前冻结的 proof controls：

```text
probe_mean_lifetime = 1,
T = 20,
h = 1/100,
```

在 exact-hex validated checkpoint 的第175段（`t=7/4`）上，用 §28.15 mechanical-gap checkpoint-to-infinity 余项直接得到中心材料完整无限时 `G_tau` 的严格本征值下界：

```text
lambda_max(G_tau, center)
 > 0.379158640785727588...
 > 29/100
 > 0.
```

这里 `29/100` 的比较是对 validated Fraction 的精确有理比较，不是对打印小数做比较。完整 exact Fraction 以无损十六进制形式保存于：

```text
reports/a124_zero_birth_proof.json
```

所以中心材料同时满足：

```text
1. lambda_max(G_tau) > 0,          正结构边际严格存在；
2. G_xx-G_yy > 0,                 方向偏好严格存在；
3. G_xy = 0                       由 §28.11 镜像/轴向几何严格给出。
```

因此从严格 `S=0` 出发，PSD projected structural flow 的正谱部分非零，并且最大方向不是各向同性退化：存在一个真实、由资源/机械后果决定的方向性结构出生方向。

这关闭的是**结构从零出生的局部边际门**，不是形态门、分裂门或 通用智能 门。它只允许下一步研究：一个材料单元的结构变化怎样通过真实微观物理改变邻近材料的结构边际，以及这种耦合是否会被局部动力学必然放大为空间组织。

判定：

```text
A124 zero-structure directional birth: PASSED.
```

后续禁止继续为本 gate 扫 `tau_p`、换 fixture、调物理参数或把剩余2000段 proof 跑完。其余传播已经是重复证明算术，应停止。

## 29. 从局部方向出生到空间自组织：真实结构耦合与动力学放大门

### 29.1 `K_ij != 0` 不是形态证明

§28.17 只证明了一个材料单元在 `S=0` 时存在严格正、严格有方向偏好的结构边际。下一问不是“结构能不能存在”，而是：

```text
某个材料单元的持久结构稍微改变
-> 当前机械/资源状态怎样改变
-> 其他材料单元以后再试探结构时的真实 G_tau 怎样改变
-> 这些局部影响进入结构动力学以后，是否形成会被放大的空间模式。
```

只证明

```text
K_ij = dG_i/dS_j != 0
```

最多说明“存在影响”，不能说明“会协同形成形态”。一个非零耦合也可能是负反馈，或者被本地库存成本、当前资源状态、PSD 投影、credit 记忆完全压掉。因此本 gate 必须分成：

```text
可表达：真实微观方程能产生跨材料结构耦合；
可达：耦合只通过真实机械/资源路径传播，局部 probe 能激发相关空间方向；
正边际：某些结构扰动使后续结构价值增加；
动力学放大：完整结构-资源闭环的非均匀扰动存在严格增长模式。
```

前3项都不能替代第4项。

### 29.2 持久结构扰动必须沿真实库存交易方向取导数

快状态仍记为

```text
z = [x, C_env, e_material, S_env].
```

持久结构场为 `S={S_i}`，临时 probe 为 `P={P_i}`。在一笔 causal probe 的条件轨迹里，慢结构冻结，真实快方程写成

```text
z_dot = F(z,S,P),
r_i^op = h_i(z,S,P).
```

当前源码有一个关键恒等式：active pair force 与 maintenance 都只通过

```text
T_i = S_i + P_i
```

进入快物理；probe 与 persistent structure 没有两套执行器。二者的库存都使用同一个 `kappa_s tr(.)` 账。

因此“给材料 `j` 增加一个持久结构方向 `H`”不能在固定 `e_j` 下取普通偏导。合法的物理切向必须同时满足

```text
delta S_j = H,
delta e_j = -kappa_s tr(H).
```

令 `Q_j H` 表示只在材料 `j` 的自由资源坐标写入上述 debit 的快状态向量，则物理结构导数定义成

```text
D^phys_{S_j:H}
 = D_{S_j:H} + D_z[Q_j H].
```

这里 `Q_j H` 本身已经带负号。等价地，标量写法就是

```text
partial_{S_j:H} - kappa_s tr(H) partial_{e_j}.
```

若固定 `e_j` 直接增加 `S_j`，就等于在导数里免费注入结构库存；这种 `K_ij` 一律作废。

### 29.3 `G_tau` 的完整状态导数必须拆成 `J_z` 与 `K_S`

对材料 `i` 的 infinitesimal local probe `P`，定义与 §25--28 相同的 normalized lifetime value：

```text
V_i(z,S;P)
 = integral_0^infinity rho exp(-rho t)
   h_i(z_P(t),S,P) dt,

rho = 1/tau_p,
z_P(0) = z + Q_i P.
```

其中条件轨迹表示“probe 至少活到当前积分时刻”；真实 exponential death 已由 survival weight 结算。于是

```text
G_i : P
 = D_P V_i(z,S;0)[P].
```

空间耦合不能只保存一个模糊的 `dG/dS`。完整 Fréchet 导数必须拆成：

```text
J_i[xi] : P
  = D_z (D_P V_i[P]) [xi],

K^0_ij[H] : P
  = D_{S_j} (D_P V_i[P]) [H]
  # 当前快状态 z 固定。
```

真正做一次“结构增加 + 库存 debit”的静态物理比较时：

```text
K^phys_ij[H]
 = K^0_ij[H] + J_i[Q_j H].
```

这个拆分不能省。真实运行中，过去的结构已经留下 `delta x/delta e/delta C` 历史；下一时刻的 credit 会同时读取

```text
delta G_i
 = J_i[delta z]
   + sum_j K^0_ij[delta S_j].
```

若把全部东西提前塞进 `K^phys`，再在完整状态动力学里保留 `delta z`，会把库存/状态后果算两遍。

### 29.4 光滑 reference 上 `J_z` 与 `K_S` 由混合切线方程直接给出，不做有限差分

沿任意无 probe 基准轨迹 `(z_0(t),S)`，记

```text
A(t) = F_z,
B_i(t)[P] = F_{P_i}[P],
E_j(t)[H] = F_{S_j}[H].
```

probe 一阶 tangent：

```text
X_dot = A X + B_i[P],
X(0)  = Q_i P.
```

若只扰动当前快状态 `xi`：

```text
Y_dot = A Y,
Y(0)  = xi.
```

若在固定当前 `z` 下扰动持久结构 `H`：

```text
Y_dot = A Y + E_j[H],
Y(0)  = 0.
```

二者与 probe 的混合 tangent `Z = D_Y D_P z` 满足精确二阶变分方程。对 state perturbation：

```text
Z_dot
 = A Z
   + F_zz[X,Y]
   + F_zP_i[Y,P],
Z(0)=0.
```

对 persistent-structure perturbation：

```text
Z_dot
 = A Z
   + F_zz[X,Y]
   + F_zP_i[Y,P]
   + F_zS_j[X,H]
   + F_P_iS_j[P,H],
Z(0)=0.
```

probe inventory debit 与 persistent inventory debit 都对 tensor 线性，所以没有隐藏的二阶初值项。

输出的混合一阶 credit integrand 同样直接二次求导。以 persistent structure 为例：

```text
chi_ij(P,H)
 = h_z Z
   + h_zz[X,Y]
   + h_zP_i[Y,P]
   + h_zS_j[X,H]
   + h_P_iS_j[P,H].
```

于是

```text
(K^0_ij[H]) : P
 = integral_0^infinity
   rho exp(-rho t) chi_ij(P,H,t) dt.
```

`J_i` 是同一公式去掉所有 `S_j` 直接项后的 state 版本。

这是 current ODE 在 `F,h` 对相关变量 `C^2` 的 reference 上的精确 mixed sensitivity；没有 finite-difference epsilon，没有“加一点结构跑两次”的经验步长，也没有 task loss。若 reference 只分段 `C^2`，则本式只能在确定的一侧分支上作为方向二阶变分使用，不能把不存在的经典 Hessian 强行拼出来。

### 29.5 当前 `S=0` D4 上该二阶响应严格存在

第一实现 gate 继续使用 §28.9 已冻结 D4，只作为公式/因果响应验收，不拿它直接冒充形态世界。该基准满足：

```text
1. 所有 current cohesive edges 严格位于 r0=1；
2. 所有 non-edge 与 finite-support cutoff 有正距离；
3. baseline geometry 在 S=P=0 时严格静止；
4. resource baseline 是有限维 Metzler 线性系统；
5. phi、compact kernel 及当前支撑分支上的二阶导数都有界。
```

这里必须补一个此前遗漏的正则性边界：当前 `CohesiveBond` 在 `r=r0` 的压缩支与拉伸支满足 `U'`、`U''` 连续，但 `U'''` 跳变。因此 force field 在冻结 D4 平衡点是 `C^1`、分段 `C^2`，**不是经典 `C^2`**。所以 §28 的一阶 `G_tau` 完全合法，但当前点的 `DG_tau/D S` 一般只能定义成沿物理结构方向的单侧/Hadamard-Bouligand 导数。

对任一固定合法方向 `H_i >= 0`，定义真实原子交易后的单侧结构路径

```text
S(epsilon)=epsilon H,
e(epsilon)=e0-epsilon kappa_s tr(H),
epsilon -> 0+.
```

并先在每个 `epsilon>0` 的真实轨迹上定义 probe gradient `G_tau(epsilon H)`，再取

```text
D_H^+ G_tau
 = lim_(epsilon->0+) [G_tau(epsilon H)-G_tau(0)]/epsilon.
```

只要该方向的一阶 bond-length tangent 在某时间区间内严格落在 compression 或 tension 一侧，相应分支的 §29.4 mixed tangent 就给出这一单侧导数；若一阶 bond tangent 为0或换号，则必须分段/使用广义方向导数，禁止用任意 `epsilon` finite difference 猜一个 Hessian。

§27--28 已给 first tangent 的多项式/指数加权可积界；每个固定光滑侧分支上的 directional mixed tangent forcing 仍只是 bounded second derivatives 乘 first tangents，所以至多增加有限阶多项式增长。对任意 `rho>0`：

```text
integral_0^infinity
  rho exp(-rho t) polynomial(t) dt < infinity.
```

故光滑 reference 上 `J_i`、`K^0_ij`、`K^phys_ij` 是良定义有限线性/双线性算子；当前冻结 D4 的正确对象则是有限的方向映射 `D_H^+G_tau`，它不要求对 `H` 线性。

同理，未来真实形态落在 `r=r_c` 等 branch boundary 时也必须使用一侧/广义导数；禁止加一个 epsilon 距离阈值把 branch boundary 假装光滑。

### 29.6 `K` 是只读理论对象，不允许变成新的全局控制网络

`K_ij` 只用于回答“当前局部物理已经隐含了什么空间反馈”。runtime 生命绝不读取、存储或执行 `K_ij`。真实运行仍只有：

```text
局部 S_i/P_i/e_i
-> 当前 pair mechanics / local resource transport
-> 每个材料自己的 realized r_i^op
-> 异步 probe sample
-> 本地 Ghat_i
-> 本地 projected structure flow.
```

有效的远距离 `K_ij` 若非零，只能由一串真实 mechanical/resource paths 在时间中传播出来；不存在 component id、body reward 或中央 broadcast。

特别地，若在当前 fast causal graph 中从材料 `j` 到材料 `i` 的输出没有任何有向路径，则 mixed tangent 的相应坐标保持严格0，由 ODE 唯一性直接得到

```text
K_ij = 0.
```

所以有效耦合不是预装 fully-connected structure network。

### 29.7 真正的“会不会放大”必须看完整理想闭环 Jacobian

先定义一个**理想精确信用系统**作为必要筛选器；它让结构瞬时读到当前真实 `G_tau(z,S)`，因此比实际 finite-gain/noisy `Ghat` 拥有更多信息。若连这个上界系统都没有空间放大，禁止靠 estimator noise 偶然造形态。

令

```text
B(z,S,G)
```

表示 §23/当前 `structure_rates()` 的 PSD projected structure rate（含 `phi(e)`、positive/negative spectral parts 与未来 corotation；不含库存 debit 本身）。令 `F_op(z,S)` 表示已有 mechanics + transport + active-work + maintenance 的快状态率，但不重复计 `e <-> S` principal。则理想闭环是

```text
S_dot = B(z,S,G_tau(z,S)),
z_dot = F_op(z,S) + Q_S S_dot.
```

其中 `Q_S` 正是

```text
(Q_S S_dot)_{e_i}
 = -kappa_s tr(S_dot_i),
```

与当前 `structure_rates()["resource_dot"]` 一致。

在 PSD projector 与 spectral positive/negative map 可微的 regular reference 上，定义

```text
C_z = B_z + B_G J,
C_S = B_S + B_G K^0.
```

完整理想闭环线性化严格为

```text
L_ideal = [ F_z + Q_S C_z,   F_S + Q_S C_S ]
          [ C_z,             C_S           ].
```

这才是空间扰动真正看到的反馈算子。`K^phys` 不能直接塞进 `C_S`，否则 `Q_S`/`delta z` 的物理库存后果会被重复计算。

若参考点位于 PSD 边界或 `G` 有零特征值，普通 Jacobian 要换成 projected dynamical system 的 Bouligand/一侧方向导数；禁止靠 machine tolerance 把边界改成 interior。

### 29.8 空间组织必须是非均匀模式自身的动力学结果

对具有物理对称群 `Gamma` 的 reference state，令 `R_g` 是群元素对完整 perturbation state `(delta z,delta S)` 的真实坐标/材料置换作用。若 reference 与局部方程都保持该对称，则

```text
R_g L_ideal = L_ideal R_g.
```

定义唯一的 symmetry-preserving projector

```text
P_0 = (1/|Gamma|) sum_{g in Gamma} R_g,
P_perp = I-P_0.
```

`P_0` 只保留不破坏 reference 对称性的扰动；`P_perp` 是所有真正 symmetry-breaking spatial perturbations。这里没有手写“颈部模式”“分裂轴”或“肌肉环”。

若 reference 上 `L_ideal` 为常系数，只有出现

```text
exists v in Range(P_perp), v != 0,
L_ideal v = lambda v,
Re(lambda) > 0,
and v has nonzero structure component
```

才证明一个非均匀结构模式在一阶动力学中指数放大。

对非定常但始终保持 `Gamma` 对称的 base trajectory，改用 variational propagator

```text
Phi_dot = L_ideal(t) Phi,
Phi(0)=I.
```

`P_perp` 仍是不变子空间。有限时间只能在严格证明

```text
sigma_max(P_perp Phi(T,0) P_perp) > 1
```

时说“存在 symmetry-breaking amplification”；要宣称持续形态形成，还必须进一步证明这种增益不会只是随后消失的 transient。

### 29.9 probe reachability 与动力学放大分开证明

§23 已证明每个有资源材料的 local PSD probe covariance 在 `Sym(d)` 上正定。若各材料 probe 独立，则 stacked structure-field probe covariance 是 block-positive-definite。因此任意非零空间 mode `H={H_i}` 都满足

```text
Var(sum_i H_i : zeta_i) > 0
```

只要该 mode 至少在一个有资源材料上非零。

所以一旦真实闭环存在 symmetry-breaking unstable mode，局部随机 probe 不会因为“采不到那个方向”而自锁。有限时间里只能得到非零触达概率；若持续生态满足某相关材料

```text
integral_0^infinity nu_probe phi(e_i(t)) dt = infinity,
```

则 probe birth 反应会重复发生，任何开集方向都会被反复采样，才有资格谈 almost-sure stochastic reachability。有限源 fixture 不能偷换成“有限时间必然随机到一次”。

### 29.10 本节判定与第一个实现动作

本节已经闭合：

```text
1. naive dG/dS 在固定 e 下违法；物理库存 tangent 已定义；
2. 完整 DG_tau 必须拆成 J_z 与 K^0_S；
3. 光滑 reference 上 J/K 有 exact mixed-tangent 方程，不用有限差分；当前 D4 equilibrium 必须改用单侧方向版本；
4. 当前冻结 D4 上一阶 G_tau 严格存在；二阶 coupling 的存在性由 §30–31 的 compression-side 方向定理单独处理；
5. K 只读，不进入 runtime，因果断开时 K_ij 严格为0；
6. 完整理想闭环 Jacobian L_ideal 已由真实 resource principal 账推导；
7. 非均匀空间模式必须在 L_ideal / Phi 的 symmetry-breaking 子空间中严格放大；
8. probe reachability 与动力学 amplification 是两个不同证明义务。
```

但尚未计算任何 `J/K`，也尚未证明任何 symmetry-breaking mode 增长。实际 fixed-gain stochastic `Ghat` 还有 lag/noise；即使 `L_ideal` 通过，也只能进入下一 stochastic-dynamics gate，不能直接宣称 runtime 必然成形。

判定：**空间结构耦合的守恒导数身份与光滑情形表达门通过；当前 `r=r0` D4 的实际 coupling 必须遵守 §30–31 的单侧方向门。mixed-response 公式/交易身份证已经通过，但它不等于当前 D4 已存在经典 Hessian。**

## 30. 第一份空间耦合/放大证书的结果前预注册

§29 的 mixed-response 公式验收完成以后，任何 `J/K` 数值读取之前，第一份 coupling fixture 与判据固定如下。若结果不通过，只能回理论；禁止换一个更容易出图样的资源场。

### 30.1 完全 D4 对称的身体与环境

材料几何继续使用 §28.9 的 D4 cross：

```text
m0=(0,0)
m1=(1,0)
m2=(-1,0)
m3=(0,1)
m4=(0,-1)
```

初始材料自由资源固定为 `e_i(0)=1`，并取 `S_i(0)=0`。普通 cohesive material、drag、`LocalStructureConfig`、`probe_mean_lifetime=1` 全部保持当前 canonical 默认值，不复制 coupling 专用 phenotype。

环境仍使用四个正方形控制体

```text
(-1/2,-1/2), (-1/2,1/2), (1/2,1/2), (1/2,-1/2),
V_a=1/4.
```

但本 gate 不再使用 §28.9 的左/右资源梯度。初始环境浓度冻结为

```text
c_env(0)=[1,1,1,1],
C_env(0)=[1/4,1/4,1/4,1/4].
```

有限 source inventory 仍为 `S_env(0)=2`。source raw weights 固定成

```text
[1,1,1,1] -> normalized [1/4,1/4,1/4,1/4],
```

outflow weights 固定成 `[1,1,1,1]`。环境扩散四条边、conductance、environment/material exchange、material internal exchange、source rate、loss rate 全部沿用 §28.9：

```text
G_edge=1/4,
environment_exchange_conductance=3/4,
environment_exchange_cutoff=5/4,
material_exchange_conductance=1/2,
source_rate=1/8,
loss_rate=1/8.
```

因此完整无结构 baseline 对正方形二面体群 `D4` 严格协变；资源条件不再替系统预选 x/y 方向。

### 30.2 群作用与“非均匀”不能靠肉眼定义

令 `Gamma=D4` 的8个刚体对称作用同时旋转/反射空间坐标、置换四个臂和四个环境节点，并对每个二阶结构张量做 `S_i -> R S_i R^T`。在完整 perturbation state `u=(delta z,delta S)` 上记群表示为 `R_g`，预注册

```text
P0 = (1/8) sum_{g in D4} R_g,
Pperp = I-P0.
```

`Pperp` 检测真正破坏整个 fixture D4 对称性的 perturbation。

但 D4-invariant 状态仍可因“中心/边界”而具有真实空间结构，所以额外定义结构图梯度：

```text
E_gradS(v)
 = sum_(0,j), j=1..4 ||delta S_0-delta S_j||_F^2
   + (1/4) sum_(j,k adjacent arms) ||delta S_j-delta S_k||_F^2.
```

它在共同刚体坐标变换下不变。只有 `E_gradS(v)>0` 才把 mode 记为真正 spatially nonuniform；全材料完全相同的结构变化不算形态组织。

### 30.3 第一张证书只证明“空间不均匀度放大 onset”，不偷换成完整形态

`S=0` 位于 PSD 边界，而且 symmetric base 本身可能开始长结构，所以本 gate 不假装存在一个静止线性平衡点。使用 §29 的 ideal exact-credit 闭环及其 Bouligand/一侧变分。

原先写成 `d/dt ||delta u||_*^2>0` 还不够：即使总扰动变大，也可能只是其空间均匀部分变大，真正的结构差异反而缩小；并且资源块使用 `l1` 时该平方范数在零分量处也不是普通二次型。因此第一 gate 直接测量已经预注册的空间结构梯度能量 `E_gradS`。

令 `U_0(t)` 是 ideal exact-credit 的 D4 对称基准轨迹；对一个合法物理初始结构方向 `H={H_i}`，`H_i>=0`，定义带库存交易的邻近轨迹

```text
S_epsilon(0)=epsilon H,
e_epsilon,i(0)=e_i(0)-epsilon kappa_s tr(H_i),
epsilon>0.
```

其单侧变分记作

```text
xi_H(t)=lim_(epsilon->0+) [U_epsilon(t)-U_0(t)]/epsilon.
```

第一 gate 的严格通过条件改为：

```text
存在一个合法 H_i>=0，
E_gradS(xi_H,S(0))>0，

并且在 t=0+ 的完整 ideal closed-loop 中
D_t^+ E_gradS(xi_H,S(t)) |_(0) > 0.
```

因为 `E_gradS` 本身只用 Frobenius 差和固定身体邻接图，它是光滑二次型、坐标协变，并且只测真正的结构空间不均匀度；快状态 `delta z` 仍完整进入 `xi_H,S_dot` 的计算，只是不再拿一个混合量纲总范数冒充“形态”。

### 30.3a PSD 锥顶不可能存在非零纯 `Pperp` 结构切向

在 `S=0`，每个材料的合法结构切向都是 `H_i>=0`。群作用只做材料置换和正交共轭，因此保持 PSD 与 trace。若 `H` 非零，则

```text
T(H)=sum_i tr(H_i) > 0.
```

而 `T(R_g H)=T(H)`，故

```text
T(P0 H)=T(H)>0.
```

因此

```text
Tangent_PSD(0) intersect Range(Pperp) = {0}.
```

也就是说，从严格零结构出发要求一个非零合法扰动同时满足 `P0 H=0` 是数学不可能，不是模型失败。**spontaneous D4 symmetry breaking 不能在 PSD cone apex 用纯 `Pperp` 一阶模来验。**

本 gate 只允许证明 geometry/boundary-driven spatial organization onset。纯 `Pperp` 对称破缺必须等 D4 对称基准结构实际长到允许 signed tangent 的相对内部后，再做下一门 variational stability；若永远进不了该内部，则不能宣称 spontaneous symmetry breaking。

### 30.3b D4-invariant 合法零态切锥只有三个生成方向

为了不在结果出来后挑“好看的 H”，当前 D4-invariant feasible cone 在任何 coupling 数值读取前解析降维。

中心材料在完整 D4 下不变，所以其 invariant PSD tensor 只能是

```text
H_center = c I, c>=0.
```

右臂的 stabilizer 包含关于径向轴的镜像，因此其 invariant tensor 在 `(radial,tangential)` 基中必须对角；PSD 给两个非负系数。其他三臂由 D4 旋转得到。因此整个 D4-invariant legal tangent cone 恰好是三维正锥：

```text
H = a H_C + b H_R + c H_T,
a,b,c >=0,
```

其中

```text
H_C:  center=I, all arms=0;
H_R:  center=0, each arm=n_i n_i^T;
H_T:  center=0, each arm=t_i t_i^T.
```

这三个生成元与任何 coupling 结果无关。第一证书必须在这个完整三维锥上判 `D_t^+ E_gradS>0` 的存在性；不能计算后再新增第四个结构模板。若证书只能在该锥外找到方向，本 gate 不算通过。

### 30.4 为什么这一步还不等于“身体会形成稳定形态”

严格正的 `t=0+` 一侧增益只证明**非均匀扰动开始被动力学放大**。它排除了“所有结构扰动都立即衰减”，但不保证后续不会回落。

因此第一张 coupling certificate 通过后，下一理论门必须继续证明：

```text
持续/累计放大
-> 非线性饱和或稳定结构
-> 才允许真正形态运行。
```

禁止把一个正瞬时导数写成“已经必然形成颈部/分裂”。

### 30.5 预注册纪律

在第一次读取任何 `J_z`、`K^0_S` 或 `L_ideal` coupling 数值以前已经冻结：

```text
fixture geometry,
resource symmetry,
source/outflow symmetry,
tau_p=1,
physical phenotype,
D4 group action,
P0/Pperp,
E_gradS definition,
onset pass/fail semantics,
D4-invariant legal tangent cone generators H_C/H_R/H_T.
```

允许以后改变的只有证明算术精度/区间宽度；它们不能进入生命动力学。

判定：**第一份 coupling fixture 与 onset 判据预注册完成。由于当前 cohesive equilibrium 只 `C1/piecewise-C2`，下一步不再假装存在全局线性 `K`；只实现上述三维合法锥上所需的 validated one-sided lifetime directional response `D_H^+G_tau`，再组装 ideal closed-loop 的 `D_t^+E_gradS`。仍禁止形态、分裂和训练。**

## 31. D4 零态 coupling 的单侧分支定理与最小九标量证书

### 31.1 三维合法锥的机械分支在结果计算前已经可解析决定

记 §30.3b 的任意 D4-invariant 合法方向为

```text
H = a H_C + b H_R + c H_T,
a,b,c >= 0.
```

冻结 D4 cross 的每条中心--臂 bond 都位于 `r0=1`，active contact kernel 的精确值为

```text
w0 = (1-1/(5/4)^2)^2 = 81/625 > 0.
```

cohesive compression stiffness 为

```text
k_b = 6 E_b/Delta^2 = 96,
```

且 drag=1。D4-invariant 扰动下中心的四个 active force 精确相消，四个臂只沿各自径向运动。令 `q(t)` 为任一中心--臂 bond 的一阶长度变化，`e_C(t),e_A(t)` 分别为零结构 D4 baseline 的中心/臂自由资源。则

```text
q_dot
 = -96 q
   - w0 [a phi(e_C(t)) + b phi(e_A(t))],
q(0)=0.
```

baseline 是正 Metzler 资源系统且所有 material resource 初值为1，所以任意有限 `t` 都有

```text
e_C(t)>0,
e_A(t)>0,
phi(e_C),phi(e_A)>0.
```

因此若 `a+b>0`：

```text
q(t)
 = - integral_0^t exp[-96(t-s)]
     w0[a phi(e_C(s))+b phi(e_A(s))] ds
 < 0,
t>0.
```

更强地，对任意足够小但真实的 `epsilon>0`，当实际 bond 恰在 `r=r0` 时，cohesive force 为0而 active radial force 严格向内，所以向量场指向 `r<r0`；轨迹不能从 compression 侧穿回 `r>r0`，因为每次到达 `r0` 时同一个严格向内条件仍成立。故

```text
a+b>0
=> r_epsilon(t)<r0 for every t>0.
```

所以所有含 `H_C` 或 `H_R` 的单侧 coupling 都必须使用 **compression branch**，不是由 autograd/数值 epsilon 选择分支。

若 `a=b=0,c>0`，每个臂只有 tangential projector，而其唯一 contact normal 是 radial：

```text
n_i^T H_T,i n_i = 0.
```

中心又没有结构，因此 active mechanical force 严格为0。资源变化不进入 `S=0` ordinary cohesive mechanics，所以无 probe 的 pure-`H_T` 基轨迹满足

```text
x_epsilon(t)=x0,
r_epsilon(t)=r0
```

精确成立；它只通过初始 inventory debit、maintenance 和后续 resource transport 改变状态。

### 31.2 probe 也只需使用真实 PSD 方向；不需要负结构虚拟基

对当前 D4-invariant base，结构边际的群约束是：

```text
center: G_C = g_C I,

right arm:
G_A = g_R n n^T + g_T t t^T,
```

其他臂由 D4 旋转得到，所有 `xy` 交叉项由 stabilizer reflection 严格为0。

所以完整 base `G_tau` 只需三个真实 PSD probe 读出：

```text
P_C = I on center,              gives 2 g_C;
P_R = n n^T on one arm,         gives g_R;
P_T = t t^T on the same arm,    gives g_T.
```

对 persistent direction 也只需 §30 的 `H_C,H_R,H_T`。因此第一 coupling certificate 的全部 lifetime second response 只有

```text
3 persistent directions x 3 local probe readouts = 9 scalars.
```

不计算 15x15 `K`，不在结果后挑模式。

### 31.3 为什么这9个量就是同一个物理 functional 的单侧二阶导

在一笔 probe 的条件生存轨迹里，persistent `S` 与 temporary `P` 对快物理只通过

```text
T=S+P
```

进入 active force 和 maintenance；两者开始时又都用同一个库存本金交易

```text
delta e_i=-kappa_s tr(delta T_i).
```

对材料输出 `i` 定义真实 lifetime functional

```text
V_i(T)
 = integral_0^infinity rho exp(-rho t)
   h_i(z_T(t),T) dt,

z_T(0)=z0+Q T.
```

这里 `T` 在条件轨迹中保持，指数 survival weight 仍来自 probe 自身 death hazard。对合法 PSD 方向 `H,P`：

```text
G_i(0):P = D_P^+ V_i(0),

(D_H^+ G_i):P
 = D_H^+ D_P^+ V_i(0).
```

取 `epsilon,delta>0`，`T=epsilon H+delta P`。若 `H/P` 中任一含 radial active component，则 §31.1 保证所有被驱动 bond 立即进入 compression 侧；若二者都只含 tangential component，则几何严格不动。故从正象限内部接近 `(0,0)` 时，使用的物理分支唯一，不存在“epsilon 取正还是负”的任意选择。

在 compression branch 内，cohesive radial force 对 bond extension 是线性的；其所需二阶方向系数连续延伸到 `(epsilon,delta)=(0,0)`。因此上述9个正象限 mixed derivative 都严格存在。它们不要求把 `V` 延拓到负结构区域。

### 31.4 用 bivariate physical jet 直接传播二阶响应

对固定 `(H,P)` 写

```text
z_(epsilon,delta)
 = z0
   + epsilon Y
   + delta X
   + epsilon delta Z
   + o(epsilon delta)
   + pure-square terms.
```

初始库存交易对 `T` 严格线性，所以

```text
Y(0)=QH,
X(0)=QP,
Z(0)=0.
```

在 §31.1 已确定的物理侧分支上，直接对**真实快 ODE**做二变量 jet 展开。其 cross coefficient 与传统记号完全一致：

```text
Y_dot = F_z Y + F_T[H],
X_dot = F_z X + F_T[P],

Z_dot
 = F_z Z
   + F_zz[Y,X]
   + F_zT[Y,P]
   + F_zT[X,H]
   + F_TT[H,P].
```

输出 cross coefficient：

```text
chi_i(H,P)
 = h_z Z
   + h_zz[Y,X]
   + h_zT[Y,P]
   + h_zT[X,H]
   + h_TT[H,P].
```

所以

```text
(D_H^+ G_i):P
 = integral_0^infinity
   rho exp(-rho t) chi_i(H,P,t) dt.
```

实现优先用 bivariate jet 逐项通过当前 mechanics/resource formulas，而不是手写一张容易漏项的 Hessian。jet 的 `epsilon*delta` 系数就是上式；它仍然不是 finite difference。

### 31.5 baseline `g_C,g_R,g_T` 的严格符号是二阶门的前置条件

在 `S=0`，当前 structure law 是

```text
S_dot_i
 = Pi_TPSD(0) [M_+ phi(e_i) G_i,+]
 = M_+ phi(e_i) G_i,+.
```

若某个 D4 scalar `g` 严格为正，则该谱方向在零态附近属于 smooth positive branch；若 `g=0`，positive-part map 本身非光滑；若 `g<0`，从 `S=epsilon H>0` 一侧允许 finite negative removal rate，而 `S=0` 上投影为0，普通 vector-field directional derivative不能直接使用。

所以在读取9个 coupling scalar 以前先固定一个独立前置 gate：只用已经通过的 §27–28 **first-order validated response**，在 §30 完全 D4 对称 fixture、同一个 `tau_p=1` 上严格认证

```text
g_C,
g_R,
g_T.
```

判定在结果前固定为：

```text
all three strictly positive:
  允许进入 §31.6 二阶 ideal-onset certificate；

any interval touches 0:
  结论=未证，先收紧证明算术；不得调 phenotype；

any scalar strictly negative:
  当前 smooth-onset route 不适用，返回 projected nonsmooth solution-map 理论；
  不得把负值 clip 成0后继续算 Jacobian.
```

这一步不是新的物理扫描；fixture、tau、phenotype 已在 §30 先验冻结。

### 31.6 三维坐标中的空间不均匀度与唯一 onset 判据

对 D4-invariant structure variation

```text
H=a H_C+b H_R+c H_T
```

§30 的结构图梯度可精确降成

```text
E_gradS(a,b,c)
 = 4[(a-b)^2+(a-c)^2]
   +2(b-c)^2

 = [a b c] L [a b c]^T,

L = [[ 8,-4,-4],
     [-4, 6,-2],
     [-4,-2, 6]].
```

`L>=0` 且唯一零方向是 `(1,1,1)`，即所有材料同样的 isotropic structure。

若 §31.5 证明三个 base scalar 都正，则 positive spectral map 与 zero-state tangent projection 在这三个 D4 通道上都局部退化成恒等映射。令

```text
s=[s_C,s_R,s_T]^T
```

表示 D4 structure coefficient，ideal exact-credit flow 在 `t=0` 的单侧线性化可写成

```text
delta s_dot = A_struct^+ delta s.
```

`A_struct^+` 的每一列由两部分组成：

```text
1. phi'(e) * physical resource-debit/state tangent * base g;
2. phi(e) * 对应的 D_H^+ g_{C/R/T} 九标量列.
```

并乘固定 `growth_mobility`；库存 principal 已经包含在 physical state tangent 中，不能再加第二次。

于是预注册 onset 条件等价于：存在

```text
h=(a,b,c)>=0,
h^T L h > 0,
```

使

```text
D_t^+ E_gradS
 = 2 h^T L A_struct^+ h
 > 0.
```

因为只需判断三维正锥上的一个齐次二次式，最终证书必须对**整个** `a,b,c>=0` 锥做解析/区间判定；禁止看完9个数再挑一个未经预注册的结构模板。

### 31.7 二阶 validated propagation 的证明对象与收敛门

9个 mixed response 仍然是无限寿命积分，不能用普通 autograd ODE 或 finite-difference convergence 当证明。当前 fixture 的 baseline `y(t)` 继续是 exact-rational Metzler linear system；`X,Y` 是 §28 已有的一阶 tangent。新增 `Z` 是同一个 stable mechanical/resource triangular operator 驱动的线性方程，其 forcing 是 baseline 与 `X,Y` 的已知有界双线性函数。

有限区间 proof state 对每个 `(H,P)` 只需

```text
[ baseline y ; X_P ; Y_H ; Z_HP ; mixed owner-credit ].
```

每段都使用：

```text
baseline y truth ball;
X/Y first-tangent truth balls;
compression-side bivariate jet 的 exact rational centre;
对同一 certified tube 做 outward rational interval evaluation，
得到 mixed forcing 的逐坐标真区间与 Lipschitz/time-variation 上界.
```

机械 diagonal block仍是 `A_x<=0`，resource diagonal block仍是 l1-contractive `M`；因此误差传播不得用 `exp(||A_x||T)` 这种会把稳定 `96` 模写成爆炸的粗界。沿 §28 的 block-contractivity 递推，若每段 mixed model/证明误差满足

```text
ell2_k + eta2_k <= C2 h^2
```

且进入段首的证书半径为 `r2_k`，则存在由当前 certified tube 直接计算的有限 `L2` 使

```text
r2_(k+1) <= (1+L2 h) r2_k + C2 h^2.
```

固定 finite horizon `T` 上由离散 Gronwall：

```text
r2_N <= C2 [(exp(L2 T)-1)/L2] h = O(h).
```

证明层的 dyadic centre/interval width仍必须随 `h` 自动收紧到 `O(h^2)` per segment；不能固定 tolerance 后靠重复步长实验宣称收敛。

无限未来方面，§28.15 已证明所有 radial mechanical first tangent 在可达子空间有 gap `alpha=96`；pure tangential channel 的 mechanical tangent恒0。故 `X_x,Y_x` 有界，resource first tangents至多线性；mixed mechanical forcing至多线性，`Z_x` 至多线性有界滤波，mixed resource tangent至多低阶多项式增长。于是可从 checkpoint 真状态和当前 coefficient bounds构造

```text
|chi(t0+u)| <= p0+p1 u+...+pm u^m
```

的有限显式多项式上界，从而

```text
R2_future(t0)
 <= exp(-rho t0)
    sum_k p_k k!/rho^k.
```

这与 §27–28 是同一种真实 exponential-lifetime tail，不引入新的 future window。

判定：**D4 零态 coupling 的正确单侧数学对象、唯一物理分支、9标量最小表示、base-G 前置符号门、三维 onset 二次型和 validated 收敛要求已经闭合。§31.5 的三个 first-order base scalar 已由 `reports/a124_symmetric_sign_certificate.json` 严格认证为全正；下一步只实现9个 validated one-sided second directional scalar，并对整个 `a,b,c>=0` 正锥判定 `D_t^+E_gradS`。仍禁止形态运行。**

### 31.8 §31.5 完全 D4 对称 base-G 三标量正式通过

预注册 fixture、`tau_p=1`、`T=20`、`h=1/100` 均未改变。`tools/a124_symmetric_sign_certificate.py` 只传播 `g_C/g_R/g_T` 三条 first-order validated tangent，并在每25段用 §28.15 mechanical-gap infinity remainder 做严格 anytime 判定。

正式 report：`reports/a124_symmetric_sign_certificate.json`。该 runner 历史字段 `g_C` 实际保存的是中心 isotropic probe 的 trace response `G:I=2g_C`；这不影响当时的符号 gate，但从本节起固定标量坐标为 `g_C=(G:I)/2`，禁止把 trace response 直接当 `g_C`。证明在 `t=2.25` 自动提前结束，规范化后得到：

```text
g_C in [0.726669994461366332, 1.8888508869732867735],
g_R in [0.059366989213366321, 1.178684866413572091],
g_T in [0.069206009520527317, 1.168836261649348657].
```

所以

```text
g_C>0,
g_R>0,
g_T>0
```

全部严格成立。该结论只解决 zero-state positive-branch 前置条件，不等于已经证明空间不均匀结构会放大。现在允许进入 §31.6--31.7 的9个 one-sided mixed lifetime response；禁止回头扫 `tau_p`、改 fixture 或继续把 first-order proof 跑到 `T=20`。

### 31.9 九个 one-sided mixed response 的正式 validated 传播规则预注册

在读取任何9个 mixed lifetime response 结果之前，正式冻结：

```text
fixture = §30 完全 D4 对称 fixture；
probe_mean_lifetime tau_p = 1；
rho = 1；
horizon T = 20；
proof step h = 1/100；
checkpoint cadence = 25 steps；
不扫描 phenotype / tau_p / fixture / physical parameter。
```

只保留5条唯一 first-order trajectory：

```text
Y_C : global H_C；
Y_R : global H_R；
Y_T : global H_T；
X_R : +x arm local radial probe；
X_T : +x arm local tangential probe；
```

中心 isotropic probe `X_C` 与 `Y_C` 是同一个 first-order physical direction，因此不重复传播。D4 对称性再把其他三臂读出归约到 +x representative。9个 mixed pair 仍完整保留：

```text
(H_C,H_R,H_T) x (P_C,P_R,P_T).
```

每段 `[t_k,t_k+h]` 使用已经通过的 §28 first-order validated machinery 得到 baseline 与上述5条 tangent 的段首 truth ball。由真实 ODE 的 contractive block bound 构造 whole-segment coordinate tube：

```text
Y_base,k,
Y_C,k, Y_R,k, Y_T,k,
X_R,k, X_T,k.
```

这些 tube 不是额外行为实验，而是现有 truth ball 加该段严格导数界的解析外包络。将它们直接代入同一份 bivariate physical jet

```text
u = u0 + eps u_H + delta u_P + eps delta u_HP
```

做 outward exact-rational interval evaluation，得到该整段 mixed forcing 真区间：

```text
f_HP(t) in F_HP,k,
d_HP(t) in D_HP,k,
for all t in [t_k,t_k+h].
```

点区间必须严格退化回 exact rational jet；该身份证由 `reports/a124_validated_mixed_jet_acceptance.json` 独立验收，不能用浮点近似替代。

mixed state/credit 写成

```text
Z_dot = A(t) Z + f_HP(t),
Hdot_HP = rho exp(-rho t) [ C(t) Z + d_HP(t) ].
```

中心传播使用与 §28 相同的 frozen-midpoint rational `Abar` + exact affine Taylor centre；误差半径只由以下真实 enclosure 组成：

```text
baseline coefficient truth radius；
whole-segment interval mixed-forcing radius；
Taylor analytic tail；
dyadic centre projection radius。
```

机械 diagonal block仍利用 `A_x<=0` 的 contractive semigroup，resource diagonal block仍利用 Metzler/substochastic `M` 的 l1 contraction；禁止使用 `exp(||A_x||T)` 把稳定 `96/288` 模伪造成爆炸。若段首 mixed truth ball 半径为 `r2_k`，interval forcing width 由 first-order `O(h)` whole-segment tube 给出，因此 one-step model enclosure 为 `O(h^2)`，沿 §31.7/§28.10 的同一离散 Gronwall 得：

```text
r2_N = O(h)
```

固定 finite horizon 上系统性收紧成立，不需要 `h -> h/2` 的经验收敛试跑。

到 `T=20` 后使用 §31.7 已证明存在的 exponential-lifetime polynomial tail；若在更早 checkpoint 能用同一定理严格判定整个最终 cone 二次型符号，则允许 anytime 提前结束，但不得用 partial centre 值后验改 proof controls。

最终 3x3 matrix 的 row 规范固定为：

```text
row C = 1/2 * derivative of centre trace response (G:I)；
row R = derivative of +x arm radial scalar；
row T = derivative of +x arm tangential scalar。
```

随后只允许判定预注册的整个正锥问题

```text
exists h=(a,b,c)>=0, h!=0:
2 h^T L A_struct^+ h > 0 ?
```

优先用区间矩阵的解析 copositivity / cone quadratic-form 推理；禁止网格扫描 `a,b,c` 冒充证明。若证书结果为 unresolved，只能收紧 proof arithmetic/enclosure，不得改物理 fixture 或 phenotype 参数救结论。

### 31.10 根修：严格零态的第一空间组织判据是 affine onset，不是齐次 Jacobian

§31.6 把 `S=0` 附近首先写成

```text
delta s_dot = A_struct^+ delta s
```

来问一个已有结构扰动是否被放大。这个齐次问题本身有意义，但**不是严格零结构起步的第一问题**。因为 §31.8 已经严格证明

```text
g_C>0,
g_R>0,
g_T>0,
```

所以在 `S=0` 上 canonical structure law 本身就有非零 affine drift：

```text
s_dot(0)=b0
        = growth_mobility * phi(1) * [g_C,g_R,g_T]^T.
```

因此从零态开始，若 `g_C,g_R,g_T` 不全相等，空间不均匀结构会直接由真实 credit 驱动产生；不需要先人为放入一个 `delta s`。§31.6 的 `A_struct^+` 从本节起只属于**已经出现非均匀结构之后的 persistence/feedback gate**，不再作为 zero-state onset 的前置条件。

对 §31.6 已固定的 D4 gradient energy

```text
E_gradS(s)=s^T L s,

L=[[ 8,-4,-4],
   [-4, 6,-2],
   [-4,-2, 6]],
```

从 `s(0)=0` 出发有

```text
E_gradS(0)=0,
d/dt E_gradS(0)=0,
d^2/dt^2 E_gradS(0)=2 b0^T L b0.
```

`L` 的唯一零方向是 uniform `(1,1,1)`。所以 zero-state onset 的充分且在当前三维 D4 cone 内必要条件就是

```text
[g_C,g_R,g_T] 不是 uniform 向量。
```

### 31.11 无穷未来 contrast 的 exact resource-resolvent 尾界

不再为证明 `g_C!=g_R` 把三条 full tangent 粗暴传播到 `T=20`。在完全 D4 对称 zero-structure baseline 上，baseline geometry 静止，resource generator `M` 是常系数；对任意 first-order probe tangent，把 resource tangent 记为 `eta`，则

```text
eta_dot = M eta + f(t),
```

而材料 `i` 的 local operating surplus 一阶响应恰好就是该材料自由资源坐标的时间导数：

```text
delta r_i^op = e_i^T eta_dot.
```

从任意 certified checkpoint `t0` 改用 `u=t-t0`，令

```text
R=(I-M)^-1,
a_i^T=e_i^T R,
p_i^T=e_i^T(R-I).
```

由于 `M` 是严格 Hurwitz/substochastic resource block，`R` 是普通 exact-rational 真逆。交换两个绝对收敛积分得到精确恒等式：

```text
integral_0^infinity exp(-u) e_i^T eta_dot(u) du

= p_i^T eta(0)
  + a_i^T integral_0^infinity exp(-u) f(u) du.
```

这里没有数值时间窗，也没有新的 discount；外面的 `exp(-t0)` 与 `exp(-u)` 就是已冻结 `tau_p=1` 的真实 probe survival kernel。

对当前 first-order tangent，forcing 只有两部分：

```text
f(t)=A_yx(t)x(t) - c_a phi(e_owner(t)) trace(P) e_owner.
```

baseline resource 始终非负，且 `||y(t)||_1<=E0`。因此对每个 mechanical coordinate `k`：

```text
|a_i^T M_x[k] y(t)|
 <= E0 * ||a_i^T M_x[k]||_infinity.
```

把这些坐标界组成 Euclidean 常数 `D_i`，则

```text
|a_i^T A_yx(t)x(t)| <= D_i ||x(t)||_2.
```

§28.15 已严格证明当前所有 radial probe forcing 位于去掉 rigid modes 的机械可达子空间，谱隙

```text
alpha=96.
```

若 checkpoint 给 `||x(0)||<=X0`，且 forcing norm `<=kF`，则

```text
||x(u)||
 <= exp(-96u) X0
    + (kF/96)(1-exp(-96u)),
```

所以

```text
integral_0^infinity exp(-u)||x(u)||du
 <= kF/96 + (X0-kF/96)/97.
```

maintenance 项则直接有

```text
|a_i^T f_maint|
 <= c_a |a_i[owner]| trace(P),
```

因为 `0<=phi<=1`。

checkpoint 的 composite truth radius `r` 控制

```text
||delta x||_2 + ||delta eta||_1 + ||delta H||_2 <= r,
```

所以 resource state linear functional 的误差可用 dual `l_infinity` 精确包住；不需要把整个 future response 再放进一个全局 `l1` worst-case 球。

### 31.12 正式 affine zero-state spatial-onset certificate：PASSED

正式 runner：

```text
tools/a124_symmetric_affine_onset_certificate.py
```

正式 report：

```text
reports/a124_symmetric_affine_onset_certificate.json
```

仍使用预注册的完全 D4 对称 fixture、`tau_p=1,T=20,h=1/100`，不改 phenotype。runner 只读已有 exact checkpoint；不再推进 ODE。

在 checkpoint `t0=2.25`，规范化中心 isotropic response 与 +x arm radial response 的**有限前缀**已经严格满足

```text
centre(g_C-g_R) = 0.688734512903857346,
prefix radius   = 0.515018969214877750,

(g_C-g_R)_[0,t0]
  > 0.173715543688979595.
```

用 §31.11 exact rational resolvent + `alpha=96` 对整个 `t>t0` 尾巴一次封住：

```text
future tail
 > -0.042514000529193517.
```

因此完整无限 lifetime contrast 严格有

```text
g_C-g_R
 > 0.131201543159786077
 > 0.
```

这已经证明 `[g_C,g_R,g_T]` 不可能位于 uniform null direction。更强地，只使用一个 contrast 下界 `delta=g_C-g_R>0`，对未知 `g_T` 和任意 uniform offset 做解析最小化：

```text
g^T L g >= (16/3) delta^2.
```

当前 canonical

```text
growth_mobility = 1/100,
phi(e=1)=1/2,
```

故

```text
d^2/dt^2 E_gradS(0)
=2 [growth_mobility*phi(1)]^2 g^T L g
> 0.000004590358647335
>0.
```

最终结论：

```text
完全 D4 对称环境
+ 完全 S=0
+ 没有手写形态方向

=> canonical 真实结构 credit 自身产生非 uniform affine growth
=> E_gradS 在 t=0 后以严格正二阶项增长。
```

所以 **zero-state spatial organization onset 正式 PASSED**。这只证明“不均匀结构必然开始出现”，尚未证明它会长期持续、饱和成稳定形态或产生分裂。

从本节起，§31.9 的9个 one-sided mixed response 被重新归类为下一门：

```text
persistence / feedback gate：
已经出现的 nonuniform structure
-> 是否继续得到正反馈或至少不会立即被拉回 uniform
-> 是否存在有限时间严格累计放大
-> 是否进入非线性稳定/饱和结构。
```

禁止把9个 mixed scalar 再写成 zero-state onset 的必要条件；也禁止因为 onset 已过就直接跑分裂/形态。

### 31.13 mixed credit 可严格化成二阶资源状态的单一加权积分

当前 canonical 快状态中，材料自由资源坐标的导数与结构 credit 使用的 operating surplus 是逐项同一个物理量：

```text
h_i(z,S,P) == e_dot_i(z,S,P).
```

原因不是近似：二者都恰好等于

```text
environment-material exchange
+ material-material redistribution
+ active mechanical work
- structure maintenance.
```

initial `e<->kappa_s tr(T)` transaction 是对 `T=S+P` 严格线性的，因此对任意预注册 `(H,P)`：

```text
Z_e_i(0)=0.
```

于是 §31.4 的 mixed lifetime response 可直接分部积分：

```text
K_HP
 = integral_0^infinity rho exp(-rho t) d/dt[Z_e_i(t)] dt
 = rho^2 integral_0^infinity exp(-rho t) Z_e_i(t) dt.
```

边界项在 `t=0` 为0；在无穷远由 §31.7 的 polynomial-growth bound 与 `exp(-rho t)` 严格压到0。

所以正式9标量 validated proof **不再传播另一套 output Hessian/credit forcing**。每个 pair 只传播

```text
[Z_state ; I_HP],
I_dot = rho^2 exp(-rho t) Z_e_owner.
```

这不是改 target，而是对同一个 `G_tau` 的严格积分恒等变形。

`reports/a124_validated_mixed_jet_acceptance.json` 已独立验收这一实现身份：
- operating surplus 与 fast-state material `e_dot` 最大误差 `2.1684e-19`；
- 9个 compression-side bivariate physical jet 与独立 analytic autograd mixed derivative 最大误差 `3.3307e-16`；
- point interval 严格退化回 exact rational jet；
- 未使用 finite difference，未读取任何 lifetime coupling 结果。

### 31.14 九标量只作为 zero-state 局部 feedback 诊断，不再作为 onset / persistence 充分证书

令9个 validated mixed scalar 组成

```text
K =
[ d_HC g_C   d_HR g_C   d_HT g_C
  d_HC g_R   d_HR g_R   d_HT g_R
  d_HC g_T   d_HR g_T   d_HT g_T ].
```

其中第一行按 §31.8 固定为 center trace response 导数的 `1/2`。

在 zero state 有 `e_C=e_A=1`，因此

```text
phi(1)=1/2,
phi'(1)=1/4.
```

令 `mu_+=growth_mobility`。三个全局结构坐标对各 readout 所在材料的初始 free-resource debit 固定为

```text
D_e =
[ -8,  0,  0
   0, -4, -4
   0, -4, -4 ],
```

因为 `kappa_s=4`、center `H_C` trace=2，而每个 arm 的 `H_R/H_T` trace=1。

故 ideal exact-credit zero-state **局部 feedback Jacobian** 可按唯一公式组装：

```text
A_struct^+
 = mu_+ [ (1/2) K
          + (1/4) diag(g_C,g_R,g_T) D_e ].
```

这里 `K` 已经是带真实 inventory transaction 的 `D_H^+G`，所以 `D_e` 项只来自外层 `phi(e)` 的导数；禁止再把 resource principal 重复塞进 `K`。

定义

```text
M = L A_struct^+ + (A_struct^+)^T L.
```

则对任意合法正锥方向 `h>=0`：

```text
D_t^+ E_gradS = h^T M h.
```

又因 `L[1,1,1]^T=0`，uniform isotropic null direction 自动给0；所以

```text
exists h>=0 with D_t^+E_gradS>0
```

等价于

```text
B=-M is NOT copositive.
```

若以后读取这9个 zero-state mixed scalar，仍采用 3x3 对称矩阵的解析 copositivity 充要判据，不做 `a,b,c` 网格扫描。对 exact matrix `B=[b_ij]`：

```text
b_ii >= 0,

bar_b_ij = b_ij + sqrt(b_ii b_jj) >= 0,

F =
 sqrt(b11 b22 b33)
 + b12 sqrt(b33)
 + b13 sqrt(b22)
 + b23 sqrt(b11)
 + sqrt(2 bar_b12 bar_b13 bar_b23)
 >= 0
```

三组条件全部成立 iff `B` copositive。

对 validated interval matrix，判定纪律预先冻结：

```text
POSITIVE ZERO-STATE FEEDBACK DIRECTION:
  任一 diagonal 的整个区间 <0；
  或任一 bar_b_ij 的整个区间 <0；
  或在 diagonals/bar_b_ij 已严格非负时，F 的整个区间 <0。
  这些都严格证明 B 非 copositive，因此存在合法 h 使**已有的一阶结构差异在零态局部线性化里得到正反馈**。

NO POSITIVE ZERO-STATE FEEDBACK PROVED:
  所有 diagonal 下界 >=0，
  所有 bar_b_ij 下界 >=0，
  且 F 下界 >=0。
  此时整个 truth box 中每个可能的 B 都 copositive。

UNRESOLVED:
  其余所有 interval-overlap 情况。
  只允许收紧 proof arithmetic/enclosure；禁止改 fixture、tau、phenotype 或另挑结构模板。
```

区间 `sqrt` 使用 outward rational enclosure；所有乘加都使用 outward rational interval arithmetic。这个判定器对**整个** `a,b,c>=0` 锥生效，不允许结果出来后挑某个视觉上“像形态”的方向。

但 §31.10--31.12 已证明 `S=0` 本身存在非 uniform affine drift，因此这个齐次 Jacobian **既不是 zero-state onset 的必要条件，也不是 persistence 的充分条件**。即使它有正方向，也只能说明最初一阶反馈；即使没有，也不能推翻已经严格成立的 affine onset。真正 persistence 必须沿真实非定常基轨迹 `U_0(t)` 证明有限时间累计不均匀度不会立即回落。

判定：**nine-scalar proof object 与 copositivity 判据保留为 zero-state local-feedback diagnostic；禁止再把它写成下一 gate 的唯一通过条件。**

### 31.15 onset 已通过后的分层职责：下一门是沿真实基轨迹的 persistence

§31.12 已正式关闭 zero-state onset；这里不再重新定义 onset，只固定后续职责。对 D4 三坐标

```text
s=(s_C,s_R,s_T)^T
```

在 zero state：

```text
s_dot(0+)
 = b0
 = mu_+ phi(1) [g_C,g_R,g_T]^T
 = (mu_+/2) [g_C,g_R,g_T]^T.
```

而 §30 的空间不均匀度是二次型

```text
E_gradS(s)=s^T L s.
```

从 `s(0)=0` 出发当然仍有

```text
D_t^+ E_gradS(0)=0
```

而 §31.12 已经用完整无限寿命 contrast 严格证明二阶项为正。这一结论从此不再重证。

正确 Taylor onset 是

```text
s(t)=b0 t+O(t^2),

E_gradS(t)
 = t^2 b0^T L b0 + O(t^3),

D_t^{2,+} E_gradS(0)
 = 2 b0^T L b0
 = 2[4(b_C-b_R)^2
     +4(b_C-b_T)^2
     +2(b_R-b_T)^2].
```

因此：

```text
g_C,g_R,g_T 不全相等
<=> b0 不在 L 的唯一零方向 (1,1,1)
=> D_t^{2,+}E_gradS(0)>0.
```

这证明的是**无外加结构扰动时，真实 zero-state vector field 自己开始产生 geometry/boundary-driven 空间不均匀结构**，比“某个人工 perturbation 会长”更直接。

正式 onset receipt 已固定为 `reports/a124_symmetric_affine_onset_certificate.json`。

9个 `D_H^+g` mixed scalar 的职责因此分开：

```text
zero-state affine onset:
  由 base g 的不等性决定；

real cross-channel coordination:
  由 K 的 off-diagonal truth intervals 是否严格排除0决定；

zero-state local feedback diagnostic:
  可由 §31.14 的整个正锥 copositivity 判据判断；

persistence / cumulative organization:
  必须沿真实非定常 D4-invariant base `s_0(t)` 直接证明。
```

后两者不能反过来否定已经严格成立的 affine onset；反之 affine onset 也不能冒充“结构之间已经协同”或“偏差会正反馈”。

因此后续分层结果必须分别报告：
1. zero-state spatial organization onset；
2. real cross-channel structure coupling；
3. zero-state local feedback diagnostic；
4. finite-time persistence / cumulative organization；
5. nonlinear saturation / stable morphology。

当前第1项已经通过。进一步检查机械可达性后发现：D4 cross 本身不是局部刚性二维身体，所以不能继续承担 morphology persistence gate；见 §32。

## 32. 形态门根修：D4 cross 只是 credit fixture；真正形态必须使用局部刚性材料体

### 32.1 D4 cross 的机械秩直接淘汰 persistence 过度证明

§28--31 的五材料 cross 只有中心到四个臂的4条中心力接触。二维中 `N=5` 有10个机械自由度；bond-length rigidity matrix 只有4行，因此

```text
rank(R_cross)<=4,
nullity(R_cross)>=6.
```

二维整体刚体运动只有3维（两平移+一转动），故至少还存在3个内部 floppy mode。等价地，每个臂沿其唯一 bond 法向的垂直方向做 infinitesimal tangential displacement 时，一阶 bond-length change 严格为0。

因此 cross 可以严格回答 structure credit 能否从零出生、真实 resource consequence 能否选方向、不同材料位置能否自主分化；但它不能回答一个二维身体能否承载一般内部应力或形成真实非刚体形态模。继续给 cross 证明“坚持一个 tau_p”不会修复这个 rank defect，只会过度证明测试架。

结论：§31 的 zero-state differentiation receipt 保留有效；D4-cross persistence 从 morphology gate 中淘汰。

### 32.2 最小局部刚性身体 HEX7

下一 fixture 不增加任何新材料定律，只换成同一 `CohesiveBond` 自然形成的最小二维刚性连通分量：单位正六边形加中心。

```text
x_0=(0,0),
x_k=(cos((k-1)pi/3),sin((k-1)pi/3)), k=1..6.
```

所有中心--外环距离与外环相邻距离严格为 `r0=1`。当前 cutoff `r_c=5/4` 自动产生且只产生12条接触：6条 spoke + 6条 ring edge。其他材料对最小距离 `sqrt(3)>5/4`，因此不存在隐藏 diagonal bond；dynamics 仍只按距离决定 interaction support。

### 32.3 HEX7 exact rigidity theorem

令 `R_hex` 为12条单位 bond 的二维 rigidity matrix。直接在 `Q(sqrt(3))` 上消元得到

```text
rank(R_hex)=11=2*7-3,
nullity(R_hex)=3,
12-rank(R_hex)=1.
```

因此 nullspace 恰好只有两平移+一转动，没有内部 floppy mode，并存在1维 self-stress。

对 normalized stiffness `K0=R_hex^T R_hex`，非零谱精确为

```text
1,
2,
3,
(11-sqrt(37))/4 [x2],
(11+sqrt(37))/4 [x2],
(7-sqrt(13))/4 [x2],
(7+sqrt(13))/4 [x2].
```

最小正本征值

```text
lambda_min^+(K0)=(7-sqrt(13))/4>0.
```

当前 compression stiffness `k_b=96`、drag=1，所以真实 non-rigid mechanical gap

```text
alpha_HEX7=24(7-sqrt(13))>81.
```

从本节起，只有去掉 rigid modes 后具有严格正 mechanical gap 的 fixture 才有资格承担 morphology coordination/stability 证明。

### 32.4 D6 环境离散由材料几何生成

在读取任何 HEX7 credit 结果前冻结六个环境控制体为六条**外环材料 bond 的几何中点**：

```text
y_k=(x_k+x_{k+1})/2.
```

这些节点构成半径 `sqrt(3)/2` 的正六边形。当前 exchange cutoff `5/4` 自动给出：每个 env node 到中心材料平方距离 `3/4`，到对应外环 edge 两端平方距离 `1/4`，其余材料在 cutoff 外；所以每个环境节点只和“中心+对应两颗 boundary material”交换资源。

环境节点相邻 midpoint 的平方距离也是 `3/4<25/16`，非相邻节点在 cutoff 外，因此 local diffusion support 自动是6边环。

除几何和节点数外，所有已有物理常数原样冻结：

```text
material resources initially = 1;
environment volume = 1/4;
environment resource initially = 1/4;
adjacent environment conductance = 1/4;
environment_exchange_conductance = 3/4;
material_exchange_conductance = 1/2;
source_inventory = 2;
source_rate = 1/8;
loss_rate = 1/8;
source weights = six equal weights;
loss weights = six ones;
tau_p = 1;
all LocalStructureConfig / CohesiveBondConfig unchanged.
```

禁止为了 coupling 结果改 midpoint、source、tau、conductance 或 phenotype。

### 32.5 D6 symmetry-breaking sector 在结果前全部冻结

D6-invariant base 上，中心结构只能是 `s_C I`；每个 boundary material 的 mirror stabilizer 只允许 `s_R nn^T+s_T tt^T`。若 zero-state `g_C,g_R,g_T` 全部严格正，则任意 `t>0` 的右极限进入 PSD interior，signed structure perturbation 从此合法。

六个 boundary site 的 radial/tangential scalar perturbation 按 D6 循环对称精确分成 Fourier sectors

```text
m=0,1,2,3
```

其中 `m=1,2` 各有 cos/sin 二重简并；`m=3` 为 alternating sector。`m=0` 是 D6-preserving base，不算 spontaneous morphology breaking。

第一 symmetry-breaking gate 必须同时检查 `m=1,2,3`，禁止看完结果后挑一个“像颈部”的 mode。每个 sector 的状态必须包括 material positions、environment/material resources、local structure tensor coordinates 与真实 structure-principal resource transaction；component id/body id/neck score/预写 axis 都不能进入算子。

### 32.6 HEX7 后续 gate 顺序

```text
A. fixture identity / rigidity：
   exact support、internal-force、resource ledger、rank=11、mechanical gap；

B. zero-structure credit interior-entry：
   在完全 D6 对称 finite-source 环境证明/否证 g_C,g_R,g_T；

C. mechanical relevance：
   local structure tangent 到 non-rigid edge-strain subspace 的映射必须非零；

D. symmetry-breaking feedback：
   在进入 PSD interior 的 t->0+ 右极限，对 m=1,2,3 全部 sector 组装真实 ideal exact-credit variational operator；
   任何 positive growth / transient amplification 必须同时含 nonzero mechanical-strain component；

E. nonlinear finite-source trajectory：
   只有 D 通过后才证明有限幅度增长/饱和；不拿 arbitrary wall-clock window 当 pass threshold。
```

若完全对称 HEX7 的所有 symmetry-breaking sector 都严格稳定，不能“调环境直到会变形”。只能得出当前物理不支持该 symmetric fixture 自发破缺，再回理论找缺失物理，或另行证明真实外部 resource gradient 驱动的 morphology response。

判定：**D4 cross persistence gate 被 rigidity theorem 淘汰；下一唯一动作改为 HEX7 rigid-fixture identity gate。**

## 33. HEX7 D6 zero-structure credit：resolvent + rigidity-gap 解析下界

### 33.1 目标与禁止项

§32 的 rigid-fixture identity 只证明 HEX7 是一个合格二维材料体；下一门仍必须证明，在完全 D6 对称 finite-source 环境、`S=0`、`tau_p=1` 下，三个 D6-invariant zero-structure lifetime credit

```text
g_C : center isotropic,       P_C=I;
g_R : one boundary radial,    P_R=n n^T;
g_T : same boundary tangent,  P_T=t t^T
```

是否严格为正。其他五个 boundary site 由 D6 rotation 等价，不重复证明。

本节不扫 `tau_p`、不换 source/outflow、不改 phenotype，也不需要 finite-difference / ODE tolerance / empirical horizon convergence。

### 33.2 zero-structure baseline 的 resource block 是常系数 exact-rational generator

在 `S=P=0` 时 active force 和 maintenance 都为0；§32 又证明全部12条 material bond 都在 `r0`。所以数学基轨迹的 geometry 严格静止，resource state

```text
y=[C_env(6), e_material(7), S_env]
```

满足

```text
y_dot=M y
```

且 `M` 为常系数有理矩阵。所有系数直接由冻结几何给出：

```text
environment neighbor diffusion:
  G=1/4, V=1/4
  => flux_ab = C_a-C_b;

environment-material kernel:
  d^2=1/4 => K=(1-4/25)^2=441/625;
  d^2=3/4 => K=(1-12/25)^2=169/625;

material-material kernel at d=1:
  K=(1-16/25)^2=81/625;

source injection per env:
  (1/8)*(1/6) S = S/48;

loss:
  C_a/8.
```

`M` 是 Metzler，且每列和 `<=0`；所以 `exp(Mt)` 对 `l1` 非扩张，baseline nonnegative resource 满足

```text
||y(t)||_1 <= ||y(0)||_1 = 6/4 + 7 + 2 = 21/2 = E0.
```

对 `rho=1` 定义 exact resolvent

```text
R=(I-M)^-1.
```

因为 `M` Metzler 且 spectral bound `<=0`，`R=integral_0^infinity exp(-t)exp(Mt)dt`，因此 `R>=0`；无需正则化。

### 33.3 一阶 probe 响应的精确分块式

固定一个 owner `o` 和真实 PSD probe `P`，记

```text
tau = tr(P),
q   = kappa_s tau = 4 tau.
```

probe 开始时真实 inventory debit 给

```text
x(0)=0,
eta(0)=-q e_o,
```

其中 `x` 是 mechanical position tangent，`eta` 是 resource tangent。zero-structure 一阶方程为

```text
x_dot=A_x x + phi(e_o(t)) b_P,

eta_dot=M eta
       + A_yx(y(t)) x
       - c_a phi(e_o(t)) tau e_o.
```

active mechanical work 是 `active_force * velocity = O(P^2)`，所以在这个一阶方程中没有遗漏一个线性 active-work debit；一阶直接结构成本只有 maintenance。

固定 probe 持有期间，没有新的 structure-principal transaction，所以 owner 的一阶 operating surplus 就是

```text
delta r_o^op = d/dt eta_o.
```

因此 `rho=1` 的 lifetime credit 精确为

```text
G_o:P
 = integral_0^infinity exp(-t) d/dt eta_o(t) dt.
```

令

```text
a_o^T=e_o^T(I-M)^-1.
```

对 resource tangent 做 variation-of-constants 并交换绝对收敛积分，得到

```text
G_o:P
 = q(1-a_oo)
   + a_o^T integral_0^infinity exp(-t)
       [A_yx(y(t))x(t)
        -c_a phi(e_o(t))tau e_o] dt.
```

这条式子直接把“库存恢复收益”和“几何/维护副作用”分开，不需要把无限未来逐段积分到 `T=20`。

### 33.4 maintenance 的严格最坏界

由 `R>=0`、`0<=phi<=1`：

```text
a_o^T integral exp(-t)
  [-c_a phi tau e_o] dt
>= -c_a tau a_oo.
```

当前 `c_a=1/10`，没有额外时间窗口。

### 33.5 geometry-resource coupling 的统一上界

compact kernel

```text
K(d)=(1-d^2/r_c^2)^2,
r_c=5/4
```

在当前三种真实接触距离上的 gradient magnitude 精确为

```text
d=1/2:
  |grad K| = 672/625;

d=sqrt(3)/2:
  |grad K| = 416 sqrt(3)/625;

d=1:
  |grad K| = 576/625.
```

对一个 environment-material exchange `(a,m)`，任意 nonnegative baseline state 满足

```text
|c_a-u_m|
<= 4 C_a + e_m
<= 4 E0.
```

因此在 linear functional `a_o^T eta_dot` 中，该 pair 对 material `m` position coefficient 的 norm 不超过

```text
|a_o[m]-a_o[a]|
*(3/4)*(1/4)*|grad K|*(4E0).
```

对 material-material edge `(i,j)`：

```text
|u_i-u_j|<=e_i+e_j<=E0,
```

所以每个 endpoint 的 coefficient norm 不超过

```text
|a_o[j]-a_o[i]|*(1/2)*|grad K|*E0.
```

对每个 material `m` 把所有 incident pair 的上述 norm 相加为 `L_m`，再定义

```text
D_o = sqrt(sum_m L_m^2).
```

则 Cauchy-Schwarz 给出整个 geometry term 的统一真界

```text
|a_o^T A_yx(y)x| <= D_o ||x||_2
```

对任意允许的 finite-source baseline 都成立。

把 exact-rational `R` 与 §32 的 exact support 代入，可在 `Q(sqrt(3))` 上直接证明

```text
D_C < 47,
D_A < 22,
```

其中 `D_A` 对所有6个 boundary owner 相同。正式证书必须通过比较 `47^2-D_C^2`、`22^2-D_A^2` 的 exact quadratic-radical 符号来证明，不能只打印浮点值。

### 33.6 机械 tangent 的 discounted norm 由 rigidity gap 一次封住

任意 local active probe 只产生 bond-parallel action-reaction pair forces，所以

```text
sum force = 0,
sum torque = 0.
```

故 `b_P` 与两平移+一转动的 rigid nullspace 正交，mechanical tangent 永远留在 §32 的 non-rigid subspace。

§32 已严格证明

```text
alpha_HEX7 = 24(7-sqrt(13)) > 81.
```

因此

```text
||exp(A_x t)||_nonrigid <= exp(-alpha_HEX7 t).
```

又因 `0<=phi<=1` 且 `x(0)=0`：

```text
integral_0^infinity exp(-t)||x(t)||_2 dt
 <= ||b_P||_2/(1+alpha_HEX7)
 <  ||b_P||_2/82.
```

三个预注册 probe 的 unit forcing norm 由12条 unit bond 直接精确求得：

```text
P_C=I:
  ||b_C|| = 81 sqrt(6)/625 < 1/3;

P_R=nn^T:
  ||b_R|| = 81 sqrt(43)/2500 < 1/4;

P_T=tt^T:
  ||b_T|| = 243 sqrt(3)/2500 < 1/5.
```

三个 `<` 都由两边为正后平方成整数/有理比较证明；不使用浮点 tolerance。

### 33.7 三个 lifetime credit 的统一解析下界

合并 §§33.3--33.6：

```text
G_o:P
>
q(1-a_oo)
- c_a tau a_oo
- D_o ||b_P||/82.
```

exact resolvent diagonal 为

```text
a_CC = 192810776/314171429,

a_AA =
1195191782682944923110281
/
1668194626500180555386324.
```

为了让最终符号证明完全落在有理数上，正式证书不用 radical 的近似中心，而只使用已经严格证明的 outward rational 上界：

```text
D_C<47,  ||b_C||<1/3;
D_A<22,  ||b_R||<1/4;
D_A<22,  ||b_T||<1/5.
```

于是

```text
g_C=(G_C:I)/2
>
[8(1-a_CC) -(1/5)a_CC -47/246]/2
=1072927088809/772861715340
>1;

g_R
>
4(1-a_AA) -(1/10)a_AA -11/164
=680846448541510729812065089
 /683959796865074027708392840
>9/10;

g_T
>
4(1-a_AA) -(1/10)a_AA -11/205
=690021518987261722866689871
 /683959796865074027708392840
>1.
```

所以只要正式 runner 逐项确认 exact resource generator 与冻结 runtime fixture 一致、radical inequalities 全部成立，本 gate 不需要任何长期 ODE truth-ball：

```text
g_C>0,
g_R>0,
g_T>0.
```

这只证明 HEX7 从 `S=0` 会进入 D6-invariant PSD interior；不等于 symmetry-breaking mode 已经正反馈。

判定：**HEX7 D6 zero-structure credit gate 已化成有限 exact-rational / quadratic-radical 身份证明；下一动作只运行一次该解析 certificate。**

### 33.8 正式 certificate 结论：HEX7 从严格零结构进入 PSD interior

`reports/a124_hex7_credit_sign_certificate.json` 已一次通过。正式解析下界为

```text
g_C > 1072927088809/772861715340 > 1,

g_R >
680846448541510729812065089
/
683959796865074027708392840
> 9/10,

g_T >
690021518987261722866689871
/
683959796865074027708392840
> 1.
```

因此在完全 D6 对称、finite-source、`tau_p=1` 的冻结 HEX7 上：

```text
g_C>0,
g_R>0,
g_T>0.
```

从 `S=0` 出发，D6-invariant structure flow 的三个允许分量都会立即向 PSD interior 运动。故对任意 `t->0+`，boundary radial/tangential structure 都严格为正，之后 signed `m=1,2,3` perturbation 成为合法 tangent；不需要人为给一个 interior epsilon。

本 gate 只证明“能进入 interior”，不证明 symmetry-breaking feedback 为正。下一门必须在结果前同时冻结 `m=1,2,3`，并先证明每个候选 mode 是否真正映射到 non-rigid mechanical strain；mechanically invisible 的结构方向不能冒充 morphology。

判定：**HEX7 D6 zero-structure credit interior-entry PASSED。下一唯一 gate：signed `m=1,2,3` mechanical relevance + symmetry-breaking feedback。**

## 34. HEX7 完整 D6 signed structure 表示与 mechanical-relevance 商空间

### 34.1 进入 PSD interior 后不能只保留 radial / tangential 两个标量

§33.8 已证明 `g_C,g_R,g_T>0`，所以从 `S=0` 出发的 D6-invariant base 在任意 `t->0+` 都进入 PSD interior。此后每个 boundary material 的合法 signed tangent 是完整 `Sym(2)`，在自己的局部正交基 `(n_k,t_k)` 中必须写成

```text
delta S_k
 = R_k n_k n_k^T
   + T_k t_k t_k^T
   + X_k (n_k t_k^T+t_k n_k^T).
```

第三个 `X_k` 是真实 shear structure coordinate；若只保留 `R/T`，会漏掉合法结构方向。

中心材料也不能只保留 isotropic scalar。`Sym(2)` 在 D6 下分成：

```text
trace / isotropic       -> m=0;
traceless anisotropy    -> m=2 two-real-dimensional irrep.
```

所以第一份 signed symmetry-breaking gate 的完整 structure sector 维数预注册为：

```text
m=1: boundary (R,T,X)                         -> 3 complex coords;
m=2: boundary (R,T,X) + center anisotropy C  -> 4 complex coords;
m=3: boundary (R,T,X)                         -> 3 real coords.
```

这里 complex Fourier amplitude 只是六站点实 cos/sin 二重简并的记号；物理结构始终是实对称张量。`m=1,2` 的实部/虚部分别给两个真实相位，`m=3` 是 alternating `(-1)^k` 实 sector。

### 34.2 从完整 structure tangent 到两类真实 bond tension 的 exact map

边界站点角度为 `theta_k=k*pi/3`，定义

```text
z_m = exp(i m pi/3),
(R_k,T_k,X_k)=z_m^k (R,T,X).
```

在 `t->0+` 的 D6 base 上所有材料资源相同，active-force prefactor

```text
alpha_a phi(e) w(r0) > 0
```

只是公共正标量，不影响 rank/kernel。故下面省略它。

**spoke** 法向就是 boundary radial `n_k`，因此 boundary 端点贡献为

```text
q_spoke,k = z_m^k R.
```

只有 `m=2` 的中心 traceless tensor 能在 spoke 上产生同一 Fourier character。取 complex center basis

```text
H_2 = [[1, i],
       [i,-1]],
```

则

```text
n_k^T H_2 n_k = exp(i 2 theta_k)=z_2^k.
```

所以 `m=2` 时

```text
q_spoke,k=z_2^k (R+C).
```

对 rim edge `(k,k+1)`，从站点 `k` 看其单位法向在 `(n_k,t_k)` 中是 `(-1/2,sqrt(3)/2)`，从站点 `k+1` 看是 `(+1/2,sqrt(3)/2)`。把两个 endpoint 的 `n_edge^T delta S n_edge` 相加得到 exact Fourier amplitude

```text
q_rim,k
 = z_m^k [
     (1+z_m)(R+3T)/4
     + sqrt(3)(z_m-1)X/2
   ].
```

因此结构到 edge-tension 的 mechanical relevance map 为

```text
B_m(R,T,X)
 = [ R,
     (1+z_m)(R+3T)/4
     +sqrt(3)(z_m-1)X/2 ],          m=1,3;

B_2(R,T,X,C)
 = [ R+C,
     (1+z_2)(R+3T)/4
     +sqrt(3)(z_2-1)X/2 ].
```

### 34.3 三个 symmetry-breaking sector 的 rank 都严格为2

对 `z_1=1/2+i sqrt(3)/2`、`z_2=-1/2+i sqrt(3)/2`、`z_3=-1`，直接在 `Q(sqrt(3),i)` 上消元：

```text
rank(B_1)=2,  dim ker(B_1)=1;
rank(B_2)=2,  dim ker(B_2)=2;   # 含 center C
rank(B_3)=2,  dim ker(B_3)=1.
```

可选的 exact kernel generators 为：

```text
m=1: (R,T,X)=(0,-2i/3,1);
m=2: (R,T,X,C)=(0,-2i,1,0), (1,-1/3,0,-1);
m=3: (R,T,X)=(0,1,0).
```

所以每个 symmetry-breaking sector 都恰好只有一个2维 edge-tension image 真正直接驱动机械；其余 kernel 方向在 `t->0+` 一阶只改变结构库存/维护等状态，不直接给任何 cohesive edge 施加载荷。

这些 kernel 不能被删出生命状态：它们是真实结构自由度，之后在有限 `S` base 上仍可能通过资源/已有主动应力间接参与动力学。这里只规定：**它们不能在 zero-interior right-limit 的第一 morphology gate 中冒充机械形态。**

### 34.4 非零 `m>0` tension 一定产生 non-rigid strain，不会掉进 self-stress

§32 已有 exact rigidity：`rank(R_hex)=11`、`dim ker(R_hex)=3 rigid modes`、`dim ker(R_hex^T)=1`。`R_hex^T` 的唯一 self-stress 可取

```text
w_self = (-1,-1,-1,-1,-1,-1,
           +1,+1,+1,+1,+1,+1),
```

前6项对应 spokes，后6项对应 rim edges。它在60度旋转下不变，因此完全属于 `m=0`。

任意 `m=1,2,3` edge-tension Fourier pattern 都满足六站点和为0，因此与 `w_self` 属于不同 D6 sector。于是

```text
q_m !=0, m>0
=> q_m not in ker(R_hex^T)
=> R_hex^T q_m !=0.
```

这个 nodal force 是内部 pair action-reaction force，所以总力、总力矩严格为0，因而与3个 rigid modes 正交。又因为 HEX7 在 non-rigid subspace 上有严格 gap `alpha_HEX7=24(7-sqrt(13))>81`，故其过阻尼机械响应非零，并且不能是刚体运动。若 edge strain `R_hex delta x` 仍为0，则 `delta x` 必为 rigid mode；与上面的非零、正交 rigid subspace 矛盾。因此

```text
B_m h !=0
=> real non-rigid edge strain !=0.
```

### 34.5 下一 feedback gate 必须在 mechanical quotient 上判，不准挑视觉模式

定义每个 sector 的机械商空间 `Q_m = structure_m / ker(B_m)`。三个 `Q_m` 的机械 image rank 都是2。下一 ideal exact-credit feedback 证书必须同时检查 `m=1,2,3`，并满足：

```text
1. full variational state 包含 positions/resources/structure principal；
2. structure block 使用完整 R/T/X，m=2 还含 center anisotropy；
3. 不允许先删除 ker(B_m)，因为其资源动力学仍是真实的；
4. 任何被称为 morphology amplification 的 mode，必须有 B_m delta S !=0，
   或等价地其完整 variational trajectory 具有严格非零 non-rigid strain component；
5. m=1,2,3 全部先验冻结，禁止结果出来后只挑“像颈部”的一个 sector。
```

判定：**HEX7 symmetry-breaking structure 的完整表示与 mechanical-relevance 商空间理论通过。下一步只允许做 exact/static mechanical-relevance certificate；通过后才组装全部 `m=1,2,3` exact-credit feedback。**

### 34.6 正式 mechanical-relevance certificate

`reports/a124_hex7_mechanical_relevance_certificate.json` 已一次通过：

```text
rank(B_1)=2, dim ker(B_1)=1;
rank(B_2)=2, dim ker(B_2)=2;
rank(B_3)=2, dim ker(B_3)=1;
```

§34.3 的四个 kernel generators 全部逐项 exact 命中0；HEX7 唯一 self-stress 也逐项确认为

```text
(-1,-1,-1,-1,-1,-1,+1,+1,+1,+1,+1,+1)
```

的非零倍数，而 `m=1,2,3` 两个 edge orbit 的 Fourier 和全部严格为0。因此任意 `m>0`、`B_m h!=0` 的结构 tangent 都严格不能落入 self-stress，并必然产生 non-rigid mechanical strain。

判定：**HEX7 signed mechanical relevance PASSED。下一唯一 gate 是完整 `m=1,2,3` exact-credit feedback；不得把 mechanically invisible kernel 的慢资源模当成 morphology amplification。**

## 35. 有限资源直接排除 HEX7 D6 基轨迹上的“纯机械屈曲先破缺”

### 35.1 总可用资源给出结构总 trace 的硬上界

把已有 spatial-resource、structure-principal 和 mechanical ledger 合并。定义不含已耗散/已流出的可用量

```text
A_avail
 = S_env
   + sum_a C_a
   + sum_i e_i
   + kappa_s sum_i tr(S_i).
```

在 HEX7 初态：

```text
S_env=2,
sum C=6*(1/4)=3/2,
sum e=7,
S_i=0,
```

所以

```text
A_avail(0)=21/2.
```

12条当前 cohesive contacts 在 `r=r0` 时总势能 `U(0)=-12`。结构 principal 只在 `e <-> kappa_s tr(S)` 之间搬运；active work 进入同一个机械/资源账；outflow、drag、maintenance 都只增加非负耗散账户。因此在12-contact branch 上

```text
d/dt [A_avail + U_coh + D_out + D_diss] = 0,

U_coh >= -12,
D_out,D_diss >=0,
```

从而

```text
A_avail(t) <= 21/2.
```

所有 `S_i` 都 PSD，其他资源库存也非负，所以 `kappa_s=4` 直接给出

```text
sum_i tr(S_i) <= (21/2)/4 = 21/8.
```

下面用 first-exit argument 同时证明12-contact branch 自洽：在达到我们给出的半径下界之前，所有非 contact pair 都仍严格在 cutoff 外，所以 `U>=-12` 的前提不会先失效。

### 35.2 D6-invariant base 半径永远只在 `[1017/1024,1]`

D6-invariant structure 写成

```text
S_C=s_C I,
S_B=s_R nn^T+s_T tt^T.
```

正六边形半径 `a` 同时也是全部 spoke/rim bond length。在 compression branch，boundary radial mechanical rate 精确为

```text
a_dot
 = 192(1-a) - A_act,
```

其中

```text
A_act
 = w(a)[
     phi(e_C)s_C
     + phi(e_B)(3/2)(s_R+s_T)
   ].
```

因为 `0<=phi,w<=1`，而

```text
2s_C+6(s_R+s_T)
 = sum_i tr(S_i)
 <=21/8,
```

有

```text
A_act
 <= s_C+(3/2)(s_R+s_T)
 <= (1/2)[2s_C+6(s_R+s_T)]
 <=21/16.
```

令

```text
a_min
 = 1-(21/16)/192
 = 1017/1024.
```

在 `a=a_min` 上，passive outward compression force `192(1-a)` 已至少等于最大可能 active contraction，所以 `a_dot>=0`；而 `a=1` 上 `a_dot<=0`。由一维 barrier：

```text
1017/1024 <= a(t) <=1.
```

这个区间内：

```text
3 a^2 > (5/4)^2,
a^2+3/4 > (5/4)^2,
```

所以 material non-neighbor 和 environment non-neighbor 都不会新进入 cutoff。原12条 material contacts、18个 env-material pairs 的 support 自洽保持不变。

### 35.3 compression geometric softening 的 operator norm 小于 `14/3`

在 regular HEX7 上方向不随统一缩放改变。对一条 compression bond，cohesive Hessian 相对 `r=1` 多出的 transverse 项大小为

```text
delta_c(a)
 = |U'(a)|/a
 = 96(1-a)/a
 <= 672/1017
 < 2/3.
```

12条 bond 的 vector-incidence operator `D` 满足

```text
||D||_2^2=lambda_max(L_W7)=7,
```

这里 `L_W7` 是中心+六环 wheel contact graph 的普通 graph Laplacian。因此 compression prestress 对全局 position Jacobian 的最坏 destabilizing perturbation 满足

```text
||Delta J_coh||_2
 <= 7 delta_c
 < 14/3.
```

### 35.4 active-force position Jacobian 的全资源可达上界

单边 active pair force 写成

```text
f(d)=w(r) A(n) n,
r=|d|,
n=d/r,

A(n)=phi_i n^T S_i n + phi_j n^T S_j n.
```

令 `t_e=tr(S_i)+tr(S_j)`。PSD 与 `phi<=1` 给

```text
|A(n)|<=t_e,
|delta A|<=2 t_e |delta d|/r.
```

再用 `|delta n|<=|delta d|/r`：

```text
|delta f|
 <= t_e [ |w'(r)| + 3 w(r)/r ] |delta d|.
```

在 §35.2 的整个半径区间，当前 compact kernel

```text
w(r)=(1-16r^2/25)^2
```

满足 exact rational bounds

```text
w(r) < 7/50,
|w'(r)| < 1,
1/r <= 1024/1017.
```

每条 edge 又有 `t_e<=sum_i tr(S_i)<=21/8`。所以利用同一个 `||D||^2=7`：

```text
||J_active||_2
 < 7*(21/8)*[
      1 + 3*(7/50)*(1024/1017)
   ].
```

把 §35.3 与本项相加，严格有

```text
||Delta J_mech||_2 <31.
```

### 35.5 HEX7 的 non-rigid mechanical contraction gap 始终 `>50`

§32 已证明 `r=1,S=0` 的 non-rigid passive gap

```text
alpha_HEX7=24(7-sqrt(13))>81.
```

对任何 D6-invariant、资源可达状态，position block 的 symmetric part 用 Weyl/operator-norm bound 得

```text
lambda_max(
  Sym J_mech | nonrigid
)
 < -81+31
 = -50.
```

所以整个资源可达 D6 基轨迹上，冻结当前 resources/structure 后的纯 position dynamics 始终严格收缩；不存在 mechanical eigenvalue 穿0的普通 buckling bifurcation。

这只排除“纯机械块自己先失稳”。完整 mechanochemical/credit 系统仍可能因为

```text
position -> resource -> lifetime credit -> structure -> position
```

的闭环产生 symmetry breaking；那正是当前唯一剩余的 morphology-amplification 机制。

判定：**HEX7 pure-mechanical buckling route analytically REJECTED on the entire finite-resource D6-invariant branch。下一 gate 收窄为真正的 `m=1,2,3` exact-credit feedback / first mechanochemical symmetry-breaking instability。**

## 36. HEX7 的真实 D6-invariant ideal-credit 基轨迹精确约化为8个标量

### 36.1 为什么必须先约化基轨迹

§35 已经证明整个 finite-resource D6-invariant branch 上纯 position block 始终有 `>50` 的 non-rigid contraction gap。因此下一 gate 不能再用冻结 `t=0` 的 stationary Jacobian 冒充真实生命动力学；必须沿**真实非定常 finite-source 基轨迹**判 `m=1,2,3` 的完整 mechanochemical feedback。

D6 对称性使所有外环材料、所有环境节点保持等价。定义8个基变量

```text
U_0(t)
 = (a, C, e_C, e_B, Sigma, s_C, s_R, s_T),
```

其中：

```text
a      : 六边形半径，也等于12条 material contact 的长度；
C      : 每个环境 control volume 的资源量；
e_C    : 中心材料自由资源；
e_B    : 每个外环材料自由资源；
Sigma  : 有限 source inventory；
s_C    : 中心 S_C=s_C I；
s_R,s_T: 外环 S_B=s_R nn^T+s_T tt^T.
```

初态严格为

```text
(a,C,e_C,e_B,Sigma,s_C,s_R,s_T)
=(1,1/4,1,1,2,0,0,0).
```

环境 outflow 与耗散只做 ledger diagnostic，不反馈上述8维状态。

### 36.2 三个固定几何 kernel

结构与 material diffusion 在所有12条 material contact 上共享

```text
w(a)=(1-16 a^2/25)^2.
```

每个环境节点到中心距离平方恒为 `3/4`，故

```text
k_C
 =(1-(16/25)(3/4))^2
 =(13/25)^2
 =169/625.
```

环境节点是初始外环边中点。当前边界材料半径为 `a` 时，到相邻两个环境节点的距离平方为

```text
d_B^2(a)=a^2-(3/2)a+3/4,
```

因此

```text
k_B(a)
 =[1-(16/25)d_B^2(a)]^2.
```

§35 已证明整个可达支上 interaction support 不变，所以这里没有 hidden neighbor switch。

定义

```text
phi(e)=e/(e+1),

J_C
 =(3/16) k_C [4C-e_C],

J_B
 =(3/16) k_B(a) [4C-e_B].
```

`J_C/J_B` 分别是一条 env-center / env-boundary pair 的正向环境→材料 flux。

### 36.3 精确 D6 mechanical equation

12条 bond 在 regular scaling 下长度都等于 `a`。compression cohesive force 对一个 boundary material 的总 radial outward contribution为

```text
192(1-a).
```

中心结构通过 spoke 给 boundary 的 inward active amplitude为

```text
A_C=w(a) phi(e_C) s_C.
```

一个 boundary 自己通过1条 spoke +2条 rim edge 给自身 radial contraction 的总 endpoint contribution 为

```text
A_B
 =w(a) phi(e_B) (3/2)(s_R+s_T).
```

所以

```text
a_dot
 =192(1-a)-A_C-A_B.
```

这就是 §35 radius barrier 使用的精确一维 mechanical law，不是拟合或 quasi-static 近似。

### 36.4 环境与 source 的精确约化

D6 基态上所有环境节点资源相等，所以 environment-environment diffusion 严格为0。每个环境节点只与：

```text
中心材料 1个；
该外环边的两个 boundary materials；
```

交易。因此每个环境节点

```text
C_dot
 = -J_C -2J_B
   + Sigma/48
   - C/8.
```

六向 normalized source weight 各为 `1/6`、source_rate=`1/8`，故

```text
Sigma_dot=-Sigma/8.
```

总 outflow rate 只是 diagnostic：

```text
Dout_dot=6(C/8)=3C/4.
```

### 36.5 material resource equations：transport、active work、maintenance、structure principal 全部逐项保留

material diffusion 的每条 contact flux 系数为 `(1/2)w(a)`。因此中心与边界的 transport 部分分别为

```text
T_C
 =6J_C-3w(a)(e_C-e_B),

T_B
 =2J_B+(1/2)w(a)(e_C-e_B).
```

ring 上 boundary-boundary diffusion 因两端 `e_B` 相等而严格为0。

所有12条 bond 在 uniform scaling 下都有

```text
r_dot=a_dot.
```

因此 active mechanical work 对中心材料为6条 spoke endpoint 之和：

```text
W_C=6 A_C a_dot,
```

对每个 boundary material为其1条 spoke +2条 rim endpoints之和：

```text
W_B=A_B a_dot.
```

maintenance 为

```text
M_C=(1/5) phi(e_C) s_C,
M_B=(1/10)phi(e_B)(s_R+s_T).
```

最后，structure principal 不能藏进 operating surplus。中心 `tr(S_C)=2s_C`，boundary `tr(S_B)=s_R+s_T`，所以真实自由资源方程是

```text
e_C_dot
 = T_C+W_C-M_C
   -8 s_C_dot,

e_B_dot
 = T_B+W_B-M_B
   -4(s_R_dot+s_T_dot).
```

其中最后两项恰好是 `kappa_s=4` 的 `e <-> kappa_s tr(S)` principal transaction。它们不得计入 `G_tau` 的 operating reward，但必须改变未来 state。

### 36.6 ideal exact-credit structure flow

令

```text
g_C(U_0), g_R(U_0), g_T(U_0)
```

表示在**当前**8维 state 上冻结 persistent structure、从当前 fast state 出发，按 canonical exponential probe lifetime `rho=1` 计算得到的完整 infinite-future lifetime credit eigenvalues：

```text
temporary probe
 -> real mechanics/resource trajectory
 -> local operating surplus
 -> integral_0^infinity exp(-tau) (...) d tau.
```

这里 future source 继续按真实有限库存衰减；不是 steady reservoir，也不是把 slow structure 在 probe lifetime 内继续更新。

定义当前代码的精确标量结构率

```text
B(e,g)
 = mu[ phi(e) g_+ - g_- ],

mu=1/100,
g_+=max(g,0),
g_-=max(-g,0).
```

因为 growth/removal mobility 当前相同均为 `1/100`。则 D6 ideal exact-credit base 为

```text
s_C_dot = B(e_C,g_C(U_0)),
s_R_dot = B(e_B,g_R(U_0)),
s_T_dot = B(e_B,g_T(U_0)).
```

§33.8 只保证初始三者严格为正；后续若某个 `g_q` 穿0，必须按上述真实 piecewise spectral law继续，禁止把“初始全正”外推到整个生命周期。

### 36.7 8维系统已经是一一对应的 exact D6 base，不是 morphology model

把 §36.3--36.6 合并：

```text
U_0_dot = F_D6[U_0,G_tau(U_0)].
```

它只是 full local world 在 D6-invariant manifold 上的精确 restriction：

```text
没有新的 body variable；
没有手写 morphology mode；
没有 neck/axis；
没有 steady-state replacement；
没有删除 finite source；
没有删除 structure principal；
没有把 G_tau 当外部 reward。
```

### 36.8 下一步的 symmetry-breaking 变分维数也可按 D6 精确压缩

沿任意 `U_0(t)`，完整 `m>0` perturbation 不需要携带 source scalar、中心 scalar resource 或 D6-invariant变量，因为这些属于 `m=0`。

用 boundary local radial/tangential displacement 表示位置后：

```text
m=1:
  positions: center vector + boundary (u_R,u_T) -> 3 complex
  env resource                               -> 1 complex
  boundary material resource                 -> 1 complex
  structure (R,T,X)                          -> 3 complex
  total                                      -> 8 complex;

m=2:
  positions: boundary (u_R,u_T)              -> 2 complex
  env resource                               -> 1 complex
  boundary material resource                 -> 1 complex
  structure (R,T,X)+center anisotropy C      -> 4 complex
  total                                      -> 8 complex;

m=3:
  positions: boundary (u_R,u_T)              -> 2 real
  env resource                               -> 1 real
  boundary material resource                 -> 1 real
  structure (R,T,X)                          -> 3 real
  total                                      -> 7 real.
```

center scalar `e_C`、source `Sigma` 和 center isotropic structure 都只有 `m=0`，不能混入 symmetry-breaking sector。

每个 sector 的 exact ideal-credit variational equation 仍必须使用 §29 的完整结构：

```text
delta G_tau
 = J_z delta z + K_S^0 delta S,

delta S_dot
 = D B[delta z,delta S,delta G_tau],

delta z_dot
 = F_z delta z+F_S delta S+Q_S delta S_dot.
```

注意最后的 `Q_S delta S_dot` 是真实 structure-principal debit；若同时把 `K_phys=K_S^0+J_zQ_S` 塞回结构块会重复计账，继续禁止。

### 36.9 first-instability 判据先验冻结

后续不能按视觉挑一个 mode。对 `m=1,2,3` 同时构造沿 `U_0(t)` 的非定常 variational propagator

```text
Phi_m_dot=L_m(t)Phi_m.
```

纯 mechanical kernel 已由 §34 分离，纯 mechanical buckling 已由 §35 排除。第一 morphology-amplification gate 的通过条件固定为：

```text
存在最早 t*=inf{t>0 : 某个 m 的完整 mechanochemical variational flow
                    在 mechanical quotient 上失去收缩并产生严格增长}；

且对应增长向量的 B_m delta S !=0
或其 non-rigid strain component 严格非零。
```

若直到 finite source耗尽/所有结构 credit 不再支持生长都没有任何 `m` 失稳，则当前 local physics 的 morphology-amplification gate **失败**，必须回理论找缺失物理；禁止扫描 `tau_p`、environment、growth mobility 或主动强度救结果。

判定：**D6-invariant ideal exact-credit base 与 `m=1,2,3` 非定常变分对象理论闭合。下一实现只允许做 reduced-base / full-runtime 身份验收，再构造 read-only sector feedback inspector；不得直接跑 morphology。**

## 37. D6 群作用把完整 exact-credit 变分严格分块到 `m=0..5`

### 37.1 一步60度旋转作用在真实 full state 上，而不是作用在手写 mode 标签上

记二维60度旋转矩阵为

```text
R = [[1/2,-sqrt(3)/2],
     [sqrt(3)/2,1/2]].
```

定义 full fast state 上的一步群作用 `T_z`：

```text
center position:       x_0 -> R x_0;
boundary position k:   x_k -> position slot k+1 with vector R x_k;
environment resource:  C_k -> slot k+1;
boundary resource:     e_k -> slot k+1;
center resource/source: unchanged.
```

定义 structure/probe coordinate 上的 `T_S`：

```text
center tensor:       S_0 -> R S_0 R^T;
boundary tensor k:   S_k -> slot k+1 with tensor R S_k R^T.
```

这些作用只是“把整个物理配置旋转60度后重新写回固定数组槽位”，不是 engine 中的新动力学。

冻结 HEX7 的环境几何、source/loss weight、材料常数全部 D6 对称，所以对任意合法 state：

```text
F(T_z z,T_S S,T_S P)=T_z F(z,S,P),
h(T_z z,T_S S,T_S P)=T_h h(z,S,P),
```

其中 `T_h` 只把7个 local operating-surplus 输出按 center-fixed / boundary-cycle 旋转。structure principal matrix 也满足

```text
T_z Q_S=Q_S T_S.
```

沿 D6-invariant base `U_0(t)` 取导数，因此所有 fast/structure/output Jacobian 都与群作用 intertwine。

### 37.2 Fourier projectors 是群作用的谱投影，不手写“颈部模式”

令

```text
omega=exp(i*pi/3),

P_m^z
 =(1/6) sum_{k=0}^5 omega^{-mk} T_z^k,

P_m^S
 =(1/6) sum_{k=0}^5 omega^{-mk} T_S^k,

m=0,...,5.
```

则由 `T^6=I`：

```text
(P_m)^2=P_m,
P_m P_n=0 (m!=n),
sum_m P_m=I.
```

真实 state 下 `m=5` 是 `m=1` 的共轭，`m=4` 是 `m=2` 的共轭；`m=3` 自共轭。因此 morphology gate 只需同时检查 `m=1,2,3`，但这不是挑选结果，而是完整实表示的不可约分解。

### 37.3 full fast/structure 维数与 §36.8 完全一致

full fast state dimension 为

```text
14 position + 6 environment resource
+7 material resource +1 source =28.
```

full structure tangent dimension为

```text
7 * dim Sym(2)=21.
```

群表示的 complex projector ranks 必须为：

```text
             fast z    structure S    closed total
m=0             6           4             10
m=1             5           3              8
m=2             4           4              8
m=3             4           3              7
m=4             4           4              8
m=5             5           3              8
```

总实维数检查：

```text
10 + 2*8 + 2*8 + 7 =49 =28+21.
```

这与 §36.8 独立按局部 radial/tangential 坐标计数完全一致。

### 37.4 exact lifetime-credit derivative 也必然 sector-preserving

`G_tau(z,S)` 不是新的全局网络，而是由同一 equivariant fast ODE、local output 和 exponential probe survival functional定义。对任意旋转：

```text
G_tau(T_z z,T_S S)=T_S G_tau(z,S).
```

在 D6-invariant base 上求 Fréchet 导数：

```text
DG_tau [T_z delta z,T_S delta S]
 =T_S DG_tau[delta z,delta S].
```

因此

```text
J_z P_m^z = P_m^S J_z,
K_S^0 P_m^S = P_m^S K_S^0.
```

所以完整闭环 `L(t)` 与群作用交换，严格分块为 `L_m(t)`。不同 `m` 之间不存在需要数值“近似忽略”的 coupling；它们在 exact D6 base 上就是零。

这允许后续证明器分别传播 8-complex、8-complex、7-real 三个 sector，而不是49维全矩阵，也避免先看结果再挑 mode。

### 37.5 reflection 只固定简并关系，不新增候选 sector

取 x-axis reflection `M=diag(1,-1)`。材料外环 `k->-k`，环境边中点 `k->-1-k`，tensor按 `S->M S M^T`。反射作用 `K` 满足

```text
K^2=I,
K T K=T^{-1}.
```

因此 `m` 与 `6-m` 具有完全相同的真实增长率/奇异值。只检查 `m=1,2,3` 已经覆盖整个 symmetry-breaking real state；不能把 `m=4,5` 当成额外独立机会重复统计。

判定：**D6 exact-credit closed-loop 的群论分块理论通过。下一实现门只验证 full runtime Jacobians / principal transaction 与上述旋转、反射、projector ranks 完全一致；通过后 lifetime-credit derivative 只按 `m=1,2,3` 分块实现。**

## 38. HEX7 的 nonstationary lifetime-credit sector derivative 与 `t=0+` 首失稳判据

### 38.1 先利用真实账本恒等式消掉一套输出二阶方程

对固定 persistent structure `S` 和一笔存活中的 infinitesimal probe `P`，快系统仍写成

```text
z_dot = F(z,S,P).
```

当前 canonical `operating_metabolic_surplus()` 剔除的只有可逆 structure principal；在 probe 存活期间 persistent `S` 不更新、probe principal 只发生在出生/死亡原子交易，因此材料 `i` 的真实 operating surplus 与快状态中该材料自由资源坐标严格满足

```text
r_i^op(t) == d e_i(t)/dt.
```

设 probe 方向为 `p`，一阶 probe tangent 为 `X_p`：

```text
X_dot = A X + B p,
X(0)=Q p.
```

材料寿命核仍为 `rho exp(-rho tau)`。因此

```text
G_tau,i : p
 = integral_0^infinity rho exp(-rho tau) dX_{e_i}/dtau d tau
 = -rho (Qp)_{e_i}
   + rho^2 integral_0^infinity exp(-rho tau) X_{e_i}(tau) d tau.
```

现在对当前 base state / persistent structure 取任意 signed tangent `(eta,H)`。其 future-base tangent `Y` 与 probe-mixed tangent `Z` 满足 §29 的精确二阶变分方程，并且 probe debit `Qp` 与当前 `(z,S)` 无关，所以

```text
Z(0)=0.
```

于是 lifetime-credit derivative 直接化成

```text
DG_tau,i[eta,H] : p
 = rho^2 integral_0^infinity
     exp(-rho tau) Z_{e_i}(tau) d tau.
```

这条恒等式非常重要：HEX7 sector proof 不需要再传播一套独立 credit-output Hessian；只需传播真实 mechanics/resource mixed tangent，并读取 owner 的 `e_i` 坐标。target 没有改变。

### 38.2 complex sector 的 test probe 必须取共轭 sector

§37 的 `P_m` 是 complexified Fourier projector。若当前 perturbation `(eta,H)` 属于 sector `m`，则输出 `DG_tau[eta,H]` 也属于 structure sector `m`。

物理 credit pairing 是 real bilinear Frobenius pairing，而 complex 坐标下恢复一个 sector coefficient 使用 Hermitian dual。若 `u_m` 是 `Range(P_m^S)` 的 orthonormal basis column，则

```text
u_m^* delta G
 = (conj u_m)^T delta G.
```

所以 mixed proof 中作为 test probe 的方向必须取

```text
p = conj(u_m) in Range(P_{6-m}^S).
```

这也与群选择规则一致：base perturbation 在 `m`，dual probe 在 `-m`，二者的 mixed scalar credit 落回 `m+(-m)=0` 的 invariant scalar。若错误地让 probe 也取 `m`，除 `m=0,3` 外会把 bilinear pairing投到错误 harmonic。

runtime 生命并不会生成 complex probe；complexification 只是证明器对真实 sine/cosine 二维不可约表示的紧凑记法。

### 38.3 不需要一次构造 full 21x49 `DG_tau`

`G_i` 的定义是“材料 `i` 自己的 probe -> 材料 `i` 自己的 realized operating consequence”，不是对所有材料 probe 的一个全局梯度。因此不能把一个任意 global simultaneous probe 当作 `G` 的 test vector，否则会混入 `D_{P_j} r_i (j!=i)` 的非本地 credit 项。

在 D6 invariant base 上可利用协变性只计算代表材料：

```text
boundary representative k=0:
  local probe basis (radial, tangential, shear)；

center representative:
  仅 m=2/4 需要中心 traceless tensor；
  m=1,3 的 center structure rank 为0。
```

其余五个 boundary local credit tensors由 rotation character精确恢复。这样 `m=1,2,3` 分别只需恢复 §37 已预注册的 `3,4,3` 个 structure-output coordinates，而不是计算 full 21x49 Hessian。

### 38.4 zero-structure 之后立刻允许 signed sector tangent

§33 已严格证明 HEX7 初态

```text
g_C>1,
g_R>9/10,
g_T>1.
```

因此 ideal exact-credit structure law 在 `t=0` 的三个 D6 eigen-directions 都有严格正速度：

```text
s_C_dot>0,
s_R_dot>0,
s_T_dot>0.
```

所以对任意 `t>0` 足够小，base persistent structure 已进入 PSD cone interior；此时 signed `m=1,2,3` structure tangent 是合法的一阶 variation。与此同时 active contraction 使12条 bond 从 `r=r0` 进入 compression side。故 symmetry-breaking closed-loop Jacobian 存在一个由 compression chart 定义的单侧极限

```text
L_m(0+) = lim_{t downarrow 0} L_m(t),
m=1,2,3.
```

这里 cohesive 的普通二阶导数在 `r=r0` 不存在，禁止让 autograd 默认选 tensile branch 冒充 `L_m(0+)`；proof/inspector 必须显式使用 compression-side derivative。

### 38.5 `t=0+` 若已失稳，则 first-instability gate 可直接关闭

§36.9 定义

```text
t* = inf{t>0 : 某 symmetry-breaking sector 的完整 mechanochemical
              variational flow 失去收缩并产生严格增长}.
```

若某个 `m in {1,2,3}` 的单侧极限 `L_m(0+)` 已存在一个非刚体增长方向，并且该方向的 structure component 或 induced non-rigid strain 非零，则

```text
t*=0+.
```

这时无需继续积分整条 finite-source D6 base；“首失稳”已经由局部单侧动力学决定。

只有当三个 `L_m(0+)` 都严格收缩时，才有必要沿真实8维 `U_0(t)` 继续构造 nonstationary propagator `Phi_m(t,0)`，寻找更晚的 mechanochemical instability。禁止因为 `t=0+` 稳定就扫描 `tau_p`、source、mobility 或主动强度。

### 38.6 本节实现边界

下一步分两层，身份和结果严格分开：

```text
1. 已有 full-runtime D6 rotation/reflection/projector identity acceptance 必须先 PASSED；
2. 构造 read-only `L_m(0+)` inspector：
   - fast Jacobian 使用 compression-side cohesive derivative；
   - G_tau 使用真实 rho=1 exponential lifetime；
   - DG_tau 只用本节的 mixed-resource identity；
   - local credit 只认 owner-local probe/output diagonal；
   - complex dual probe 使用 6-m sector；
   - structure principal Q_S 只计一次。
```

第一次实现可做高精度数值诊断来决定需要严格外包络的 sector，但诊断不能作为 gate 结果。最终 PASSED/FAILED 只能来自对决定性 sector 的 strict enclosure 或解析不等式。

判定：**HEX7 exact-credit symmetry-breaking 的最小理论对象已经闭合。先验下一问是 `L_1(0+),L_2(0+),L_3(0+)` 是否已有严格非刚体增长；只有三者都收缩才进入整条 nonstationary D6 base。**

### 38.7 `m=3` 的 reflection-even mechanical quotient 只有一个真实方向

§37 的 x-axis reflection 与 `m=3` 自共轭 sector 交换为两个真实 parity block。用每个 boundary site 的局部 `(n_k,t_k)` 坐标，reflection-even block 恰好由

```text
u_R : alternating radial displacement,
e_B : alternating boundary free-resource tangent,
R   : alternating radial structure,
T   : alternating tangential structure
```

张成；reflection-odd block 则含 `u_T / C_env / X`。两块在 exact D6 base 上严格不耦合，不是数值近似。

§34 已经在任何 credit 结果读取前证明 `m=3` 的结构到非刚体 edge-strain 映射为

```text
B_3(R,T,X) = [R, -sqrt(3) X].
```

所以 even block 的 mechanical kernel 恰好是

```text
Ker(B_3) intersect even = span{T}.
```

其 mechanical quotient 只有一维。取由几何唯一固定的 Frobenius-orthogonal representative

```text
H_3R:
  center = 0,
  boundary k = (-1)^k n_k n_k^T,
  k=0,...,5.
```

则

```text
||H_3R||_F^2 = 6,
B_3 H_3R != 0.
```

这不是看完结果后新增一个“颈部模板”；它就是 §34 预注册 `m=3` mechanical quotient 的唯一 even 方向。

### 38.8 第一 amplification gate 可化成一个 owner-local mixed lifetime scalar

令 `P_R` 是 boundary representative `k=0` 自己的 local radial PSD probe：

```text
P_R = n_0 n_0^T.
```

定义 compression-side right-limit scalar

```text
kappa_3
 = (D^+_{H_3R} G_tau,0) : P_R.
```

在 D6 协变性下，六个 boundary site 的 radial credit variation 自动为

```text
delta g_R,k = (-1)^k kappa_3.
```

现在从任意足够小的 `t0>0` 取真实 interior D6 base，并令 full closed-loop initial variation

```text
delta z(t0)=0,
delta S(t0)=H_3R.
```

由于当前三个 base credit 都严格正，positive spectral map 在 `t0>0` interior 上是普通光滑 identity branch。又因为这里初始 `delta e_B=0`，外层 `phi'(e) delta e * G` 项在这个瞬间为0，所以

```text
delta S_dot(t0)
 = mu_+ phi(e_B(t0)) DG_tau[0,H_3R].
```

令 structure perturbation 的物理范数只用 Frobenius 度量：

```text
N_S = ||delta S||_F^2.
```

取 `t0 downarrow 0`，`phi(e_B)->phi(1)=1/2`，得到严格右导数

```text
D_t^+ N_S(0+)
 = 2 mu_+ phi(1) <H_3R, DG_tau[0,H_3R]>
 = 12 mu_+ phi(1) kappa_3
 = 6 mu_+ kappa_3.
```

当前 `mu_+=1/100`，故

```text
D_t^+ N_S(0+) = (3/50) kappa_3.
```

因此

```text
kappa_3 > 0
```

就严格证明一个 symmetry-breaking structure perturbation 在**完整 closed-loop** 中立即增长；同时 `B_3H_3R !=0` 已独立证明它机械可见、会产生 non-rigid edge strain。快状态的 `delta z_dot` 当然同时按 `F_S H + Q_S delta S_dot` 响应；这里只是不拿混合量纲的 `||delta z,delta S||` 冒充形态度量。

这正对应 §32.6D 已预注册的 `positive growth / transient amplification` 分支。它不要求先证明 `L_3(0+)` 存在正特征值；正特征值属于更强的 sustained linear-instability 结论，不能反过来变成第一门的必要条件。

### 38.9 `kappa_3` 的 canonical nonstationary mixed IVP

`kappa_3` 不能用 frozen-resource resolvent 冒充。其 future baseline 是从当前 `S=0` 极限状态出发的真实 finite-source trajectory：geometry 因无 probe/无 persistent structure 而保持 `r=r0`，资源满足

```text
y_dot = M y,
```

但 `y(t)` 本身继续真实演化。

令

```text
Y : persistent H_3R 对 future fast state 的 tangent,
X : local P_R probe tangent,
Z : 二者的 mixed tangent.
```

compression-side right-limit 方程唯一为

```text
Y_dot = A(t)Y + F_S(t)[H_3R],   Y(0)=0,

X_dot = A(t)X + F_P(t)[P_R],    X(0)=Q P_R,

Z_dot = A(t)Z
        + F_zz[Y,X]
        + F_zP[Y,P_R]
        + F_zS[X,H_3R]
        + F_SP[H_3R,P_R],
Z(0)=0.
```

其中所有二阶项都在 §38.4 已证明的 compression chart 上取真实方向导数。由 §38.1 的账本恒等式，`rho=1` 时最终标量就是

```text
kappa_3
 = integral_0^infinity exp(-t) Z_eB,owner(t) dt.
```

没有 finite-difference epsilon，没有 frozen future，没有额外 output Hessian，也没有人为 future window。

### 38.10 strict certificate 只证明这一 scalar；证明算术仍必须系统收敛

有限区间证书沿用 §§28.10、31.7 已通过的结构：

```text
baseline y truth enclosure
 -> Y / X first-tangent truth enclosure
 -> compression-side bivariate physical jet interval
 -> Z mixed-tangent enclosure
 -> I_dot = exp(-t) Z_eB,owner
 -> prefix interval I(T).
```

HEX7 的12条 material contact 都在同一个 compression chart；所有内部 pair force 的一、二阶方向导数仍满足净力/净力矩为0。因此 `Y_x/X_x/Z_x` 都留在 non-rigid mechanical subspace。§32 已严格给出

```text
alpha_HEX7 = 24(7-sqrt(13)) > 81.
```

resource block仍是 Metzler/substochastic，所以在 resource-amount `l1` 下非扩张。于是 mixed future state 至多多项式增长，而 mechanical 部分被 `exp(-alpha_HEX7 t)` 过滤；真实寿命核 `exp(-t)` 给出显式 analytic tail bound

```text
|R_tail(T)|
 <= exp(-T) * polynomial(T).
```

每段 proof arithmetic 必须和 §28.10 一样满足 local enclosure error `O(h^2)`，从而固定有限 `T` 上 global radius `O(h)->0`。`T/h/interval bits/Taylor degree` 都只属于证明算术；可以自动收紧直到真值区间排除0，但不得改变 `tau_p=1`、fixture 或任何生命参数。

正式判定预先固定为：

```text
lower(kappa_3) > 0:
  m=3 reflection-even mechanical quotient 已严格 positive-amplification；
  当前 first symmetry-breaking feedback gate PASSED，t*=0+。

upper(kappa_3) < 0:
  只淘汰这个预注册 witness；仍需检查 m=1/m=2/m=3-odd，禁止调参。

0 in interval(kappa_3):
  UNRESOLVED；只收紧证明算术。
```

一旦 `lower(kappa_3)>0`，继续严格夹其他 sector 不能推翻“存在一个预注册 symmetry-breaking mechanical quotient 正增长方向”这个 existential gate，因此属于重复证明；但不得把这一结论升级成 nonlinear stable morphology。下一门仍必须证明有限幅度 persistence / saturation。

判定：**`m=3` first-amplification 的理论门已压成单一 canonical nonstationary mixed scalar `kappa_3`。允许实现只读 strict certificate；在 `kappa_3` 严格排除0以前仍禁止形态、分裂和训练。**

## 39. 客观共转根修：直接拟合局部刚体角速度，并修正 `kappa_3` mixed IVP

### 39.1 §25 的 `skew(N M^+)` 在降秩邻域不是最终 canonical

§25.1 用局部最小二乘速度梯度

```text
L_i = N_i M_i^+,
Omega_i = (L_i-L_i^T)/2
```

来运输材料局部方向张量。它在邻域张成整个空间时满足刚体转动协变，但在降秩邻域会丢掉可观测角速度。最简单的二维单 bond 反例是

```text
d=(r,0),
Delta v = omega J d.
```

此时 minimum-norm `L` 只有 `L_yx=omega`，故 `skew(L)` 只给 `omega/2`。但这一条 bond 的相对切向速度已经足够观测完整 rigid angular velocity `omega`。数字材料以后可能自然形成边界、链和细丝，不能把这个误差留到形态阶段。

因此 §25 的**物质客观性原则保留**，但局部 spin 的构造由本节 supersede。

### 39.2 canonical spin 直接在 `so(d)` 上做局部 rigid-fit

不先拟合任意速度梯度，而直接定义

```text
Omega_i
 = argmin_{Omega^T=-Omega}
   sum_{j!=i} W(r_ij) ||Delta v_ij - Omega d_ij||^2,
```

其中

```text
d_ij = x_j-x_i,
Delta v_ij = v_j-v_i.
```

`W` 不新增任何参数，严格复用当前 active-structure 已有 contact kernel：

```text
W(r) = (1-(r/r_c)^2)^2,  r<r_c,
       0,                 r>=r_c,
```

并使用同一个 physical finite-range cutoff `r_c`。

取 `so(d)` 任一固定 Frobenius basis `E_alpha`，则 normal equations 为

```text
A_i[alpha,beta]
 = sum_j W(r_ij) (E_alpha d_ij) dot (E_beta d_ij),

b_i[alpha]
 = sum_j W(r_ij) Delta v_ij dot (E_alpha d_ij),

omega_i = A_i^+ b_i,
Omega_i = sum_alpha omega_i[alpha] E_alpha.
```

`A_i^+` 是数学 Moore-Penrose inverse，不是生命参数或阈值；不可观测的 rotation generator 自动投到0。若局部几何能观测某 rigid rotation，则该分量被精确恢复。

当前 A124 世界是二维，公式严格退化成无矩阵 rank 判定的标量：

```text
omega_i
 = [sum_j W(r_ij) d_ij^perp dot Delta v_ij]
   / [sum_j W(r_ij) ||d_ij||^2],

Omega_i = [[0,-omega_i],[omega_i,0]].
```

只要至少存在一个真实 finite-range 邻居，分母严格正；完全孤立时没有任何局部方向相互作用，定义 `Omega_i=0`。因此二维单 bond rigid rotation 也恢复完整 `omega`，不存在旧的 `1/2` 缺失。

### 39.3 所有材料局部方向状态必须由同一个 spin 共转

对任一材料局部 symmetric tensor `T_i`，纯坐标/物质运输率为

```text
C_i(T) = Omega_i T_i - T_i Omega_i.
```

必须同时作用到

```text
S_i,
P_i,
Ghat_i,
probe descriptor zeta_i.
```

不能只转 `S` 而让 probe 或 credit 留在实验室坐标。对 symmetric `T` 和 skew `Omega`：

```text
C_i(T)^T = C_i(T),
tr C_i(T) = 0,
T:C_i(T) = 0.
```

因此纯共转保持 tensor 对称性、trace、Frobenius norm 与本征值；它不生成/销毁结构库存，也不产生 `e <-> kappa_s tr(S/P)` principal。结构资源账只对真正 growth/removal rate 收费。

### 39.4 `kappa_3` 的旧 mixed IVP 漏了恰好二阶的 orientation transport

zero-birth 的**一阶** probe 证明以前可以忽略 corotation：base `Omega=0`，probe 诱发 `Omega=O(P)`，于是

```text
[Omega,P] = O(P^2).
```

但 §38.9 的目标已经是 mixed derivative `O(H P)`。令

```text
Y : persistent H_3R 的 first fast tangent,
X : local P_R probe 的 first fast tangent.
```

由它们的 first-order relative velocities 通过 §39.2 得到 first spin tangents

```text
Omega_Y(t), Omega_X(t).
```

由于 unperturbed base velocity 为0，spin normal-equation 的 denominator/geometry variation 乘 base numerator 后消失；first spin 只需当前 base contact geometry 与 first relative velocity，定义无歧义。

slow tensor 在 causal future 中“冻结”只意味着**不生长/不回缩**，绝不意味着钉死在实验室坐标。mixed-order orientation corrections 必须满足

```text
U_S_dot = Omega_X H_3R - H_3R Omega_X,
U_S(0)=0,

U_P_dot = Omega_Y P_R - P_R Omega_Y,
U_P(0)=0.
```

因此 §38.9 的 mixed fast equation 被根修为

```text
Z_dot = A(t)Z
      + F_zz[Y,X]
      + F_zP[Y,P_R]
      + F_zS[X,H_3R]
      + F_SP[H_3R,P_R]
      + F_S[U_S]
      + F_P[U_P],
Z(0)=0.
```

最终 strict scalar 仍然完全不变：

```text
kappa_3
 = integral_0^infinity exp(-t) Z_eB,owner(t) dt.
```

所以本修正没有更换 gate、fixture、`tau_p` 或 reward；只是补上之前漏掉的真实 material-frame transport。

### 39.5 `Ghat` / descriptor 的共转与 `G_tau` scalar 定义不冲突

真实异步 probe runtime 中，`P` 与其 centered descriptor 必须一起共转；`Ghat` 也必须持续共转。这样在纯刚体运动下，credit tensor 只随材料坐标旋转，不会产生虚假的学习方向。

§38 的 scalar `G_tau:p` 则定义为“在当前时刻给定初始 local tensor `p` 后，未来真实资源后果的方向导数”。其 causal future 已通过 `P(t)` 的共转包含物理方向运输；不需要再人为加入一个实验室坐标 reward correction。

### 39.6 实现与重新开证书的硬门

下一步只允许：

```text
1. 在 MaterialWorld 实现 read-only local rigid-spin rate，二维使用上面的 exact scalar law；
2. 在 LocalStructureField 暴露 S/P/Ghat/descriptor 的 objective transport rates；
3. 验收：
   - 单 bond 与多 bond rigid rotation 都恢复完整 omega；
   - pure translation 给0；
   - 全局坐标旋转协变；
   - tensor transport 与 Q(t)TQ(t)^T 的解析导数一致；
   - trace / Frobenius / eigenvalue 一阶不变；
   - structure principal 对纯共转严格为0；
4. 把 §39.4 两条 orientation mixed state 接入 read-only mixed response；
5. 只重新证明预注册 scalar kappa_3，禁止回头扫描 m1/m2 或调物理参数。
```

判定：**旧的无-corotation `m=3` 数值正根与 Schur determinant 只保留为诊断，不能作为 gate 证据。当前唯一 gate 改为“客观共转实现/身份通过 -> 修正后的 `kappa_3` strict certificate”。**

### 39.7 `H_3R` 的 first spin 严格为0，所以 `U_P` 通道解析消失

§39.4 的一般 mixed equation 同时保留 `U_S` 与 `U_P`；但当前已经预注册的 `m=3` reflection-even witness 还有额外的 exact D6 约化，不能把不存在的通道继续按 worst-case 误差球计入证书。

令 `r_3` 表示六个 boundary material 的 alternating radial 位移：

```text
delta x_0 = 0,
delta x_{1+k}=(-1)^k n_k.
```

在 HEX7 unit-contact compression-side right limit 上，exact rigidity algebra 给出

```text
A_x r_3 = -96 r_3.
```

而 `H_3R` 在 uniform initial resource `phi(1)=1/2` 下的 direct active forcing 也严格属于同一一维子空间：

```text
F_S[H_3R]_x = (81/1250) r_3.
```

资源只改变这个 forcing 的公共 scalar prefactor `phi(e_B(t))`；zero-structure position equation又没有 resource->position block。因此

```text
Y_x(t)=a(t) r_3
```

对整个 causal future 都严格成立。

再把 §39.2 的 local rigid-spin map记为 `L_omega`。对 unit-edge HEX7 逐 bond exact 求和得到

```text
L_omega r_3 = 0.
```

直觉上这是 reflection-even radial `m=3` 模：所有相对运动的局部旋转矩严格相消；该结论不是浮点“小量”。于是

```text
Omega_Y(t) = L_omega Y_x_dot(t)=0,
U_P_dot = Omega_Y P_R-P_R Omega_Y =0,
U_P(0)=0,
```

故

```text
boxed: U_P(t) identically 0.
```

当前 `kappa_3` strict proof 只需保留 probe-induced `Omega_X -> U_S` 共转通道。一般 objective law 不变；这里只对预注册 witness 使用其 exact invariant subspace。

### 39.8 strict tail 必须尊重 zero-structure fast ODE 的块三角结构

zero-structure right-limit 的 fast system具有

```text
x_dot = F_x(x),
y_dot = M(x)y,
```

其中 `x` 是14维位置、`y` 是14维环境/材料/source资源。因此二阶导数块满足 exact identity

```text
F_yy = 0.
```

probe 的初始 principal debit `X_y(0)=-4 e_owner` 绝不能被当成 mechanical amplitude。first tangent 的未来包络必须分开写：

```text
X_x(u) <= xbar_P,
X_y(u) <= yP_0 + (k xbar_P+bP_y)u,

Y_x(u) <= xbar_H,
Y_y(u) <= yH_0 + (k xbar_H+bH_y)u,
```

其中 mechanical gap给

```text
xbar_q <= max(||x_q(t0)||, kF_q/alpha_HEX7),
alpha_HEX7>81.
```

于是 mixed future forcing 必须按真实块组合：

```text
F_zz[Y,X]
 = F_xx[Y_x,X_x]
 + F_xy[Y_x,X_y]
 + F_yx[Y_y,X_x],
```

`F_yy` 项严格不存在；`F_zP` 与 `F_zS` 也分别拆成 position/resource 输入块。objective correction只剩 `F_S[U_S]`。最后再乘真实 `exp(-t)` probe survival kernel做解析 Laplace tail。

判定：**§39 strict certificate 的 proof arithmetic 只能使用上述 block-aware tail；把 `(x,y)` 合成一个 unit box 虽然安全但会制造百万量级假尾界，不能作为当前 gate 的有效证明。**

### 39.9 owner-local radial probe 必须完整分解到四个 reflection-even D6 sector

§39.8 继续使用一个 full-state norm 仍然会丢掉 D6 sector 的相关抵消。这里进一步只做**证明坐标约化**，不改变 runtime probe，也不挑结果。

令 boundary radial Fourier cosine pattern 为

```text
P_m^c(k)=cos(m k pi/3) n_k n_k^T,
m=0,1,2,

P_3(k)=(-1)^k n_k n_k^T.
```

owner `k=0` 的真实局部 radial probe 是离散 delta，因此有 exact six-point Fourier identity

```text
P_R^local
 = (1/6) P_0^c
 + (1/3) P_1^c
 + (1/3) P_2^c
 + (1/6) P_3.
```

这不是把一个 physical probe 换成同时在六处施加 signed probe。真实 runtime 仍只执行 owner-local PSD probe；上式只在线性化后的 read-only proof 中把同一个方向作完整 Fourier 分解。

corrected mixed lifetime functional 对 probe tangent `P` 严格线性，包括：

```text
X(0)=QP,
F_P[P],
F_zP[Y,P],
F_SP[H,P],
Omega_X,
U_S=Omega_X H-H Omega_X.
```

因此令

```text
kappa_3m
 = D^+_{H_3R} D_{P_m} V_owner,
```

其中 `m=0,1,2,3` 已含上式对应权重，则 exact identity 为

```text
kappa_3
 = kappa_30+kappa_31+kappa_32+kappa_33.
```

等价地若 `K_m` 用未加权 `P_m` 定义：

```text
kappa_3
 = K_0/6 + K_1/3 + K_2/3 + K_3/6.
```

四项必须全部保留，禁止看完结果后丢某个 sector。

### 39.10 每个 Fourier 项的 first/mixed tangent 都在小的 reflection-even 不变子空间内闭合

zero-structure D6 base 与 objective local law 都与 D6/reflection 作用交换。`H_3R` 属于 `m=3` reflection-even。若 probe 属于 `m` reflection-even，则：

```text
X_m(t)        始终属于 m；
Y_3(t)        始终属于 m=3 reflection-even；
Z_{3,m}(t)    始终属于 (m+3) mod 6；
Omega_X       属于 m；
U_S           属于 (m+3) mod 6.
```

真实场是实数，所以 `m=4,5` 分别与 `m=2,1` 的 cosine sector同构。reflection-even fast coordinates 可以取下列最小实表示：

```text
m=0:
  boundary radial position,
  env scalar,
  center material resource,
  boundary material resource                  -> 4 real;

m=1:
  center-x position,
  boundary radial cos position,
  boundary tangential sin position,
  env cos-at-edge-midpoint resource,
  boundary cos resource                       -> 5 real;

m=2:
  boundary radial cos position,
  boundary tangential sin position,
  env cos-at-edge-midpoint resource,
  boundary cos resource                       -> 4 real;

m=3:
  boundary alternating radial position,
  boundary alternating material resource      -> 2 real.
```

`source` tangent严格为0；`m>0` 没有 center scalar resource。`m=3` 的 reflection-even env scalar不存在，因为 edge-midpoint pattern `(-1)^k` 在 x-reflection 下为 odd；这与 full §37 projector rank独立一致。

因此四个 mixed problems 的 `(X_m,Z_{m+3})` fast 维数为：

```text
m=0:  X_0 4  -> Z_3 2;
m=1:  X_1 5  -> Z_4~Z_2 4;
m=2:  X_2 4  -> Z_5~Z_1 5;
m=3:  X_3 2  -> Z_0 4.
```

公共 `Y_3` 只有2个 fast coordinates。这个 sector reduction 是 exact invariant-subspace restriction，不是删掉小分量。

### 39.11 strict certificate 改为四块 validated sum，full-state unit box 路线淘汰

正式 `kappa_3` 证书必须：

```text
1. baseline resource 仍用真实 finite-source D6 trajectory；
2. H_3R 的 Y_3 只传播其2维 exact sector；
3. owner-local P_R 按 §39.9 固定分成 m=0,1,2,3 四项；
4. 每个 X_m 与 Z_{m+3} 只在 §39.10 的 exact reflection-even sector 内传播；
5. m=1,2 的 probe-induced spin 继续产生 objective U_S；
6. m=0,3 的 radial reflection-even motion若 exact spin为0，则解析删除相应 U_S；
7. 每块分别给 strict interval [L_m,U_m]，最终只用
      sum L_m <= kappa_3 <= sum U_m；
8. 不允许用 diagnostic sign 调物理参数、tau_p、fixture 或 sector 权重。
```

无-corotation / corrected float diagnostic 只能作为证明器调试参照。当前 corrected decomposition 在同一离散 causal diagnostic 中逐 roundoff 满足四块和等于 owner-local结果，但它仍不是 gate 证据。

判定：**当前 strict arithmetic 的 canonical root fix 是完整四-sector validated reduction。旧 full-state unit-box tail 即使形式安全，也因破坏 exact D6 invariant-subspace 信息而不再作为可接受的 gate 证明器。**

### 39.12 `m=1` 的 rigid-translation 零模对当前 probe 是严格不可达的，strict proof 再约化一维

§39.10 的 `m=1` 五维 fast 表示是**完整物理 sector**，其中前三个位置坐标记为

```text
(x_C,u_R,u_T).
```

它们包含 x 方向整体刚体平移。对 boundary site `theta_k=k*pi/3`，整体 `+x` 平移在局部 `(n_k,t_k)` 基中为

```text
x_hat = cos(theta_k) n_k - sin(theta_k) t_k,
```

所以 rigid translation generator 的 reduced coordinate 为

```text
r_tr=(1,1,-1).
```

但当前所有 cohesive / active mechanical forces 都是 pairwise action-reaction，环境资源交换也不施加机械外力。因此任意真实 fast/probe tangent 都满足总机械力为0，center-of-mass velocity 不变。用 §39.10 basis 的真实 Euclidean Gram weights

```text
||center-x||^2=1,
||boundary radial cos||^2=3,
||boundary tangential sin||^2=3,
```

得到 rigid translation amplitude 的 exact invariant

```text
x_C+3u_R-3u_T = const.
```

预注册 radial Fourier probe 的初态只有 resource debit、没有 position offset，所以常数严格为0。direct probe active force 的总和也严格为0，故全时间

```text
x_C+3u_R-3u_T =0,

x_C=-3u_R+3u_T.
```

这不是从生命状态删除 rigid translation：full runtime 与 §37 sector 仍保留它；这里只是在**当前 owner-local probe 的 strict proof 可达子空间**内使用守恒恒等式。若 interval proof 把独立半径灌入这个零模，会制造一个真实动力学永远到不了的 non-contracting uncertainty，并导致假 tube blow-up。

因此 §39.11 的 `m=1` strict block 可进一步 exact substitution 为

```text
X_1 reachable fast coordinates:
  (u_R,u_T,C_1,e_B1) -> 4 real,

x_C=-3u_R+3u_T.
```

所有 `U_S` 与 `Z_2` forcing 必须先做上述 exact substitution；同时必须符号验证

```text
x_C_dot+3u_R_dot-3u_T_dot ==0
```

在该约束面上恒等成立。只有这个 exact invariant reduction 可用于 strict arithmetic；禁止用数值投影/tolerance 删除 rigid mode。

判定：**`m=1` proof-only reachable subspace 再约化一维理论通过。该修正只消除证明器伪零模，不改变 full physics、probe、credit 或 sector 权重。**

### 39.13 同一个 `q=1` 刚体平移不变量也必须用于 `m=2 -> Z_1` mixed sector

§39.12 的守恒不是“只对 `X_1` 成立的技巧”，而是 pairwise action-reaction 的机械恒等式。对任意参数 jet 系数，只要机械 RHS 仍由内部成对反力组成，就有

```text
sum_i v_i == 0
```

对参数做一阶或 mixed 导数后仍逐项成立。因此所有落在 reflection-even `q=1` 物理 sector 的 position jet 都满足同一个 center-of-mass invariant。

当前四块中除了 `m=1` 的 probe tangent `X_1`，还有

```text
m=2 probe  x  H_3R  ->  q=(2+3) mod 6 = 5 ~ 1
```

的 mixed state `Z_1`。在 §39.10 的实 cosine representative 中，其前三个位置坐标同样记为

```text
(z_C,z_R,z_T),
```

同一个 Gram 权重立即给出

```text
z_C + 3 z_R - 3 z_T = const.
```

mixed 初态严格为0；mixed mechanical forcing 是原 pairwise force 对两个参数的导数，其总和仍严格为0，所以常数严格为0：

```text
z_C = -3 z_R + 3 z_T.
```

因此 `m=2` strict block 的 `Z_1` 也必须在 proof-only reachable subspace 内 exact substitution，不能给 `z_C` 独立 interval radius。实现前必须符号验证

```text
z_C_dot + 3 z_R_dot - 3 z_T_dot == 0
```

为恒等式；禁止 numerical projector / tolerance。

判定：**`q=1` rigid-translation reduction 是 sector-level 守恒，不是 `m=1` 特例。`X_1` 与 `Z_1` 都必须删除不可达零模。**

### 39.14 strict first-exit tube 必须围绕移动预测线，而不是把确定漂移当区间误差

旧 prefix 证明器在一步 `[t_n,t_n+h]` 内使用静态盒

```text
x(t) in c + [-R,R]
```

并以 `h sup|f|` 扩张 `R`。这会把确定性的 `h f(c)` 漂移本身算成“不确定性”。对 §39.10 的高刚度但稳定机械模，这会人为制造 `O(h)` tube 半径，甚至让 Picard first-exit box 在真实解完全稳定时无法闭合。缩小 `h` 只能掩盖表示错误，不是 canonical root fix。

正确的 first-exit 构造取一个 dyadic predictor slope `v`，严格包含点值 `f(c)` 的 midpoint，并定义移动预测线

```text
p(theta) = c + theta h v,    0 <= theta <= 1.
```

初始真值属于 `c+[-r,r]`。令

```text
B(R) = hull_{0<=theta<=1} p(theta) + [-R,R].
```

若逐分量满足

```text
R_i >= r_i + h sup_{x in B(R)} |f_i(x)-v_i|,
```

则 `B(R)` 是严格 first-exit tube。证明直接令

```text
delta(t)=x(t)-[c+(t-t_n)v],
delta_dot=f(x)-v,
```

于是任一首次触碰 `|delta_i|=R_i` 的时刻之前都有

```text
|delta_i(t)|
 <= r_i + integral |f_i(x(s))-v_i| ds
 <= r_i + h sup_B |f_i-v_i|
 <= R_i,
```

与严格首次越界矛盾。这里确定漂移由 `p(theta)` 承担，tube 只承担 defect；当 `r=0` 时半径自然从旧的 `O(h|f(c)|)` 降为 `O(h^2 |J f|)`。

endpoint enclosure 仍可使用 Euler center 加严格二阶 remainder：

```text
c^+ = round_dyadic(c + h v),

r_i^+
 <= sum_j sup_B |delta_ij + h J_ij| r_j
    + h * point-evaluation/rounding error_i
    + (h^2/2) sup_B sum_j |J_ij f_j|.
```

所以这不是换物理模型、调参数或近似删项；只是把同一个 exact ODE 的 validated enclosure 改成不把确定运动重复记成 uncertainty 的形式。

判定：**§39.11 的 strict arithmetic 允许且应使用 moving-predictor first-exit tube；继续靠缩步长维持 static tube 属于证明表示错误，不接受为根修。**

### 39.15 finite-source D6 baseline 是常系数线性系统，不是 nonlinear uncertainty source

在 `r=r0,S=P=0` 的 canonical future baseline 中，记

```text
b=(C,e_C,e_B,Sigma)^T.
```

由 §36 的 exact rates 直接展开得到

```text
b_dot = A0 b,

A0 = [ -6931/5000   507/10000    1323/5000    1/48 ]
     [  1521/1250  -693/1000      243/625      0    ]
     [  1323/1250    81/1250    -1647/5000    0    ]
     [      0            0            0        -1/8 ].
```

其 characteristic polynomial 为

```text
(8 lambda + 1)
*(200000000 lambda^3
  +481720000 lambda^2
  +255717288 lambda
  +5076999) / 1600000000.
```

三次因子的所有系数严格为正，且 cubic Routh-Hurwitz 的唯一非平凡条件为

```text
481720000*255717288 - 200000000*5076999
= 122168732175360000 > 0.
```

故 `A0` 严格 Hurwitz；另外一根是 `-1/8`。因此 baseline 是一个 exact stable rational linear flow

```text
b(t)=exp(A0 t)b(0),
```

不是“finite-source nonlinear trajectory”。strict proof 可以用 validated matrix exponential / linear Taylor recurrence 任意收紧它，不能把 baseline 的 generic unit-box wrapping 当成物理不可避免误差。

这也确定了 §39.11 的误差层级：

```text
baseline: exact stable linear flow；
Y_3, X_m: baseline-driven linear tangent systems；
U_S: X_m 的 exact linear spin/corotation response；
Z_{m+3}: baseline-driven linear mixed state + 已知 Y/X/U 双线性 forcing。
```

判定：**proof engine 必须尊重这个 triangular hierarchy。baseline 与不可达 rigid mode 都不再允许成为 interval width 的主要来源；剩余宽度才是真正需要控制的 tangent/mixed enclosure。**

### 39.16 moving tube 的后验 Jacobian 膨胀可直接构造 supersolution，禁止逐 ulp 慢迭代

§39.14 的 fixed-point map 记为

```text
T_i(R)
 = r_i + h sup_{x in B(R)} |f_i(x)-v_i| + eps_i,
```

其中 `eps_i` 是 dyadic outward-rounding allowance。只要找到 `T(R)<=R` 就得到严格 first-exit tube；不要求用任何特定迭代方式找到它。

设已算得一个半径向量 `R` 及其严格上界 `C>=T(R)`。令

```text
d_i = max(0,C_i-R_i).
```

考虑统一向所有坐标再膨胀 `Delta>=0`：

```text
R^+ = R + Delta * 1.
```

在扩大后的 `B(R^+)` 上令

```text
L_i = sup_{x in B(R^+)} sum_j |J_ij(x)|,
q_i = h L_i.
```

对任意 `x in B(R^+)`，沿坐标投影到 `B(R)` 得到某个 `y in B(R)`，且

```text
||x-y||_infinity <= Delta.
```

由 mean-value theorem，逐分量严格有

```text
|f_i(x)-f_i(y)| <= L_i Delta.
```

于是

```text
T_i(R^+)
 <= C_i + h L_i Delta
 <= R_i + d_i + q_i Delta.
```

只要对全部 `i` 有 `q_i<1`，并取

```text
Delta >= max_i d_i/(1-q_i),
```

就立即得到

```text
T(R^+) <= R^+.
```

这给出一个**后验严格 supersolution certificate**。由于 `L_i` 必须在最终扩大盒 `B(R^+)` 上计算，实际算法只需对标量 `Delta` 做 outward 单调更新，直到上式自洽；它不是 ODE 步进，也不是调参，更不改变 `h`。与逐 dyadic ulp 固定点相比，它直接利用当前稳定高刚度块的真实 Jacobian contraction。

在 72-bit 定点实现中，上式必须用整数有理不等式计算：若 `J` 的 row-sum 上界以 `SCALE` 为单位记为 `ell_i`，`h=1/h_den`，则

```text
q_i < 1  <=>  ell_i < SCALE*h_den,

Delta_i
 >= ceil( d_i * SCALE*h_den
          / (SCALE*h_den-ell_i) ).
```

因此整个 supersolution 判定不需要浮点 contraction factor。

判定：**strict tube finder 应使用 moving predictor + exact Jacobian a-posteriori inflation；任意固定的“迭代 32/64 次”都不是数学条件，不能决定 gate。**

### 39.17 supersolution 必须保留坐标尺度；统一 `Delta` 不是 canonical

§39.16 的统一标量膨胀是充分条件，但对当前 mixed block 过粗：机械位置、资源、spin 与 mixed resource 的自然尺度不同，把最大的 defect 同时灌入所有坐标会无谓扩大非线性 Jacobian 包络。严格证明应保留逐坐标半径。

令当前 moving tube 半径为 `R`，严格计算

```text
C >= T(R),
d_i = max(0,C_i-R_i).
```

取任意非负向量 `Delta`，最终候选盒为 `B(R+Delta)`。在该最终盒上定义逐元素非负 Jacobian 上界

```text
A_ij = sup_{x in B(R+Delta)} |J_ij(x)|.
```

对任意 `x in B(R+Delta)`，逐坐标投影到 `B(R)` 得 `y`，满足

```text
|x_j-y_j| <= Delta_j.
```

mean-value theorem 给出

```text
|f_i(x)-f_i(y)| <= sum_j A_ij Delta_j,
```

故

```text
T_i(R+Delta)
 <= R_i + d_i + h sum_j A_ij Delta_j.
```

于是只要最终候选满足逐分量不等式

```text
Delta_i >= d_i + h sum_j A_ij Delta_j,
```

就严格得到 `T(R+Delta)<=R+Delta`。这比统一 `Delta` 的行和条件严格更强：它不要求任意一行的无权 `h sum_j A_ij < 1`，只要求存在一个正的坐标尺度向量使上述 M-matrix 型 supersolution 成立。

72-bit 定点下无需求逆、无需浮点谱半径。若 `a_ij` 是 `A_ij` 的 `SCALE`-scaled outward upper bound，`D=SCALE*h_den`，最终证书只验整数不等式

```text
D * Delta_i
 >= D * d_i + sum_j a_ij * Delta_j
```

对全部 `i` 成立。候选 `Delta` 的寻找方式不参与可信根；可以用非负单调迭代

```text
Delta^{n+1}_i
 = max(Delta^n_i,
       d_i + ceil(sum_j a_ij Delta^n_j / D)),
```

每次扩大后重新在新候选盒上取 `A`，直到上述整数不等式直接成立。最终通过与否只由最终盒上的 exact integer verification 决定，不由迭代次数、浮点近似或调步长决定。

判定：**§39.16 的统一标量膨胀只保留为推导特例；canonical strict tube 使用 §39.17 的 componentwise Jacobian supersolution。**

### 39.18 `U_S` 共转 mixed state 是位置 tangent 的 exact primitive，不得作为独立中性积分坐标传播

§39.4 引入的 `U_S=[Omega_X,H_3R]` 是 objective corotation 必须保留的真实 mixed-order 通道，但在当前 D6 base 上它**不是独立动力学自由度**。原因是 local-spin 拟合在未扰动几何处是固定线性算子：对 probe tangent 的位置场 `X_pos(t)`，

```text
Omega_X(t) = L_spin X_pos_dot(t),
```

而 `H_3R` 在这一 mixed derivative 中是固定的一阶 structure tangent，所以

```text
U_S_dot
 = [Omega_X,H_3R]
 = B_spin X_pos_dot
```

其中 `B_spin` 是常系数线性映射。故存在 exact primitive

```text
U_S(t)-B_spin X_pos(t) = const.
```

预注册 probe 初态只有 resource debit，没有 position offset；同时 mixed orientation 初态为0，因此该常数严格为0。

对当前 reflection-even reduced coordinates，符号消元给出：

```text
m=1 full q=1 position coordinates (x_C,u_R,u_T):

  Udot = d/dt [(11 x_C + 24 u_R)/18].
```

primitive 不唯一，因为可以加任意倍 §39.12 的 conserved rigid-translation amplitude

```text
x_C+3u_R-3u_T.
```

在当前可达面 `x_C=-3u_R+3u_T` 上唯一得到

```text
U = (-3 u_R + 11 u_T)/6.
```

对 `m=2` 两个位置坐标 `(u_R,u_T)`，符号恒等直接给出

```text
Udot = (u_R_dot+u_T_dot)/2,
U    = (u_R+u_T)/2.
```

这些恒等包含 probe 的直接机械 forcing 与随 baseline resource 变化的系数；不是 frozen-coefficient 近似。

因此 strict block 中必须：

```text
1. 保留 objective U_S 对 Z forcing 的全部作用；
2. 先用上式把 U_S exact substitution 成当前 X position coordinates；
3. 删除独立 u state 与 Udot 积分；
4. compile-time 符号验证 d(B_spin X_pos)/dt-Udot == 0；
5. 禁止把 u 的积分半径当成物理 uncertainty。
```

这不是删除 corotation，而是解析积分它。旧独立 `u` 坐标会把 `X` 的 enclosure error 再经过一个无衰减积分器累计一次，制造不存在的中性 wrapping；该误差没有物理意义。

判定：**`m=1,2` 的 objective `U_S` 通道必须保留，但其状态用 exact geometric primitive 消元。独立 `u` interval state 淘汰。**

### 39.19 `m=1` 剩余机械 wrapping 来自 proof basis，不是动力学；用 exact rational similarity 消除

在 §39.12 删除 rigid translation 后，`m=1` 的两个可达位置坐标记为

```text
x_pos = (u_R,u_T)^T.
```

直接从 exact reduced ODE 化简得到

```text
x_pos_dot = A_1 x_pos + b_1 phi(e_B),

A_1 = [ -456   216 ]
      [  -72   -72 ].
```

这里 `A_1` **严格不依赖** `C,e_C,e_B,Sigma`；所有 baseline 依赖只在 forcing `b_1 phi(e_B)` 中。因此这不是 frozen approximation，而是当前 canonical D6 tangent 的 exact constant mechanical operator。

其连续谱严格稳定：

```text
lambda_± = -264 ± 24 sqrt(37) < 0.
```

但在原 `(u_R,u_T)` 坐标上，一阶 validated endpoint map 使用

```text
|I+hA_1|.
```

当 `0<h<=1/456` 时第二行绝对值和恰为

```text
72h + (1-72h) = 1,
```

所以真实严格稳定性被 axis-aligned box 表示成一个假的非收缩方向。把这个误差继续灌入 `Z_2` boundary-resource 只会制造 wrapping，不能解释成物理 uncertainty。

取 exact rational similarity

```text
x_pos = W y,
W = diag(1,2),

y = (u_R, u_T/2)^T.
```

则

```text
y_dot = A'_1 y + W^-1 b_1 phi(e_B),

A'_1 = W^-1 A_1 W
     = [ -456   432 ]
       [  -36   -72 ].
```

对所有

```text
0 < h <= 1/456
```

都有严格的 infinity-box contraction：

```text
row_1 |I+hA'_1| = 1 - 24h < 1,
row_2 |I+hA'_1| = 1 - 36h < 1.
```

所以当前 `h=1/1024` 并不是为了结果调出的特殊值；它只是落在一个解析证明出的整个 admissible interval 内。即使换成任何该区间内的 proof step，上述收缩仍成立。

实现必须把这看成**证明坐标变换**而非物理变量修改：

```text
old u_R = y_R,
old u_T = 2 y_T,
```

然后把该 exact substitution 同时施加到 `Xdot`、§39.18 的 `U_S` primitive 以及所有 `Zdot` forcing；`y_T_dot=(1/2)u_T_dot`。最终物理 `X/Z` 值通过 `W` 可无损恢复，sector 权重与 `kappa_3` 定义完全不变。

判定：**`m=1` 的 non-contracting box 是坐标 wrapping。canonical strict proof 使用 exact rational weighted basis `(u_R,u_T/2)`；禁止靠缩步长、扩大 tube 或给 `z3` 单独加误差预算掩盖它。**

### 39.20 `m=1` 高刚度机械块必须用 exact semigroup enclosure，不能再付 Euler stiff truncation

§39.19 的 weighted proof coordinates 解决了 axis-aligned box 的假非收缩，但短前缀严格算术仍显示 `u_R` 半径远大于其真实中心，并继续灌入 `Z_2` resource。检查 exact 方程可把剩余来源唯一定位到一阶 Euler endpoint remainder，而不是新的动力学不确定性。

在

```text
y=(u_R,u_T/2)^T
```

坐标中，符号化简严格得到

```text
y_dot = A y + q phi(e_B(t)),

A = [ -456   432 ]
    [  -36   -72 ],

q = [ -891/5000  ]
    [ -243/10000 ].
```

特别地：

```text
1. A 为常系数有理矩阵；
2. y 不受 X-resource、Y、Z 或其他 fast coordinate 反馈；
3. 唯一非自治 forcing 是真实 baseline scalar phi(e_B(t));
4. 因此把 A y 再交给 generic Euler remainder
     (h^2/2) sup |J f|
   是重复支付已知线性动力学的 stiff truncation，不是物理误差。
```

canonical endpoint 应直接使用 variation of constants：

```text
y(t+h)
 = E_h y(t)
   + integral_0^h exp(A tau) q phi(e_B(t+h-tau)) d tau,

E_h = exp(Ah).
```

#### 39.20.1 `E_h` 的全有理 strict enclosure

不需要浮点 eigendecomposition，也不需要调用非严格 matrix exponential。令

```text
r = h ||A||_infinity.
```

当前 weighted basis 有

```text
||A||_infinity = max(456+432,36+72)=888.
```

取任意整数 `N>=0` 且 `r<N+2`。Taylor 截断

```text
P_N = sum_{n=0}^N (Ah)^n/n!
```

的 operator-infinity tail 满足

```text
||E_h-P_N||_infinity
 <= R_N(r)
 := r^(N+1)/(N+1)! * 1/(1-r/(N+2)).
```

证明：从第 `N+1` 项起，相邻项模之比最多为 `r/(N+2)`，故由几何级数直接上界。这里 `A,h,r` 全为有理数，所以 `P_N` 与 `R_N` 可完全用 Fraction/dyadic outward arithmetic 构造；每个矩阵元素只需加 `[-R_N,R_N]` 即为严格 enclosure。

当前 proof step `h=1/1024` 下

```text
r = 888/1024 = 111/128,
N = 12,

R_12(r)
 = 1598057680081709444709717
   / 59515948092707513324215235667558400
 < 2.686e-11.
```

这不是用 `h` 调结果：`h` 是既有 strict quadrature discretization，而上式是对该 exact flow 的后验解析 enclosure；更换 proof discretization 时只需重算同一个有理公式。

#### 39.20.2 非自治 forcing 只用 baseline tube，不冻结 `e_B`

设 §39.14 的整个 step tube 已严格给出

```text
e_B(s) in [e_-,e_+],  0<=s<=h.
```

当前 baseline 保持 `e_->-1`，且

```text
phi(e)=e/(1+e)
```

在该区间单调，因此得到 strict interval

```text
G = phi([e_-,e_+]).
```

展开 convolution：

```text
F
 = integral_0^h exp(A tau) q phi(e_B(t+h-tau)) d tau

 = sum_{n=0}^N A^n q / n!
     * integral_0^h tau^n phi(e_B(t+h-tau)) d tau
   + F_tail.
```

因为 `tau^n>=0`，每个 weighted integral 严格满足

```text
integral_0^h tau^n phi(e_B(...)) d tau
 in G * h^(n+1)/(n+1).
```

所以有限和可直接 interval-evaluate 为

```text
sum_{n=0}^N (A^n q) * G * h^(n+1)/(n+1)!.
```

tail 不需要知道 kernel 的符号。令 `G_abs=sup|G|`，则

```text
||F_tail||_infinity
 <= h ||q||_infinity G_abs R_N(r).
```

其中

```text
||q||_infinity = 891/5000.
```

即便只用通用上界 `G_abs<=1`，在 `h=1/1024,N=12` 下也有

```text
||F_tail||_infinity < 4.673e-15.
```

因此 endpoint strict update 可以直接写成

```text
Y0_j = [center_j-radius_j, center_j+radius_j],

Y1_i = sum_j (E_h)_ij Y0_j + F_i,
```

然后取 `Y1_i` 的 dyadic midpoint/radius 作为下一步 center/radius。这个 endpoint enclosure 已经包含：

```text
- 初值 interval；
- exact constant mechanical flow；
- 当前 step 内真实 baseline e_B 变化；
- matrix exponential Taylor tail；
- forcing Taylor tail；
- dyadic outward roundoff。
```

所以 `m=1` 两个机械坐标**禁止再叠加 generic Euler truncation/radius propagation**；否则是在严格 semigroup enclosure 之外重复加一个假的 stiff error。

step 内部的 first-exit tube 与 `kappa_3` quadrature 仍继续用 §39.14/§39.17，因此 semigroup endpoint 不会偷掉中间时刻，也不会冻结 baseline。

判定：**`m=1` 机械 endpoint 的 canonical strict propagation 改为 exact semigroup + baseline-tube convolution enclosure。generic Euler 只继续处理其余坐标；这是对已知常系数子流的解析积分，不是特殊补丁。**

### 39.21 q=1 的 weighted proof basis 是 sector-level 结构，`Z_1` 也必须使用

§39.19 的 `W=diag(1,2)` 不是 `X_1` 的特殊数值技巧。它只依赖 q=1 reflection-even 可达机械 sector 在删除 rigid translation 后的 exact homogeneous operator

```text
A_1 = [ -456   216 ]
      [  -72   -72 ].
```

任何落在同一个 q=1 reachable position sector 的 jet 都有同一 homogeneous operator。因此四块中除了 `m=1` 的 `X_1`，`m=2 -> Z_1` mixed state 在 §39.13 删除 `z_C` 后也必须取

```text
z = (z_R,z_T)^T = diag(1,2) z_tilde,

z_tilde = (z_R,z_T/2)^T.
```

于是它的 homogeneous mechanical operator同样严格变为

```text
A'_1 = [ -456   432 ]
       [  -36   -72 ],
```

并有

```text
mu_infinity(A'_1)
 = max(-456+432,-72+36)
 = -24 < 0.
```

所有 mixed forcing 必须先做 `z_T=2 z_T_half` substitution，第二个 position rate 再除以2；这是 invertible rational coordinate change，不改变 physical `Z_1`、target resource、sector weight 或 `kappa_3`。

判定：**q=1 reachable mechanical proof basis统一冻结为 `(radial,tangential/2)`；`X_1` 与 `Z_1` 都使用它。只在 X 上使用属于不完整 proof representation。**

### 39.22 四个 reduced sector 的 strict infinite tail 改为加权 logarithmic-contraction ball

§39.8 的 block-aware polynomial/Laplace tail 是安全上界，但在 §39.10--§39.21 已把每块约化到 12--14 维后，可以得到更直接且更紧的 strict tail。对第 `m` 块，把所有真实 proof state 按固定顺序写成

```text
w_m = (b, Y_3, X_m, Z_{m+3}),
```

其中已经包含：q=1 rigid-mode deletion、objective `U_S` primitive substitution、q=1 weighted proof basis。固定 H/P 方向只是方程参数，不是额外状态。exact reduced ODE 写成

```text
w_dot = F_m(w),
F_m(0)=0.
```

其 Jacobian 层级严格下三角：baseline 不读 tangent；`Y_3` 不读 X/Z；`X_m` 不读 Y/Z；`Z` 只读 baseline/Y/X/Z。更细地，每个 first/mixed fast block内部又是“mechanical -> resource”的下三角结构。因此 off-diagonal forcing 再大也不改变 diagonal homogeneous block 的稳定谱。

#### 39.22.1 diagonal blocks 已有显式 strict comparison gap

baseline `b=(C,e_C,e_B,Sigma)` 的 Metzler matrix用 positive scaling

```text
s_b = (3/13, 1, 1, 1/10)
```

得到逐行 logarithmic margins至少

```text
1957/180000, 117/5000, 1323/65000, 1/8,
```

故

```text
alpha_b >= 1957/180000 > 0.
```

四个 reflection-even fast sector 的 homogeneous mechanical/resource blocks可取：

```text
q=0:
  mechanical alpha_x = 192;
  resource scale (3/13,1,1), alpha_y >= 199/10000.

q=1 reachable:
  mechanical scale (1,1/2) in physical coordinates,
  alpha_x >= 24;
  resource scale (1/4,1),
  using sqrt(3)<7/4 gives alpha_y >= 6507/40000.

q=2:
  mechanical alpha_x >= 48;
  resource scale (1/2,1), alpha_y >= 162/625.

q=3:
  mechanical alpha_x = 96;
  resource alpha_y = 2943/5000.
```

这些都是 exact rational inequalities（唯一代数数只用严格上界 `sqrt(3)<7/4`）；所以每个 diagonal comparison block严格 Hurwitz。

#### 39.22.2 final tail certificate 只认一个加权不等式

在某个已 validated 的 prefix 时刻 `T`，设 exact state enclosure为 `I_T`。取任意正有理/dyadic scale vector `s` 与半径 `R>0`，定义 star-shaped proof domain

```text
B(s,R):
  baseline coordinates     0 <= b_i <= R s_i,
  all tangent coordinates -R s_i <= w_i <= R s_i.
```

baseline 初值非负且 `A0` Metzler，所以正正交锥严格 forward invariant；从0到任意真实状态的线段也始终留在上述 baseline half-box。要求先直接验

```text
I_T subset B(s,R).
```

在整个 `B(s,R)` 上用 interval Jacobian 计算 Metzler comparison matrix `C`：

```text
C_ii = upper(J_ii),
C_ij = sup |J_ij|,  i!=j.
```

若存在严格有理 `alpha>0` 使逐行

```text
C s <= -alpha s,
```

则对 weighted max norm

```text
V(w)=max_i |w_i|/s_i
```

由 `F(0)=0` 与 mean-value theorem 得到

```text
D^+ V <= -alpha V.
```

因此 `B(s,R)` 自身 forward invariant，而且对所有 `u>=0`

```text
V(w(T+u)) <= R exp(-alpha u).
```

scale `s` 怎么找到不进入可信根。可以利用下三角结构从 diagonal block 向下递推，或对最终 comparison matrix 求 candidate；**最终证书只验** `I_T subset B` 与 exact outward `C s <= -alpha s`。

若 target `Z_eB` 的 scale 是 `s_z`，则真实 survival-weighted tail 直接满足

```text
| integral_T^infinity exp(-t) Z_eB(t) dt |
 <= exp(-T) * R s_z / (1+alpha).
```

`exp(-T)` 继续用 strict outward exponential interval上界。这个尾界没有 full-state unit box、没有 frozen baseline、没有调物理参数，也没有把不同 D6 sector 合并；它只在每个 exact reduced sector 内证明未来收缩。

判定：**§39.11 四块 certificate 的 canonical infinite tail 使用 §39.22 weighted contraction ball。旧 full-state tail 不恢复；§39.8 polynomial tail只保留为理论兜底，不再作为当前最紧证明路径。**

### 39.23 interval arithmetic 之前必须先做 exact rational canonicalization，禁止把代数恒等依赖当 uncertainty

§39.22 的 comparison matrix 必须来自**数学上的 Jacobian**，不能来自一个尚未约消的表达式树。当前 reduced ODE 中存在大量由 `phi(e)=e/(1+e)`、objective substitution 与 sector projection 产生的可约公因子。例如 §39.19 的 `m=1` mechanical rate 在未约消形式可写成

```text
u_R_dot
 = -3[760000 e_B u_R - 720000 e_B u_T'
      +297 e_B +760000 u_R-720000 u_T']
   /(5000(e_B+1)),
```

其中 `u_T'=u_T/2`。对 `u_R` 求导后，exact algebra 给出

```text
partial u_R_dot / partial u_R
 = -456 (e_B+1)/(e_B+1)
 = -456.
```

若直接把未约消的商送进普通 interval arithmetic，同一个 `e_B` 在分子和分母会被当作独立出现，于是即使真实导数恒为 `-456`，也会得到类似

```text
[-912,-228]
```

的伪区间。这个宽度不是 roundoff，也不是 nonlinear physics，而是经典 interval dependency artifact；继续扩大 box、缩步长或改 tail scale 都是在错误表达式上打补丁。

因此 strict proof compiler 的顺序必须冻结为

```text
1. exact SymPy/rational sector reduction；
2. exact invariant / primitive / proof-basis substitution；
3. 对每个 RHS 做 cancel/together，使有理公因子 exact 约消；
4. 对 canonical RHS 做 symbolic derivative；
5. 对每个 derivative 再做 exact cancel；
6. 最后才编译成 outward dyadic interval expression tree。
```

该 canonicalization 只使用恒等变换，不使用数值 tolerance。它必须同时作用于 RHS 与 Jacobian：只简化 Jacobian 而保留未约消 RHS，first-exit tube 仍会重复制造同一种 dependency 宽度。

正式验收至少保留一个 exact identity witness：§39.19 的 `m=1` q=1 mechanical Jacobian在任意 admissible baseline box上必须严格退化为点区间

```text
[[-456,432],[-36,-72]],
```

而不是随 `e_B` 变宽。

判定：**exact algebraic canonicalization 是 validated arithmetic 的组成部分，不是优化。任何可 exact 约消却留给 interval arithmetic 的重复变量依赖都属于证明器表示错误，禁止作为 gate uncertainty。**

### 39.24 `q=1` reachable mechanical sector 统一使用 exact semigroup；`m=2 -> Z_1` 禁止继续付 generic Euler stiff truncation

§39.20 对 `m=1` 的 `X_1` 已证明：删除 rigid translation、换到 weighted proof basis 后，`q=1` reachable mechanical homogeneous operator 是固定有理矩阵

```text
A_1' = [ -456   432 ]
       [  -36   -72 ].
```

§39.21 又证明 `m=2 -> Z_1` 落在完全相同的 reachable `q=1` mechanical sector。对当前 `m=2` mixed state，先执行 §39.13 的

```text
z_C = -3 z_R + 3 z_T
```

再执行 §39.21 的

```text
z = (z_R,z_T/2)^T,
```

并把 §39.18 的 objective `U_S=(u_R+u_T)/2` exact substitution 后，直接对 canonical mixed RHS 化简可得

```text
z_dot = A_1' z + g_2(b,Y_3,X_2),
```

其中 `g_2` 的两个分量只依赖

```text
e_B, Y_3, X_2
```

以及它们的已知代数组合；**严格不含 `z_R,z_T/2` 本身**。因此 `Z_1` 的 stiff mechanical 部分和 `X_1` 一样是一个已知常系数线性子流，generic Euler endpoint remainder 再次支付 `A_1' z` 的高刚度截断误差没有数学必要。

统一写成

```text
y_dot = A_1' y + g(t),
```

其中对 `X_1` 有

```text
g(t)=q phi(e_B(t)),
```

对 `Z_1` 有

```text
g(t)=g_2(b(t),Y_3(t),X_2(t)).
```

一步 exact variation-of-constants 恒等式都是

```text
y(t+h)
 = exp(A_1' h) y(t)
   + integral_0^h exp(A_1' tau) g(t+h-tau) d tau.
```

设整个 validated moving tube 已给出逐分量 forcing enclosure

```text
g_j(s) in G_j,  0<=s<=h.
```

令

```text
P_N(tau)=sum_{n=0}^N (A_1' tau)^n/n!,
```

且 `R_N(r)` 仍取 §39.20 的 operator-infinity exponential tail，其中

```text
r=h ||A_1'||_infinity = 888 h.
```

因为 `tau^n>=0`，对每个 forcing coordinate 有

```text
integral_0^h tau^n g_j(t+h-tau) d tau
 in G_j * h^(n+1)/(n+1).
```

所以 convolution 的有限和严格包含于

```text
sum_{n=0}^N
  A_1'^n
  [ G * h^(n+1)/(n+1)! ].
```

这里方括号表示逐分量 interval vector；常数有理矩阵 `A_1'^n` 对它做 ordinary outward interval matrix-vector multiplication。指数 remainder 满足

```text
||F_tail||_infinity
 <= h * G_abs * R_N(r),

G_abs = max_j sup |G_j|.
```

因此同一个 strict semigroup engine 可以同时处理 `X_1` 与 `Z_1`：

```text
1. compile-time exact 验证 homogeneous Jacobian 恰为 A_1'；
2. exact 验证 residual forcing 不再含当前 q=1 mechanical coordinates；
3. whole-step moving tube 只用于给 g(t) 和 quadrature 提供真实 enclosure；
4. endpoint 用 exp(A_1'h)+convolution strict enclosure；
5. 这两个 mechanical coordinates 不再叠加 generic Euler radius/truncation；
6. 其余 resource/mixed coordinates仍按同一个 canonical validated ODE 传播。
```

这不是给 `m=2` 加特判。`q=1` 是一个已经由 D6 symmetry、center-of-mass invariant 与 weighted proof basis 定义好的 exact physical sector；凡 proof state 落入该 reachable sector，都应使用同一个解析子流。只对 `X_1` 使用 semigroup、却让 `Z_1` 重新走 generic Euler，反而是不一致的证明表示。

判定：**`q=1` reachable mechanical sector 的 canonical strict endpoint 统一冻结为 exact semigroup + validated nonautonomous forcing convolution。`X_1` 与 `Z_1` 不再允许 generic Euler stiff truncation；这只消除证明器重复支付的已知线性子流误差，不改变任何物理动力学、sector 权重或 `kappa_3` 定义。**

### 39.25 corrected `kappa_3` 四块 strict certificate 通过：`t*=0+` 一阶 symmetry-breaking positive amplification

§39.11–§39.24 的 canonical strict arithmetic 已完整执行，证据落盘于：

```text
reports/a124_kappa3_strict_certificate.json
```

固定证明控制为

```text
tau_p = 1,
rho   = 1,
h     = 1/1024,
T     = 6,
dyadic precision = 72 bits.
```

`T=6` 不是物理窗口参数；寿命核仍是 canonical `exp(-t)`。它只是 strict prefix / infinite-tail 的证明切分点。每个 sector 在 `[0,6]` 用 moving first-exit tube、exact sector invariant、§39.24 `q=1` semigroup 与 outward dyadic quadrature 严格传播；`[6,infinity)` 用 §39.22 weighted-contraction ball 闭合。tail scale 的浮点 LP 只找候选，可信根只接受 endpoint containment 与 exact integer row inequality

```text
alpha_den * sum_j C_ij_scaled s_j
 + alpha_num * SCALE * s_i <= 0,
```

最终 certificate 用 exact

```text
alpha = 1/100000000 > 0.
```

四个未加权 `K_m` 的 strict whole-lifetime enclosure 为

```text
K_0 in [0.047740681368961424, 0.061185091725238366],
K_1 in [0.039496524547976500, 0.063235241832707940],
K_2 in [0.047190124905430570, 0.055696943159569814],
K_3 in [0.028826684126482663, 0.080416298200328210].
```

按 §39.9 已预注册且不可调的 exact owner-local Fourier 权重

```text
kappa_3 = K_0/6 + K_1/3 + K_2/3 + K_3/6
```

做 outward dyadic sum，得到

```text
kappa_3
 in [0.04165677740037637,
     0.06324429331835368].
```

因此

```text
lower(kappa_3)=0.04165677740037637 > 0,
0 notin interval(kappa_3).
```

§38.8 的 exact growth identity

```text
D_t^+ N_S(0+) = (3/50) kappa_3
```

于是同步给出严格正区间

```text
D_t^+ N_S(0+)
 in [0.0024994066440225822,
     0.0037946575991012208].
```

证书同时解析/符号附带：

```text
1. m=0,3 probe-induced spin == 0 exact；
2. real D6 sectors m=5~1、m=4~2 是 exact signed basis isomorphism；
3. corrected float diagnostic 四块仅作独立调试参照：
   0.009137268234297643
 + 0.017145225846956554
 + 0.017244947192042937
 + 0.009171903591355597
 = 0.052699344864652733,
   与 owner-local 0.05269934486465271 的 float roundoff residual
   为 2.0816681711721685e-17；它没有参与 strict 判号。
```

所以 §38.8 的预注册 existential gate 已严格满足：完整 closed-loop 中存在机械可见的 `H_3R` symmetry-breaking structure perturbation，其 `t*=0+` structure norm 右导数严格为正。

这里禁止升级语义。该结论只证明**一阶/线性 immediate positive amplification**；没有证明有限幅度轨迹保持远离0、没有证明非线性饱和到稳定形态、没有证明颈缩或拓扑断裂，也没有证明“身体已经长成某个形状”。正特征值仍不是本门必要条件。

判定：**corrected scalar `kappa_3` strict gate PASSED。下一唯一理论门转为 finite-amplitude persistence / saturation：必须从同一 canonical 局部动力学证明这一已证正的一阶方向能否在有限幅度上持续并形成非线性受限结构；该门未过前仍禁止真实形态运行、分裂和训练。**

## 40. finite-amplitude persistence 根修：`m=3` nonlinear fixed subspace、有限源耗散与 support-boundary dichotomy

### 40.1 不能把 signed `H_3R` 单独当有限身体；合法非线性对象是 D6 interior base 上的 D3 fixed-point subspace

§38.8 的 `H_3R` 是 `t0>0` 的 D6 interior base 上的 signed tangent。它不是从严格 `S=0` 直接放入一个含负本征值的 persistent tensor。有限幅度阶段必须保留 base inventory，并在真实 PSD / resource 约束内继续。

取 `sigma_k=(-1)^k`。预注册 `m=3` reflection-even 相位的 isotropy subgroup 是由120度旋转与 x-reflection 生成的 D3。由于 full local mechanics、resource transport、ideal lifetime credit 与 projected structure law 全部 D6-equivariant，群作用固定点集 `Fix(D3)` 对完整非线性 ideal exact-credit ODE 严格正向不变。

在该 fixed-point subspace 内，真实状态可精确写成12个标量：

```text
material geometry:
  x_0 = 0,
  x_k = (a + sigma_k u) n_k;

environment resource:
  C_k = C;                       # reflection swaps the two edge parities

material free resource:
  e_0 = e_C,
  e_k = e_B + sigma_k q;

finite source:
  Sigma;

persistent structure:
  S_0 = s_C I,
  S_k = (s_R + sigma_k R) n_k n_k^T
      + (s_T + sigma_k T) t_k t_k^T.
```

即

```text
U_D3=(a,u,C,e_C,e_B,q,Sigma,s_C,s_R,s_T,R,T).
```

没有 `X` cross tensor：它属于相反 reflection parity。也没有 environment `m=3` scalar：edge-midpoint alternating scalar 同样 reflection-odd。local rigid spin 是 pseudoscalar，在这一 reflection-even fixed set 上严格为0，所以 finite-amplitude `S` 不需要额外手写 orientation transport。

合法域由真实状态约束直接给出：

```text
a>|u|,
C,e_C,Sigma >=0,
e_B+q >=0,
e_B-q >=0,
s_C>=0,
s_R+R>=0,
s_R-R>=0,
s_T+T>=0,
s_T-T>=0.
```

几何长度也不需要数值测量：三条 even spoke、三条 odd spoke 与六条 rim 分别为

```text
r_+   = a+u,
r_-   = a-u,
r_rim = sqrt(a^2+3u^2).
```

这是 exact nonlinear symmetry reduction，不是把 full body 投影到一个手写“颈部坐标”。任意 `m=3 x m=3` 非线性乘积只回到 `m=0`；不会在这一 fixed set 内凭空生成 `m=1/2`。

### 40.2 不再假设12-contact branch：21对全局 cohesive 下界仍给 structure 硬上界

§35.1 的 ledger 不依赖 D6；真正全局的 `MaterialWorld.cohesive_energy()` 对7个材料的全部21对都求和。每个 `CohesiveBond` 满足

```text
U_ij >= -E_b = -1,
```

所以无论以后是否有原来 cutoff 外的 pair 进入作用程，都有

```text
U_coh >= -21.
```

定义与 §35 相同的可用库存

```text
A_avail
 = Sigma
   + sum_a C_a
   + sum_i e_i
   + kappa_s sum_i tr(S_i).
```

初态仍有

```text
A_avail(0)=21/2,
U_coh(0)=-12,
```

而完整 continuous-time ledger 给

```text
A_avail + U_coh + D_out + D_drag + D_maint = -3/2.
```

其中所有 inventory 与 dissipation 非负。结合 `U_coh>=-21`：

```text
A_avail(t) <= 39/2,
D_out(t)+D_drag(t)+D_maint(t) <=39/2.
```

因此在**任何 contact support** 上都有全局结构上界

```text
sum_i tr(S_i)
 <= (39/2)/kappa_s
 = 39/8.
```

这个界比 §35 的12-contact `21/8` 松，但它不需要先假设 topology 不变，适合 finite-amplitude gate。

### 40.3 finite source 使全部 active mechanical forcing 可积；永久形变不能靠无限主动功维持

ideal exact-credit slow trajectory 没有持久 probe `P`，所以当前 maintenance 精确为

```text
M_i=(1/10) phi(e_i) tr(S_i).
```

由上一节 `D_maint(infinity)<=39/2`：

```text
integral_0^infinity
  sum_i phi(e_i(t)) tr(S_i(t)) dt
 <=195.
```

任意 active pair endpoint amplitude 满足

```text
0 <= A_i
   = phi(e_i) w(r_ij) n^T S_i n
 <= phi(e_i) tr(S_i),
```

因为 `0<=w<=1`、`S_i>=0`。7个材料的 complete pair graph 中每个 endpoint 最多出现6次；pair force 又按两个 endpoint amplitude 相加，并在两个节点反对称施力。因此

```text
sum_i ||F_i^active||_2
 <= 2 sum_(i<j)(A_i+A_j)
 <=12 sum_i phi(e_i) tr(S_i).
```

从而

```text
integral_0^infinity
  sum_i ||F_i^active(t)||_2 dt
 <=2340 < infinity.
```

这条结论不依赖 D3，也不依赖某个 morphology window：**当前 finite-source phenotype 的主动机械 forcing 是 L1-time 的。** 因而一个 connected finite-amplitude deformation 若想永久存在，最终必须落到 ordinary cohesive material 自己的被动平衡；不能靠永不结束的 active stress 托住。

### 40.4 D3 wheel-support chamber 内不存在任何非零 `m=3` passive equilibrium

现在只讨论 material support 仍是原 HEX7 wheel 的 strict chamber：6条 spoke 和6条 rim 都满足 `0<r<5/4`，其余 material pair 严格在 cutoff 外。把 active force 置0后，D3 fixed set 的 cohesive potential 精确为

```text
U_W(a,u)
 =3 V(a+u)
 +3 V(a-u)
 +6 V(sqrt(a^2+3u^2)),
```

其中 `V` 是当前 `CohesiveBond.energy`，记 `f(r)=V'(r)`。在 strict interaction interval `0<r<5/4`：

```text
f(r)<0  for r<1,
f(r)=0  iff r=1,
f(r)>0  for 1<r<5/4.
```

假设存在 symmetry-broken passive critical point。利用 `u -> -u` 是60度旋转等价相位，可取

```text
a>u>0.
```

定义

```text
r_- = a-u,
r_o = sqrt(a^2+3u^2),
r_+ = a+u.
```

直接平方比较给

```text
r_- < r_o < r_+.
```

`partial_a U_W=partial_u U_W=0` 等价于

```text
f_+ + f_- + 2(a/r_o) f_o =0,
f_+ - f_- + 6(u/r_o) f_o =0,
```

所以

```text
f_+ = -(a+3u) f_o/r_o,
f_- = -(a-3u) f_o/r_o.
```

分三种符号即可排完：

```text
f_o=0:
  => f_+=f_-=0
  => r_+=r_-=r_o=1
  => u=0，矛盾；

f_o>0:
  => r_o>1
  => f_+<0 => r_+<1，
  与 r_+>r_o 矛盾；

f_o<0:
  => r_o<1,
  => f_+>0 => r_+>1.
```

最后一种下 `r_-<r_o<1`，故 `f_-<0`，上式迫使

```text
a<3u.
```

此时 `r_-` 与 `r_o` 都在 compression branch，当前势满足 exact

```text
f(r) = -96(1-r).
```

于是

```text
1-r_-
 = ((3u-a)/r_o)(1-r_o).
```

令

```text
t=u/a,
c=sqrt(1+3t^2),
r_o=a c.
```

因为 `a<3u` 且 `u<a`，有 `1/3<t<1`。代入上式并 exact 化简得到

```text
r_o = (3t-1-c)/(4t-2).
```

对 `0<t<1`：

```text
c^2-(3t-1)^2 = 6t(1-t)>0,
```

故分子严格负。`r_o>0` 迫使 `4t-2<0`，即 `t<1/2`。又因

```text
c > 1-t,
```

有

```text
3t-1-c < 4t-2 <0,
```

从而两个负数相除给

```text
r_o>1,
```

与本分支 `r_o<1` 矛盾。

所以 strict wheel-support chamber 中根本不存在 `u!=0` 的 passive critical point。`u=0` 时三种长度全等于 `a`，平衡方程退化为 `f(a)=0`，故唯一内部被动平衡是

```text
(a,u)=(1,0)
```

（再乘全局 rigid translation/rotation 等价类）。

### 40.5 因此“connected nonzero saturation”这条路解析淘汰；finite-amplitude gate 改为 physical support-boundary escape

把 §40.2--40.4 合起来。考虑 exact D3 reduced ideal-credit trajectory。存在且仅存在下面的完备二分：

```text
A. 轨迹最终留在某个与所有 kernel/cutoff/碰撞边界保持正距离的
   compact fixed-support 子域；

B. 轨迹到这些真实物理 branch boundary 的距离沿某列时刻趋于0
   （随后必须进入对应 exact 新 branch 继续证明）。
```

在 A 中，vector field 在 compact interior 上一致光滑有界。§40.3 给 `F_active in L1`；能量账给 `velocity in L2`。因此 active force 与 velocity 都一致连续并趋于0，进而

```text
F_cohesive = velocity - F_active ->0.
```

所有 omega-limit 点必须是该 fixed-support chamber 的 passive critical point。§40.4 已证明 D3 wheel chamber 只有 `(a,u)=(1,0)`，所以

```text
u(t) ->0,
a(t) ->1.
```

即：**在 finite source 下，预注册 `m=3` 方向不可能在 intact HEX7 wheel 内饱和成永久非零几何。** 一阶 `kappa_3>0` 可以产生真实 transient amplification，但若反馈没有把系统推到 physical support branch boundary，长期几何必回到 D6 被动平衡。

因此 §32.6E 的下一证明义务从“找一个任意时间窗内的变形平台”根修为：

```text
证明或否证 nonlinear m=3 trajectory
在 active forcing 衰尽并回到 D6 之前，
是否严格到达一个由现有局部物理定义的 branch boundary。
```

material morphology 的首个自然边界不是手写 neck threshold，而是已有 finite-range cohesive support：

```text
r_+   = 5/4,
r_-   = 5/4,
r_rim = 5/4.
```

若 environment/material exchange support 更早改变，只能切到对应 exact resource branch 继续证明，不能把“换了 exchange 邻居”冒充 morphology PASSED。只有 ordinary material contact 真正到达/越过 `CohesiveBond.cutoff` 才算 finite-amplitude mechanical branch event；是否最终造成 connected-component split 仍是更后一门。

还有一个门禁不能跳过：ideal exact-credit D6 trajectory 从完全对称初态不会自己离开 invariant manifold。§39 的 `H_3R` 是必要的 infinitesimal feedback witness，不是 runtime 人工 seed。**下一理论子门必须先把 actual asynchronous local-probe / finite-gain `G_hat` 动力学能产生的物理可达 seed 集合定义清楚，再预注册 nonlinear branch-escape certificate。禁止任选一个方便的 finite `epsilon H_3R` 作为初值，然后把它写成“生命自己变形”。**

判定：**finite-source connected-saturation route 在预注册 m=3 D3 wheel branch 上解析 REJECTED；下一唯一理论问题收窄为“actual stochastic local credit 能产生什么 canonical finite seed，以及该可达 seed 经同一局部物理是否能把 nonlinear D3 trajectory 推到真实 cohesive support boundary”。在 seed reachability 与 branch-escape 判据都理论闭合以前，仍禁止 morphology/division run。**

### 40.6 §40.5 的渐近步骤补成严格 Barbalat 条件，不允许从 `L1/L2` 直接跳到趋零

§40.5 的 case A 必须把“留在 compact fixed-support interior”理解为：轨迹从某时刻起包含在一个与

```text
pair collision,
cohesive cutoff,
environment/material cutoff,
resource boundary,
PSD boundary,
以及 canonical G_tau 的任何正则性边界
```

都有严格正距离的 compact set `K`。在这种 `K` 上，所有现有 pair kernel、cohesive branch、local transport、objective spin 与 finite-lifetime credit map 都处于同一光滑 chart；canonical vector field 及其一阶导数一致有界。因此 state trajectory 是 Lipschitz，且

```text
F_active(t),
v(t)
```

都是一致连续函数。

§40.3 已经严格给出

```text
F_active in L1([0,infinity)),
```

而机械 ledger 给

```text
integral_0^infinity ||v(t)||_2^2 dt < infinity.
```

于是分别对一致连续的 `L1` 函数和一致连续的平方可积函数应用 Barbalat lemma，才得到

```text
F_active(t) -> 0,
v(t)        -> 0.
```

当前 drag=`1`，机械方程是

```text
v = F_cohesive + F_active,
```

故

```text
F_cohesive(t) ->0.
```

从 compactness 取任意 omega-limit subsequence，连续性立即推出每个 omega-limit geometry 都是该 fixed-support passive potential 的 critical point。这样 §40.4 的唯一性才可严格推出 wheel chamber 中

```text
(a(t),u(t)) -> (1,0).
```

若轨迹不能进入上述 compact regularity chamber，则它本身已经属于 §40.5 的 branch-boundary case B；不能用缺失正则性偷过 case A。

判定：**§40.5 的 connected-saturation rejection 现在只依赖 compact-chart smoothness + exact dissipation integrals + Barbalat，不再把 `L1/L2` 本身误写成 pointwise convergence。**

### 40.7 actual asynchronous probe 从严格对称零态产生 symmetry-breaking seed 的概率支持可解析证明

§29.9 已证明 stacked local probe covariance 在 `Sym(2)^7` 上 block-positive-definite，因此任意非零 Fourier mode 都有非零 sampling variance。但 finite-amplitude gate 还需要把这条“可识别”穿过实际的

```text
probe transaction
 -> finite-lifetime operating outcome
 -> finite-gain G_hat update
 -> PSD projected structure flow
```

变成真正的物理 seed，而不是手工塞 `epsilon H_3R`。

先看 canonical HEX7 初态的一颗 boundary material。此时

```text
e=1,
a_probe
 = probe_max*e/(e+kappa_s*probe_max)
 = (1/5)/(1+4/5)
 =1/9.
```

令实际随机 probe 为

```text
P=p vv^T,
p=a_probe*u,
0<u<1.
```

出生原子交易把 owner free resource 变成

```text
e'=1-4p.
```

在出生后的同一个瞬间，geometry 仍是 regular HEX7，所有 cohesive force 严格为0。owner 有两个 environment neighbours、三个 material neighbours。由现有 transport 公式，resource debit 造成的**真实正向恢复流**恰为

```text
R_env
 =2*(3/16)*(441/625)*(4p)
 =1323/1250 p,

R_mat
 =3*(1/2)*(81/625)*(4p)
 =486/625 p.
```

所以 transport 总正项为

```text
R_env+R_mat=459/250 p.
```

maintenance 最坏只需用 `phi<=1`：

```text
M <= p/10.
```

此刻 active endpoint 只来自 owner probe。任一 incident pair amplitude 满足

```text
q_l <= (81/625)p.
```

owner 的三个 pair vector 与三个 neighbour reaction vector 构成全部 active force field，因此

```text
||F_active||_2^2
 <= (q_1+q_2+q_3)^2 + q_1^2+q_2^2+q_3^2
 <=12(81/625)^2 p^2.
```

由于 cohesive force 此刻为0、drag=1，owner 是唯一支付 active endpoint work 的材料，故 owner active-work rate 恰为 `-||F_active||_2^2`。又因 `p<=1/9`：

```text
W_owner
 >= -12(81/625)^2 p^2
 >= -(8748/390625)p.
```

于是出生瞬间 owner 的 canonical operating surplus 有完全 orientation-independent 的严格下界

```text
r_owner^op(0+)
 >= [459/250 -1/10 -8748/390625]p
 = 669377/390625 p
 >0.                                             (40.7a)
```

这不是 lifetime-credit 近似，而是当前 runtime 各 ledger term 的同一瞬间精确不等式。

取任意闭的 normalized amplitude 区间，例如

```text
u in [1/2,3/4],
```

以及任一 boundary radial direction `n_k` 的足够小开锥。由 (40.7a) 的严格 margin 与 fixed-support vector field 连续性，存在 `epsilon_0,delta_0>0`，使得只要：

```text
1. 该 boundary probe 在 t in (0,epsilon_0) 内出生；
2. u in [1/2,3/4]；
3. v 落在上述 radial open cone；
4. probe lifetime T_p in (0,delta_0)；
5. 这段短 lifetime 内没有别的 probe event；
```

则其累计 normalized operating outcome `R` 仍严格正。每个条件都是 canonical 连续随机变量/有限 hazard 的开事件：初始 boundary birth hazard=`phi(1)=1/2>0`，death hazard=`1`，其余 birth hazards 有界，方向在圆上的开锥有正测度，`u` 区间也有正 Lebesgue measure。因此上述 event cylinder 的概率严格 `>0`；不需要也不允许声称有限源下概率为1。

现在把 probe-death 样本本身展开。`d=2` 时

```text
zeta_tilde = u vv^T-I/4.
```

§23.4 的 exact covariance inverse 给

```text
C_0^-1[zeta_tilde]

沿 v      的本征值 =18u-6,
沿 v_perp 的本征值 = 6u-6.
```

所以对 `u in [1/2,3/4]`：

```text
18u-6 in [3,15/2] >0,
6u-6  in [-3,-3/2] <0.
```

而死亡样本为

```text
Y=(R/a_probe) C_0^-1[zeta_tilde].
```

由于本 event cylinder 上 `R>0`，`Y` 必为一正一负的严格 anisotropic symmetric tensor。初始 `G_hat=0`，固定有限事件增益 `beta_A=1/20` 给

```text
G_hat^+ = beta_A Y,
```

仍有同一个严格正本征方向 `v`。在 `S=0`，canonical requested structure rate 是

```text
B=(1/100)[phi(e)G_hat,+ - G_hat,-],
```

而 PSD tangent projection 在锥顶只保留 `B` 的 positive spectral part。因此死亡后的 material structure rate 立即含严格正的 rank-1 `vv^T` 分量；若随后存在任意足够短的无事件 interval，这一分量就产生真实有限 `S_i>0`。

最后把它与预注册 `m=3` witness 联系起来，但不偷换成 exact D3 seed。若 owner 是 boundary site `k`，则

```text
<H_3R, S_seed>
 = (-1)^k s (n_k^T v)^2,
```

对上述 radial open cone 严格非零。因此这个**实际可达的单材料 PSD seed** 的 reflection-even `m=3` projection 非零。

同时它一般还含 `m=0,1,2` 与另一 reflection parity；这点必须保留。精确 D3 fixed subspace 本身是连续随机事件空间中的 measure-zero set，禁止把“m3 projection 非零”升级成“runtime 恰好进入 D3”。

判定：**actual asynchronous finite-gain local-probe dynamics 从完全 D6 对称零结构出发，以严格正概率产生带非零预注册 m=3 分量的真实 PSD finite seed；人工 `epsilon H_3R` 不再需要，也继续禁止。**

### 40.8 seed reachability 通过后，branch escape 必须做 robust open-set certificate，不能只证明 measure-zero D3 orbit

§40.1--§40.5 的 exact D3 subsystem 仍然非常重要：它给出 nonlinear symmetry branch、passive-equilibrium obstruction 与真实 cohesive support boundary。但 §40.7 已证明 actual seed 一般不在 `Fix(D3)` 内。因此下一张 finite-amplitude certificate 的对象必须升级为：

```text
一个包含 actual reachable seed 的 full-state open set U_seed，
以及一个围绕 D3 branch 的 validated tube U_branch，
```

并证明同一冻结物理下

```text
U_seed -> U_branch -> material cohesive cutoff
```

的 robust reachability；或者严格否证这种连接。

只给出一条 exact D3 trajectory 到 cutoff 不足以 PASSED，因为它对应 stochastic seed space 的零测集合。反过来，也禁止为了制造 open set 去调 `tau_p/source/mobility/active_force_scale`。

这里还不能直接跳到 full nonlinear interval run。正确的下一理论分解是先在线性/小幅区把 stochastic seed 的所有 Fourier components 分开：

```text
P_3^+ seed !=0             # §40.7 已证可达

P_{1,2,3^-} components     # 必须保留，不可手删
```

然后证明是否存在一个由 canonical flow 自己产生的 cone/tube，使 `m=3+` 分量相对其他 symmetry-breaking components 获得严格主导并进入 D3 nonlinear neighbourhood。若这种 robust dominance 不成立，则 D3 branch 不能代表 actual runtime，finite-amplitude gate 必须判失败或改用完整 full-state proof；禁止靠挑随机种子救结果。

判定：**下一唯一理论子门改为 actual finite-gain stochastic linearization / robust m3-dominance：证明或否证可达 seed 开集是否被 canonical dynamics 带入 D3 nonlinear branch 的开邻域。只有这门过后，才允许做 nonlinear support-boundary validated reachability。**

### 40.9 asynchronous fixed-event-gain estimator 的 frozen-state 生成元可精确消元；`beta_A` 不改变 DC target

§25.8 已经正确地把“若单次完成样本满足 `E[Y]=target`，则固定事件增益不改变事件序列固定点”写成条件命题；这里把 actual asynchronous birth/death process 本身补全，避免把它误写成连续时间 EMA。

固定一个 local physical state `U`，暂时不让它在 probe cycle 之间变化。记

```text
b = nu_probe phi(e) >0,          # inactive -> active birth hazard
d = 1/tau_p >0,                  # active -> inactive death hazard
beta = beta_A in (0,1].
```

对**当前真实 finite-amplitude probe protocol**，定义一笔完成 probe 的真实样本均值

```text
Gbar_a(U) := E[Y_finite | probe born at frozen U].
```

这里的期望包含实际 `u,v,T_p` 随机性、真实 inventory debit、probe 活着期间的 fast mechanics/resource trajectory，以及 `finish_probe()` 中同一个 covariance inverse。它不是定义成 infinitesimal `G_tau`。§25.11 只给

```text
Gbar_a(U)=G_tau(U)+O(a_probe(U))
```

的零幅极限；当前 `a_probe(1)=1/9`，所以有限幅 bias 必须以后单独证明，不能删掉。

令 `I/A` 表示该材料当前 inactive/active。对任意一个 `Ghat` tensor coordinate，定义未归一一阶矩

```text
m_I = E[Ghat * 1_I],
m_A = E[Ghat * 1_A],
p_A = P(A),
p_I = 1-p_A.
```

由 runtime 原子跳转

```text
I --b--> A,             Ghat unchanged,

A --d--> I,             Ghat^+=(1-beta)Ghat+beta Y,
```

Kolmogorov forward generator 逐坐标严格给

```text
p_Adot = b p_I-d p_A,

m_Idot
 = -b m_I
   +d[(1-beta)m_A+beta Gbar_a p_A],

m_Adot
 = b m_I-d m_A.                              (40.9a)
```

冻结 `U` 时 `Gbar_a` 是常数。两态链的唯一 stationary occupancy 是

```text
p_A^*=b/(b+d),
p_I^*=d/(b+d).
```

把 (40.9a) 直接代入可得唯一 stationary first moment

```text
m_I^*=p_I^* Gbar_a,
m_A^*=p_A^* Gbar_a,

E[Ghat]^*=m_I^*+m_A^*=Gbar_a.                (40.9b)
```

所以固定事件增益的真正 identity 是

```text
finite probe runtime target: E[Ghat]^*=Gbar_a,
zero-probe limit:           Gbar_a -> G_tau.
```

`beta` 不改变 fixed point，但 finite probe amplitude 可以改变 fixed point。禁止再把这两件事混成一句“actual Ghat fixed point 恒等于 G_tau”。

进一步令

```text
h_I=m_I-p_I Gbar_a,
h_A=m_A-p_A Gbar_a.
```

冻结 target 下误差严格满足

```text
[h_Idot]   [ -b      d(1-beta) ] [h_I]
[h_Adot] = [  b          -d     ] [h_A].      (40.9c)
```

其 characteristic polynomial 是

```text
lambda^2+(b+d)lambda+beta b d.
```

因 `b,d,beta>0`，两个根严格在左半平面。也就是说 asynchronous occupancy 与 finite event gain 只增加稳定 estimator states，不会自己制造 symmetry-breaking instability。

若只把完成样本均值当作外部小信号 `g(t)` 输入，并在线性 frozen-statistics 层读取 `E[Ghat]=m_I+m_A`，则 transfer function 为

```text
H_est(s)
 = [beta b d/(b+d)]
   [s+b+d]
   /[s^2+(b+d)s+beta b d],

H_est(0)=1.                                  (40.9d)
```

当前 canonical D6 初始资源 `e=1` 给

```text
b=1/2,
d=1,
beta=1/20,

lambda_est^±
 = -3/4 ± sqrt(215)/20
 ~= -0.0168561, -1.48314,

H_est(s)
 = (1/60)(s+3/2)
   /[s^2+(3/2)s+1/40].
```

因此旧的“把 `beta` 写成一个连续 EMA time constant”不是 canonical；真正的慢 estimator pole 是 birth/death occupancy 与 fixed event gain 一起产生的。

### 40.10 unit-DC lag 不会改变 static feedback 的零频符号；actual finite-probe bias 才是下一唯一未知量

考虑任一 D6 sector 的 frozen linearization。把 physical/structure state 记为 `x`，把 actual finite-probe mean target 的一阶扰动记为

```text
delta gbar = J_a delta x,

J_a := D Gbar_a |_(D6 reference).
```

先定义一个只用于消元的“instantaneous actual-target”闭环 `L_a`：它与 §29.7 的 ideal operator 完全同一物理账，只把 infinitesimal `DG_tau` 换成 runtime 真正需要的 `J_a`。然后再把 §40.9 的 estimator states 显式插回，得到实际 mean linearization `L_aug`。

在 `lambda=0`，(40.9c--d) 的 estimator resolvent 对每个 credit tensor coordinate 都严格等于 identity：

```text
delta E[Ghat] = delta gbar.
```

因此对 estimator internal states 做 Schur elimination 后

```text
det(-L_aug)
 = det(-A_est)^q det(-L_a),                  (40.10a)
```

其中 `q` 是独立 credit coordinates 数，且

```text
det(-A_est)=beta b d>0.
```

所以

```text
sign det(-L_aug)=sign det(-L_a).             (40.10b)
```

`L_aug` 的 characteristic polynomial 是 monic real polynomial；若能严格证明某个 symmetry-breaking sector 有

```text
det(-L_a)<0,
```

则当 real `lambda -> +infinity` 时 characteristic polynomial 为正，由连续性必存在一个**严格正实根**。也就是说：

```text
stable asynchronous lifetime/fixed-gain lag
不能把一个已经存在的 actual static-feedback instability 稳定掉；
它只能改变正根的位置和 transient speed。
```

这条定理对任意 `beta in (0,1]`、`b,d>0` 成立，不需要扫 `credit_gain`、probe rate 或 lifetime。

但这里绝不把 diagnostic ideal operator 冒充 `L_a`。`reports/a124_hex7_sector_feedback_diagnostic.json` 的 ideal exact-credit m3+ block 虽给

```text
det(-L_ideal,m3+) ~= -1.49e-9,
lambda_max ~= +6.46e-5,
```

它明确是 `NOT_A_CERTIFICATE`，而且使用的是 `DG_tau`。当前 actual probe 在 `e=1` 有 `a_probe=1/9`；§25.11 只保证 `J_a=DG_tau+O(a_probe)`，没有足以保护这个很小 determinant margin 的 strict 常数。

因此 finite-gain stochastic linearization 现在已经被根修成唯一一个明确的证明对象：

```text
J_a = D Gbar_a
```

在预注册 D6 base 上的 sector-resolved validated enclosure。

正式判定顺序冻结为：

```text
1. 直接从 actual finite probe transaction 定义 Gbar_a；
2. 证明其 D6 equivariance，因此 m=0,1,2,3± sectors exact block-diagonal；
3. validated enclosure J_a，不用 Monte-Carlo seed、不用 finite difference；
4. 组装 instantaneous actual-target sector operator L_a；
5. 若 m3+ 的 det(-L_a)<0，同时其他真正 symmetry-breaking sector 严格无正根/有可分离谱隙，才允许说 robust m3 dominance 有线性入口；
6. §40.9 自动把该 DC instability 提升到 actual asynchronous finite-gain mean dynamics；不再为 beta/birth/death 重跑物理证明。
```

若 actual finite-probe bias 使 m3+ 的 determinant 不能严格为负，当前机制在这一 gate **FAILED/UNRESOLVED 就按结果写**；禁止缩 probe、改 `probe_max`、调 `beta_A` 或挑随机 seed 把 ideal result 救回来。

判定：**async/fixed-gain estimator 本身的理论已闭合；下一唯一未知量不是 lag，而是 actual finite-amplitude probe mean response `D Gbar_a`。**

### 40.11 actual finite-probe mean `Gbar_a` 的 exact live-probe ODE 与方向导数

§25.2 已经冻结了 causal probe 的语义：一笔 probe 活着期间不做任何结构增减或 credit 学习；只让 fast mechanics/resource future 真实演化。§39.4 又补足客观性：persistent `S` 与 temporary `P` 的**本征值/amount 冻结**，但它们必须随 local rigid spin 共转。`Ghat` 不进入 fast physics；probe descriptor 也和 `P` 共转。这个定义与 `MixedResponseInspector.objective_causal_rates()` 一致，后续 scheduler 只能实现它，不能另造“probe 活着时结构继续学习”的第二套 target。

对 material owner `i`，令出生前局部状态为 `U=(z,S)`。canonical probe birth amplitude 是

```text
a_i(U)
 = p_max e_i/(e_i+kappa_s p_max).
```

descriptor 写成

```text
xi = u vv^T,
u ~ Uniform[0,1],
v ~ Uniform(S^1)/{v~-v},

zeta = xi-I/(2d).
```

出生时只有 owner 有 temporary tensor：

```text
P_i(0)=a_i xi,
P_j(0)=0, j!=i,
```

并做同一原子 inventory debit

```text
e_i(0+)=e_i(0-)-kappa_s a_i tr(xi).
```

定义 live-probe extended state

```text
y=(z,S,P,q),
```

其中 `q` 直接累计 runtime 最后会使用的 normalized outcome。令 `rho=1/tau_p`，则 probe 活着时 exact ODE 是

```text
z_dot = F(z,S,P),

S_dot = Omega(z,S,P) S-S Omega(z,S,P),
P_dot = Omega(z,S,P) P-P Omega(z,S,P),

q_dot = rho h_i(z,S,P),
q(0)=0.                                           (40.11a)
```

这里没有 `V_struct`，因为 causal future 内结构 amount 冻结；只有 objective corotation。由同一个共转方程和 trace invariance，owner descriptor 在任意活着时刻可以直接写成

```text
zeta_i(t)=P_i(t)/a_i-I/(2d),                     (40.11b)
```

不需要再引入一份独立方向状态。

若死亡发生在 `T=t`，`finish_probe()` 产生的 tensor sample 恰为

```text
Y_i(t)
 = [q(t)/a_i] C_0^-1[zeta_i(t)].                 (40.11c)
```

因为 `T~Exp(rho)`，actual finite-probe completion-sample mean 因而有 exact deterministic representation

```text
Gbar_a,i(U)
 = E_(u,v) integral_0^infinity
     rho exp(-rho t) Y_i(t;U,u,v) dt.            (40.11d)
```

这条式子已经把 lifetime randomness 解析积掉；剩余随机性只有 compact descriptor domain `(u,v)`。它也自动包含：inventory debit、finite probe nonlinear mechanics/resource response、objective corotation、finite source 与真实 operating surplus。不存在额外 window、discount 或 Monte-Carlo seed。

在当前 regular HEX7 D6 reference：

```text
e_i=1,
p_max=1/5,
kappa_s=4,

a_* = 1/9,
a_*' = d a/de |_(e=1) =4/81.                    (40.11e)
```

所以 actual amplitude 及其 base-state tangent 都是冻结的解析常数，不允许当成 proof tuning knob。

现在取任意 base-state direction `H=dU/d epsilon|_0`。记

```text
eta(t)=D_U y(t;U,u,v)[H],
delta a = D_U a_i[H].
```

只要 live-probe trajectory 留在同一个 `C^1` physical chart，standard parameter-dependent ODE theorem 给 exact tangent

```text
eta_dot = D_y f(y) eta,                          (40.11f)
```

其初值不是手写0，而必须同时包含 base perturbation、birth amplitude perturbation和 inventory debit：

```text
delta P_i(0)=delta a * xi,

delta e_i(0+)
 = delta e_i(0-)-kappa_s delta a tr(xi),         (40.11g)
```

其余 fast/structure 初值就是 `H` 对应分量。

由 (40.11b--c)：

```text
delta zeta_i
 = delta P_i/a_i-P_i delta a/a_i^2,

delta Y_i
 = (delta q/a_i-q delta a/a_i^2) C_0^-1[zeta_i]
   +(q/a_i) C_0^-1[delta zeta_i].                (40.11h)
```

因此真正需要的 directional derivative 没有 finite difference：

```text
D Gbar_a,i(U)[H]
 = E_(u,v) integral_0^infinity
     rho exp(-rho t) delta Y_i(t) dt.            (40.11i)
```

`J_a=D Gbar_a` 就是 (40.11i) 在一组 exact D6 sector basis 上的有限个线性读数。

### 40.12 `Gbar_a` 继承 D6 equivariance，sector block-diagonal 是 exact identity

对任意 `g in D6`，令它同时作用于 material labels、positions、persistent tensors 和 owner label。probe descriptor law 对空间旋转/反射 isotropic，且

```text
a_{g i}(gU)=a_i(U).
```

当前 cohesive force、resource kernels、objective local spin、inventory debit 与 operating surplus 都已分别证明/实现为相同 group action 下的 equivariant local physics。由 ODE solution uniqueness，live-probe future 满足

```text
y_{g i}(t;gU,g xi)=g y_i(t;U,xi).
```

`C_0^-1` 是 isotropic covariance inverse，故与 orthogonal conjugation commute。对 descriptor distribution 做 change of variables 后得到

```text
Gbar_a(gU)=g Gbar_a(U).                          (40.12a)
```

在 D6 fixed reference `U_*` 上微分：

```text
J_a g = g J_a.                                  (40.12b)
```

所以 `J_a` 与之前 ideal `DG_tau` 一样**严格**按 `m=0,1,2,3` 及 reflection parity 分块；finite amplitude 不会把不同 irreducible sectors 混在同一个线性 block 里。需要验证的是每个 block 的数值/符号，不是重新猜 sector basis。

### 40.13 cohesive cutoff 处 force Jacobian 跳变；普通 tangent 证书必须先证明 live probe 不触边

当前 compact resource kernel

```text
w(r)=[1-(r/r_c)^2]^2_+
```

在 cutoff 处 value 与一阶导数都连续。但 `CohesiveBond.energy_gradient` 在 `r=5/4` 处虽然 force 连续归零，inside derivative 为 `-96`，outside derivative 为0；所以 mechanical vector field 在 cohesive cutoff 处不是 `C^1`。

因此 (40.11f--i) 的 ordinary tangent 不能靠“碰到 cutoff 的概率也许很小”通过。对当前 `a_*=1/9` 的 actual finite probe，strict certificate 必须先覆盖 compact descriptor domain并证明存在统一 margin

```text
delta_pair>0,
```

使所有 live-probe futures 满足

```text
min_{i<j,t>=0}
| ||x_i(t)-x_j(t)||-5/4 | >= delta_pair,         (40.13a)
```

并且 material pair distance 也有统一 collision margin `r_ij>=delta_col>0`。为后续 interval Jacobian/Hessian arithmetic 不跨 resource-kernel branch，certificate 同时记录 material-environment 与 material-diffusion cutoff margins；这些只是 smooth-chart 证据，不是新的物理 threshold。

这张 support certificate 必须同时覆盖两种 D6 owner orbit：center owner 与任一 boundary owner。不能只验 boundary，因为 full `J_a` 也包含 center credit response。

若 (40.13a) FAILED，不能缩 `probe_max`。那就说明 current actual finite probe 的 mean response 必须用 piecewise/event-sensitive directional derivative重新定义并证明；不得把 ideal small-probe tangent硬套到 runtime。

### 40.14 strict `J_a` certificate 的可信根：descriptor box + live ODE/tangent + exponential tail

在 §40.13 smooth chamber 通过后，`J_a` 不需要 stochastic simulation。令 rank-1 direction angle `theta` 取 modulo `pi`，则 descriptor domain 恰为

```text
(u,theta) in [0,1] x [0,pi).
```

对每个 descriptor proof box，validated propagator同时推进

```text
y(t)       # finite live-probe nonlinear future
eta_H(t)   # pre-registered sector directions H 的 exact tangent
```

并积累 (40.11d) 与 (40.11i)。descriptor integral 用 outward interval quadrature；refinement 只允许收紧 proof arithmetic，不改变 probe distribution、amplitude、lifetime 或 physics。

无限 lifetime 不靠任意 horizon 截断。证明器必须给一个统一 weighted tangent bound：存在 proof norm `||.||_W`、`M<infinity`、`gamma<rho`，使 tail chamber 内

```text
||Phi(t,s)||_W <= M exp(gamma(t-s)).              (40.14a)
```

同时由全局 finite-resource ledger / compact local kernels 给 `|h_i|` 及其一阶导数有限上界。于是 `q(t)` 至多线性增长，而 `eta_H` 至多按 `exp(gamma t)` 增长；乘死亡密度 `rho exp(-rho t)` 后，(40.11d,i) 的 tail 都有显式可积上界。最终 report 必须给出 tail bound 本身，不能只写“horizon足够长”。

可信根只接受：

```text
1. exact runtime constants a_*=1/9, a_*'=4/81, rho=1；
2. center/boundary 两 owner orbit 的 smooth-support/collision margins；
3. descriptor domain 的完整 outward cover；
4. live ODE + tangent 的 validated enclosure；
5. exponential infinite-tail enclosure；
6. D6 sector projection identity；
7. actual-target sector operator L_a 的 determinant / characteristic sign。
```

Monte-Carlo、finite difference、缩 probe、改 lifetime、改 gain 或只抽几个方向都只能做 diagnostic，不能进入 gate。

判定：**`J_a=D Gbar_a` 的数学对象、方向导数和 strict certificate 结构已闭合。下一步只允许实现 read-only actual finite-probe response inspector，先做 §40.13 smooth-support certificate；通过后才计算 sector-resolved `J_a`。**

### 40.15 actual `a_*=1/9` 单 probe 的 material smooth-support 证书可解析闭合，不需要长时积分

§40.13 要求的是：在 regular HEX7、`S=0` 上，一笔**实际最大幅度** temporary probe 活任意久时，material mechanics 不能碰 cohesive cutoff 或 collision。这个条件可以直接由 wheel 的 quotient 刚度证明；不需要对 `(u,theta,t)` 做三维网格。

令 `X_*` 是 regular HEX7 material geometry，`O=SE(2)X_*` 是其全部刚体轨道。定义 Euclidean quotient distance

```text
d_Q(X)=inf_{Y in O} ||X-Y||_2.
```

预注册 proof radius

```text
R_Q=1/64.
```

在任意 `d_Q(X)<=R_Q` 的点，取一个最近刚体像 `Y`，写

```text
X=Y+y,
||y||_2<=1/64.
```

最近点一阶条件使 `y` 正交于 `Y` 处的两个平移方向和一个刚体转动方向。对任意 material pair，

```text
||(y_j-y_i)|| <= sqrt(2)||y||
               <=sqrt(2)/64
               <3/128.                           (40.15a)
```

因此原 wheel 的12条 unit edges 始终满足

```text
125/128 < r_e <131/128 <5/4.                    (40.15b)
```

其余9条 material nonedges 的初始最短距离是 `sqrt(3)`；用 `sqrt(3)>221/128` 得

```text
r_nonedge
 >sqrt(3)-3/128
 >218/128
 >5/4.                                          (40.15c)
```

所以只要 quotient tube 不被穿出，material cohesive support 就严格固定为原12-edge wheel，且全局 collision margin 至少

```text
delta_col =125/128,                              (40.15d)
```

cohesive-cutoff margin 至少

```text
delta_coh
 =min(5/4-131/128, 218/128-5/4)
 =29/128.                                        (40.15e)
```

下面证明这个 tube 自己严格前向不变。

#### 40.15.1 regular wheel 在 rigid quotient 上有 exact spectral gap

令 `R_0` 为 regular 12-edge framework 的 unit-direction rigidity matrix：每一行在 edge `(i,j)` 的两个 material block 上分别放 `-n_ij,+n_ij`。exact D6/Fourier diagonalization 给

```text
spec(R_0^T R_0)
 = {0,0,0,
    1,2,3,
    (7-sqrt(13))/4  [x2],
    (7+sqrt(13))/4  [x2],
    (11-sqrt(37))/4 [x2],
    (11+sqrt(37))/4 [x2]}.
```

三个零根恰是两个平移和一个转动。最小正根是

```text
lambda_0=(7-sqrt(13))/4.
```

因为 `sqrt(13)<361/100`，

```text
sqrt(lambda_0)>23/25.                            (40.15f)
```

沿 segment `Y+s y`，每条 edge vector 相对 regular unit edge 的扰动仍小于 `3/128`。normalize map `z -> z/||z||` 在 `||z||>=125/128` 上的 operator norm 至多 `128/125`，故每条 unit direction 满足

```text
||n_e(s)-n_e(0)|| <(3/128)/(125/128)=3/125.
```

12行 rigidity matrix 的 Frobenius perturbation 因而满足

```text
||R_s-R_0||_2
 <=||R_s-R_0||_F
 <sqrt(24)*(3/125)
 <3/25.                                         (40.15g)
```

对任何与 base rigid tangent 正交的 `y`，由 singular-value perturbation：

```text
||R_s y||_2
 >(23/25-3/25)||y||_2
 =(4/5)||y||_2.                                 (40.15h)
```

#### 40.15.2 nonlinear cohesive Hessian 在整个 quotient tube 内仍严格强单调

一条 radial pair potential 的 Cartesian Hessian 有标准分解

```text
H_e
 = U''(r) n n^T
   +[U'(r)/r](I-n n^T).
```

在 (40.15b) 的区间内：

```text
U''(r) >=78.
```

理由是 compression branch 恒为96；tensile branch 中 `x=4(r-1)<=3/32`，故

```text
U''=96(1-2x)>=96(1-3/16)=78.
```

transverse coefficient 的唯一负值来自 compression，且

```text
U'(r)/r
 =96(r-1)/r
 >= -288/125.                                   (40.15i)
```

所以对任意 test displacement `z`：

```text
z^T Hess(U_coh) z
 >=78 ||R_s z||_2^2
   -(288/125) sum_edges ||z_j-z_i||_2^2.
```

原12-edge wheel graph 的 scalar Laplacian spectrum 是

```text
{0,7,5,4,4,2,2},
```

故第二项的 graph operator norm 是7。把 (40.15h) 代入，得到整个 quotient tube 上统一强单调常数

```text
mu
 =78*(16/25)-(288/125)*7
 =4224/125
 >0.                                             (40.15j)
```

于是由 `grad U_coh(Y)=0` 和沿 `Y+s y` 积分 Hessian：

```text
y . grad U_coh(Y+y)
 >=mu ||y||_2^2.                                (40.15k)
```

#### 40.15.3 actual temporary probe 的全方向主动力远小于 quotient restoring margin

在当前 gate 的 reference 上 persistent `S=0`，一笔 probe 只有一个 owner 的 `P` 非零。objective corotation 保持其 trace；actual birth law 给

```text
tr(P)=a_* u <=1/9.
```

对 PSD rank-1 `P`，任意 pair direction 都有

```text
n^T P n <=tr(P)<=1/9.
```

在 (40.15b) 内 contact kernel 随 `r` 单调下降，所以

```text
w(r)
 <=w(125/128)
 =[1-(25/32)^2]^2
 =(399/1024)^2
 =159201/1048576.                               (40.15l)
```

又 `phi(e)<=1`，故任一 incident edge 的 owner endpoint active amplitude 严格小于等于

```text
q_max
 =159201/(9*1048576).
```

center owner degree最多6，boundary owner只有3。若 owner incident degree 为 `d<=6`，full 7-material active-force vector 满足

```text
||F_active||_2^2
 =||sum_e q_e n_e||_2^2+sum_e q_e^2
 <=d(d+1)q_max^2
 <=42 q_max^2.
```

用 `sqrt(42)<13/2` 得 exact conservative bound

```text
||F_active||_2
 <(13/2)q_max
 =2069613/18874368
 <1/9.                                           (40.15m)
```

这个 bound 同时覆盖 center/boundary owner、全部 `u in [0,1]`、全部 orientation `theta`、全部 nonnegative resource histories，以及任意长 probe lifetime。

#### 40.15.4 first-exit inequality 关闭全时间 support certificate

在 quotient tube boundary `d_Q=R_Q=1/64`，取最近刚体像 `Y` 与 `y=X-Y`。对 squared distance-to-orbit 的 upper Dini derivative，可以固定当前 minimizer 得

```text
D^+ [d_Q^2/2]
 <= y . X_dot.
```

drag=`1` 且 mechanical ODE 是

```text
X_dot=-grad U_coh+F_active.
```

由 (40.15k,m)：

```text
D^+[d_Q^2/2]
 <= -mu R_Q^2+R_Q ||F_active||
 < R_Q[-mu R_Q+1/9].
```

而

```text
mu R_Q
 =(4224/125)(1/64)
 =66/125,

66/125-1/9
 =469/1125
 >0.                                             (40.15n)
```

所以 vector field 在 quotient tube 的整个 boundary 都严格朝内。first-exit theorem 给

```text
d_Q(X(t))<1/64
```

对所有 `t>=0` 成立，即使把 probe 条件为“永不死亡”也成立。于是 §40.13 的 material smooth-support/collision 条件解析 PASSED，且 margins 就是 (40.15d,e)。

这里顺便修正 §40.13 的一个 proof-engine 过强要求：environment-material compact resource kernel 在其 cutoff 处是 `C^1`（value 和一阶导数都归零），因此 global material rigid rotation 相对固定 environment 即使让某条 env/material pair 穿过 resource cutoff，也**不会破坏 (40.11f) 的 ordinary first tangent**。后续 validated evaluator可以对该 `C^1` piecewise kernel做 branch-aware interval enclosure；只有在实现选择固定单一多项式 branch 时才需要额外 env-cutoff margin。真正必须有严格 margin 的是 cohesive cutoff、material collision，以及 local-spin denominator 的 material contact support；它们已由 (40.15b-e) 一次性保证。

判定：**§40.13 smooth-support gate PASSED；不再允许为它运行长时 descriptor/time 网格。下一唯一实现对象直接前进到 §40.14 的 actual `J_a=D Gbar_a` validated response。**

### 40.16 `lambda=0` 的 resource-principal coupling 精确消失；m3+ strict DC 门只需两条 actual finite-probe directional response

§40.10 把 async estimator lag 从 DC sign 中精确消掉以后，actual-target `m=3+` block 还可以继续做一次**纯代数**降维。按预注册的 reflection-even basis，把 fast coordinates 写成

```text
x=(delta e_3, delta r_3),
```

structure coordinates 写成

```text
s=(delta S_R3, delta S_T3).
```

在 zero-structure D6 reference 上，instantaneous actual-target mean linearization 必然有现有 inventory ledger 的形式

```text
x_dot = A x + B s + Q s_dot,
s_dot = C_f x + C_s s.                          (40.16a)
```

`Q s_dot` 不是新反馈；它只是 `e <-> kappa_s tr(S)` 可逆 principal transaction 在 fast resource coordinate 里的同一时刻 debit。不能把它删掉，也不需要把它数值近似掉。

作单位行列式的 exact state change

```text
y=x-Qs.
```

则

```text
y_dot
 =A y +(A Q+B)s,

s_dot
 =C_f y +(C_f Q+C_s)s.                         (40.16b)
```

在 `lambda=0` 的 Schur complement 中，若 fast block `A` 可逆：

```text
y=-A^-1(AQ+B)s
  =-Qs-A^-1 B s.
```

代回 structure equation：

```text
0
 =[C_f(-Q-A^-1B)+(C_fQ+C_s)]s
 =[C_s-C_f A^-1 B]s.                           (40.16c)
```

所以 static structure Schur block **严格**是

```text
S_DC := C_s-C_f A^-1 B,                        (40.16d)
```

`Q` 完全相消。等价地，对完整 block determinant：

```text
det(-L_a)
 =det(-A) det(-S_DC).                           (40.16e)
```

这条 identity 对任意 actual `J_a=D Gbar_a` 成立；它和 ideal/finite probe 的区别无关。

因此 strict m3+ gate 不需要先 enclosing 完整 `2x4` matrix `[C_f,C_s]`。定义 structure basis vectors `e_1,e_2`，只需两条**预注册组合方向**

```text
H_j
 = (x_j,s_j)
 = (-A^-1 B e_j, e_j),
j=1,2.                                          (40.16f)
```

由线性性：

```text
D V_struct[H_j]
 =C_f(-A^-1Be_j)+C_s e_j
 =S_DC e_j.                                    (40.16g)
```

所以两次 actual finite-probe directional response 就是 `S_DC` 的两列；不是近似 reconstruction，也没有漏掉 resource principal。

对 boundary representative `i=1`，D6 equivariance 把 full alternating six-site projection化成一个 local owner readout。若 `H` 是 normalized m3+ direction，则

```text
D V_struct[H]_(R,T)

= mu_+ phi(1) sqrt(6)
  D Gbar_a,1[H]_(R,T)

 +mu_+ phi'(1) sqrt(6)
  delta e_1[H]
  Gbar_a,1(U_*)_(R,T).                          (40.16h)
```

这里

```text
mu_+=1/100,
phi(1)=1/2,
phi'(1)=1/4.
```

第二项是 base credit 随 owner resource 改变 `phi(e)` 的真实 derivative，不能漏掉。`Gbar_a` 与它的 directional derivative 都必须来自 §40.11 的 actual finite probe，而不是 ideal `G_tau`。

#### 40.16.1 一次性 actual finite-probe m3+ diagnostic 只用于决定 strict proof 是否值得做

为了避免在 sign 已经翻掉时浪费 strict interval work，做了一次固定 controls 的 `NOT_A_CERTIFICATE` 诊断：

```text
a_*=1/9,
T=8,
h=0.01,
u: 2-point Gauss,
theta: reflection-even half-domain 3-point Gauss,
```

live future 使用同一 canonical mechanics/resource/corotation；方向导数用 forward-mode JVP，不用 finite difference；没有扫描物理参数。

其 fast block diagnostic 为

```text
A ~= diag(-0.5886,-96),

B ~= [ -0.05   -0.05 ]
     [ -0.0648  0    ].
```

由 (40.16f) 得

```text
-A^-1 B
 ~= [ -0.08494733265  -0.08494733265 ]
     [ -0.000675       0              ].
```

actual finite-probe diagnostic 给

```text
S_DC
 ~= [ 8.5579975734e-5   8.2184790342e-5 ]
     [ 8.5858600867e-5   8.2214185573e-5 ],

det(-S_DC)
 ~= -2.0383105010e-11,

det(-A)
 ~= 56.5056,

det(-L_a)
 ~= -1.1517595785e-9 <0.                        (40.16i)
```

这个 sign 与旧 ideal exact-credit diagnostic 的

```text
det(-L_ideal,m3+) ~= -1.49e-9
```

同号，说明 actual `a=1/9` finite-probe bias **没有在该诊断中把 m3+ DC instability 直接翻掉**，因此 strict proof 值得继续。

但 (40.16i) 绝不是 gate evidence：descriptor quadrature、time propagation 与 `t>8` tail 都未 outward certify。

另外 diagnostic 对 owner `+x` 的 reflection-even `(R,T)` readout 只需 `theta in [0,pi/2]`，因为镜像 `theta -> pi-theta` 保持 `xx,yy` 而翻转 global `xy`。所以该 half-domain run 中第三个 global `xy` raw number**没有做镜像抵消，不能解释为 reflection-odd leakage**；正式 report 只保留前两个 even readouts。

#### 40.16.2 strict m3+ DC acceptance criterion 冻结

下一张 strict certificate 只允许证明：

```text
1. exact/pre-registered A,B fast block 与 A 可逆；
2. 两条 H_1,H_2 =(-A^-1Be_j,e_j)；
3. actual Gbar_a base `(R,T)` enclosure；
4. actual D Gbar_a[H_1], D Gbar_a[H_2] `(R,T)` enclosures；
5. 由 (40.16h) outward 组装 interval S_DC；
6. strict upper(det(-S_DC)) < 0；
7. strict lower(det(-A)) > 0.
```

则由 (40.16e) 立即有

```text
det(-L_a,m3+) <0,
```

monic real characteristic polynomial 必有严格正实根；再由 §40.10 自动提升到 actual asynchronous fixed-gain mean dynamics 的正实根存在性。

这只会通过 **actual m3+ static-instability subgate**。它仍不能宣称 robust m3 dominance；通过后还必须处理真正 competing symmetry-breaking sectors。禁止为了让 determinant 变负而改变 descriptor subdivision、probe amplitude、lifetime、gain 或 source；proof subdivision 只能收紧 outward arithmetic。

判定：**m3+ strict actual-target 的可信根已从“完整 `J_a`”根修成两条 exact Schur directions；下一实现只做这两列，不再计算无关的完整 `2x4` derivative。**

### 40.17 structure sum/difference similarity 把 near-cancelling determinant 变成有大余量的符号乘积证书

§40.16 已把 actual m3+ 的 static gate 精确降成 `2x2` structure Schur block

```text
S_DC
 = [ a  b ]
   [ c  d ]
```

作用在旧的 `(S_R3,S_T3)` coordinates 上。诊断里 `a,b,c,d` 都约 `8e-5`，直接按

```text
det(S_DC)=ad-bc
```

做 interval subtraction 会人为制造 near-cancellation。这个表示问题可以用一个**固定 exact similarity** 根修，不改变任何 dynamics 或 determinant。

取

```text
P = [ 1  1 ]
    [ 1 -1 ],

P^-1
  = (1/2)[ 1  1 ]
         [ 1 -1 ].
```

定义新的 structure proof coordinates

```text
s_old = P s_new,

s_new
 = (s_sum, s_diff),
```

即

```text
S_R3 = s_sum+s_diff,
S_T3 = s_sum-s_diff.
```

这只是 fixed rational basis change；不能写回 runtime，也不是新的 structure mode。对应 Schur block 是

```text
S'_DC = P^-1 S_DC P.                            (40.17a)
```

逐元素 exact 为

```text
S'00=(a+b+c+d)/2,
S'01=(a-b+c-d)/2,
S'10=(a+b-c-d)/2,
S'11=(a-b-c+d)/2.                              (40.17b)
```

因为 similarity 保持 determinant：

```text
det(S'_DC)=det(S_DC).                           (40.17c)
```

对 §40.16 那一次 `NOT_A_CERTIFICATE` actual finite-probe diagnostic，纯代数变换给

```text
S'_DC
 ~= [ +1.679187762578e-4   +3.519800343663e-6 ]
    [ -1.540101822478e-7   -1.246149511634e-7 ]. (40.17d)
```

因此 determinant 的负号不再表现为四个 `~8e-5` 量的危险相减，而是

```text
det(S'_DC)
 = S'00 S'11-S'01 S'10

 = - |S'00 S'11| + |S'01 S'10|.
```

诊断中心处

```text
|S'00 S'11| ~= 2.0925e-11,
|S'01 S'10| ~= 5.421e-13,
```

前者约为后者的 `38.6` 倍。这个比值仍只是 diagnostic，但它说明 strict certificate 应验一个有大几何余量的乘积不等式，而不是要求原坐标 determinant 直接做高精度 cancellation。

#### 40.17.1 strict acceptance 改成 sign + product dominance，数学上与 `det<0` 等价

令 validated outward intervals 为

```text
S'00 in I00,
S'01 in I01,
S'10 in I10,
S'11 in I11.
```

certificate 只需严格得到

```text
lower(I00) >0,
lower(I01) >0,
upper(I10) <0,
upper(I11) <0,                                  (40.17e)
```

再验

```text
lower(I00) * [-upper(I11)]
 >
upper(I01) * [-lower(I10)].                     (40.17f)
```

注意右侧必须用 `-lower(I10)`，因为 `I10<0` 时它给 `|S'10|` 的 outward upper bound。于是对所有 admissible matrices：

```text
S'00 S'11-S'01 S'10

<= -lower(I00)[-upper(I11)]
   +upper(I01)[-lower(I10)]
<0.                                             (40.17g)
```

由 (40.17c)：

```text
det(S_DC)<0.
```

而 `2x2` 时 `det(-S_DC)=det(S_DC)`，所以这正是 §40.16 要求的 strict negative Schur determinant。

如果某个 interval 暂时跨0，结论只能是 `UNRESOLVED`，只允许收紧 descriptor/time/tail 的 proof arithmetic；禁止旋转到 diagnostic 自适应 eigenbasis，因为那会让 proof basis 依赖结果。`P` 在看 strict 结果之前已经由 radial/tangential 的固定 sum/difference 结构预注册，属于合法 exact representation change。

#### 40.17.2 两条 probe directions 也直接变换，避免先 enclosure 原列再相减

不能先分别求原 basis 的 `S_DC e_R`、`S_DC e_T` 宽区间，再用 (40.17b) 做差；那会重新引入 dependency。由线性性和 (40.16f)，直接在 new structure basis 预注册

```text
e_sum  =(1, 1),
e_diff =(1,-1),

H_sum
 =(-A^-1 B e_sum,  e_sum),

H_diff
 =(-A^-1 B e_diff, e_diff).                    (40.17h)
```

一次 actual directional response `D V_struct[H_sum]` 给 `S_DC e_sum`；另一次给 `S_DC e_diff`。再只对**输出**做 fixed exact `P^-1`：

```text
column_0(S'_DC)=P^-1 D V_struct[H_sum],
column_1(S'_DC)=P^-1 D V_struct[H_diff].         (40.17i)
```

所以 strict propagator仍只需两条 tangent，但它们从入口就与最终 proof coordinates 对齐，避免 interval dependency 被人为放大。

对 §40.16 的 exact fast matrices，两个组合 fast directions 也是预注册解析量：

```text
-A^-1 B e_sum
 =2*(-A^-1 B e_R) 在 resource 分量上
  +原 radial mechanical 分量，

-A^-1 B e_diff
 =两列之差。
```

实现必须从 exact `A,B` 有理/代数表达式直接生成，不允许从 diagnostic decimals 回填。

判定：**strict actual m3+ DC gate 的最终可信判据冻结为 fixed sum/difference basis 下的 (40.17e-f)。这是与原 determinant 完全等价的 exact similarity，但把诊断约38倍的乘积余量暴露出来；下一验证器只传播 `H_sum,H_diff` 两条 actual finite-probe tangent。**

### 40.18 exact Schur directions、live-probe ledger 与 covariance readout 再降维：strict root 只保留真实需要的状态

§40.17 已经解决 determinant 表示本身的 near-cancellation。实现前还必须把两条 proof direction 与 runtime sample 继续做 exact algebraic reduction；否则把已知恒等式重新交给 interval ODE 传播只会制造无意义的 wrapping。

#### 40.18.1 `A,B` 在预注册 m3+ fast/structure basis 中是 exact rational matrix

fast basis 仍按 §40.16 固定为

```text
x=(delta e_3, delta r_3),
```

structure basis 为

```text
s=(delta S_R3, delta S_T3).
```

在 regular HEX7、`S=0` 的 canonical local equations 上逐项读取：

```text
A
 = [ -2943/5000     0 ]
   [      0        -96 ],

B
 = [ -1/20     -1/20 ]
   [ -81/1250    0   ].                         (40.18a)
```

这里 `-2943/5000` 是 boundary `m=3` resource tangent 的 environment exchange 与三条 material diffusion 的 exact 和；`-96` 是 compression-side radial mechanical coefficient；`-1/20` 是 zero-structure maintenance derivative；`-81/1250` 是 radial structure 对 alternating radial mechanics 的 direct active forcing。没有任何数来自 §40.16 diagnostic decimal。

因此

```text
-A^-1 B
 = [ -250/2943  -250/2943 ]
   [ -27/40000       0     ].                   (40.18b)
```

对 §40.17 固定的 sum/difference inputs：

```text
e_sum =(1, 1),
e_diff=(1,-1),
```

直接得到

```text
-A^-1 B e_sum
 =(-500/2943, -27/40000),

-A^-1 B e_diff
 =(0,          -27/40000).                     (40.18c)
```

第二式给出一个决定性 exact zero：`H_diff` 的 fast resource coefficient严格为0。

为避免 normalized Fourier basis 的 `1/sqrt(6)` 进入 strict arithmetic，proof propagator改用仅作列缩放的未归一化物理方向

```text
Hhat_sum  =sqrt(6) H_sum,
Hhat_diff =sqrt(6) H_diff.                     (40.18d)
```

这不是改 state basis 或 physics；只是把 Schur matrix 的两列分别乘同一个正数 `sqrt(6)`。determinant 因而只乘正数，sign 完全不变。此时 boundary owner `k=0` 的出生前 fast tangents恰为

```text
Hhat_sum:
  delta e_owner = -500/2943,
  delta r_owner = -27/40000,

Hhat_diff:
  delta e_owner = 0,
  delta r_owner = -27/40000.                   (40.18e)
```

structure tensors也不含 normalization：

```text
Hhat_sum:
  delta S_k =sigma_k I,

Hhat_diff:
  delta S_k =sigma_k(n_k n_k^T-t_k t_k^T),

sigma_k=(-1)^k.                                (40.18f)
```

`Hhat_sum` 的 persistent tensor与任意 local spin commute，所以 causal future 中它的 structure tangent **严格常量**；不需要作为 ODE state传播。`Hhat_diff` 是 traceless，才需要随各 boundary local spin传播其两个 traceless coordinates。

由 (40.11e) `a_*'=4/81`，所以

```text
delta a_sum
 =-(2000)/(238383),

delta a_diff=0.                                (40.18g)
```

因此决定性的 diff column 没有 probe-amplitude tangent，也没有 §40.16h 的 `phi'(e) Gbar_a` base-credit term。

#### 40.18.2 live-probe `q` 不是独立 dynamical state：它就是 owner free-resource difference

§40.11 的 causal future 在 probe 存活期间冻结 persistent/probe **amount**；`S/P` 只做 objective corotation。corotation严格 trace-free，所以没有连续 structure/probe principal transaction。probe inventory debit只在出生原子交易发生，refund只在死亡后发生，不属于 live ODE。

因此 live future 内 owner operating surplus仍逐点等于该 owner 的真实 free-resource rate：

```text
h_i(t)=d e_i(t)/dt.                             (40.18h)
```

当前 `rho=1`，而 (40.11a) 定义

```text
q_dot=h_i,
q(0)=0.
```

所以对每个 descriptor 与任意 live time：

```text
q(t)=e_i(t)-e_i(0+).                           (40.18i)
```

对任意 base-state direction `H` 微分同一 identity：

```text
delta q(t)
 =delta e_i(t)-delta e_i(0+).                  (40.18j)
```

故 strict propagator禁止再把 `q,delta q` 当独立积分坐标；从 validated owner-resource enclosure直接读取它们即可。这同时消掉一份积分误差与其 tangent wrapping。

#### 40.18.3 d=2 covariance inverse 的 sum/difference readout 可解析消元

runtime `LocalStructureField._inverse_unit_probe_covariance()` 在 `d=2` 精确为

```text
C_0^-1[X]
 =12 X +6 tr(X) I.                             (40.18k)
```

对 boundary owner `+x` 定义 fixed local readout

```text
ell_sum(G) =(G_xx+G_yy)/2,
ell_diff(G)=(G_xx-G_yy)/2.                     (40.18l)
```

descriptor `xi=u vv^T`，owner probe trace在 corotation 下严格守恒：

```text
tr P(t)=a u.
```

再记

```text
D_P(t)=P_xx(t)-P_yy(t).
```

把 (40.11b-c) 代入 (40.18k)，sample 的两个 transformed readout **精确**化为

```text
ell_sum(Y)
 =12 [q/a] (u-1/2),

ell_diff(Y)
 =6 q D_P/a^2.                                 (40.18m)
```

所以不需要传播完整 `Y` tensor。对 base-state tangent：

```text
D ell_sum(Y)[H]
 =12(u-1/2)
   [ delta q/a - q delta a/a^2 ],

D ell_diff(Y)[H]
 =6[
      (delta q D_P + q delta D_P)/a^2
      -2 q D_P delta a/a^3
    ].                                         (40.18n)
```

对 `Hhat_diff`，由 (40.18g) `delta a=0`，因此进一步简化为

```text
D ell_diff(Y)[Hhat_diff]
 =6/a^2 [delta q D_P+q delta D_P]
 =486 [delta q D_P+q delta D_P],               (40.18o)
```

因为当前 `a=1/9`。决定 `S'11` 符号的 actual infinite-lifetime target由一个单独标量 integrand 给出，不再含 covariance inverse、base `Gbar`、`delta a` 或完整 sample tensor。

#### 40.18.4 strict determinant 可以在未归一化 local response matrix 上验证，完全消去 `sqrt(6)` 与 `mu`

令 `Gbar` 的两个 local readout仍为 (40.18l)，并定义 `2x2` proof matrix `M`：

```text
M_00
 = (1/2) D ell_sum(Gbar)[Hhat_sum]
   +(1/4)(-500/2943) ell_sum(Gbar),

M_10
 = (1/2) D ell_diff(Gbar)[Hhat_sum]
   +(1/4)(-500/2943) ell_diff(Gbar),

M_01
 = (1/2) D ell_sum(Gbar)[Hhat_diff],

M_11
 = (1/2) D ell_diff(Gbar)[Hhat_diff].           (40.18p)
```

这里 `1/2=phi(1)`、`1/4=phi'(1)` 都是 exact rational。由 (40.16h)、(40.17i) 与 (40.18d)：

```text
S'_DC = mu_+ M,                                (40.18q)
```

其中 `mu_+=1/100>0`。所以

```text
sign det(S'_DC)=sign det(M).                   (40.18r)
```

strict certificate 可以直接对 `M` 做 §40.17e-f 的 sign + product-dominance；不需要在可信根里出现 `sqrt(6)` 或 mobility decimal。

特别地，真正困难的 entry 已压成

```text
M_11
 =(1/2) E_(u,v) integral_0^infinity
      exp(-t)
      D ell_diff(Y(t))[Hhat_diff] dt,           (40.18s)
```

其 integrand由 (40.18o) 直接从 owner `e,delta e,D_P,delta D_P` 读取。其余 `M_00,M_01,M_10` 只需足够粗但 outward 的 bounds，最终仍按 (40.17e-f) 验证，不要求四个 entries 同精度。

判定：**strict actual m3+ DC proof engine 的最小可信状态已冻结：base live fast state + owner probe traceless orientation；`Hhat_sum` 只传播 fast/probe tangent，`Hhat_diff` 额外传播六个 boundary traceless persistent-structure corotation tangent；`q/δq`、covariance inverse、normalized `sqrt(6)` basis 与完整 sample tensor全部由 exact identities消元。下一实现不得重新把这些冗余状态加回 interval ODE。**

### 40.19 `actual finite-probe` 的证明对象必须与 §39 同层：exact canonical physics，不把 IEEE 几何舍入冒充新的物理模型

§40.11–§40.18 中的 `actual` 只表示：使用 runtime 已冻结的**真实有限 probe 振幅、真实 inventory debit、真实 objective corotation、真实 finite-lifetime sample 与 fixed-gain estimator target**，不再用 §38–§39 的 infinitesimal ideal probe target 替代它。它不表示“把 Torch 中 `sqrt(3)`、`0.1` 等 IEEE-754 舍入值重新定义为另一套物理常数”。

这一层级必须与已经 PASSED 的 §39 strict certificate 完全一致。§39 的可信物理对象由

```text
Q(sqrt(3)) regular HEX7 geometry,
exact rational material/resource constants,
exact D6 group action,
exact canonical local equations
```

定义；`brain3/hex7_kappa3_sectors.py` 也是直接在 `SymPy Rational + sqrt(3)` 上构造该对象。Torch fixture 只承担 implementation identity / diagnostic，不参与 exact D6 projector、sector invariant 或 strict sign 的数学定义。

这一区分不是放松实现要求，反而是防止两个错误：

```text
错误A：
  用 exact D6 sector theorem，
  却把含 sqrt(3) rounding 的 Torch fixture 当成 exact invariant subspace；

错误B：
  看到 runtime 打印 -0.5886000000000002，
  就宣称它与 exact -2943/5000 是同一个实数。
```

前者会让 m3 Schur block 失去 exact invariant-subspace 资格；后者会把 implementation roundoff 偷渡进 theorem。两者都禁止。

因此 §40 strict certificate 的层次冻结为：

```text
proof layer:
  exact canonical HEX7 + actual finite-probe semantics；

implementation-identity layer:
  从 MaterialWorld / SpatialResourceField / LocalStructureField
  直接读同一方向导数与交易公式，证明其数值实现与 canonical
  exact formulas 在机器舍入范围内一致；该 receipt 不参与 sign acceptance。
```

在 proof layer，§40.18a-c 的

```text
A=diag(-2943/5000,-96),
B=[[-1/20,-1/20],[-81/1250,0]]
```

是 exact canonical identity；在 implementation layer，对应 Torch 数值可以是邻近 binary floating values，但不能反向改写 theorem。

同理，canonical probe constants解释为当前模型配置的 exact intended values

```text
probe_max=1/5,
kappa_s=4,
e_*=1,
```

所以

```text
a_*=(1/5)/(1+4/5)=1/9
```

在 proof layer 是 exact rational。runtime acceptance 必须独立核对 `begin_probe()` 使用的公式与这条 canonical transaction 相同；不能拿一次 float 输出当证明。

判定：**§40 的 strict actual-target 继续证明 exact canonical physical model，但 finite-probe/estimator 语义必须是实际 runtime 那一套。exact theorem 与 IEEE implementation receipt 分层，不允许混层。下一步先落 A/B、Schur directions、probe transaction、ledger/readout 的公式身份证；通过后才实现 interval live-future certificate。**

### 40.20 actual finite-probe live future 的 strict tail 比较系统：寿命核严格压过全部 Schur tangent 增长

§40.18 已把 strict target 压成两条固定 `Hhat_sum/Hhat_diff` directional responses。下一风险不是物理模型，而是 infinite-lifetime tail：若用 full coordinate absolute Jacobian，会重新把 `96` 级 passive stiffness 当成增长，得到假的 `exp(+100t)`。因此 tail 必须继续使用物理块的 one-sided contraction，而不是 elementwise `|J|`。

本节只证明 actual finite-probe **条件存活 future** 的 tangent growth envelope；它不计算 Schur entry 的中心值，也不替代 finite prefix quadrature。

#### 40.20.1 boundary-owner 三边几何抵消把 actual live base chamber 收到 `R_Q=1/1024`

owner 是预注册 boundary material `k=0`。在任意刚体 regular HEX7 上，其三条 incident unit directions 可取

```text
n_0=(-1,0),
n_+=( -1/2, +sqrt(3)/2 ),
n_-=( -1/2, -sqrt(3)/2 ).
```

令 actual rank-1 probe 为

```text
P=p vv^T,
0<=p<=1/9,
|v|=1.
```

regular wheel 上 `w(1)=81/625`。把共同正因子 `w phi p` 去掉，full seven-material active-force vector的平方范数是

```text
Fshape^2
 = |sum_j (n_j.v)^2 n_j|^2
   +sum_j (n_j.v)^4.
```

写 `v=(cos theta,sin theta)`，exact 化简得到

```text
Fshape^2
 =43/16 + sin^2(theta) -2 sin^4(theta)
 <=45/16.                                      (40.20a)
```

故 regular rigid orbit 上，对所有 descriptor、所有 resource `phi<=1`：

```text
||F_act||_2
 <= (81/625)(1/9)(3 sqrt(5)/4).
```

用 exact rational upper `sqrt(5)<2237/1000`：

```text
F_0 < 60399/2500000 < 1/40.                   (40.20b)
```

现在预注册 quotient candidate chamber

```text
R_A = 1/1024.
```

任意 wheel edge 相对 unit regular edge 的长度变化满足

```text
|delta r| <= sqrt(2) R_A < 3/2048,
```

所以

```text
2045/2048 <= r <= 2051/2048.                  (40.20c)
```

在该区间，`w(r)=(1-16r^2/25)^2` 与 `|w'(r)|` 都由左端给出上界。记

```text
w_A = w(2045/2048),
g_A = |w'(2045/2048)|.
```

§35.4 的单边 active-force position derivative，对 boundary-owner 三边 star 的 incidence eigenvalue `lambda_max=4`，给出

```text
L_A
 <= (4/9)[ g_A + 3 w_A/(2045/2048) ]
 =30157358773/51464110080
 <3/5.                                         (40.20d)
```

§40.15 已有 cohesive quotient strong monotonicity

```text
mu_Q =4224/125.
```

若 `d_Q=R_A` 第一次发生，比较 nearest rigid regular orbit，active force 至多 `F_0+L_A R_A`，因此

```text
D^+ d_Q
 <=-(mu_Q-L_A)R_A+F_0
 <-4037920283/491520000000
 <0.                                            (40.20e)
```

所以由 first-exit：

```text
d_Q(t) <1/1024   for every live time t>=0.     (40.20f)
```

这是 actual finite-probe conditional future 的专用 sharp chamber，比 §40.15 为 support 设计的 `1/64` 粗 barrier 再收紧16倍。它来自 D6 wheel 三边力抵消，不是缩 probe。

此外 chamber 内 cohesive Hessian operator norm至多 `672`，而 active force总量由 (40.20b-d) 小于 `1/40`。故 base velocity统一满足

```text
||x_dot||_2
 <=672/1024 +1/40
 <7/10.                                         (40.20g)
```

#### 40.20.2 resource tangent 改用物理加权 `L2`；transport homogeneous block严格耗散

Schur directions 的 source tangent初值为0，且

```text
delta Sigma_dot=-(1/8)delta Sigma,
```

所以它永远严格为0。只对6个 environment amounts 与7个 material free resources定义

```text
Y^2
 =4 sum_a (delta C_a)^2
  +  sum_i (delta e_i)^2.                       (40.20h)
```

权重 `4` 不是调参；它就是 environment volume `V_a=1/4` 的 reciprocal。对任意当前 geometry：

```text
environment diffusion : symmetric dissipative；
material diffusion    : symmetric dissipative；
environment-material pair
  [C_dot,e_dot]^T
  =w * [[-3/4,3/16],[3/4,-3/16]][C,e]^T
```

满足

```text
diag(4,1) M_pair = (diag(4,1) M_pair)^T <=0.
```

outflow `-C/8` 也严格耗散。因此**删掉 position dependence、active work 与 maintenance 后，整个 resource homogeneous transport 对 (40.20h) 是非扩张的**；不存在需要额外支付的正 `Y->Y` transport rate。

#### 40.20.3 三个 homogeneous comparison blocks

对任意一条 `Hhat_sum/Hhat_diff` tangent，把 time-dependent、但范数固定的 persistent-structure forcing以及 `Hhat_sum` 的 constant probe-amplitude tangent放到 affine forcing；它们不进入 homogeneous growth matrix。

定义：

```text
X = non-rigid position tangent L2 norm,
Y = (40.20h) weighted resource tangent norm,
Z = owner temporary-probe dynamic traceless tangent Frobenius norm.
```

`Z` 不含 constant trace/amplitude tangent。corotation homogeneous term `[Omega,delta P]` 在 Frobenius norm中是严格等距，只剩 `[delta Omega,P]` 能增加 `Z`。

**mechanics row.** 由 (40.20d) 与 `mu_Q`：

```text
D^+ X
 <= -33 X
    +(13/250) Y
    +(12/25) Z
    + affine_H(t).                              (40.20i)
```

其中：

```text
sqrt(12) w_A/9 <13/250
```

是 owner-resource 对三边 active force 的 operator bound；

```text
sqrt(12) w_A <12/25
```

是 traceless probe-tensor tangent 到三边 active force 的 bound。

**resource row.** environment-material compact kernel的 global gradient满足

```text
|grad w_env| <=32/25.
```

complete `K_{6,7}` env-material incidence在 (40.20h) 权重下的 norm 是 `sqrt(34)<35/6`。再用全可用 inventory `E_0=21/2`，position-dependent env-material transport贡献严格小于

```text
294/5 X.
```

wheel material diffusion用 `lambda_max(L_W7)=7` 与 chamber `g_A<1`，贡献严格小于

```text
34 X.
```

active work逐项微分；用

```text
w_A <21/160,
w_A/9 <7/480,
||x_dot||<7/10,
sqrt(2)<3/2,
1/r <501/500,
||J_mech|| <672+3/5
```

得到：

```text
position -> active-work resource <35 X,
resource -> active-work resource <13/250 Y,
probe     -> active-work resource <9/20 Z.
```

base-probe maintenance 对 owner `e` 的 homogeneous derivative是非正 diagonal，故上界中可丢弃。于是

```text
D^+ Y
 <=128 X
   +(13/250)Y
   +(9/20)Z
   +affine_H(t).                               (40.20j)
```

**objective probe row.** 记 `L_omega(x)` 为 owner local-spin 对 material velocity 的 linear map。regular wheel 上现有 exact `Q(sqrt3)` fixture给出

```text
||L_omega(0)||_2 <1,
||L_omega(0) A_x(0)||_2 <133.                 (40.20k)
```

在 `R_A=1/1024` chamber 中，三边 denominator 保持严格正；直接对 weighted least-squares coefficients作 rational mean-value bound：

```text
||L_omega(x)-L_omega(0)||_2 <1/25,
Lip(L_omega) <6.                               (40.20l)
```

cohesive Hessian相对 regular wheel 的 operator perturbation小于 `11`，因此其全 operator norm小于 `683`。再加 active position Jacobian `<3/5` 与 base velocity `<7/10`：

```text
||D_x omega_owner||_2
 <133
   +11
   +(1/25)683
   +(26/25)(3/5)
   +6(7/10)
 <177.                                         (40.20m)
```

同理：

```text
||D_Y omega_owner|| < (26/25)(13/250),
||D_Z omega_owner|| < (26/25)(12/25).          (40.20n)
```

对 rank-1 `P=p vv^T`，`p<=1/9`：

```text
||[delta Omega,P]||_F
 =sqrt(2) p |delta omega|
 <(283/1800)|delta omega|,
```

所以

```text
D^+ Z
 <=28 X
   +(9/1000)Y
   +(33/400)Z
   +affine_H(t).                               (40.20o)
```

#### 40.20.4 一个固定 rational supersolution 已严格给出 growth exponent `gamma=4/5<rho=1`

合并 (40.20i,j,o)，homogeneous comparison matrix固定为

```text
C_cmp =
[ -33      13/250    12/25  ]
[ 128      13/250     9/20  ]
[ 28        9/1000   33/400 ].                 (40.20p)
```

取**预先固定、无优化器依赖**的正 scale

```text
s=(3/2, 300, 70)^T.
```

逐行 exact rational arithmetic 得

```text
C_cmp s
 =(-3/10, 2391/10, 2019/40)^T,

(4/5)s-C_cmp s
 =(3/2, 9/10, 221/40)^T >0.                   (40.20q)
```

Metzler comparison theorem因此给出：所有 homogeneous actual Schur tangent 在 weighted max norm中至多按

```text
exp((4/5)t)
```

增长；固定 `Hhat_sum/Hhat_diff` affine forcing只增加同阶 convolution，不改变 exponent。

actual probe survival/death kernel仍是 canonical

```text
rho exp(-rho t),  rho=1.
```

故 weighted target tail统一含净因子

```text
exp(-t) exp((4/5)t)=exp(-t/5),                 (40.20r)
```

严格可积。§40.18 的 target只含 bounded base `q,D_P` 与 `delta q,delta D_P`；前者由 inventory/probe trace有界，后者分别被 `Y,Z` 控制，所以同一个 `exp(-t/5)` tail适用于 `M_00,M_01,M_10,M_11`。

判定：**actual finite-probe infinite-lifetime tail 的理论门已闭合：不需要全局 coordinate Jacobian，也不需要假设整个 nonlinear live system渐近稳定。固定 physical block norm 已严格证明 tangent growth exponent `<=4/5<rho=1`，所以寿命核留下 `1/5` 的指数净衰减。下一实现只剩 finite prefix 的 validated defect/tube + descriptor 全覆盖；tail 不再是未知项。**

### 40.21 boundary-owner reflection 把 actual descriptor proof domain exact 减半：`theta in [0,pi/2]`

§40.14 的 descriptor 原域是

```text
(u,theta) in [0,1] x [0,pi),
```

其中 `v~ -v`，所以 `theta` 本来就是 modulo `pi`。当前 actual m3+ Schur certificate 的 owner 预注册为 boundary `k=0`，其 radial axis 正是全局 x 轴。取 §37 已冻结的 x-axis reflection `K`。

对这一 owner：

```text
K owner = owner,
K vv^T(theta) K^T = vv^T(-theta),
K Hhat_sum  = Hhat_sum,
K Hhat_diff = Hhat_diff.                       (40.21a)
```

最后一行不是数值观察。`Hhat_sum` 的 boundary tensor是 `sigma_k I`；`Hhat_diff` 是 `sigma_k(nn^T-tt^T)`，而 reflection 同时执行 `k->-k` 与 tensor conjugation，所以两者都严格 reflection-even。

§40.12 已证明 actual live-probe physics、inventory debit、objective corotation、operating surplus、death sample 与 descriptor law 全部在同一 reflection 下 equivariant。owner-local readout

```text
ell_sum(G) =(G_xx+G_yy)/2,
ell_diff(G)=(G_xx-G_yy)/2
```

也都 reflection-even。因此 §40.18p 的四个 transformed Schur integrand逐点满足

```text
f_ab(u,theta)=f_ab(u,-theta),
a,b in {0,1}.                                  (40.21b)
```

又因 descriptor tensor只依赖 `vv^T`：

```text
f_ab(u,theta+pi)=f_ab(u,theta).                (40.21c)
```

合并 (40.21b-c)：

```text
f_ab(u,pi-theta)=f_ab(u,theta).                (40.21d)
```

所以 uniform orientation expectation可 exact 改写为

```text
(1/pi) integral_0^pi f(u,theta)dtheta
 =(2/pi) integral_0^(pi/2) f(u,theta)dtheta.   (40.21e)
```

`u` 没有对应对称性，仍必须完整覆盖 `[0,1]`；禁止进一步凭数值图形只取某个 amplitude 子区间。

这意味着 strict finite-prefix descriptor boxes 的完整 proof domain冻结为

```text
D_desc=[0,1] x [0,pi/2],                       (40.21f)
```

并在最终 descriptor quadrature 乘 orientation density `2/pi`。另一半 orientation 由 exact reflection identity恢复，不需要重复 interval propagation。

判定：**actual m3+ finite-prefix 只需严格覆盖 `[0,1]x[0,pi/2]`；这是 exact reflection quotient，不是抽样减负。后续任何 descriptor subdivision 必须覆盖整个该矩形且不得按结果删 box。**

### 40.22 actual finite probe 打破 D6 后的唯一 rigid tangent：全局转动单向受 non-rigid strain 驱动，tail 仍严格低于 `rho=1`

§40.20 的 `X` 是 non-rigid mechanical tangent。对 infinitesimal ideal probe 的 exact D6 sector，这已经覆盖决定性 `m=3+` tangent；但 actual finite owner-local probe 会暂时打破 D6。此时参数 tangent 仍不可能产生刚体**平移**，却可以通过有限 base deformation 产生一个小的全局刚体**转动**分量。若把这部分继续默认为 `X` 内部收缩，就会把 quotient strong monotonicity用到 rigid kernel 上，理论不完整。

下面把这唯一缺口显式加入 comparison；不改任何物理或 target。

#### 40.22.1 平移 tangent 永远严格为0

所有 cohesive/active mechanical force都由 material pair 的中心力组成，并逐 pair 反对称。因此对任意合法 live state：

```text
sum_i F_i(x,e,P)=0.                             (40.22a)
```

对任意 Schur direction求参数导数：

```text
sum_i delta F_i=0.                             (40.22b)
```

`Hhat_sum/Hhat_diff` 的初始 position tangent 都是 alternating boundary radial field，center-of-mass严格为0。因此 translation tangent从0出发且导数恒为0；无需新增平移 proof state。

#### 40.22.2 总内力矩恒等式给出 rigid rotation coefficient 的 exact ODE

把7个 material positions堆成 centered vector `x in R^14`，令 `J` 在每个二维 material block上都是90度旋转。中心力还给出逐时刻 exact torque identity：

```text
<F(x,e,P), J x>=0.                             (40.22c)
```

对当前 Schur tangent `delta x` 定义其 instantaneous rigid-rotation coefficient

```text
beta = <delta x,Jx>/||x||^2,

xi = delta x-beta Jx,
<xi,Jx>=0.                                     (40.22d)
```

这里 `xi` 就是 §40.20 的 non-rigid mechanical component。对 (40.22c) 求参数导数：

```text
<delta F,Jx>+<F,J delta x>=0.
```

利用 `J^T=-J`，可改写为

```text
<delta F,Jx>=<delta x,JF>.                     (40.22e)
```

令 `N=<delta x,Jx>`、`I=||x||^2`。则

```text
N'
 =<delta F,Jx>+<delta x,JF>
 =2<delta x,JF>,

I'=2<x,F>.
```

代入 `delta x=xi+beta Jx`、`N=beta I`，`beta<x,F>` 两项严格抵消，得到

```text
beta'
 = 2<xi,JF>/||x||^2.                           (40.22f)
```

所以 rigid rotation不是新的 autonomous instability：**没有 `beta -> beta` 项，也没有 resource/probe 直接驱动项；它只能由 non-rigid strain乘当前真实 base force单向驱动。**

§40.20 已有

```text
||x_dot||=||F|| <7/10,
d_Q<1/1024.
```

regular HEX7 centered radius满足 `||x_0||=sqrt(6)`。用 `sqrt(6)>12/5`：

```text
||x||^2
 >=(sqrt(6)-1/1024)^2
 >(12/5-1/1024)^2
 >23/4.                                        (40.22g)
```

因此从 (40.22f)：

```text
|beta'|
 <= [2(7/10)/(23/4)] ||xi||
 = (28/115) X.                                 (40.22h)
```

#### 40.22.3 quotient probe tangent 去掉同一个 global rotation 后，mechanical row不新增 `beta` feedback

actual live probe base `P` 非零。若只从 `delta x` 扣掉 `beta Jx`，却不同时从 probe tangent扣掉同一个 group tangent，会人为把 rigid rotation解释成 probe orientation change。

定义 quotient probe tangent

```text
zeta_P
 = delta P-beta[J,P].                          (40.22i)
```

base persistent `S=0`，所以 global group tangent在 persistent-structure coordinate上仍为0；`Hhat_sum/Hhat_diff` 的 causal structure tangent继续作为 §40.20 的 fixed affine forcing，不需要减 `beta[J,S]`。

内部 mechanical equations在 simultaneous

```text
x -> R x,
P -> R P R^T
```

下严格 rotationally equivariant。因此 `(beta Jx,beta[J,P])` 对 quotient mechanics只是纯 group tangent，不进入 `X` row。`X` 的 homogeneous comparison仍保持 (40.20i)：

```text
D^+X
 <=-33X+(13/250)Y+(12/25)Z+affine_H.          (40.22j)
```

其中现在 `Z=||zeta_P,dyn||_F`。

#### 40.22.4 `beta` 只通过 fixed environment geometry进入 resource row

material diffusion、active mechanics/work、maintenance 都在 simultaneous rigid rotation下不变。只有 material positions 相对**固定 environment nodes** 的几何发生变化，所以 `beta` 只额外进入 environment-material exchange。

§40.20 已严格给出该 exchange 的 position-to-resource operator bound `294/5`。又用

```text
||x|| <=sqrt(6)+1/1024 <2501/1000,
```

所以纯 rigid rotation position tangent满足

```text
||beta Jx||
 <(2501/1000)|beta|.
```

从而 resource row增加至多

```text
(294/5)(2501/1000)|beta|
 <148 |beta|.                                  (40.22k)
```

即

```text
D^+Y
 <=128X+(13/250)Y+(9/20)Z+148 B+affine_H,

B=|beta|.                                      (40.22l)
```

#### 40.22.5 quotient probe corotation只多一个 `-beta'[J,P]`；原 `Z_X<28` 仍有余量

base probe满足

```text
P'=[Omega,P],
```

参数 tangent满足

```text
delta P'=[delta Omega,P]+[Omega,delta P].
```

把 (40.22i) 求导。二维 rigid generator `J` 与 `Omega=omega J` commute；同时 global simultaneous rotation不改变 local-spin scalar，因此纯 `(beta Jx,beta[J,P])` 对 `delta omega` 的贡献严格为0。直接化简得

```text
zeta_P'
 =[Omega,zeta_P]
  +[delta Omega_quot,P]
  -beta'[J,P].                                 (40.22m)
```

第一项 Frobenius 等距。对 rank-1 `P=pvv^T`：

```text
||[J,P]||_F=sqrt(2)p
 <=sqrt(2)/9
 <283/1800.                                    (40.22n)
```

§40.20 machine certificate 给出的实际 `X -> Z` coefficient不是刚好28，而是

```text
3115547/112500
 =27.693751111... .
```

用 (40.22h,n)：新增项严格小于

```text
(283/1800)(28/115)
 =1981/51750.
```

两者相加：

```text
3115547/112500 +1981/51750
 =7972959/287500
 <28.                                           (40.22o)
```

所以 corrected quotient probe row仍可保持原来的简单 rational bound：

```text
D^+Z
 <=28X+(9/1000)Y+(33/400)Z+affine_H.          (40.22p)
```

#### 40.22.6 corrected 4-block comparison仍有固定 exponent `17/20<rho`

把 (40.22h,j,l,p) 合并，corrected homogeneous Metzler matrix为

```text
C_rot =
[ -33      13/250    12/25      0 ]
[ 128      13/250     9/20    148 ]
[ 28        9/1000   33/400     0 ]
[ 28/115       0         0       0 ].          (40.22q)
```

取固定正 scale

```text
s_rot=(1,257,42,31/100)^T.                    (40.22r)
```

exact rational multiplication：

```text
C_rot s_rot
 =(131/250,
   25768/125,
   16889/500,
   28/115)^T.
```

取

```text
gamma_rot=17/20,
```

逐行余量：

```text
gamma_rot s_rot-C_rot s_rot
 =(163/500,
   6153/500,
   961/500,
   921/46000)^T
 >0.                                           (40.22s)
```

所以 actual finite-probe Schur tangent 的**完整 mechanical tangent，包括 finite-probe 引出的 rigid rotation**，在 fixed weighted max norm中至多按

```text
exp((17/20)t)
```

增长。canonical probe survival仍是 `exp(-t)`，故 corrected net tail至少按

```text
exp[-(1-17/20)t]
 =exp(-3t/20)                                  (40.22t)
```

衰减，仍严格可积。

判定：**§40.20 的三块 tail comparison 必须由本节四块版本取代；旧 report 只能算“未含 rigid-rotation closure 的中间证据”，不得继续作为最终 tail PASSED receipt。corrected actual finite-probe tail 仍满足严格 `gamma_rot=17/20<rho=1`，因此理论路线不变，但最终 strict certificate 必须重新落盘这四块不等式。**

### 40.23 finite-prefix 与 quantitative tail 统一根修：传播 killed Schur tangent，而不是传播会增长后再乘寿命核的 tangent

§40.22 已证明 physical Schur tangent 的 homogeneous comparison exponent 至多

```text
gamma_rot = 17/20 < rho=1.
```

但“可积”本身还不是最终 `M_11` 的数值 tail certificate。若先传播可能按
`exp(17t/20)` 增长的 physical tangent，最后再乘 `exp(-t)`，finite-prefix interval
会无谓承受一个本来应被寿命核抵消的增长因子。正确的 proof coordinate 应把
canonical survival weight 从一开始就吸收到 tangent 中。

#### 40.23.1 killed tangent 是 exact state change，不是新动力学

令

```text
w(t)=exp(-t),
w_dot=-w,
w(0)=1.
```

对两条预注册 Schur direction `j in {sum,diff}`，把任意 physical tangent
`eta_j` 改写成

```text
eta_hat_j = w eta_j.                            (40.23a)
```

若 physical tangent 方程写成

```text
eta_dot = J(y) eta + R_H(y;H,delta a),
```

其中 `R_H` 收集 persistent direction 与 probe-amplitude direction 的线性 forcing，
则 exact differentiation 给

```text
eta_hat_dot
 = J(y) eta_hat
   + R_H(y; w H, w delta a)
   - eta_hat.                                  (40.23b)
```

所以现有 dual physical evaluator仍可原样给出第一、二项：只需把所有固定 tangent
input 同乘 `w`，然后在每个动态 tangent coordinate 上减去自身。没有除以 `w`，
也没有改变 live-probe base ODE。

同理：

```text
Hhat_sum(t)=w(t) Hhat_sum(0),

Hhat_diff_dot
 =[Omega,Hhat_diff]-Hhat_diff,                 (40.23c)

delta a_hat_sum=w delta a_sum,
delta a_hat_diff=0.
```

owner initial resource reference也只在 readout 中使用其 killed tangent
`w delta e_owner(0+)`；它不是新的动态库存。

由 §40.22 的 comparison，killed homogeneous block直接满足

```text
C_kill = C_rot-I,

C_kill s_rot
 <= -(3/20) s_rot.                             (40.23d)
```

因此 finite-prefix 与 infinite-tail 现在在同一个收缩 proof coordinate 中工作；
不再存在“prefix 传播增长量、tail 才把它乘死亡核”的表示断层。

#### 40.23.2 owner resource 用 exact difference coordinate，禁止重新丢掉 `q=e-e(0+)` 的相关性

§40.18.2 的

```text
q(t)=e_owner(t)-e_owner(0+)
```

在普通 interval subtraction 中若分别 enclosure 两项，会把同一个 descriptor debit
的相关性丢掉。strict prefix 因此不同时保存 `e_owner` 与 `q`。proof state直接用
`q` **替换** owner free-resource coordinate，并在 RHS evaluation 前 exact 重构

```text
e_owner=e_owner(0+;u)+q.                       (40.23e)
```

base 初值及两条 killed tangent 初值都严格有

```text
q(0)=0,
delta q_hat_sum(0)=0,
delta q_hat_diff(0)=0.                         (40.23f)
```

其 rate 由同一个 owner `e_dot` 读取；killed tangent rate再按 (40.23b) 减自身。
这只是 exact affine coordinate substitution，不新增 `q` 状态，也不重复积分 ledger。

#### 40.23.3 四个 Schur entries 直接作为 ODE accumulator；时间 quadrature 被完全消去

令 `Y_sum,Y_diff` 仍是 §40.18m 的两个 local sample readout，但其 dual tangent
coefficients现在由 killed tangent产生。于是线性性直接给

```text
(Y_sum)^sum = w D ell_sum(Y)[Hhat_sum],
(Y_sum)^diff= w D ell_sum(Y)[Hhat_diff],

(Y_diff)^sum = w D ell_diff(Y)[Hhat_sum],
(Y_diff)^diff= w D ell_diff(Y)[Hhat_diff].      (40.23g)
```

因此定义四个零初值 accumulator：

```text
A00_dot
 = (1/2)(Y_sum)^sum
   +(1/4)(-500/2943) w (Y_sum)^base,

A01_dot
 = (1/2)(Y_sum)^diff,

A10_dot
 = (1/2)(Y_diff)^sum
   +(1/4)(-500/2943) w (Y_diff)^base,

A11_dot
 = (1/2)(Y_diff)^diff.                         (40.23h)
```

对一个固定 descriptor，`A_ab(infinity)` 就是 §40.18p 的 `M_ab` contribution。
所以 finite-prefix 不再另做 trapezoid/Gauss time quadrature；validated ODE endpoint
本身就是 validated prefix integral。

#### 40.23.4 descriptor expectation 用完整 box mass，不用 Gauss quadrature

§40.21 已把 descriptor domain exact 化为

```text
D_desc=[0,1] x [0,pi/2].
```

取任意 proof-only integers

```text
N_u>=1,
N_theta=2^m>=2,
```

并完整覆盖为

```text
B_ij
 =[i/N_u,(i+1)/N_u]
  x[j*pi/(2N_theta),(j+1)*pi/(2N_theta)].      (40.23i)
```

由 uniform `u` 与 §40.21 的 reflection quotient，每个 box 的概率质量**exact**为

```text
mass(B_ij)=1/(N_u N_theta).                    (40.23j)
```

所以不存在 descriptor quadrature error。对每个 box 只需证明一个 response interval
`M_ab(B_ij)`，最终 expectation 是这些 interval 的 exact 等权 Minkowski sum。

为避免把 `pi` 带入可信算术，令 `phi=2 theta`。当 `N_theta=2^m` 时，端点
`cos(k pi/N_theta)` 可从 `cos(pi/2)=0` 反复使用

```text
cos(x/2)=sqrt((1+cos x)/2)
```

做 outward algebraic enclosure，再由

```text
c_(k+1)=2 c_1 c_k-c_(k-1)
```

生成全部端点；`sin(k pi/N_theta)` 由余角/对称性恢复。`cos(phi)` 在 `[0,pi]`
单调，`sin(phi)` 只需在 `pi/2` 两侧分别单调取端点。descriptor subdivision只能
收紧 proof arithmetic，不能按 response sign 删除 box。

#### 40.23.5 finite-prefix trust root 继续使用 §39.14/§39.17 moving first-exit；Jacobian 只做 action，不组装大矩阵

把 live base、两条 killed tangent、`Hhat_diff` killed corotation coordinates、
`w`、descriptor-static `u` 与四个 accumulators组成一个 autonomous extended state
`xi`。对一步 `[t_n,t_n+h]`，当前 enclosure写成

```text
xi_n in c+[-r,r].
```

取 dyadic predictor `v` enclosure 点值 `F(c)`，仍使用 §39.14 的

```text
p(theta)=c+theta h v,
B(R)=hull p(theta)+[-R,R].
```

最终可信条件仍只有

```text
R_i >= r_i+h sup_(xi in B(R)) |F_i(xi)-v_i|.  (40.23k)
```

候选 `R` 如何寻找不进入 trust root；只验最终 box 上的 outward inequality。

endpoint 也不需要显式构造约百维 Jacobian。给 scalar interval algebra再嵌一层
proof dual `epsilon`：其 value 是 tube interval，其 dual coefficient是任意输入 box。
同一个 canonical evaluator于是直接给两种 Jacobian action：

```text
D(Id+hF)(B)[-r,r]
  =(I+hJ(B))[-r,r],

DF(B)[F(B)]
  =J(B)F(B).                                   (40.23l)
```

因此 §39.14 的 contraction-aware endpoint radius可不组装 `J` 而直接写成

```text
r_plus
 <= rad( D(Id+hF)(B)[-r,r] )
    +h |F(c)-v|
    +(h^2/2)|DF(B)[F(B)]|
    +rounding.                                 (40.23m)
```

这保留 `I+hJ` 的稳定对角抵消；禁止退回 `r+h|J|R` 或 static-box Euler。
compact resource kernel与 cohesive compression/tension join只需要它们已证明的
`C^1` first derivative；嵌套 proof dual跨二阶 kink时使用对应一侧导数 convex hull，
不能假装全局 `C^2`。

#### 40.23.6 quantitative tail 必须带 prefactor，不能只写 exponent

令 killed block weighted max norm为

```text
V=max(X/1, Y/257, Z/42, B/(31/100)).
```

把 fixed `Hhat_sum/Hhat_diff` 与 probe-amplitude killed input 对 killed block 的统一
forcing weighted norm记为严格常数 `F_H w(t)`。由 (40.23d)：

```text
D^+ V <= -(3/20)V + F_H w.                    (40.23n)
```

所以任意 prefix endpoint `T` 后

```text
V(T+s)
 <=exp(-3s/20)
    [ V(T)+(20/17)F_H w(T) ].                 (40.23o)
```

若某个 accumulator integrand有严格线性 majorant

```text
|A_ab_dot| <= K_ab V + K_ab^w w,              (40.23p)
```

则 infinite tail显式满足

```text
|A_ab(infinity)-A_ab(T)|
 <=(20/3)K_ab[ V(T)+(20/17)F_H w(T) ]
   +K_ab^w w(T).                               (40.23q)
```

`F_H,K_ab,K_ab^w` 必须由 §40.20/§40.22 的同一 certified chamber与 §40.18m-n
outward 推出并落盘；它们是 proof constants，不得由 diagnostic trajectory拟合。
最终 strict report必须记录 (40.23q) 的实际数值 tail radius。只有 exponent 没有
prefactor的 report不能参与 `M` sign acceptance。

判定：**actual m3+ 最终 strict engine 冻结为：killed tangent + owner `q` replacement +
四 accumulator + exact descriptor-box mass + moving-predictor/nested-dual endpoint +
带 prefactor 的 quantitative tail。该表示同时根修 prefix stiffness、time quadrature、
descriptor quadrature与“tail 只有 exponent 没有数值半径”四个问题；实现不得退回
physical-growing tangent、独立 q、Gauss descriptor sampling 或 full Jacobian。**

### 40.24 mechanical first-exit 不能逐坐标重新支付 regular-wheel 负刚度：三块 exact semigroup split

§40.23 的 moving predictor 对一般坐标是正确的，但 actual live-probe proof state 里有三组
14维 mechanical coordinates：

```text
x          # live base material positions,
xhat_sum   # killed Hhat_sum position tangent,
xhat_diff  # killed Hhat_diff position tangent.
```

若对这42个坐标仍逐行用 (40.23k)，interval absolute value 会把 regular wheel 的稳定
`-O(10^2)` 刚度重新解释成正反馈；这与 §§35、40.15 已证明的 quotient contraction
相矛盾。该问题属于 proof representation，不是 physical stiffness failure。

#### 40.24.1 regular-wheel reference operator 是 exact negative-semidefinite block

令 `R_0` 仍为 §40.15 的12-edge unit-direction rigidity matrix。regular reference 上的
compression-side mechanical Jacobian严格为

```text
A_0 = -96 R_0^T R_0.                          (40.24a)
```

所以 `A_0` 是 real symmetric negative semidefinite，三个零方向恰是两个平移与一个
rigid rotation，并有全空间 semigroup bound

```text
||exp(A_0 t)||_2 <= 1.                         (40.24b)
```

对 killed tangent，§40.23 的 `-eta_hat` 与 mechanical block合并为

```text
A_k = A_0-I,

||exp(A_k t)||_2 <= exp(-t).                   (40.24c)
```

这两个不等式不需要 finite-amplitude trajectory留在 linear neighbourhood；`A_0` 只是
variation-of-constants 的固定 reference split。所有真正 nonlinear cohesive、active-force、
resource与corotation dependence都保留在 residual 中。

#### 40.24.2 canonical nonlinear RHS 只做 algebraic split，不改任何 force

以 regular reference position `X_*` 为原点，定义

```text
g_0(x,rest)
 := F_x(x,rest)-A_0(x-X_*).                   (40.24d)
```

对两条 killed Schur tangent定义

```text
g_sum
 := F_xhat_sum-A_k xhat_sum,

g_diff
 := F_xhat_diff-A_k xhat_diff.                (40.24e)
```

这里右侧 `F` 全部仍由 §40.23 的同一个 canonical dual evaluator读取；(40.24d-e)
只在 proof layer 做 exact subtraction。尤其 active probe force、finite-resource work、
cohesive tensile correction与 objective coupling没有被 linearized away。

#### 40.24.3 moving predictor 的 mechanical remainder 用一个 L2 ball，而不是14个独立 absolute rows

对任一上述 mechanical block记 reference operator为 `A_ref`，其中 base 取 `A_0`，
killed tangent取 `A_k`。当前 enclosure写成

```text
x_n in c_x+E_x,
||E_x||_2 <= r_x.
```

仍取 predictor

```text
p_x(s)=c_x+s v_x,
0<=s<=h.
```

令真实 remainder `e_x=x-p_x`。由 (40.24d-e)：

```text
e_xdot
 =A_ref e_x
  +A_ref[p_x-c_x]
  +g(x,rest)-g(c)
  +[F_x(c)-v_x].                               (40.24f)
```

假设 whole-step candidate box `B(R)` 已给 residual vector enclosure

```text
R_g(s)
 =A_ref[p_x(s)-c_x]
  +g(B(R))-g(c)
  +[F_x(c)-v_x].
```

则 variation-of-constants 与 (40.24b-c) 直接给可信 first-exit 条件

```text
base:
  R_x >= r_x+h sup_s ||R_g(s)||_2,

killed sum/diff:
  R_x >= r_x+h sup_s ||R_g(s)||_2.             (40.24g)
```

第二行刻意只用 `||exp(A_k t)||<=1` 的弱化形式来闭 whole-step tube；若要收紧 endpoint
才允许使用 `exp(-t)`。candidate box中每个 mechanical coordinate用 `[-R_x,R_x]`
包住同一个 L2 ball，安全但不会把 `A_ref e_x` 重新送进 absolute-value fixed point。

最终 trust root必须在最终 `B(R)` 上重新计算 `g(B(R))` 并逐块验证 (40.24g)；候选
`R_x` 的寻找方法仍不进入证据。

#### 40.24.4 endpoint radius 同样用 semigroup，不再对 mechanical rows调用 `(I+hJ)`

从 (40.24f) 得

```text
r_x^+
 <= r_x+h sup_s ||R_g(s)||_2                  (40.24h)
```

对 killed tangent可进一步严格收紧为

```text
r_x^+
 <= exp(-h) r_x
    +h sup_s ||R_g(s)||_2.                    (40.24i)
```

其中 `exp(-h)` 必须 outward enclosure。其余66个非机械 proof coordinates继续使用
§40.23 的 nested-dual `(I+hJ)` 与 `JF` endpoint formula；它们对 mechanical uncertainty
的依赖从同一个 final tube box读取。因此机械块不会再由 full Jacobian row absolute value
污染，但真实 position->resource / position->spin coupling完全保留。

该 split也解释了为什么逐坐标原型在 `h=1/64,1/128` 会把物理分母包到0、在
`h=1/256` 仍不能闭管：regular wheel 的 raw row-absolute scale约 `7.4e2`，而真实
semigroup是 nonexpansive/contractive。继续缩步长只是用计算量掩盖错误 proof norm。

判定：**actual m3+ finite-prefix 的 mechanical 42维必须按 (40.24a-i) 三块 semigroup
split传播；§40.23 的逐坐标 moving tube只保留给非机械 coordinates。禁止通过缩到
`h<<1/288` 来救逐坐标 stiffness。**

### 40.25 cohesive residual 必须在代数表达式树里显式二阶化；禁止 interval 后再做 `JF-A_0` 抵消

§40.24 把 regular-wheel 负刚度从 first-exit norm 中解析分离，但这还不足以保证 interval
实现紧。若先对完整 cohesive Jacobian做 interval enclosure，再在结果层减去 `A_0`，则
两个本应完全相关的 `O(delta x)` 项已经分别区间化；事后相减仍会留下假的一阶宽度。
因此 reference split 必须进入**每条 bond 的代数表达式本身**。

取一条 regular reference unit edge `(i,j)`，固定 reference unit vector

```text
n_0 = x_j^*-x_i^*,
||n_0||=1.
```

当前 edge vector写成

```text
dvec = n_0+z,
r    = ||dvec||,
n    = dvec/r,

alpha = n_0.z,
beta  = z.z,
d     = r-1.                                   (40.25a)
```

由

```text
r^2-1=2 alpha+beta=d(r+1)
```

得到**无消差**的 exact identity

```text
d=(2 alpha+beta)/(r+1).                        (40.25b)
```

再由

```text
n-n_0=(z-d n_0)/r,

d-alpha=(beta-alpha d)/(r+1),                 (40.25c)
```

严格得到

```text
d n-alpha n_0
 =d (z-d n_0)/r
  +[(beta-alpha d)/(r+1)] n_0.                (40.25d)
```

(40.25d) 右侧每一项都显式至少含两个 small factors：`d*z`、`d^2`、`beta` 或
`alpha*d`。因此它在 reference 上不仅 value 为0，一阶导数也严格为0；这一事实不再
依赖 interval engine 识别两个独立表达式之间的相关性。

在 §40.15 已证的 material chamber `r<5/4` 内，canonical cohesive pair force on endpoint
`i` 是

```text
f_coh
 =[96 d-384 (d_+)^2] n.                       (40.25e)
```

其 exact reference-linear part为

```text
f_lin=96 alpha n_0.                            (40.25f)
```

所以 strict evaluator必须按以下 algebraically identical 形式计算：

```text
f_coh
 =f_lin+f_rem,

f_rem
 =96 { d (z-d n_0)/r
       +[(beta-alpha d)/(r+1)] n_0 }
  -384 (d_+)^2 n.                              (40.25g)
```

对 endpoint `j` 仍取严格反号。把所有12条 `f_lin` 汇总，恰得到 §40.24 的

```text
A_0(X-X_*).
```

而 `f_rem` 的 interval width现在从表达式结构上就是二阶，不再含待数值抵消的
`96 d n-96 alpha n_0`。

这同一表达式必须同时用于 base、`Hhat_sum`、`Hhat_diff` dual coefficients。因为 dual
algebra对 (40.25g) 自动求一阶方向导数，killed tangent 的 residual会直接给

```text
D f_rem[eta_hat]
```

以及 active-force contribution；不允许先求 full cohesive tangent 再在 interval 结果层减
`A_0 eta_hat`。

注意这里没有做 Taylor truncation，也没有把 finite-amplitude cohesive law替换成 quadratic
model。(40.25b-g) 在整个 certified `r>0, r<5/4` chamber都是 exact algebraic identity；
唯一目的只是把已知 reference-linear semigroup与真实 nonlinear remainder在**可信算术之前**
分开。

判定：**§40.24 的 semigroup split 在 strict implementation 中必须由 (40.25g) 的
dependency-preserving bond expression实现。`JF-A_0` 的 post-interval subtraction只可做
identity diagnostic，不能进入最终 first-exit radius。**

### 40.26 objective corotation 也必须按 skew semigroup 传播；`D/O` 逐坐标 box 会制造不存在的增长

§40.25 消除了 mechanical stiffness 的伪宽度后，短前缀严格推进暴露出下一层纯表示问题：
最大 enclosure radius 来自 temporary probe 与 `Hhat_diff` 的 traceless tensor coordinates

```text
(D,O)=(T_xx-T_yy, 2T_xy),
```

而不是来自 resource 或 mechanics。原因是 canonical objective transport 对这两个坐标是
严格的平面旋转。

令

```text
J = [[0,-1],[1,0]].
```

对 local rigid spin `omega`，任意 frozen-amount traceless tensor满足

```text
v_dot = 2 omega J v.                           (40.26a)
```

所以对每一条真实 trajectory：

```text
d/dt ||v||_2^2 =0.                            (40.26b)
```

§40.23 的 killed tangent再多一个 survival derivative `-I`。因此若 `zeta` 是 probe
orientation 的 killed directional tangent，则

```text
zeta_dot
 =(2 omega J-I) zeta
  +2 delta_omega J v.                         (40.26c)
```

其中 `v` 是对应 temporary probe 的真实 base orientation。对 persistent `Hhat_diff`，
因为 D6 reference persistent structure为0，不存在 `delta_omega*S_base` forcing，所以

```text
eta_dot=(2 omega J-I) eta.                     (40.26d)
```

#### 40.26.1 每一步取 point spin reference；homogeneous semigroup 的2-norm完全已知

在一个 validated step 的 centre `c` 上，对每个 material取 centre spin point enclosure
`omega_c`，定义

```text
B_0 =2 omega_c J,
B_k =2 omega_c J-I.                            (40.26e)
```

因为 `J^T=-J`：

```text
||exp(B_0 t)||_2=1,
||exp(B_k t)||_2=exp(-t).                      (40.26f)
```

所以以下9个二维 proof blocks必须走 semigroup，而不是逐坐标 `(I+hJ)`：

```text
1. owner temporary-probe base (D_P,O_P),
2. owner probe killed Hhat_sum tangent,
3. owner probe killed Hhat_diff tangent,
4--9. 六个 boundary persistent Hhat_diff (D_k,O_k).
```

#### 40.26.2 residual 只包含真实 spin variation；constant rotation不得再次进入 absolute-value closure

对 probe base，令 `Delta omega=omega-omega_c`：

```text
g_P =2 Delta omega J v.                        (40.26g)
```

对 probe killed tangent：

```text
g_zeta
 =2 Delta omega J zeta
  +2 delta_omega J v.                         (40.26h)
```

对 persistent killed `Hhat_diff`：

```text
g_eta=2 Delta omega J eta.                     (40.26i)
```

这些 residual 必须在同一个 canonical dual evaluator中直接读取 `omega` / `delta_omega`；
不能先 intervalize (40.26a-d) 的完整 RHS 后再减 `B_0/B_k`，否则会重复 §40.25 已禁止的
相关性丢失。

whole-step first-exit 对每个2维 block只维护一个 Euclidean ball radius。base probe用

```text
R >= r+h sup ||B_0[p-c]+g(B)-g(c)+F(c)-v||_2, (40.26j)
```

killed blocks同式取 `B_k`。endpoint 对 killed blocks允许用

```text
r_plus
 <=exp(-h)r+h sup ||residual||_2,              (40.26k)
```

base probe则用 nonexpansive coefficient1。

#### 40.26.3 为什么这不是优化，而是正确 proof geometry

逐坐标 interval closure把

```text
D_dot=-2 omega O,
O_dot= 2 omega D
```

的反对称耦合当成两个正的 absolute-value feedback，因而可以在真实 `D^2+O^2` 恒定时
制造指数增长。短前缀诊断中 flat coordinates `85,86,88,89,90..101` 的 width正是以此
方式先放大，随后才反向污染 mechanical/local-spin denominator。

这与普通“换一个更小 timestep”无关；在任意固定小步长上长期累计都会重新支付同一个
假增长。只有把 `SO(2)` objective transport按其天然2-norm semigroup表示，proof norm才与
真实几何一致。

判定：**actual m3+ finite-prefix 中所有 objective `(D,O)` block必须按 (40.26e-k)
传播；constant spin的 skew part禁止进入 componentwise absolute-value first-exit。完成这一步后，
剩余 prefix width才可解释为真实 nonlinear/resource coupling。**

### 40.27 structured block 的 predictor 也必须沿 frozen semigroup；只改半径而中心仍走 Euler 会重复支付曲率

§§40.24、40.26 已把 mechanical stable block 与 objective skew block 从逐坐标误差传播中
移出，但若 predictor 中心仍统一取

```text
p(s)=c+s v,
v≈F(c),
```

则对任一已知 constant reference block

```text
y_dot=A y+g(y,rest)
```

其 remainder 方程仍含

```text
A[p(s)-c].
```

这会把 homogeneous flow 本身的圆弧/指数曲率重新作为 local defect 付一次。短前缀严格
尺度判别已经显示该项是高阶局部误差：`h` 每减半，objective persistent block 的第一步
半径约缩小 8 倍，而不是一阶缩小 2 倍。因此这不是 physical instability，而是 predictor
没有与已经选择的 proof semigroup 对齐。

#### 40.27.1 frozen-linear predictor

对每个 structured block，在 step centre `c` 取一个**严格可证明收缩的 point reference
operator** `Ahat`。objective block可直接取 dyadic `omega_c` 对应的 skew operator；mechanical
block由于正六边形 Cartesian 坐标含 `sqrt(3)`，禁止把其 outward algebraic enclosure 的中点
冒充 exact `A_0`。机械 reference 必须按下述 rational-Gram 方式构造：

```text
choose rational/dyadic edge directions nhat_e from certified reference boxes,
Rhat := rigidity matrix assembled from nhat_e,
Ahat_0 := -96 Rhat^T Rhat,
Ahat_k := Ahat_0-I,

objective base:         Bhat_0=2 omegahat_c J,
objective killed:       Bhat_k=2 omegahat_c J-I.
```

于是 `Ahat_0` 由 Gram 形式**精确**满足 `Ahat_0<=0`，`Ahat_k<=-I`；objective 的
`Bhat_0` 精确 skew、`Bhat_k+Bhat_k^T=-2I`。这些收缩性质不依赖浮点特征值。

真实 mechanical algebraic operator记为 `A_0`，已有 validated enclosure `IA_0`。定义

```text
E := A_0-Ahat_0 in IA_0-Ahat_0.              (40.27a0)
```

`E` 不是被忽略的 rounding error，而是 residual 的正式组成部分。base/killed mechanical
block的 operator mismatch相同，因为两边同时减 `I`。

令 `v` 为 centre RHS 的 point representative，并定义

```text
b_c := v-Ac.
```

structured predictor 不再是直线，而是唯一 frozen-linear solution

```text
p_dot=Ahat p+b_c,
p(0)=c.                                      (40.27a)
```

于是 `p_dot(0)=v`，并且对真实 `y=c+e`：

```text
e_dot
=Ahat e
 +[E(y-c)]                                  # mechanical only; objective mismatch
                                             # is already in Delta omega residual
 +[g(y,rest)-g(c)]
 +[F(c)-v].                                  (40.27b)
```

与 (40.24f)、(40.26j) 相比，reference `Ahat[p-c]` **完全消失**。最终 first-exit
residual只允许包含真实 operator mismatch `E(B-c)`、nonlinear/state-dependent variation
`g(B)-g(c)` 与 centre arithmetic defect `F(c)-v`；constant stable/skew reference flow
不得再次进入 interval absolute-value closure。

#### 40.27.2 endpoint 不需要黑箱矩阵指数

由 (40.27a)，`p'(0)=v` 且 `p''=A p'`，所以

```text
p(h)
=c+sum_{n=0}^infty A^n v h^(n+1)/(n+1)!.    (40.27c)
```

`Ahat`、`h`、`c`、`v` 在证明层全是 exact rational/dyadic 数。取有限阶 `N` 后，多项式部分
用精确有理运算；若

```text
r >= h ||Ahat||_infty,
r/(N+3)<1,
```

则每个 endpoint component 的绝对 Taylor tail 可由

```text
tail_N
<= h ||v||_infty
   * r^(N+1)/(N+2)!
   / [1-r/(N+3)]                            (40.27d)
```

统一 outward 包络。该尾项只属于证明算术，不改变 canonical dynamics。

#### 40.27.3 whole-step predictor hull

whole-step box仍需覆盖 `p([0,h])`。对这里四类 reference operator，semigroup 2-norm均
不扩张：

```text
||exp(Ahat_0 s)||_2 <=1,
||exp(Ahat_k s)||_2 <=exp(-s)<=1,
||exp(Bhat_0 s)||_2 =1,
||exp(Bhat_k s)||_2 =exp(-s)<=1.
```

又因 `p'(s)=exp(As)v`，故

```text
||p(s)-c-sv||_2
<= s^2 ||Ahat v||_2 /2
<= h^2 ||Ahat v||_2 /2.                     (40.27e)
```

因此 whole-step candidate box可由原 linear predictor hull 加上 (40.27e) 的同块 L2
curvature ball得到；这只是 enclosure，不把曲率送回 residual。

#### 40.27.4 trust root

最终 strict step 必须同时满足：

```text
1. structured predictor endpoint 由 (40.27c-d) outward 包络；
2. structured whole-step predictor hull覆盖 (40.27e)；
3. first-exit residual 使用 (40.27b)，mechanical 必须显式包含 `E(B-c)`，并禁止出现
   `Ahat[p-c]`；
4. mechanical / objective endpoint uncertainty仍分别使用 §§40.24/40.26 的 semigroup bound；
5. 非 structured coordinates 才继续使用 §40.23 的 generic moving-linear predictor。
```

判定：**对 actual m3+ strict finite prefix，mechanical 与 objective structured blocks 的
centre predictor 和 uncertainty propagator必须使用同一个 frozen reference semigroup。
“半径 semigroup、中心 Euler”只可作为诊断原型，不得进入最终证书。**

### 40.28 persistent `Hhat_diff` 不应作为12个实验室系 `(D,O)` 动态坐标传播：exact 半角相位消元

§40.26 已证明每个 boundary persistent killed tensor 的 traceless pair

```text
eta_i=(D_i,O_i)
```

严格满足

```text
eta_i_dot=(2 omega_i J-I) eta_i.              (40.28a)
```

该方程没有 `delta omega*S_base` forcing。令

```text
w(t)=exp(-t),
phi_i(t)=2 integral_0^t omega_i(s) ds,
phi_i(0)=0.
```

因为任意时刻的生成元都是同一个 `J` 的标量倍数，彼此严格 commute，所以 (40.28a)
不是只能做 norm bound，而是有 exact closed form：

```text
eta_i(t)=w(t) Rot(phi_i(t)) eta_i(0).          (40.28b)
```

因此 `||eta_i(t)||_2=w(t)||eta_i(0)||_2` 是 exact identity。把它继续当两个独立 interval
coordinates传播，会把纯 phase uncertainty错误扩成 radial-amplitude uncertainty；短前缀中
六个 persistent `(D,O)` 正是当前最大 width 来源。

#### 40.28.1 用 rational half-angle chart，完全取消动态三角函数

定义 chart `sigma_i in {0,1}` 与连续标量

```text
q_i = tan((phi_i-sigma_i*pi)/2).              (40.28c)
```

在 chart 固定的连续时间段，`sigma_i` 是常数，并由 `phi_i_dot=2 omega_i` 得 exact ODE

```text
q_i_dot=omega_i(1+q_i^2).                     (40.28d)
```

令 `eps_i=(-1)^sigma_i`，则不需要任何 `sin/cos` primitive：

```text
c_i = eps_i (1-q_i^2)/(1+q_i^2),
s_i = eps_i 2q_i/(1+q_i^2),                  (40.28e)

Rot(phi_i)=[[c_i,-s_i],[s_i,c_i]].
```

所以若初始 persistent pair 是 `eta_i^0=(D_i^0,O_i^0)`，canonical evaluator所需的
实验室系 tangent可 exact 重构为

```text
D_i=w(c_i D_i^0-s_i O_i^0),
O_i=w(s_i D_i^0+c_i O_i^0).                  (40.28f)
```

`D_i^0,O_i^0` 仍取 HEX7 algebraic reference 的 outward enclosure；没有把 `sqrt(3)`
有理化。`q_i,w` 可直接进入现有 DI/JI rational algebra，所以 nested `Jv` 会自动保留
同一个 phase variable 同时出现在 `D_i,O_i` 中的相关性。

#### 40.28.2 两 chart exact 切换，表示全局完整而不是假设相位永远小

当当前 chart坐标远离0而绝对值变大时，切到另一 chart：

```text
sigma_i^+ =1-sigma_i,
q_i^+     =-1/q_i.                            (40.28g)
```

这是 `tan(x-pi/2)=-cot x` 的 exact projective identity；(40.28e-f) 重构的 physical
tensor在切换前后完全相同。切换是 proof-coordinate canonicalization，不是 physical event、
不消耗时间、也不改变 ODE。实现固定采用如下 deterministic rule：

```text
keep chart while q_i box intersects [-1,1];
when the whole certified q_i box lies in [1,+inf) or (-inf,-1],
toggle sigma_i and replace the whole interval by outward -1/q_i. (40.28h)
```

若某一步 box 同时跨0又伸出 `[-1,1]`，该 candidate enclosure本身太宽，不能通过 chart
切换掩盖；必须收紧 proof arithmetic / time subdivision 后重新闭 first-exit。这样两-chart
表示对任意真实相位全局完整，同时不会把 over-enclosure 当成物理。

#### 40.28.3 proof state 降维与 first-exit

原 prefix state 中六个 `D_i` 与六个 `O_i` 共12个动态标量删除，替换成六个 `q_i`；
离散 `sigma_i` 只作为 exact chart metadata，不进入 ODE dimension。于是 continuous proof
state 从108维降到102维：

```text
84 fast/q dual coefficients
+6 owner-probe D/O dual coefficients
+6 persistent phase q_i
+1 survival w
+4 Schur accumulators
+1 descriptor u
=102.                                         (40.28i)
```

六个 phase row是普通 scalar nonlinear ODE (40.28d)，不再存在 skew 2x2 first-exit
block。其 whole-step enclosure与 endpoint可使用 §40.23 generic moving-predictor/Jv；
实验室系 persistent tensor只在调用 canonical physical RHS前由 (40.28e-f) 重构。

owner temporary probe的 base/sum/diff `(D,O)` 仍保留 §§40.26--40.27 的3个 skew
semigroup blocks，因为其 tangent方程含 `delta omega J v_base` forcing，不能用本节的
homogeneous phase消元。

判定：**最终 actual m3+ finite-prefix proof state 中禁止继续传播六个 persistent killed
`(D,O)` 实验室坐标；必须按 (40.28c-i) 用6个 half-angle phase坐标 exact 重构。该替换
同时保留 objective physics、survival amplitude和 phase correlation，并从根上删除纯旋转
造成的 radial interval width。**

### 40.29 endpoint 不能比已闭合的 first-exit tube 更宽：终点必须与 tube endpoint slice 取严格交

§40.23 的 first-exit 证明本身已经给出比“whole-step box”更强的逐时刻信息。对 generic
coordinate，令 `p_i(s)` 是该步 predictor，`e_i=x_i-p_i`。最终接受条件

```text
R_i >= r_i(0) + h sup_B |F_i-v_i|             (40.29a)
```

证明的是对整个 `s in [0,h]`：

```text
|e_i(s)| <= R_i.                              (40.29b)
```

因此在终点必有

```text
x_i(h) in p_i(h)+[-R_i,R_i].                 (40.29c)
```

同理，对 mechanical / objective structured block，§§40.24、40.26、40.27 的 L2
first-exit closure 给出

```text
||e_g(h)||_2 <= R_g,                          (40.29d)
```

从而每个 component 都严格属于 `p_j(h)+[-R_g,R_g]`。

现有 endpoint Taylor/Jv 或 semigroup-Duhamel 公式会给出另一份独立 enclosure `E_i`。
两份都包含同一个真实终点，所以最终可安全取

```text
I_i^+ := E_i intersect [p_i(h)-R_owner(i),
                         p_i(h)+R_owner(i)],  (40.29e)
```

其中 `R_owner(i)` 对 generic coordinate 是 `R_i`，对 structured coordinate 是对应
block radius `R_g`。若 predictor endpoint 本身是 outward interval `[pL,pU]`，tube slice
相应取

```text
[pL-R_owner, pU+R_owner].                     (40.29f)
```

该交集不是经验“clamp”，也不是补丁：它只是同时使用两个已经独立证明的 enclosure。
若两者交集为空，说明 proof implementation 至少有一处不一致，必须立即拒绝该步，禁止
取 hull 或继续传播。

#### 40.29.1 为什么这是 trust-root 必需而不是可选优化

若 first-exit tube 已证明整个轨迹都留在半径 `R` 内，而后处理 endpoint 却输出半径大于
该 endpoint slice 的盒子，虽然形式上仍可能是 enclosure，但它主动丢掉了已经证明的相关
信息，并会把虚假 width 送入下一步。连续多步后，这种“证明后再遗忘”会重新制造与
componentwise stiff/skew over-enclosure 相同的假增长。

所以 strict prefix 的状态传递必须满足：

```text
next_box subset endpoint_slice_of_certified_first_exit_tube. (40.29g)
```

判定：**所有 actual m3+ strict prefix endpoint 都必须执行 (40.29e-f)；空交集直接
REJECT。禁止让任何 endpoint 后处理比同一步已经闭合的 first-exit endpoint slice 更宽。**

### 40.30 owner temporary probe 的6个实验室系 `(D,O)` dual coordinates 也必须相位化：1个 base phase + 2个 killed phase tangent

§40.29 后剩余 finite-prefix width 已集中到 owner temporary probe 的 killed
`(D,O)` sum/diff tangent。其根因与 §40.28 相同：proof state 仍把一个共同旋转相位
展开成多个实验室 Cartesian coordinates，随后 interval box 会把纯 phase uncertainty
重新解释成 radial uncertainty。

owner probe 的 traceless pair记为

```text
eta=(D,O),
A=a u,
deltaA_sum=(delta a)u,
deltaA_diff=0.
```

descriptor 初始方向记为静态 proof parameters

```text
r0=(c0,s0)=(cos(2 theta),sin(2 theta)).
```

在一个 descriptor box 内 `c0,s0` 仍使用 §40.23.4 的 outward algebraic interval；
它们是 `dot c0=dot s0=0` 的静态 proof coordinates，不是新的 physics。

#### 40.30.1 base probe 只需要一个 objective phase

定义动态 objective phase `psi`：

```text
psi_dot=2 omega_owner,
psi(0)=0.
```

仍使用 §40.28 的 two-chart half-angle coordinate

```text
q_p=tan((psi-sigma_p*pi)/2),
q_p_dot=omega_owner(1+q_p^2).                 (40.30a)
```

由 `q_p,sigma_p` rationally 重构

```text
c=cos psi,
s=sin psi,

r=(r_D,r_O)
 =(c c0-s s0,
   s c0+c s0).                                (40.30b)
```

于是 live probe base exact 为

```text
D_base=A r_D,
O_base=A r_O.                                 (40.30c)
```

#### 40.30.2 killed sum/diff tangent 只需要两个 phase sensitivity scalars

令 physical phase 对两条 Schur direction 的 tangent 分别为
`delta psi_sum,delta psi_diff`，并吸收 survival kernel：

```text
chi_sum = w delta psi_sum,
chi_diff= w delta psi_diff.                   (40.30d)
```

由于 `psi_dot=2 omega_owner`，exact differentiation 给

```text
chi_sum_dot =2 omega_owner^sum-chi_sum,
chi_diff_dot=2 omega_owner^diff-chi_diff,      (40.30e)
```

其中 `omega_owner^sum/diff` 是同一个 killed-dual canonical evaluator 直接给出的
owner local-spin dual coefficient。没有新增 tangent dynamics。

令

```text
B=w (delta a)u.
```

则 killed probe tangent 的实验室系坐标不是动态变量，而由 `(q_p,chi_sum,chi_diff)`
exact 重构：

```text
D_sum = B r_D - A chi_sum r_O,
O_sum = B r_O + A chi_sum r_D,

D_diff=          - A chi_diff r_O,
O_diff=            A chi_diff r_D.            (40.30f)
```

这正是

```text
eta_hat_sum = w deltaA_sum Rot(psi)r0
              +A chi_sum J Rot(psi)r0,

eta_hat_diff= A chi_diff J Rot(psi)r0.
```

对 (40.30c,f) 直接求导，可逐项恢复 §40.26 的 base/sum/diff corotation ODE，
包括 `2 delta omega J eta_base` forcing；因此这里不是删除 forcing，而是把它放回真正的
phase tangent scalar 中。

#### 40.30.3 chart 切换

base phase `q_p` 使用与 §40.28 完全相同的 deterministic projective切换：

```text
sigma_p^+=1-sigma_p,
q_p^+=-1/q_p.                                 (40.30g)
```

`chi_sum,chi_diff` 是对 physical phase `psi` 的 killed sensitivity，与 chart 无关，
切换时保持不变。由 (40.30b) 的 `eps=(-1)^sigma_p` 规则，physical `(D,O)` 及其两条
tangent 在切换前后严格相同。

#### 40.30.4 strict proof state 再降维

旧 §40.28 state 中 owner probe 占6个动态 coordinates：

```text
D_base,D_sum,D_diff,O_base,O_sum,O_diff.
```

现在替换为

```text
q_p,chi_sum,chi_diff
```

并加入两个静态 descriptor coordinates `c0,s0`。因此 continuous proof state 从102维
降为101维：

```text
84 fast/q dual coefficients
+3 owner-probe phase coordinates
+6 persistent phase q_i
+1 survival w
+4 Schur accumulators
+3 static descriptor coordinates (u,c0,s0)
=101.                                         (40.30h)
```

这3个 owner-probe phase rows全部作为普通 scalar ODE 使用 §40.23/§40.29 generic
first-exit + endpoint intersection；旧的3个 2x2 owner-probe skew blocks从 strict
prefix engine 中完全删除。

判定：**最终 actual m3+ strict prefix 不再传播任何 owner-probe laboratory `(D,O)`
dual coordinate。必须按 (40.30a-h) 用 base half-angle phase + 两个 killed phase
sensitivity exact 重构；否则纯 objective rotation 仍会被 Cartesian interval box 伪造为
amplitude growth。**

### 40.31 `chi_sum,chi_diff` 的 `-chi` 是 exact contraction，禁止再经 generic absolute-value first-exit 支付

§40.30 把 owner probe 的实验室系旋转自由度降成三个标量后，短前缀立即暴露出新的
proof-coordinate问题：`chi_sum,chi_diff` 的真实方程是

```text
chi_j_dot=-chi_j+g_j(xi),
g_sum =2 omega_owner^sum,
g_diff=2 omega_owner^diff.                    (40.31a)
```

若把它们继续交给 §40.23 的 generic componentwise first-exit，则 box evaluation中的
`-chi_j` 会被 `abs(F-v)` 重新解释为增长。该宽度不是 physical instability，而是把一个
已知 scalar contraction丢进绝对值造成的表示错误。

因此对 `j in {sum,diff}` 固定 exact reference operator

```text
A_chi=[-1].                                   (40.31b)
```

一步 centre `c_j` 与 point predictor velocity `v_j` 定义

```text
b_j=v_j+c_j,
p_j_dot=-p_j+b_j,
p_j(0)=c_j.                                   (40.31c)
```

于是误差 `e_j=chi_j-p_j` 满足

```text
e_j_dot=-e_j
         +[g_j(xi)-g_j(c)]
         +[F_j(c)-v_j].                       (40.31d)
```

最终 first-exit residual必须直接对显式 `g_j=2 omega_owner^j` 做 nested Jacobian
action：

```text
rho_j
 >= sup_B |D g_j(B)[B-c] + F_j(c)-v_j|.       (40.31e)
```

禁止先 intervalize完整 `F_j=-chi_j+g_j` 再减 `-chi_j`；那会再次丢 dependency。

若当前 endpoint 初始半径为 `r_j`，whole-step first-exit可用

```text
R_j >= r_j+h rho_j,                           (40.31f)
```

而 endpoint 利用 contraction：

```text
r_j^+
 <= exp(-h) r_j + h rho_j.                   (40.31g)
```

predictor endpoint使用 §40.27 的 exact rational Taylor semigroup，whole-step predictor
hull同样用其 curvature enclosure；最终 endpoint仍必须与 §40.29 的 certified tube slice
取交。

注意：base half-angle phase `q_p` 没有 `-q_p` reference term，六个 persistent phase
`q_i` 也没有；它们继续走 generic scalar proof。只有 `chi_sum,chi_diff` 使用本节的
`A_chi=-1` stable block。

判定：**strict prefix 中 `chi_sum,chi_diff` 必须作为两个独立 1-D contraction semigroup
block传播；`-chi` 不得进入 componentwise absolute-value residual，而 `2 delta omega`
必须通过同一 canonical evaluator 的 nested `Jv` 完整付账。**

### 40.32 `chi` 不能与 killed mechanics 分开做 predictor：必须吸收 regular-wheel spin 的三角线性驱动

§40.31 去掉 `-chi` 的假增长后，短前缀仍显示 `chi` residual 远大于其自反馈。点值
Jacobian 分解给出：

```text
d(2 delta omega)/d chi = -0.00315,
D(2 delta omega)[Jx]   =  0.0063,
```

均不足以解释第一步约 `O(10^-3)` 的 `chi` width。真正的大项来自 regular-wheel
**快速稳定 mechanical tangent 经 local-spin readout 驱动 chi**。若 mechanical predictor
已经沿 `Ahat_k` semigroup 走，而 `chi` predictor却只沿 `-1` 走，则这条确定性的 stiff
三角驱动会被整个塞入 residual，等价于再次支付已知 linear flow。

#### 40.32.1 固定 rational spin-reference row

沿用 §40.27 的 rational Gram reference

```text
Ahat_0=-96 Rhat^T Rhat,
Ahat_k=Ahat_0-I.
```

对 owner material 的三条 incident regular-wheel edge，取同一 rational reference edge
direction `dhat_e`。定义一个固定 rational row `Lhat in Q^(1x14)`：

```text
Lhat z
 := (2/3) sum_(e=(i,j), owner in e)
      dhat_e^perp dot [(Ahat_0 z)_j-(Ahat_0 z)_i].   (40.32a)
```

这里 `2/3` 是“tensor phase rate = 2 omega”与 regular owner degree `3` 的组合。`Lhat`
只是 proof reference，不宣称等于真实 algebraic local-spin Jacobian；真实差额会在下述
explicit residual中完整付账。因此 `dhat_e` 可取 certified algebraic reference box 的
rational midpoint，而不会把 `sqrt(3)` 当成有理真值。

当前 frozen HEX7 reference 的该 row 在普通 double 打印下满足

```text
||Lhat||_2^2 ~= 70656.
```

这里**不能**写成 exact `70656`：`dhat_e` 是 algebraic `sqrt(3)` enclosure 的
rational midpoint，所以 `Lhat` 本身虽是 exact rational row，其 norm-square 也是一个
exact rational，但一般不恰好等于整数 `70656`。正式 proof 只能使用该 exact rational
值或其 outward bound；`70656` 只保留为尺度诊断，不进入任何等式证明。

#### 40.32.2 两个 killed direction 各自形成 15 维上三角 reference system

对 `j in {sum,diff}`，令 `xhat_j in R^14` 是对应 killed mechanical position tangent。
reference operator改为

```text
             [ Ahat_k   0 ]
Atri_j   :=  [             ].                 (40.32b)
             [ Lhat     -1]
```

centre predictor必须同时满足

```text
[p_x,p_chi]_dot
 =Atri_j [p_x,p_chi] + b_j,
[p_x,p_chi](0)=[c_x,c_chi],
[p_x,p_chi]'(0)=[v_x,v_chi].                 (40.32c)
```

所以 mechanical stiff transient 对 `chi` 的确定性驱动直接进入 predictor，而不是进入
interval residual。`Atri_j` 的全部 entries 都是 rational，可继续用 §40.27.2 的 exact
Taylor polynomial + outward tail生成 endpoint。

#### 40.32.3 whole-step predictor hull 不假设 15D operator 是 Euclidean contraction

`Atri_j` 虽然 eigenvalues 全在左半平面，但 off-diagonal `Lhat` 使其 Euclidean operator
norm不必小于1。因此禁止把 §40.27.3 的“semigroup 2-norm不扩张”直接套到整个15维块。

对任意 constant rational matrix `A`，由

```text
p(s)=c+sum_(n>=0) A^n v s^(n+1)/(n+1)!,
s in [0,h],                                  (40.32d)
```

逐 component 把 `s^(n+1)` enclosure 为 `[0,h^(n+1)]`，有限多项式部分 exact rational
求和，并用 §40.27d 在 `s<=h` 上同一个绝对 Taylor tail outward 扩张，即得到不依赖
contractivity 的 whole-step predictor hull。实现只需把该 general hull 用在 `chi`
component；mechanical 14D hull仍可保留 §40.27.3 的更紧 contraction bound。

#### 40.32.4 residual 必须同时减掉 `Lhat(B_x-c_x)`

写

```text
g_j(xi)=2 omega_owner^j(xi).
```

真实 `chi` error满足

```text
e_chi_dot
 =-e_chi +Lhat e_x+r_chi,                    (40.32e)
```

其中最终可信 residual只有

```text
r_chi
= [g_j(xi)-g_j(c)-Lhat(xhat_j-c_x)]
  +[F_chi(c)-v_chi].                          (40.32f)
```

其 interval实现必须直接计算

```text
Dg_j(B)[B-c]-Lhat(B_x-c_x)+F_chi(c)-v_chi.   (40.32g)
```

`Dg_j` 仍来自同一个 canonical evaluator 的 nested `Jv`。所以真实 local-spin Jacobian
与 `Lhat` 的全部 mismatch、finite-probe correction、resource coupling、phase coupling等
都保留在 (40.32g) 中；没有任何线性项被假定相等后丢弃。

#### 40.32.5 first-exit 与 endpoint 用三角 comparison，不假装整体 norm contraction

mechanical block已有严格

```text
||e_x(s)||_2 <= R_x,  s in [0,h].             (40.32h)
```

若 `rho_chi` 是 (40.32g) 的绝对上界，则由 (40.32e) 可用

```text
R_chi
 >= r_chi+h(||Lhat||_2 R_x+rho_chi)           (40.32i)
```

闭 whole-step first-exit。终点利用 scalar `-1` contraction：

```text
r_chi^+
 <= exp(-h) r_chi
    +h(||Lhat||_2 R_x+rho_chi).               (40.32j)
```

该 bound保守但严格；它只把**机械不确定性**通过 `Lhat` 送入 `chi`，而 mechanical
predictor 的大确定性 stiff transient已被 (40.32c) 解析吸收。最终仍与 §40.29 的
first-exit endpoint slice取交。

判定：**§40.31 的“独立 1D chi semigroup”只完成了负对角根修，但不是最终结构。
strict prefix 必须进一步使用本节的 `(xhat_sum,chi_sum)` / `(xhat_diff,chi_diff)` 三角
reference predictor，并按 (40.32g-j) 做 residual/first-exit；否则 regular-wheel 的稳定
mechanical-to-spin线性驱动仍会被错误地当成 nonlinear uncertainty。**

### 40.33 三角块还能 exact 共轭掉：最终 proof coordinate 必须用 material-relative killed probe phase

§40.32 已经定位真正根因，但其15维三角 predictor仍然不是最小表示。由于 local spin
本来就是**材料机械速度的线性读出**，`chi` 中的 stiff mechanical drive 可以通过一次
可逆 proof-coordinate change 代数消掉，而不需要把 mechanical uncertainty 再送进
`chi` comparison bound。

#### 40.33.1 把 frozen spin readout 本身记成一个 rational row

沿用 §40.32 的同一 owner 三条 incident edge 与同一 rational midpoint `dhat_e`，定义

```text
Chat v
 := (2/3) sum_(e=(i,j), owner in e)
      dhat_e^perp dot (v_j-v_i).                    (40.33a)
```

`Chat` 直接把14维**原始机械速度**读成 probe tensor phase rate `2 omega`。于是
§40.32 的 row 不是独立对象，而逐项 exact 满足

```text
Lhat = Chat Ahat_0.                                 (40.33b)
```

当前 frozen proof reference 已逐有理数验证

```text
Lhat - Chat(Ahat_0-I) - Chat == 0                  (40.33c)
```

14个坐标全部严格为0。该恒等式只用 rational midpoint proof reference，不把
algebraic HEX7 坐标冒充有理数。

#### 40.33.2 最终 killed phase 坐标是相对材料旋转，而不是 laboratory `chi`

对 `j in {sum,diff}`，令 `xhat_j` 是对应14维 killed mechanical position tangent，定义

```text
zeta_j = chi_j - Chat xhat_j.                       (40.33d)
```

这是固定、可逆、determinant=1 的三角线性换坐标：

```text
chi_j = zeta_j + Chat xhat_j.                       (40.33e)
```

因此它不删除任何物理自由度，也不改变 temporary probe tensor。`chi` 仍按 (40.33e)
重构后进入 §40.30f 的真实 laboratory `(D,O)`；`zeta` 只属于 strict proof state。

#### 40.33.3 对完整非线性 killed ODE，stiff coupling 也 exact 消失

记对应 killed mechanical position的真实方程为

```text
xhat_dot = vraw_hat - xhat,                         (40.33f)
```

其中 `vraw_hat` 是 survival-kill 之前、由同一 canonical mechanics 给出的原始机械
速度 tangent；`-xhat` 只来自 `w_dot=-w` 的 killed coordinate。§40.30 给

```text
chi_dot = -chi + g,
g = 2 delta omega_owner.                            (40.33g)
```

对 (40.33d) 直接求导，不作任何线性化假设：

```text
zeta_dot
 = chi_dot-Chat xhat_dot
 = -zeta + [g-Chat vraw_hat].                       (40.33h)
```

所以高刚度 `A_x`、killed `-I` 和它们造成的大确定性 transient 全部在代数层消失。
这里甚至不需要假定真实 mechanics 等于 `Ahat_0`。真实 nonlinear geometry、resource、
active force、finite-probe correction造成的所有差别只剩在唯一显式 residual

```text
r_rel = g - Chat vraw_hat.                          (40.33i)
```

若 geometry 恰为 frozen rational reference，则 canonical spin readout与 `Chat` 一致，
该 mechanical velocity coupling严格消失；在真实 algebraic/finite-amplitude box 中，
`r_rel` 正好测量真实 local-spin readout与 frozen proof readout的差，不能被删掉。

#### 40.33.4 strict residual 必须先形成 `g-Chat vraw` 再做 nested Jv

first-exit trust root 不能分别 intervalize `g` 与 `Chat vraw` 后相减。必须对同一个
lifted state 先构造显式表达式

```text
r_rel(B)=2 delta omega_owner(B)-Chat vraw_hat(B),
```

再取 dependency-preserving Jacobian action：

```text
rho_zeta
 >= sup_B |D r_rel(B)[B-c]
             + F_zeta(c)-v_zeta|.                  (40.33j)
```

`vraw_hat` 可由现有 killed mechanical rate exact 恢复：

```text
vraw_hat = xhat_dot + xhat.                         (40.33k)
```

所以不需要第二份 mechanics evaluator，也不需要从外部猜一个 velocity。

#### 40.33.5 predictor / first-exit 又退回真正的1维 contraction

在 `zeta` 坐标里 homogeneous reference 就是

```text
zeta_dot=-zeta.                                     (40.33l)
```

因此两个 killed relative phase 可以重新使用 §40.31 的 exact scalar `e^{-t}` semigroup：

```text
R_zeta >= r_zeta+h rho_zeta,

r_zeta^+
 <= exp(-h) r_zeta+h rho_zeta.                     (40.33m)
```

不再出现 §40.32i-j 的 `||Lhat|| R_x` 项，因为机械相关性已经保存在可逆坐标
`chi=zeta+Chat xhat` 中，而不是被丢进独立 product ball。state dimension仍为101；只是
flat 85/86 的语义从 laboratory killed phase `chi_sum/chi_diff` 改为
`zeta_sum/zeta_diff`。

#### 40.33.6 §40.32 的最终地位

§40.32 保留为“为什么 independent `chi` 是错误坐标”的中间推导，但其15维三角
predictor不再是最终实现要求。由 (40.33b-c) 可知那个三角 reference与

```text
diag(Ahat_k,-1)
```

exact 相似；继续在 `(xhat,chi)` product ball 中传播只会人为遗忘这条相关性。

判定：**最终 strict prefix 必须存储 material-relative killed probe phase `zeta`，按
(40.33e) exact 重构 physical `chi`，并按 (40.33h-k) 对 `g-Chat vraw` 做同表达式
nested-Jv enclosure。禁止实现 §40.32 的15维 product-ball作为最终方案。该变换只改
proof coordinates，不改 runtime physics、fixture、probe、credit、tau_p或任何 phenotype
参数。**

### 40.34 finite probe 使 local-spin connection 随 base geometry 变化：最终 reference 必须再吸收 `base x -> zeta` 的三角线性项

§40.33 消掉的是 killed mechanical tangent 自身的高刚度 `A_x -> delta omega`
耦合。短 strict prefix 随即给出一个不能忽略的新事实：当前 actual finite probe 让
**base mechanical state 本身真实运动**，所以 local rigid-spin readout不是一个固定 row。
这不是 §40.33 恒等式错误，而是 frozen `Chat` 只能代表 regular-wheel 点上的 connection。

#### 40.34.1 exact spin differential说明剩余项来自哪里

owner local spin写成

```text
omega(x,v)=N(x,v)/D(x),

N=sum_e W_e(x) d_e^perp dot v_e^rel,
D=sum_e W_e(x) ||d_e||^2.                         (40.34a)
```

对 killed Schur direction `(xhat,vhat)` 取一阶导：

```text
2 delta omega
 = C(x) vhat
   + [D_x C(x)[xhat]] v_base,                    (40.34b)
```

其中 `C(x)` 是当前几何下 raw mechanical velocity 到 probe tensor phase-rate `2omega`
的真实线性 readout。§40.33 的 `Chat` 恰好是 frozen regular reference 对 `C(x)` 的
rational proof representative。

因此

```text
r_rel
 = 2 delta omega-Chat vhat
 = [C(x)-Chat]vhat
   + [D_x C(x)[xhat]]v_base.                     (40.34c)
```

在 exact regular reference 上第一项的一阶 stiff coupling消失；但 actual finite probe
使 `v_base !=0`，所以第二项对**base position**仍然是一阶项。不能把它叫 nonlinear
small remainder后直接交给 absolute first-exit。

当前 frozen descriptor `u=1/2,theta=0` 的只读点 Jacobian已经确认这个结构：对
`r_rel` 的最大 base-position coefficient约为 `2.32`，而 §40.33 消掉后的 killed-position
剩余 coefficient 只有约 `1.75e-2`；旧 `96/192` stiff killed coupling 已经不存在。
这些小数只用于确认推导对象，不是 strict bound。

#### 40.34.2 每一步冻结唯一的 base-geometry coupling row

在 strict step 的 centre `c`，定义两个真实 Fréchet row

```text
B_sum(c)  = D_(x_base) r_rel,sum(c),
B_diff(c) = D_(x_base) r_rel,diff(c).             (40.34d)
```

proof 中不能把 interval Jacobian midpoint冒充真值。实际使用 rational rows
`Bhat_sum,Bhat_diff`，并同时保留 certified mismatch

```text
Delta B_j(B)=D_(x_base)r_rel,j(B)-Bhat_j.         (40.34e)
```

`Bhat` 只能由同一 canonical evaluator 的 nested-Jv / exact rational centre构造；它不
是新物理系数，也不能跨 step 被当作 phenotype。

#### 40.34.3 predictor 是一个16维下三角 affine semigroup，但 uncertainty 不必合成大球

把 base 14维 mechanical coordinate与两个 relative phase组成

```text
u_ref=(x_base,zeta_sum,zeta_diff).
```

step-local reference operator固定为

```text
A_rel = [ Ahat_0       0   0
          Bhat_sum    -1   0
          Bhat_diff    0  -1 ].                  (40.34f)
```

centre predictor仍用同一个 affine frozen-flow定义

```text
p_dot=A_rel[p-c]+F(c),
p(0)=c.                                           (40.34g)
```

所以 deterministic base motion通过 `Bhat_j` 直接进入 `zeta_j` predictor，不再被
当成 uncertainty。`A_rel` 只是 proof reference；真实 rate仍完全由 (40.33h) 的
canonical expression给出。

误差半径不需要把16个不同坐标粗暴合成一个 product-box norm。base mechanical error
继续使用 §40.27 的 `l2` 半径 `R_x`；两个 `zeta` 分别用 scalar半径。若 explicit
nonreference residual bounds为 `rho_x,rho_zeta,j`，则 whole-step first-exit可安全取

```text
R_x >= r_x+h rho_x,

R_zeta,j
 >= r_zeta,j
    +h[ ||Bhat_j||_2 R_x + rho_zeta,j ].          (40.34h)
```

endpoint可用同一 variation-of-constants（保守地以 `h` 上界卷积）：

```text
r_x^+ <= r_x+h rho_x,             # base Ahat_0 nonexpansive

r_zeta,j^+
 <= exp(-h)r_zeta,j
    +h[||Bhat_j||_2 R_x+rho_zeta,j].              (40.34i)
```

这里 `Bhat R_x` 支付的只是真实**base mechanical uncertainty**，不是 centre 的确定性
位移；后者已经由 (40.34g) predictor精确吸收。

#### 40.34.4 residual 必须先减 reference Jacobian action，不能再付一次 deterministic coupling

对 final candidate box `B`，relative-phase explicit residual定义为

```text
R_j(B)
 = r_rel,j(B)
   - Bhat_j [x_base(B)-x_base(c)].                 (40.34j)
```

strict nested-Jv只包

```text
rho_zeta,j
 >= sup_B |D R_j(B)[B-c]
             + F_zeta,j(c)-v_zeta,j|.             (40.34k)
```

也就是先在同一 dependency graph 中形成 `r_rel`，再减 `Bhat delta x_base`。禁止：

```text
intervalize r_rel;
intervalize Bhat delta x;
最后两个 interval 相减。
```

那会再次丢掉本节要保存的一阶相关性。

#### 40.34.5 这不是把 full Jacobian 偷装成新网络

`Bhat_j` 每一步只存在于 read-only validated integrator：

```text
runtime state不保存它；
生命动力学不读取它；
下一步会从新的 centre重新由同一公式构造；
它不能参与 structure credit、probe选择或 phenotype演化。
```

它与 §40.27 的 `Ahat_0` 同属“把已知稳定/三角线性项从 proof residual 中解析搬回
reference flow”的证明坐标技术，不改变被证明的 ODE。

判定：**§40.33 的 relative phase coordinate保留，但其独立1D predictor被本节
supersede。最终 strict step 必须用 (40.34f-g) 的 base-mechanics→relative-phase
step-local三角 predictor，并用 (40.34j-k) 的同表达式 residual。若这一步仍不能闭合，
只能继续分析剩余 canonical Jacobian结构，禁止回退到调 `h` 或物理参数救证书。**

### 40.35 `2 delta omega-Chat delta v` 必须在 velocity coefficient 层先合并：两个 interval 成品相减仍然会丢掉同一 force 的依赖关系

§40.34 实现后，第一 strict step 的 relative-phase residual 仍出现约 `O(1)` 的假宽度，
而同一点的 ordinary Jacobian coefficient 只有 `O(10^-2)`。把同一 certified box 的
Jacobian action按 proof coordinates拆开后，几乎全部假宽度都来自对应 killed
mechanical tangent；base geometry、resource、phase本身都小两个数量级以上。

进一步检查表明，仅仅让 `mechanical rate` 与 `local spin` 在**同一次函数调用**中计算
仍然不够。原因是 interval backend 在得到

```text
delta omega in [..],
delta v_q in [..]
```

以后，已经忘记二者来自同一批 pair forces。随后再做

```text
2 [delta omega] - Chat [delta v]
```

仍是两个成品 interval 的相减，无法恢复线性依赖消去。strict proof 必须把消去发生在
intervalize 之前的**解析 coefficient 层**。

#### 40.35.1 owner spin 的一阶导数按 velocity 与 geometry 两部分唯一分解

对 owner incident edges `e=(i,j)` 定义

```text
d_e = x_j-x_i,
v_e = v_j-v_i,
W_e = W(|d_e|),

N = sum_e W_e d_e^perp . v_e,
D = sum_e W_e |d_e|^2,
omega=N/D.                                          (40.35a)
```

对任意 killed direction `hat(.)`，把 `hat N` 中含 `hat v` 的项与纯 geometry 项分开：

```text
hat N
 = sum_e W_e d_e^perp . hat v_e
   + N_geom_hat,                                    (40.35b)

N_geom_hat
 = sum_e [
     hat W_e (d_e^perp . v_e)
     + W_e (hat d_e^perp . v_e)
   ],                                               (40.35c)

hat D
 = sum_e [
     hat W_e |d_e|^2
     +2 W_e d_e . hat d_e
   ].                                               (40.35d)
```

于是

```text
2 hat omega
 = sum_q C_q(x) hat v_q
   +(2/D) N_geom_hat
   -(2N/D^2) hat D,                                 (40.35e)
```

其中 `q` 跑14个 material velocity coordinates，而 `C_q(x)` 是把 owner incident
edge的 signed incidence coefficient 收集后得到的**当前几何真实 coefficient**：

```text
C_q(x)
 = (2/D) * coefficient of v_q in
   [sum_e W_e d_e^perp . v_e].                     (40.35f)
```

#### 40.35.2 relative phase 的合法 strict 表达式

§40.33 的 frozen proof row记为 `Chat_q`。将 (40.35e) 与 `Chat hat v` 合并，必须写成

```text
r_rel
 =2 hat omega-Chat hat v

 =sum_q [C_q(x)-Chat_q] hat v_q
  +(2/D) N_geom_hat
  -(2N/D^2) hat D.                                 (40.35g)
```

**关键要求：必须先形成 coefficient interval `[C_q(x)-Chat_q]`，再乘同一个
`hat v_q`。** 禁止先形成 `sum C_q hat v_q` 的 interval，再单独形成
`sum Chat_q hat v_q` 的 interval 后相减；后者又会把同一个 force tangent当成两个独立
变量。

在 frozen regular reference 上 `C_q=Chat_q`，所以全部高刚度 mechanical tangent
系数在乘 `hat v_q` 之前逐坐标 exact 消失。finite probe / finite geometry box下，
`C_q-Chat_q` 只支付真实 connection variation。剩余两项只含 base velocity与 geometry
tangent，是 §40.34 已识别的真实 curvature coupling。

#### 40.35.3 这仍是 canonical spin 的恒等改写，不是近似 local frame

(40.35g) 由 quotient rule 对 (40.35a) 逐项展开得到，对任何 `D>0` 的 owner
neighborhood都与 canonical rigid-fit spin derivative**代数恒等**。没有：

```text
冻结 denominator；
删除 W 的 geometry derivative；
删除 base velocity；
假设 cohesive branch；
修改 local-spin law。
```

所以实现验收必须先在 point / narrow interval 上逐项证明：

```text
direct_relative_spin(Hhat_sum)
 == 2 omega_sum-Chat v_sum,

direct_relative_spin(Hhat_diff)
 == 2 omega_diff-Chat v_diff.                      (40.35h)
```

只有这个 identity通过后，strict prefix才允许用 direct form (40.35g)。

#### 40.35.4 与 cohesive `r=r0` 分支问题的顺序

actual finite probe 的12条 material bonds在 `t=0+` 同时存在 compression、tension，
另有两条 first derivative为0，因此**不能**为了缩 interval width 先把所有 cohesive edge
统一锁到 compression branch。branch-specific enclosure若以后仍有必要，必须逐 edge从
真实 first-exit几何证明。

当前先完成 (40.35g) 的 coefficient-level dependency preservation。只有在这一步之后
relative-phase residual仍被 `positive_part` generalized derivative主导，才进入逐 edge
branch theorem；禁止把 branch选择当成修复 interval dependency loss 的替代品。

判定：**strict relative-phase residual 的唯一合法实现是 (40.35g) 的 coefficient-first
形式。共享一次 mechanics evaluator但随后相减两个 interval 成品仍然不够，必须淘汰。
该改写只保存 canonical algebraic dependency，不改变任何 runtime physics、proof step、
fixture或phenotype。**

### 40.36 mechanical first-exit 必须停在 C1/Lipschitz 层：用 canonical residual 的有限差，禁止为 tangent 场再制造二阶导

§40.25--§40.35 已经把 regular-wheel 的高刚度线性块、objective rotation 与
relative-spin dependency loss逐项解析剥离。此后对同一 `h=1/128, u=1/2, theta=0`
strict tube 的账本给出一个新的结构事实：12条 material bonds 的 certified base interval
全部跨过 `d=r-1=0`。因此不能合法地把这些边预先锁成 compression 或 tension branch。

更重要的是，剩余 mechanical width 并不是某一个 branch 或 active-force 项独占：第4步
对**同一 canonical residual**做只读有限差账本时，killed-diff 的原始三项量级为

```text
smooth cohesive      ~ 3.1944e-2,
tension correction   ~ 3.7284e-2,
active force          ~ 1.1696e-2,
```

而三项合并后的 direct residual bound约 `7.9995e-2`。所以继续围绕某一条 cohesive
branch做特殊处理会把证明对象拆错；真正需要修正的是 mechanical first-exit 所要求的
**正则性层级**。

#### 40.36.1 canonical cohesive force 在 `d=0` 是 C1；strict tangent 场只需要 Lipschitz，不需要 C2

当前 cohesive radial gradient 为

```text
q(d)=96 d - 384 p(d)^2,
p(d)=max(d,0).                                      (40.36a)
```

`p` 是全局 1-Lipschitz；`p^2` 是 C1，且

```text
(p^2)'(d)=2 p(d).                                  (40.36b)
```

因此 `q` 是 C1，而其一阶导

```text
q'(d)=96-768 p(d)                                  (40.36c)
```

是 Lipschitz。对 canonical mechanical force `F(x,...)` 而言，在 §40.15 已证的
正距离/正 denominator chamber 内，其余 `r,n,W,phi(e)` 运算均为光滑复合，所以
`F` 是 C1，Schur tangent vector field `DF(x) eta` 是局部 Lipschitz。

这已经足够保证 tangent ODE 与 first-exit enclosure。**没有任何一步要求 `DF` 再可微，
更不要求在 `d=0` 存在 classical `D^2F`。**

旧 nested-Jv 路线把已经是一阶 tangent 的 mechanical residual再 lift一次；当 box跨
`d=0` 时，只能给 `p'(d)` 塞入 `[0,1]` generalized slope。该 enclosure虽然安全，
但它证明的是一个本问题并不需要的“二阶导 surrogate”，并会系统性丢失 C1 join处的
有限差相关性。它不能继续作为最终 mechanical trust root。

#### 40.36.2 exact mechanical decomposition 与 predictor

对三个 mechanical proof blocks `g in {base,sum,diff}`，令

```text
Ahat_base = Ahat0,
Ahat_sum  = Ahat0-I,
Ahat_diff = Ahat0-I,                               (40.36d)
```

其中 `Ahat0=-96 Rhat^T Rhat` 是 §40.27 的 exact rational negative-semidefinite
reference，真实 algebraic linear operator 与它的差记为 `E=A0-Ahat0`，仍完整付账。

令 `G_g(Y)` 表示 §40.25 **同一 canonical pair evaluator** 在抽掉 reference-linear
mechanics（以及 killed block 的 `-I`）后返回的完整 residual coefficient；它同时包含：

```text
smooth cohesive geometry,
tension correction,
active force,
```

三者必须先在 canonical expression 内相加，不能分别取 norm 后再求和。

在一步起点 centre `C` 上取真实 centre rate `F_g(C)`。structured predictor定义为

```text
p_g'(t)=Ahat_g [p_g(t)-c_g] + v_g,
p_g(0)=c_g,                                        (40.36e)
```

其中 `v_g` 是 `F_g(C)` 的 fixed-dyadic point enclosure centre，rounding defect
`F_g(C)-v_g` 单独保留。§40.27 的向量 Taylor/semigroup 算法已经严格包住 (40.36e)，
无需修改。

#### 40.36.3 first-exit residual 的唯一合法对象是 `G(B)-G(C)`

设 candidate whole-step tube为 `B`，误差 `z_g=x_g-p_g`。由 canonical decomposition
逐项相减，得到 exact identity

```text
z_g'
= Ahat_g z_g
  + [G_g(Y)-G_g(C)]
  + E [x_g-c_g]
  + [F_g(C)-v_g].                                  (40.36f)
```

因此 strict residual set必须直接定义为

```text
R_g(B;C)
= hull( G_g(B)-G_g(C) )
  + E (B_g-c_g)
  + [F_g(C)-v_g].                                  (40.36g)
```

这里 `G_g(B)` 与 `G_g(C)` 必须调用**同一个 canonical residual expression**；
`G_g(C)` 是 point/narrow centre expression。`G_g(B)-G_g(C)` 是普通 range finite
difference，不需要对 `G_g` 求 Jacobian，也不需要选择 `d` 的符号。

注意 (40.36g) 不是“用粗 range 代替导数”的经验技巧，而是 (40.36f) 中真正出现的
exact quantity。只要 interval evaluation 覆盖 `G_g(B)`，它就直接覆盖 first-exit
所需的全部 residual；C1/Lipschitz 只用于保证 ODE正则性，而不是构造一个并不存在的
二阶 smooth certificate。

#### 40.36.4 semigroup first-exit 不等式

由 `Ahat0=-96 Rhat^T Rhat <= 0`，

```text
||exp(Ahat0 t)||_2 <= 1,                            (40.36h)
||exp((Ahat0-I)t)||_2 <= exp(-t).                  (40.36i)
```

若在 candidate tube上

```text
sup ||R_base||_2 <= rho_base,
sup ||R_sum ||_2 <= rho_sum,
sup ||R_diff||_2 <= rho_diff,                      (40.36j)
```

则 variation of constants直接给出，对 `0<=t<=h`：

```text
||z_base(t)||_2
 <= r_base,0 + t rho_base,                         (40.36k)

||z_killed(t)||_2
 <= exp(-t) r_killed,0
    +(1-exp(-t)) rho_killed.                       (40.36l)
```

所以 whole-step first-exit closure可使用右侧在 `[0,h]` 的严格上界；endpoint则直接用
`t=h`。若实现为了统一维度使用更松的 `r0+h rho`，它仍然安全，但最终证书优先使用
(40.36l) 的真实 contraction integral，禁止把 `-I` 再当 absolute growth付账。

一旦 (40.36k,l) 在最终 candidate box上重算仍闭合，mechanical step即被严格证明。
这里完全不需要 `DG(B)`、`D^2F`、branch lock 或 finite-difference sampling。

#### 40.36.5 与当前只读账本的关系

现有诊断已经显示，在第4步同一 certified box上：

```text
nested-Jv mechanical residual:
  [1.7768e-3, 1.4261e-1, 1.4988e-1],

direct canonical finite difference:
  [7.0844e-4, 7.4377e-2, 7.9995e-2].              (40.36m)
```

该数值**不是最终 certificate**，也不能仅凭变窄就宣布新方法正确；它只验证了上述
正则性分析确实击中了当前 over-enclosure 来源。最终可信根必须由 (40.36f--l) 本身
建立，并在每一步对最终 tube重算 direct residual。

#### 40.36.6 硬门

从本节起，actual m3+ strict prefix 的 mechanical block有以下强制规则：

```text
1. 保留 §40.25 exact A0 z + residual 分解；
2. 保留 §40.27 rational stable semigroup与 A0-Ahat0 全额误差；
3. mechanical first-exit residual只允许用 canonical G(B)-G(C)；
4. 禁止在跨 d=0 的 tube上用 nested-Jv/generalized second derivative
   作为 mechanical closure；
5. 禁止为缩宽度预选 compression/tension branch；
6. smooth/tension/active 三账本只用于诊断，最终 enclosure必须回到它们相加后的
   canonical residual expression，保存项间相关性。
```

判定：**当前 mechanical 瓶颈不是新 physics、不代表 finite-amplitude theory失败，
而是 proof engine把 C1 tangent field错误提升到了不需要的二阶正则性问题。下一唯一
合法实现对象是 (40.36g) 的 whole-residual finite-difference first-exit；该步骤通过前，
不得进入 descriptor cover、长前缀、morphology、division 或 training。**

### 40.37 mechanical certificate 不能在步间把 L2 球退化成坐标盒：structured uncertainty 必须成为 proof state 的一等对象

在实现 §40.36 前继续审查当前4步 width ledger，发现一个比 cohesive finite-difference
更上游的确定性表示错误。§40.24 的 mechanical semigroup 从一开始证明的是14维
Euclidean uncertainty ball：

```text
||x_g-c_g||_2 <= r_g,
g in {base,sum,diff}.                              (40.37a)
```

但当前一步结束后，为了把结果塞回 `ActualM3PrefixState`，实现把同一个 scalar
`r_g` 写到该 block 的每一个坐标 interval：

```text
x_{g,k} in [c_{g,k}-r_g, c_{g,k}+r_g],
k=1,...,14.                                        (40.37b)
```

(40.37b) 作为 nonlinear RHS 的 axis-aligned 外包络是安全的，因为
`||z||_infinity<=||z||_2`。错误发生在下一步：旧实现从这14个 coordinate radii重新定义

```text
r_g,next_input
 = sqrt(sum_k radius_{g,k}^2).                     (40.37c)
```

若每个坐标都继承同一个 `r_g`，则即使没有任何真实动力学误差：

```text
r_g,next_input <=? sqrt(14) r_g.                  (40.37d)
```

这不是 conservative dynamics bound，而是把同一个球信息丢掉以后把14个本来相关的
坐标假装成可以同时独立取极值。每步重复一次就制造 `sqrt(14)^n` 的伪增长。

当前 short-prefix 数字逐项验证了这个身份，而不是经验猜测：第一步 killed-diff
mechanical endpoint ball约为

```text
r_1 = 6.3336e-5.
```

单纯做 (40.37c) 已给

```text
sqrt(14) r_1 ~= 2.37e-4,
```

它正是第二步 `~2.8e-4` 输入尺度的主体；随后

```text
2.83e-4 -> ~1.06e-3 -> ~4.35e-3
```

继续由同一个 `sqrt(14)` 重包装主导。故第4步曾观察到的 `~5.49e-3` 不能再解释成
physical mechanical uncertainty；其中大部分是 proof representation 自己制造的。

#### 40.37.1 strict proof state 必须同时保存 box 与 structured ball

从本节起，一个 mechanical proof block 的可信状态不是单纯14个 interval，而是

```text
(c_g, B_g, r_g),                                   (40.37e)
```

满足

```text
x_g true in B_g,
||x_g true-c_g||_2 <= r_g.                        (40.37f)
```

其中：

```text
c_g : dyadic proof centre vector；
B_g : axis-aligned interval box，只供 nonlinear/outward expression evaluation；
r_g : semigroup 传播的 authoritative Euclidean-ball radius。
```

`B_g` 与 ball 是同一个真值集合的两个同时成立的外包络。实现允许用

```text
B_g subseteq c_g + [-r_g,r_g]^14
```

或再与其他独立 endpoint box取交来缩紧 nonlinear evaluation；但**绝不允许从 `B_g`
的14个 coordinate widths反推出新的 `r_g`**。那会把 correlation certificate不可逆地
丢掉。

#### 40.37.2 一步 semigroup 后只传播一个 ball radius

在 §40.36 的 direct residual bound `rho_g` 下，若段首 authoritative radius为
`r_g^0`，则误差 ball 直接由 variation of constants传播：

```text
base:
r_base(h) <= r_base^0 + h rho_base,                (40.37g)

killed:
r_killed(h)
 <= exp(-h) r_killed^0
    +(1-exp(-h)) rho_killed.                       (40.37h)
```

whole-step tube同理取 `0<=t<=h` 上右式最大值。这个 scalar radius就是下一步的
`r_g^0`；中间**没有** `ball -> box -> sqrt(sum box radii^2)`。

#### 40.37.3 proof centre 的数值包络只按向量范数结算一次

structured predictor 的真 endpoint可能由 Taylor/outward arithmetic 给出一个小 interval
vector `P_g`。若选 dyadic centre `chat_g`，定义每坐标 centre uncertainty

```text
epsilon_k = sup |P_{g,k}-chat_{g,k}|.
```

则只能一次性加入

```text
epsilon_c,g = sqrt(sum_k epsilon_k^2),             (40.37i)

r_g,new = r_g,dynamics + epsilon_c,g.              (40.37j)
```

随后 coordinate box可安全写成 `chat_k +/- r_g,new` 供下一步 interval RHS 使用；
但下一步 authoritative radius仍是 (40.37j)，不能再乘 `sqrt(14)`。

若另一个独立 endpoint enclosure与该 box相交，intersection只缩小 `B_g`；除非另有
严格几何定理把 intersection转换成更小 Euclidean ball，否则 `r_g` 保持不变。禁止
从“box看起来更窄”擅自缩 ball，也禁止反方向从 box重新放大 ball。

#### 40.37.4 checkpoint / resume 必须无损保存 structured certificate

因此 strict prefix 的 Markov proof state至少必须保存：

```text
physical/proof interval coordinates,
三个 mechanical proof centres,
三个 mechanical L2 radii,
其余 scalar structured radii / chart metadata,
accumulators / descriptor proof coordinates.       (40.37k)
```

resume 若只保存 coordinate intervals而丢掉 `r_g`，就不能声称与 uninterrupted proof
等价；因为下一步若用 (40.37c) 重建，会重新制造 `sqrt(14)` 假半径。

#### 40.37.5 与 §40.36 的顺序

§40.36 解决的是“residual 应该证明 `G(B)-G(C)`，而不是 tangent field 的伪二阶导”；
§40.37 解决的是“即使 residual完全正确，也不能在步间丢掉 stable semigroup 已证明的
球相关性”。两条缺一不可，但顺序上 §40.37 更上游：

```text
先让 structured L2 certificate 跨步不丢；
再用 §40.36 direct finite-difference residual闭合每一步；
最后才看真正 remaining width 是否需要进一步理论。
```

判定：**当前4步 killed-mechanical blow-up 的主要来源已经解析定位为 proof-state
geometry loss，而不是 physical instability。最终 strict engine 必须升级为
box + L2-ball 的联合 structured proof state；禁止继续从 coordinate box重建 mechanical
L2 radius。完成该根修前，不再围绕 cohesive branch、步长或物理参数做任何收紧。**

### 40.38 §§40.36--40.37 implementation acceptance：mechanical strict prefix 的两条上游伪宽度已关闭

§§40.36--40.37 已按原定数学对象落到 `brain3/validated_actual_m3.py`，且没有修改
canonical physics、probe amplitude、lifetime、gain、source、step size 或任何 phenotype。
实现新增 `ActualM3PrefixProofState`，同时保存101维 interval state、三组14维 mechanical
proof centre 与三条 authoritative L2 radius；`actual_m3_prefix_step` 只传播这三条 L2
certificate，不再从 coordinate boxes重建。

#### 40.38.1 canonical identity 未被 proof-coordinate 重构改变

重构后 `tools/a124_hex7_actual_m3_dual_evaluator_acceptance.py` 仍为 `PASSED`；主要
implementation identity residual保持原机器舍入量级：

```text
fast base             <=1.8461e-14,
fast Hhat_sum         <=3.4855e-15,
fast Hhat_diff        <=6.9091e-16,
persistent diff D/O   <=1.0658e-14,
owner probe D/O rates =0 exact mismatch.          (40.38a)
```

该 receipt 仍只证明 runtime/canonical formula identity，不参与 Schur sign acceptance。

#### 40.38.2 §40.37 的 `sqrt(14)` geometry-loss 被逐项复现并消除

初始 strict proof state 的三条 mechanical L2 radius只有 algebraic geometry outward
rounding：

```text
[6.46235e-27, 1.02179e-26, 1.02179e-26].          (40.38b)
```

第一步旧 nested residual下，新的 authoritative endpoint balls为

```text
base  =2.3046416721e-6,
sum   =6.5610858050e-5,
diff  =6.3064976489e-5.                           (40.38c)
```

若把**同一个安全 coordinate box**按旧算法重新做
`sqrt(sum_k radius_k^2)`，则得到

```text
base  =8.6231799368e-6,
sum   =2.4549642198e-4,
diff  =2.3597055523e-4,                           (40.38d)
```

三项比值逐项等于

```text
3.7416573867739413 = sqrt(14).                    (40.38e)
```

因此 §40.37 所定位的步间伪膨胀不是经验解释，而是被 implementation accounting
逐项复现的确定性 identity。新 proof state从第一步以后不再执行该逆变换。

保留旧 nested residual、只隔离 §40.37 后，同一预注册
`u=1/2, theta=0, h=1/128` 四步 killed-diff authoritative radius为

```text
6.30650e-5 -> 1.02447e-4 -> 1.42001e-4 -> 1.84362e-4, (40.38f)
```

而旧 box-reconstruction 路线第4步曾到约 `5.49e-3`。所以该旧值不再允许解释为
physical uncertainty。

#### 40.38.3 §40.36 direct C1 finite-difference trust root 已替换 nested second-derivative surrogate

随后只把 mechanical trust root从旧 nested-Jv residual替换为 (40.36g) 的

```text
G(B)-G(C) + (A0-Ahat0)(B-c) + [F(C)-v].           (40.38g)
```

同一四步 strict first-exit全部闭合，tube candidate fixed-point iterations依次为

```text
5, 3, 3, 2.                                      (40.38h)
```

三条 mechanical endpoint L2 radii变为

```text
step 1: [8.95349e-7, 4.93796e-5, 5.26714e-5]
step 2: [9.82958e-7, 7.90945e-5, 9.15350e-5]
step 3: [1.06361e-6, 1.07690e-4, 1.30140e-4]
step 4: [1.14522e-6, 1.35887e-4, 1.69052e-4].     (40.38i)
```

第4步 direct residual norms仅为

```text
[1.04462e-5, 3.72908e-3, 5.13030e-3],            (40.38j)
```

且没有旧的 `~1.5e-1` nested surrogate爆宽。最大101维 endpoint coordinate radius在
四步后仍约 `8.97e-4`，没有 mechanical denominator chamber失效。

这些数字是**proof-engine acceptance**，不是最终 Schur sign certificate；它们只关闭两条
已经解析证明的 representation/root-arithmetic错误。descriptor expectation、完整 finite
prefix 与 quantitative infinite tail仍未完成。

#### 40.38.4 下一唯一子门

现有 `reports/a124_hex7_actual_m3_tail_comparison_certificate.json` 已严格证明 corrected
physical tangent exponent `gamma=17/20<rho=1`，即 killed tail净衰减至少 `3/20`；但它
只给 exponent，没有 §40.23q 所要求的 `F_H,K_ab,K_ab^w` 数值 prefactor。因此当前
禁止直接照 diagnostic 的 `T=8` 跑长前缀。必须先由同一 certified live chamber与
§40.18 exact accumulator readout推导 quantitative tail radius；只有 tail radius与 prefix
endpoint共同给出 strict stopping condition后，prefix horizon才有证明意义。

判定：**mechanical prefix表示门已关闭；当前唯一理论/证书缺口前移为 quantitative
actual finite-probe Schur tail prefactor。该常数未证前，不跑长 prefix、不做 descriptor
cover、更不进入 morphology/division/training。**

### 40.39 quantitative tail 不应再压成单一 `V`：对 corrected 4-block comparison 直接做 exact positive resolvent

§40.23q 的 scalar `V` 形式是正确的充分条件，但它会先用

```text
V=max(X,Y/257,Z/42,B/(31/100))
```

把四个物理块混成一个最坏尺度，再把 accumulator readout 乘回这个最坏尺度。对
`ell_diff` 来说这会把本来只作用于 `Y/Z/B` 的读出人为放大，得到虽严格但几乎不可用
的 tail prefactor。这个问题属于证明表示，不是 physical tail 变慢。

corrected §40.22 已经给出更强的对象：令

```text
z=(X,Y,Z,B)^T >=0,

C_rot =
[ -33      13/250    12/25      0 ]
[ 128      13/250     9/20    148 ]
[ 28        9/1000   33/400     0 ]
[ 28/115       0         0      0 ],

A_tail := C_rot-I.                              (40.39a)
```

§40.22s 已严格证明 `s_rot>0` 且

```text
A_tail s_rot <= -(3/20)s_rot <0.
```

因此 `A_tail` 是 Hurwitz Metzler matrix，`-A_tail` 是 nonsingular M-matrix，故

```text
R_tail:=(-A_tail)^-1 >=0                       (40.39b)
```

逐 entry 成立。最终 quantitative tail 应直接在这个4-block positive system上积分；
不再经过 scalar `V`。

#### 40.39.1 fixed Schur forcing 的 blockwise strict majorant

两条预注册方向都只含 killed persistent structure forcing；`Hhat_sum` 另外含
`delta a=-2000/238383` 的 killed probe-amplitude forcing。以下统一 majorant 同时覆盖
`sum/diff`。

**mechanical row.** 六个 boundary persistent tensors均满足 operator norm `<=1`。12条
wheel edges中6条 spoke至多收到一个 endpoint structure coefficient，6条 ring edge至多
收到两个。用 `w_A<21/160`、wheel incidence `||D||_2=sqrt(7)`：

```text
||f_X,persistent||
 <=w_A sqrt(6+24)sqrt(7)
 =w_A sqrt(210)
 <(21/160)15
 =63/32.
```

owner probe-amplitude forcing只作用于三条 incident edges。用 star incidence norm `2`、
`sqrt(3)<7/4`：

```text
||f_X,amp||
 <2(7/4)(21/160)(2000/238383)
 =1225/317844.
```

所以

```text
f_X <5015843/2542752 <2.                      (40.39c)
```

**resource row.** `Hhat_sum` 的 persistent trace forcing在6个 boundary materials上逐项
maintenance幅值至多 `1/5`，故 weighted resource norm `<sqrt(6)/5<1/2`；
`Hhat_diff` trace为0。probe-amplitude maintenance另小于
`(2000/238383)/10`。

active-work 的 fixed-input 项分三部分。用 `||v||<7/10`、`sqrt(42)<13/2`：

```text
persistent delta-a_endpoint * rdot
 <(21/160)(7/10)(13/2)
 =1911/3200,

probe-amplitude delta-a_endpoint * rdot
 <(7/4)(21/160)(2000/238383)(7/5),

base active amplitude * delta rdot_from_fixed_force
 <4(7/4)(21/160)/9
 =49/480.
```

合并得到

```text
f_Y
 <917532493/762825600
 <5/4.                                           (40.39d)
```

**probe-orientation row.** fixed input只通过其直接 mechanical velocity forcing改变 owner
spin。用 chamber `||L_omega||<26/25` 与
`||[J,P]||_F<283/1800`：

```text
f_Z
 <(283/1800)(26/25)(5015843/2542752)
 =18453286397/57211920000
 <1/3.                                           (40.39e)
```

§40.22f 的 rigid coefficient `beta'` 只由 non-rigid tangent `xi` 驱动，没有 fixed-H
direct forcing，所以

```text
f_B=0.                                           (40.39f)
```

故可冻结统一 exact rational forcing vector

```text
f_H=(2,5/4,1/3,0)^T,                            (40.39g)
```

使 killed comparison满足

```text
D^+ z <= A_tail z + f_H w(t).                   (40.39h)
```

#### 40.39.2 accumulator readout 只需两个 block rows

live chamber保持12条 material contacts，cohesive potential逐边 `>=-1`。probe birth只把
free resource换成可逆 principal，因此总 available inventory仍不超过 `21/2`。owner
birth后

```text
e_owner(0+)=1-4u/9 in [5/9,1],
```

故 §40.18i 的

```text
|q|=|e_owner-e_owner(0+)| <=179/18.             (40.39i)
```

同时 base rank-1 probe满足

```text
|D_P|<=tr(P)=u/9<=1/9.                          (40.39j)
```

对 killed owner resource difference：`Hhat_sum` 的 birth-reference tangent满足
`|delta e_owner(0+)|<1/5`，`Hhat_diff` 该项exact为0。因此

```text
|delta q_sum| <=Y+(1/5)w,
|delta q_diff|<=Y.                              (40.39k)
```

对 laboratory probe traceless coordinate，quotient dynamic tangent、global rigid rotation
与 amplitude tangent给

```text
|delta D_P|
 <=(3/2)Z +(1/6)B +(1/100)w                    (40.39l)
```

统一覆盖 sum；diff 的最后一项exact为0。

把 (40.39i-l) 代入 §40.18m-n 与 accumulator (40.23h)，得到两个 strict componentwise
readout rows：

```text
k_sum =(0,27,0,0),
k_diff=(0,27,14499/4,1611/4).                  (40.39m)
```

并可取直接 survival 项

```text
k_00^w=60,
k_01^w=0,
k_10^w=110,
k_11^w=0.                                      (40.39n)
```

于是

```text
|A_00dot| <= k_sum . z +60w,
|A_01dot| <= k_sum . z,
|A_10dot| <= k_diff. z+110w,
|A_11dot| <= k_diff. z.                        (40.39o)
```

这些常数只使用 canonical inventory/chamber 与 exact readout；没有 trajectory fit。

#### 40.39.3 exact resolvent tail identity

由 positive comparison与 variation of constants，对任意 strict prefix endpoint `T`，记
`w_T=w(T)`、`z_T` 为四块 endpoint upper bounds，则

```text
z(T+s)
 <=exp(A_tail s) z_T
   +integral_0^s exp(A_tail(s-r)) f_H w_T exp(-r)dr.
```

因为 `A_tail` Hurwitz且 semigroup nonnegative，Tonelli交换积分合法，并有

```text
integral_0^infinity z(T+s)ds
 <=R_tail z_T +R_tail f_H w_T.                 (40.39p)
```

因此最终四个 accumulator tail半径直接是

```text
Tail_00(T)
 <=k_sum R_tail z_T
   +(k_sum R_tail f_H+60)w_T,

Tail_01(T)
 <=k_sum R_tail z_T
   +(k_sum R_tail f_H)w_T,

Tail_10(T)
 <=k_diff R_tail z_T
   +(k_diff R_tail f_H+110)w_T,

Tail_11(T)
 <=k_diff R_tail z_T
   +(k_diff R_tail f_H)w_T.                    (40.39q)
```

这严格强于先压成 `V` 的 §40.23q；§40.23q 保留为正确但非最终的粗充分式，最终
certificate必须使用 (40.39q)。

当前 exact rational inverse给出

```text
k_sum R_tail
 =1/7191439 *
  (4220262000,
   459410625,
   2433199500,
   67992772500),

k_diff R_tail
 =(203272613433/14382878,
   26339970327/28765756,
   84812907249/7191439,
   3909901016625/28765756).                    (40.39r)
```

以及

```text
k_sum R_tail f_H
 =39303415125/28765756,

k_diff R_tail f_H
 =3836397171891/115063024.                     (40.39s)
```

所以 direct-w coefficients分别为

```text
A00: 41029360485/28765756,
A01: 39303415125/28765756,
A10: 3849054104531/115063024,
A11: 3836397171891/115063024.                  (40.39t)
```

#### 40.39.4 stopping rule

从本节起 long prefix horizon不得预先照 diagnostic 固定成 `T=8` 或任意经验时间。对每个
descriptor proof box只允许在某个 certified endpoint `T` 检查 (40.39q)；当 prefix
accumulator intervals加上该 tail radius已经足以决定 §40.17 的四项 sign 与
product-dominance时，该 box即可停止。若还不能决定，就继续同一个 strict prefix。

判定：**quantitative infinite-tail 的最终理论对象改为 corrected 4-block positive
resolvent (40.39q)，不再使用 scalar `V` prefactor作为最终 certificate。它完全继承
§40.22 的同一 physical comparison，只消除 proof scaling loss；下一步必须把
(40.39c-t) 用 exact rational arithmetic落盘。该 receipt PASSED 后，才允许实现
descriptor-box strict stopping prefix；仍禁止 morphology/division/training。**

### 40.40 §40.39 quantitative resolvent tail receipt：PASSED；唯一剩余子门是 descriptor-box strict prefix + stopping

正式 receipt：

```text
reports/a124_hex7_actual_m3_tail_comparison_certificate.json
sha256:f911f72c2e32c23a70602759ae1dc480319bac6cea52b53ab970ee9c3d4b5183
proof_status=PASSED
```

该 receipt 保留并重新通过了 §40.22 的 corrected rigid-rotation closure 与

```text
homogeneous growth exponent <=17/20,
probe survival rate          =1,
net killed tail decay        =3/20,
```

同时新增 exact rational §40.39 quantitative block-resolvent certificate：

```text
f_H=(2,5/4,1/3,0),

k_sum R_tail f_H
 =39303415125/28765756,

k_diff R_tail f_H
 =3836397171891/115063024,

direct-w tail coefficients (A00,A01,A10,A11)
 =(41029360485/28765756,
   39303415125/28765756,
   3849054104531/115063024,
   3836397171891/115063024).
```

certificate 还逐项验证：

```text
(-A_tail)R_tail=I,
R_tail(-A_tail)=I,
R_tail>0 entrywise,
f_X<2,
f_Y<5/4,
f_Z<1/3,
f_B=0,
q_max=179/18,
k_sum=(0,27,0,0),
k_diff=(0,27,14499/4,1611/4),
A00 direct-w raw <60,
A10 direct-w raw <110.
```

所以 infinite-tail 不再只有“会收敛”的定性结论，而已经能对任意 strict prefix endpoint
`(z_T,w_T)` 给出四个 Schur accumulator 的**数值 outward tail radius**。这一步没有使用
diagnostic trajectory、经验 horizon 或 physical parameter tuning。

由此当前唯一子门正式前移为：

```text
descriptor domain 的严格有限覆盖
+ 每个 descriptor box 的 101D/L2 strict prefix
+ §40.39q endpoint-dependent tail radius
+ §40.17 sign + product-dominance stopping rule.
```

prefix horizon 不预注册成某个经验 `T`；它只由上述 strict stopping inequality 决定。

判定：**quantitative infinite-tail prefactor gate PASSED。当前唯一未闭合对象是 actual
finite-probe descriptor-box finite-prefix Schur enclosure；它与 §40.39 tail 合并后才有
资格判 strict actual m3+ DC Schur 总 gate。该总 gate 未过前，competing sectors、
morphology、division、training 继续禁止。**

### 40.41 final descriptor-prefix certificate 冻结：tail 必须从物理四块读，不准拿101维最大半径代替

§40.40 之后不再缺 tail theorem；最后一门只剩 descriptor-domain finite prefix。但这里
还有一个容易重新走歪的表示问题：§40.39 的 tail input 是 corrected physical comparison

```text
z=(X,Y,Z,B),
```

不是101维 proof state 的 coordinatewise `max radius`。若把后者直接代入
`k_ab R_tail z`，会把 mechanical/resource/phase 的不同物理尺度再次混成一个大数，等价
于把已淘汰的 scalar-`V` 松弛从另一条路塞回来。因此最终 runner 必须按下面固定 readout
逐 box 构造 `z_T`。

#### 40.41.1 killed mechanical endpoint 直接给 `X,B` 的严格 quotient readout

对一条 `j in {sum,diff}` killed Schur direction，在某个 strict endpoint 记

```text
x       = base material position vector in R^14,
eta_j   = killed mechanical tangent in R^14.
```

§40.37 proof state 对这两块各保存一个 authoritative Euclidean ball：

```text
x     in xbar + Ball(r_x),
eta_j in ebar_j+Ball(r_j).                     (40.41a)
```

令 block-diagonal `J` 是每个二维 material coordinate 的90度旋转。§40.22 的 killed rigid
coefficient仍 exact 为

```text
beta_j=<eta_j,Jx>/||x||^2.                    (40.41b)
```

从 (40.41a) 不重盒即可得到

```text
Nbar_j=<ebar_j,J xbar>,

eps_N,j
 =r_j ||xbar||+||ebar_j|| r_x+r_j r_x,

I_lo
 =||xbar||^2-2||xbar||r_x-r_x^2,

I_hi
 =||xbar||^2+2||xbar||r_x+r_x^2.              (40.41c)
```

strict prefix必须验证 `I_lo>0`。于是用 ordinary positive-denominator interval division得到

```text
beta_j in [Nbar_j-eps_N,j,Nbar_j+eps_N,j]
          /[I_lo,I_hi],

B_j := sup |beta_j|.                           (40.41d)
```

non-rigid part `xi_j=eta_j-beta_j Jx` 与 rigid part正交，所以 certainly

```text
X_j=||xi_j|| <=||eta_j|| <=||ebar_j||+r_j.     (40.41e)
```

(40.41e) 可以以后用同一 orthogonal identity进一步收紧，但最终 certificate不得为了收紧
而把 authoritative `r_j` 重新变成14个 independent coordinate radii。

#### 40.41.2 `Y` 从真实 resource tangent读；owner `q` 必须先 exact 重构成 `e`

对同一 killed direction，先用 §40.23e 的 exact substitution重构 owner free resource：

```text
e_owner=e_owner(0+;u)+q.
```

然后从6个 environment amounts与7个 material free-resource tangent直接取 outward intervals
`delta C_a,delta e_i`，定义

```text
Y_j
 :=sqrt(
      4 sum_a sup|delta C_a|^2
       +sum_i sup|delta e_i|^2
    ).                                         (40.41f)
```

source tangent由 §40.20 exact为0，不进入 `Y`。禁止从 proof-state `q` 本身冒充 owner
resource tangent；那会漏掉 birth-reference tangent。

#### 40.41.3 `Z` 必须去掉 amplitude 与同一个 global rigid rotation

§40.30/§40.33 的 proof state保存 material-relative phase `zeta_j`。laboratory killed probe
phase sensitivity是

```text
chi_j=zeta_j+Chat eta_j.                       (40.41g)
```

其中 `Chat` 是 §40.33a 已冻结的 exact rational row。由 (40.41a)，不可把 `Chat eta_j`
重新逐坐标 absolute sum；应使用

```text
Chat eta_j
 in Chat ebar_j
    +[-||Chat||_2 r_j,+||Chat||_2 r_j].        (40.41h)
```

§40.22i 的 quotient probe tangent还要减掉同一个 mechanical rigid rotation。tensor `(D,O)`
phase对 physical rotation angle的系数是2，因此 quotient dynamic phase恰为

```text
chi_j-2 beta_j.                                (40.41i)
```

base rank-1 probe的 trace amount是 `A=u/9`；去掉 fixed amplitude tangent后，traceless
dynamic tensor的 Frobenius norm exact为

```text
Z_j=(A/sqrt(2)) |chi_j-2 beta_j|.              (40.41j)
```

strict arithmetic可使用 fixed rational `1/sqrt(2)<5/7`，于是对一个 descriptor box
`u in [u_lo,u_hi]`：

```text
Z_j
 <=(5 u_hi/63) sup|chi_j-2 beta_j|.            (40.41k)
```

这正是 §40.22 的 quotient `Z`；完整 probe tangent、trace tangent、amplitude tangent都不
允许混进来。

#### 40.41.4 一个 descriptor box 的 infinite response interval

101D proof state的 accumulator顺序固定为

```text
(A00,A01,A10,A11).
```

对 endpoint `T`，分别由 (40.41a-k) 得

```text
z_sum(T) =(X_sum,Y_sum,Z_sum,B_sum),
z_diff(T)=(X_diff,Y_diff,Z_diff,B_diff),
w_T      =upper(w(T)).                         (40.41l)
```

然后 §40.39q 必须按列使用正确的 physical block：

```text
tau00 =k_sum  R_tail z_sum
       +(k_sum R_tail f_H+60) w_T,

tau10 =k_diff R_tail z_sum
       +(k_diff R_tail f_H+110)w_T,

tau01 =k_sum  R_tail z_diff
       +(k_sum R_tail f_H)w_T,

tau11 =k_diff R_tail z_diff
       +(k_diff R_tail f_H)w_T.                (40.41m)
```

该 descriptor box 的完整 infinite-lifetime response因此是

```text
M_ab(box)
 in A_ab(T)+[-tau_ab,+tau_ab].                 (40.41n)
```

不同 box 可以在不同 strict time endpoint停止；(40.41n) 已各自包含其完整未来，所以不
要求所有 box共享人为 horizon。

#### 40.41.5 descriptor cover 用 normalized dyadic rectangle tree；概率质量 exact

沿用 §40.21 exact reflection quotient，定义 normalized orientation

```text
tau=2 theta/pi in [0,1].                       (40.41o)
```

于是 descriptor law就是 unit square

```text
(u,tau) uniform on [0,1]^2.                   (40.41p)
```

proof cover只允许 dyadic rectangles。一个深度为 `(d_u,d_tau)` 的 box边长分别为
`2^-d_u,2^-d_tau`，故 probability mass exact为

```text
mass=2^-(d_u+d_tau).                           (40.41q)
```

初始 orientation先固定分成

```text
tau in [0,1/2], [1/2,1],
```

即 §40.23 的 `N_theta=2`；`u` 初始完整 `[0,1]`。以后 subdivision只做二等分，父 box
必须被两个子 box**完整替换**，不得删任何子 box。

令 `phi=pi tau=2theta`。所有 dyadic orientation endpoint
`phi=k pi/2^m` 的 `cos(phi)` outward enclosure只允许由

```text
cos(pi/2)=0,
cos(x/2)=sqrt((1+cos x)/2),
c_(k+1)=2 c_1 c_k-c_(k-1)                    (40.41r)
```

在 exact rational + outward sqrt arithmetic中生成；`sin`由余角/对称性恢复。每个 arc
box内：`cos(phi)`在 `[0,pi]` 单调，因此取两端 enclosure；`sin(phi)`在 `pi/2` 两侧分别
单调，初始 split保证任何后续 dyadic box都不会跨越该 turning point的内部。不能调用
libm float `sin/cos` 生成可信 endpoint。

最终每个 descriptor box初始化

```text
u       in exact dyadic interval,
probe_c0 in outward cos(phi) interval,
probe_s0 in outward sin(phi) interval.        (40.41s)
```

`c0,s0` 的 rectangular enclosure会遗忘 unit-circle correlation，但它是安全的。只有在
实际 strict width证明它成为剩余瓶颈后，才允许再做 projective descriptor coordinate
根修；禁止预先另造第二套 descriptor dynamics。

#### 40.41.6 global aggregation 与唯一 stopping criterion

对当前完整 disjoint cover `C`，最终 proof matrix enclosure逐项是 exact weighted
Minkowski sum：

```text
M_ab(C)=sum_(box in C) mass(box) M_ab(box).    (40.41t)
```

没有 Gauss weight、没有 quadrature remainder。global acceptance只检查 §40.17：

```text
lower(M00)>0,
lower(M01)>0,
upper(M10)<0,
upper(M11)<0,

lower(M00)[-upper(M11)]
 > upper(M01)[-lower(M10)].                    (40.41u)
```

fast block另外解析记录

```text
det(-A)
 =(2943/5000)*96
 =35316/625
 >0.                                          (40.41v)
```

一旦 (40.41u-v) 成立，总 gate PASSED；否则只有 proof arithmetic refinement 合法。

#### 40.41.7 refinement scheduler冻结为“只看宽度，不看符号”

为了避免 descriptor refinement变成结果导向的挑 box，最终 runner 的 scheduling不能读取
某个 box response的正负中心来决定保留/删除。每个当前 leaf box只计算：

```text
P_box=max_ab rad(A_ab(T)),
T_box=max_ab tau_ab(T),
W_box=mass(box)[P_box+T_box].                  (40.41w)
```

每轮选择 `W_box` 最大的 leaf（tie按 `(u_lo,tau_lo)` lexicographic）。若

```text
T_box>P_box,
```

则只把该 box 的 strict prefix前进一个固定 step；否则把该 descriptor box沿当前
normalized side较长的维度二分，边长相同时按固定顺序 `u` 后 `tau`。两个子 box从
`t=0` 重新建立各自 strict proof state；父 box立即从 cover移除。该规则只看 interval
width与 exact mass，不看 response sign，也不改变 physical controls。

strict time step在看最终 descriptor结果之前固定为

```text
h=1/128,                                       (40.41x)
```

即 §40.38 已通过4-step structured-L2 closure的同一 proof step。`h` 只是 validated
integrator arithmetic，不是 phenotype/physics；最终 certificate不得按 determinant sign
改它。若某 leaf 的一步 first-exit不能闭，则该 box只能先 descriptor二分；禁止缩物理
probe/lifetime/source/gain救结果。

判定：**strict actual m3+ DC 最终 runner 的可信对象现已完整冻结：dyadic descriptor
cover + §40.37 structured prefix + (40.41a-k) physical four-block tail readout + §40.39
resolvent + exact mass aggregation + §40.17 stopping。调度只按 width，不看 sign。下一步
只实现这些 identity；总 gate PASSED 前继续禁止 competing-sector conclusion、
morphology/division/training。**

### 40.42 descriptor coordinates 是静态参数集合，不是需要数值推进的零速动态状态

§40.41 的每个 leaf 固定一个 descriptor rectangle

```text
D_box = U_box x C_box x S_box
      = {u,c0,s0} intervals.
```

在 prefix ODE 中这三个量的 rate 虽然写成

```text
u_dot=c0_dot=s0_dot=0,
```

但 proof semantics 比“普通零速状态”更强：它们是同一 leaf 内对一族 ODE 的**静态参数**。
因此严格时间流对 parameter set 本身 exact 为恒等映射：

```text
Phi_h^parameter(D_box)=D_box                    (40.42a)
```

对任意 `h>=0` 成立。不能把它们送入 generic Euler/Taylor endpoint，再人为加 outward
rounding radius；否则例如合法的 `u=[0,1]` 会被伪扩成 `[-eps,1+eps]`，这不是动力学
不确定性，而是证明器错误改变了被证明的 descriptor domain。

strict step 因而必须满足：

```text
tube_box[98:101]    = input_state[98:101],
endpoint[98:101]    = input_state[98:101]       (40.42b)
```

逐 interval exact 相同。

同时，**静态不等于忽略**。在所有动态 RHS、mechanical finite-difference、nested-Jv 与
tail readout中，`D_box` 的完整区间宽度仍必须存在；也就是计算 `B-c` 时 descriptor
coordinates仍取原 box 相对其中心的完整偏差。只有 descriptor自身的 time propagation
是 identity，不能把它们的 uncertainty从其他状态的 cross-coupling里删掉。

判定：**final prefix engine 必须把 flat 98--100 当作 immutable parameter intervals。
这是一条 flow identity，不是 clip、补丁或调参。任何一步后 descriptor interval 改变都
直接判 proof engine 错误。**

### 40.43 Schur tail 必须先做 `(d/dt+1)` 精确补偿：survival 主项不能先绝对值化

§40.39 的四块 resolvent 是合法的通用上界，但 final gate 的两个负小量
`S'10,S'11` 比普通 structure output 小很多。若先把 target integrand 拆成
`X,Y,Z,B` 的绝对值再积分，会把 `w=e^{-t}` 自带的 kill 与真实 tangent 方程中的
同一个 `-1` 重复付账。final tail 因而必须先在 **target integrand 本身**做代数补偿。

记四个 accumulator 的瞬时 integrand 为

```text
h_ab(t)=A'_ab(t).
```

只要 `h_ab(t)->0`（已由 §40.22 的 killed decay 严格保证），分部积分给 exact identity

```text
integral_T^infinity h_ab(t) dt
 = h_ab(T)
   + integral_T^infinity R_ab(t) dt,

R_ab := (d/dt+1) h_ab.                         (40.43a)
```

这不是近似、窗口或新的 discount；`+1` 正是 canonical probe survival rate `rho=1`。
它的作用是先把 survival kill 主项解析消掉，再对真正的动态 remainder 做 tail bound。

由 §40.18 的 exact readout、`a=1/9`、`delta a_diff=0`，令

```text
c = -9 delta_a_sum + delta_e_sum/2
  = -250/26487,

k = -6 delta_a_sum/a^3 +(3/2)delta_e_sum/a^2
  = 1750/109.                                  (40.43b)
```

以 prefix proof state 中 owner difference `q`、killed tangents
`q_s,q_d`、probe diagonal `D` 及其 killed tangents `D_s,D_d` 表示，四个 integrand
严格化简为

```text
h00 =54(u-1/2)[ q_s + c w q ],
h01 =54(u-1/2) q_d,

h10 =243(q_s D + q D_s) + k w q D,
h11 =243(q_d D + q D_d).                       (40.43c)
```

这里所有符号都是 **当前 actual finite-probe live state** 的 canonical proof coordinate，
不是 frozen diagnostic。对 (40.43c) 只使用现有一阶 canonical rates 求导，并用 `w'=-w`，
得到

```text
R00 =54(u-1/2)[ (q_s'+q_s) + c w q' ],
R01 =54(u-1/2)(q_d'+q_d),                      (40.43d)

R10 =243[(q_s'+q_s)D + q_s D'
          +q' D_s +q(D_s'+D_s)]
      +k w(q'D+qD'),

R11 =243[(q_d'+q_d)D + q_d D'
          +q' D_d +q(D_d'+D_d)].               (40.43e)
```

决定性点是：`q_s'+q_s`、`q_d'+q_d`、`D_s'+D_s`、`D_d'+D_d` 中 canonical killed
`-state` 项已经 **exact 消失**。因此 final certificate 禁止再用 §40.39 的
`|h| <= k z + k_w w` 作为唯一停止半径；那会把 (40.43d-e) 已经消掉的 survival 主项
重新引入。

实现可信根只允许从当前 strict proof-state 重构同一个 physical state，调用一次现有
`killed_actual_m3_rate`，再按 (40.43c-e) 读出 `h,R`。禁止二次微分 force、禁止对 C1
cohesive join 求 Hessian、禁止新增动力学状态。

**本节只关闭 compensated-tail 的代数身份，不提前宣称 final tail sign/半径已通过。**
下一唯一理论量是对 `R00,R01,R10,R11` 建立 target-specific 的严格未来包络；该包络
必须保留 signed Schur readout，不能退回先把 R/T 或 sum/diff 拆成独立绝对值的大范数。

### 40.44 final diff readout 必须先 quotient 掉 global/material rotation：`Z` 大范数由 material-relative scalar `kappa` 取代

§40.43 已经证明 survival kill 不能在 target readout 之后才支付。对决定
`M10,M11` 的 probe traceless direction 还存在同一类表示问题：§40.22 的通用
`Z=||delta P-beta[J,P]||_F` 仍把一个一维 phase tangent 重新扩成无符号 tensor norm。
prefix proof state 实际已经按 §§40.33--40.35 保存了 material-relative phase；tail
必须使用同一个 quotient coordinate，禁止重新退回 laboratory `Z`。

#### 40.44.1 同时 quotient global rigid rotation 与 frozen material rotation

对任一 killed Schur direction，把 material position tangent exact 分解为

```text
eta = xi + beta Jx,
<xi,Jx>=0.                                      (40.44a)
```

由 §40.22f 对 killed tangent 直接乘 survival weight，得到

```text
b := beta'+beta
   =2<xi,JF>/||x||^2,
|b| <=(28/115) X.                              (40.44b)
```

令 laboratory killed probe phase 为 `chi`。由 objective corotation：

```text
chi'=-chi+2 delta_hat_omega.                    (40.44c)
```

先去掉同一个 global group tangent：

```text
theta = chi-2 beta.
```

再用 §40.33 已冻结的 raw-velocity reference row `Chat` 去掉 frozen material
rotation：

```text
kappa = theta-Chat xi
      = chi-2 beta-Chat xi.                     (40.44d)
```

记 `vhat_q` 为把 pure group contribution `beta JF` 从 killed raw mechanical
velocity tangent 中 quotient 后的量。由 `eta'+eta=vhat` 与 (40.44a-b)：

```text
xi'+xi = vhat_q-b Jx.                           (40.44e)
```

因此对 (40.44d) exact 求导：

```text
kappa'=-kappa+g_kappa,

g_kappa
 = [2 delta_hat_omega_q-Chat vhat_q]
   +b[Chat Jx-2].                               (40.44f)
```

这是 exact group quotient，不是忽略 rigid rotation。对 pure group tangent，
`xi=0,b=0`，local-spin scalar 在 simultaneous rotation 下不变，故
`g_kappa=0`。所以 **`B=|beta|` 不允许作为 direct forcing 塞回 kappa row**；
它只通过 fixed environment geometry 进入 §40.22 的 resource row。

#### 40.44.2 `Chat` 的 algebraic reference defect 必须付账，但它小于 `2^-80`

canonical `Q(sqrt(3))` regular wheel 上 exact spin row满足

```text
||Chat_exact||_2^2=28/9<4,
Chat_exact Jx_*=2.
```

strict prefix 为了有理 semigroup 使用 §40.33 的 outward-sqrt rational midpoint row
`Chat`。同一个 proof fixture 上直接 outward arithmetic 给

```text
|Chat Jx_*-2| <2^-80,
||Chat||_2<2.                                   (40.44g)
```

又由 owner-specific live chamber `||x-x_*||_2<1/1024`：

```text
|Chat Jx-2|
 <=|Chat Jx_*-2|+||Chat|| ||x-x_*||
 <2^-80+1/512
 <1/511.                                       (40.44h)
```

所以 (40.44f) 最后一项不是0，但严格只需支付

```text
|b[Chat Jx-2]| <(28/58765)X.                   (40.44i)
```

#### 40.44.3 quotient probe norm可由一个 scalar phase 与 `X` 直接控制

令

```text
K := u |kappa|.
```

probe traceless amount为 `A=u/9`。在 quotient frame 中 phase tangent 是
`theta=kappa+Chat xi`，而 traceless tensor 的 Frobenius norm恰为
`A|theta|/sqrt(2)`。用 `1/sqrt(2)<5/7`、`||Chat||<2`、`0<=u<=1`：

```text
Z
 <=(u/(9 sqrt(2)))(|kappa|+||Chat||X)
 < (5/63)K +(10/63)X.                          (40.44j)
```

这条关系直接替代 final phase tail 中的 independent `Z` coordinate；不是额外
假设。

#### 40.44.4 coefficient-first spin identity给出 closed `(X,Y,K,B)` killed comparison

§40.35 的 coefficient-first identity与 §40.20 已证 chamber bounds给

```text
|2 delta_hat_omega_q-Chat vhat_q|
 <=(2/25)||vhat_q|| +(42/5)X.                  (40.44k)
```

其中 `1/25` 是 current-vs-reference spin-row difference，`6` 是 spin-row
geometry Lipschitz，`7/10` 是 base velocity bound。对 quotient raw mechanical
tangent，§40.20/§40.25 的同一 operator bounds给

```text
||vhat_q||
 <=684 X +(13/250)Y +(12/25)Z +2w.             (40.44l)
```

把 (40.44h-l) 代回 (40.44f)，并把 §40.22 的 `X,Y,B` killed rows中的 `Z`
同样用 (40.44j) 消去，得到唯一 closed Metzler comparison

```text
z_k=(X,Y,K,B)^T,

D^+ z_k <= A_k z_k + f_k w,

A_k =
[ -3562/105       13/250          4/105        0 ]
[  1793/14       -237/250         1/28       148]
[278222474/4407375 13/3125     -2617/2625      0 ]
[    28/115          0               0         -1 ],

f_k=(2,5/4,4/25,0)^T.                          (40.44m)
```

第三行的 `X` 系数逐项是

```text
(2/25)684
+42/5
+(2/25)(12/25)(10/63)
+28/58765
=278222474/4407375.                             (40.44n)
```

没有 trajectory fit、没有 eigenvalue decimal 回填。

#### 40.44.5 一个固定 rational supersolution直接证明净收缩至少 `1/2`

取预注册正 scale

```text
s_k=(1,535,146,11/20)^T.
```

exact rational multiplication给

```text
A_k s_k +(1/2)s_k
=(-22/525,
  -4374/175,
  -158728876/22036875,
  -29/920)^T
<0.                                             (40.44o)
```

因此 homogeneous quotient-relative killed tangent 至少按 `exp(-t/2)` 收缩。
此外 `-A_k` 是 nonsingular M-matrix；exact inverse `(-A_k)^-1` entrywise strictly
positive，可直接用于 target-specific positive resolvent，不需要 spectral fit。

判定：**final `M10/M11` tail 禁止再把 probe orientation退回 §40.39 的通用 `Z`
大范数。合法 target coordinate 是 (40.44d) 的 quotient-relative scalar `kappa`；
它与 strict prefix 保存的 material-relative phase同源，并把 global/material pure rotation
在 intervalize 前 exact quotient 掉。该根修把相关 killed homogeneous decay从旧通用
`3/20` 提升到严格 `1/2`。这仍不是 final Schur sign certificate；下一步只剩把
§40.43 的 composite signed readout接到 (40.44m) 的 positive resolvent，禁止重新引入
`Z` 或独立 laboratory phase norm。**

## 40.45 训练前根门重算：当前 nematic-only 材料不能完成主动捕获，D3 intact-wheel 也不能直接 scission

§40.16--§40.44 解决的是“当前 finite probe 是否仍保留 m3+ 局部反馈”这一线性证明问题。
在继续为一个很小的 Schur margin 支付证明成本以前，必须先检查这个局部失稳即使成立，
是否真的能够沿当前 **同一套 canonical MaterialWorld** 到达训练所要求的生长/分裂物理。
下面两个结论都可以直接从现有方程解析推出，因此禁止再用数值 trajectory 反复试探。

### 40.45.1 exact D3 wheel 上，原有 cohesive edge 不能作为 first material-loss boundary 向外穿过 cutoff

在 §40.1 的 D3 fixed set 中取 `u>0`（`u<0` 由60度旋转等价），记

```text
r_+ = a+u,
r_- = a-u,
r_o = sqrt(a^2+3u^2),
sigma_k=(-1)^k.
```

只要 `a>u>0`，直接平方即有

```text
r_- < r_o < r_+.                               (40.45a)
```

把每条 spoke / rim 上 **cohesive gradient + current active pair amplitude** 合成向内的
标量 pair magnitude

```text
F_+ = f(r_+) + A_+,
F_- = f(r_-) + A_-,
F_o = f(r_o) + A_o,
```

其中 `f=dU_b/dr`；现有 `S,P` 都是 PSD，故 `A_+,A_-,A_o>=0`，并且 current
compact contact kernel 在 `r=r_c=5/4` 精确为0。

对一个 `+` boundary site，两个相邻 rim direction 在本地 radial axis 上的投影都为

```text
c_+ = (r_-/2-r_+)/r_o = -(a+3u)/(2r_o),
```

`-` site 对应

```text
c_- = (r_+/2-r_-)/r_o = -(a-3u)/(2r_o).
```

因此 canonical pair force 对 D3 两个几何坐标的 exact reduction 是

```text
a_dot
 = -(F_+ + F_-)/2 - (a/r_o) F_o,

u_dot
 = -(F_+ - F_-)/2 - (3u/r_o) F_o,             (40.45b)
```

特别地

```text
r_+dot
 = -F_+ - ((a+3u)/r_o) F_o.                  (40.45c)
```

假设从 strict wheel interior 第一次有现有 material contact 向外到达
`r_+=r_c=5/4`。此时该 spoke 自己满足

```text
F_+=0
```

（cohesive gradient 与 active compact kernel 都在 cutoff 为0）。又由 `a=5/4-u`：

```text
r_o^2
 =4u^2-(5/2)u+25/16
 =75/64 +(16u-5)^2/64
 >1,                                           (40.45d)
```

而 (40.45a) 又给 `r_o<r_+=5/4`。所以 rim 此刻严格位于 tensile branch：

```text
f(r_o)>0,
F_o>0.
```

代回 (40.45c)：

```text
r_+dot <0,                                    (40.45e)
```

与“第一次从 interior 向外穿过 cutoff”矛盾。`u<0` 完全对称。`u=0` 且全部
wheel edges 同时在 cutoff 时，所有这些 pair force/current active kernel 都为0，边界
vector field 不向外；由 current C1 finite-range ODE 的唯一性同样不能从这里穿出。

因此：**在 exact D3 intact-wheel branch 内，现有 wheel edge 的丢失不可能是第一个
material-support escape。** D3 轨迹若离开 wheel support，只能先发生别的真实 support
变化（例如新 pair 进入作用程或 environment/material support 改变），然后必须在新
branch 重新证明；禁止把 `kappa_3>0` 直接升级成“这一 wheel 会一路拉断”。

### 40.45.2 symmetric tensor-only active material 存在严格 polarity no-go

当前持久/临时 active state 只有 scalar resource 与 spatial symmetric tensor `S/P`。
考虑任何不读取外部方向、满足客观性的单体机械力候选

```text
t=t(S,e) in R^2,
t(R S R^T,e)=R t(S,e).                         (40.45f)
```

取二维合法刚体旋转 `R=-I`。对任意二阶 tensor 都有

```text
(-I) S (-I)^T=S,
```

于是 (40.45f) 同时要求

```text
t(S,e)=(-I)t(S,e)=-t(S,e),
```

故

```text
t(S,e)=0                                      (40.45g)
```

对所有 `S,e` 成立。也就是说：**只含偶宇称 rank-2 structure 的 objective local
material，无法在各向同性 substrate 上产生任何 polar one-body traction。** 这不是
参数太小，而是 SO(2) representation 的 exact no-go。现有 `P=p vv^T` 又把
`v~-v` 明确识别为同一 descriptor，所以 temporary probe 同样没有 polar channel。

### 40.45.3 当前 MaterialWorld 的每个隔离 component 质心严格守恒；孤立自由材料严格不动

当前 overdamped mechanics 只有 pair cohesive + pair active force，且逐 pair

```text
F_ij=-F_ji.
```

设某一时刻连通分量 `C` 与外部所有材料都在 finite interaction support 之外。在它再次
接触外部以前，统一 drag=`gamma` 给

```text
gamma sum_(i in C) x_i_dot
 = sum_(i in C) sum_(j in C) F_ij
 =0.
```

所以

```text
d/dt X_C =0,
X_C=(1/|C|)sum_(i in C)x_i.                    (40.45h)
```

特别地，孤立 free material 没有任何 pair force：

```text
x_free_dot=0 exact.                            (40.45i)
```

因此 §21.4 的“free material 一旦进入 `r_c` 就自动并入身体”作为**拓扑表示**仍然正确，
但“谁把远处材料送入 `r_c`”在当前 canonical dynamics 中没有实现。当前身体不能靠内部
active stress 改变自身质心，孤立材料也不会自行探索。把这一缺口留给训练去“学”是不可能
的，因为训练不能学习一个方程中不存在的自由度。

### 40.45.4 §18.1 的 continuum neck kinematics 不能再作为当前点材料世界的 scission certificate

§18.1 使用的关键恒等式是连续体局部运动学

```text
div u = 2 a_dot/a + partial_z u_z = g.
```

而当前 `MaterialWorld` state 只有 point positions、pair potential、resource 与 local
structure；没有 local area/volume state，也没有 incompressibility/finite-volume constraint
把 transverse contraction 强制转换成 axial extension。因此 §18.1 仍是一个合法的
continuum material existence argument，但**不能直接迁移成当前 discrete canonical 的
scission proof**。

### 40.45.5 根结论：旧 m3 strict certificate 不再是训练前唯一 gate

现在已经有两个与最终目标直接相关的解析 obstruction：

```text
1. current D3 intact-wheel 不能直接靠已证 m3 direction 丢失现有 material edge；
2. current nematic-only pair-force world 没有 polar transport，generic free-material
   capture 在动力学上不可达。
```

所以继续把全部时间投入 `actual m3+` 的 `1e-7` 级 Schur sign，而不先补齐材料物理，
即使最终 PASS 也不能推出“可生长/可分裂”，属于证明目标写歪。

**下一理论根门改为 active-material representation 完整性，而不是再跑旧 certificate：**

```text
必须在同一个 material-local causal-credit 框架里同时存在
polar first moment  （与环境交换动量，移动/捕获），
nematic second moment（现有 S，接触收缩/形态），
并用同一个 resource/mechanical ledger 支付；

随后必须解析证明：
  A. polar mode 从严格0可由 finite-lifetime local probe 识别并出生；
  B. component COM 不再被 pair antisymmetry 锁死，free material capture 有正可达支持；
  C. 普通 CohesiveBond 在有限资源/有限主动功下存在真正 finite-time scission route；
  D. 不出现 grow()/split()/neck/axis 身份规则。
```

在 A--D 的方程与定理全部闭合以前，禁止实现新的 morphology runtime，也禁止训练。
旧 §40.16--§40.44 结果全部保留为 nematic local self-organization 的证据，但不再冒充
完整 digital-life training gate。

## 40.46 minimal active-material completion：polar Lorentz cone + 现有 nematic PSD，共用同一资源与 credit

§40.45.2 已证明只保留 symmetric rank-2 state 不可能产生 objective polar traction。
因此这里不是增加“移动模块”，而是把局部 active material 对 `O(d)` 的最低两类空间阶数补全：

```text
polar order:   y=(m,p),   m>=||p||,
nematic order: S in Sym_+(d).                         (40.46a)
```

`m` 是 polar actuator amount，`p` 是它的一阶方向矩；约束

```text
L_(d+1)={ (m,p):m>=||p|| }
```

是 Lorentz cone。若局部非负方向密度为 `rho(n)>=0`，则

```text
m=int rho(n) dn,
p=int n rho(n) dn
```

必有 `||p||<=m`；反过来任意 Lorentz-cone 点都可由有限个方向的非负 mixture 实现。
现有 `S` 仍表示 pair-contractile structure。两者是同一个 material 的不可约空间 order，
不读取 locomotion/division/body identity。

### 40.46.1 不新增一套可调物理常数

polar order 直接复用现有 `LocalStructureConfig` 的

```text
kappa_s, e_half, active_force_scale, maintenance_rate,
probe_max, probe_attempt_rate, probe_mean_lifetime,
credit_gain, growth_mobility, removal_mobility.        (40.46b)
```

因此 persistent structure inventory 与 maintenance 统一为

```text
E_struct,i=kappa_s [m_i+tr(S_i)],

M_i=maintenance_rate * phi(e_i)
    [m_i+tr(S_i)+temporary amounts].                   (40.46c)
```

没有新的 `locomotion_gain`、`division_force` 或 phenotype rescue 参数。

### 40.46.2 polar traction 是与 substrate 的真实动量交换；pair contractility 保持原式

令 persistent + temporary polar first moment 为 `p_i^eff`。新增唯一机械耦合

```text
t_i=active_force_scale * phi(e_i) * p_i^eff.          (40.46d)
```

这是 substrate/environment 对 material 的 one-body traction；反作用由 overdamped medium
吸收。现有 nematic pair force仍由 `S_i+P_i` 的 `n^T T n` 计算并保持逐 pair 反对称。
mechanical equation 变为

```text
gamma v_i=F_i^coh+F_i^nem+t_i.                       (40.46e)
```

polar traction 的资源工作逐 material 记为

```text
r_i^polar-work=-t_i dot v_i.                         (40.46f)
```

利用 `F_coh=-grad U` 和现有 nematic work identity：

```text
dU_coh/dt
+sum_i r_i^nem-work
+sum_i r_i^polar-work
+gamma sum_i ||v_i||^2
=0.                                                  (40.46g)
```

再加 (40.46c)、structure principal、source/outflow 后仍是原来的同一本
chemical/mechanical ledger。不存在额外 energy source。

### 40.46.3 Lorentz-cone projected learning flow与 `e>=0` 边界 exact 相容

polar causal credit 写成 `g=(g_m,g_p)`。Lorentz cone自对偶。令 `r=||b||`，其
Euclidean projection 为

```text
Pi_L(a,b)=
  (a,b),                         a>=r;
  0,                             a<=-r;
  ((a+r)/2)[1,b/r],              otherwise.          (40.46h)
```

定义

```text
g_+=Pi_L(g),
g_-=Pi_L(-g),

B_p=growth_mobility*phi(e)*g_+
    -removal_mobility*g_-,

V_p=Pi_(T_L(m,p)) B_p.                              (40.46i)
```

objective transport只加

```text
m_dot^rot=0,
p_dot^rot=Omega p,                                  (40.46j)
```

所以 pure rotation 保持 Lorentz cone。polar principal resource transaction 是

```text
e_dot^polar-principal=-kappa_s V_m.                 (40.46k)
```

在 `e=0`，growth项 exact 为0。若 removal cone element为 `q=(a,z) in L`：

* `m>||p||` 时 tangent 是全空间，`V_m=-mu_- a<=0`；
* apex `(m,p)=0` 时 `T_L=L`，而 `-q` 属于 polar cone `-L`，projection 为0；
* boundary `m=||p||>0`，令 `n=p/m`。若 `-q` 不在 tangent halfspace
  `delta m>=n dot delta p`，其 projection 给

```text
V_m=-mu_- (a+n dot z)/2 <=0                        (40.46l)
```

因为 `a>=||z||>=-n dot z`。故所有情形都有

```text
e=0 => e_dot^polar-principal>=0.                   (40.46m)
```

traction、maintenance、positive probe birth在 `e=0` 又都因 `phi(e)=0` 消失；现有
passive resource transport边界不变。因此新增 polar order 不需要任何 post-step clipping。

### 40.46.4 polar finite-lifetime probe 的 covariance exact full-rank；方向不再识别 `v~-v`

polar probe是 Lorentz cone 的 extreme ray：

```text
q=a_p(e) u,
(m_probe,p_probe)=q(1,v),
u~Uniform[0,1],
v~Uniform(S^(d-1)),                                 (40.46n)

a_p(e)=p_max e/(e+kappa_s p_max).
```

出生原子扣 `Delta e=-kappa_s q`，死亡原额退款；alive期间 amount/orientation只按
objective rotation transport，并通过 (40.46d-f) 支付真实 work/maintenance。`v` 与
`-v` 不再等价，因为它们产生相反 substrate traction。

若完成 probe 的 normalized operating outcome小幅展开为

```text
R(u,v)=R_0+a_p u [g_m+g_p dot v]+O(a_p^2),          (40.46o)
```

取

```text
zeta_m=u-1/2,
zeta_p=u v.
```

球面对称与 `E[u]=1/2,E[u^2]=1/3` exact 给

```text
E[zeta_m^2]=1/12,
E[zeta_p zeta_p^T]=I/(3d),
E[zeta_m zeta_p]=0.                                 (40.46p)
```

所以 canonical inverse-covariance estimator 可取

```text
Y_m=(12/a_p)(u-1/2)R,
Y_p=(3d/a_p)u v R.                                 (40.46q)
```

zero-amplitude mean严格回到 `(g_m,g_p)`；不需要 finite difference、方向标签或 world
truth。§40.9 的 asynchronous fixed-event-gain theorem逐坐标原样适用。

### 40.46.5 strict zero polar state 有实际 stochastic birth，不需要人工 seed

取二维单个孤立 material，暂时没有 environment/material exchange、没有 nematic structure。
一次 nonzero polar probe 活着时

```text
v_material=active_force_scale*phi(e) q v/gamma,
```

真实 polar work 与 maintenance 都严格消耗 resource；任意正 lifetime 的完成 outcome有

```text
R<0.                                                  (40.46r)
```

当前 `d=2` 时由 (40.46q)：

```text
Y_m+||Y_p||
 =(|R|/a_p)[-12(u-1/2)+6u]
 =6(1-u)|R|/a_p
 >0                                                   (40.46s)
```

对所有 `0<u<1` 成立。故 `Pi_L(Y)` 非零；第一次 finite-gain update
`Ghat^+=beta_A Y` 后，在任意足够短的无事件 interval 中 (40.46i) 从 cone apex 产生
`(m,p)!=(0,0)`。方向是“上一次坏 probe 的反方向”；各向同性样本在 mean 中会抵消，
真实资源梯度存在时 directional mean才持续选择 polarity。

判定：**§40.45A 理论关闭：polar order 是 mathematically necessary 的 odd spatial
degree；其状态锥、objective transport、资源账、probe covariance、strict-zero stochastic
birth 全部闭合，并且没有新增物理调参。**

## 40.47 free-material capture 有 current-constant 的闭式正可达 witness

§40.45.3 的 COM no-go 必须被真正动力学打破，而不是只说“现在有 traction 了”。这里用
现有全部数值常数构造一次不跑 trajectory 的 strict witness。

### 40.47.1 component COM identity

对与外部 material pair support 暂时隔离的任意 component `C`，cohesive/nematic pair force
在求和时仍逐 pair 消掉；由 (40.46e)：

```text
gamma |C| X_Cdot = sum_(i in C) t_i.             (40.47a)
```

所以 single polar probe 已经足以移动 component COM；这正是旧 pair-only world 缺失的
external momentum channel。

### 40.47.2 两个原本分离的 material 可以靠一笔真实 probe 自动并成一个 component

取两个 material，初始距离

```text
r(0)=11/8,
```

故严格在 cohesive cutoff `r_c=5/4=10/8` 外。只让第一个 material 带初始 free resource

```text
e_0=1,
```

并把环境节点放在 exchange cutoff 外；两个 material 在进入 `r_c` 前也没有 material
diffusion。polar persistent state为0。

全部使用当前 frozen constants

```text
kappa_s=4,
p_max=1/5,
e_half=1,
active_force_scale=1,
maintenance_rate=1/10,
gamma=1,
tau_p=1.                                           (40.47b)
```

出生 maximum probe amount仍为

```text
a_p=(1/5)/(1+4/5)=1/9.
```

考虑正测度 event cylinder

```text
1/10 <= q <=101/1000,
n_target dot v >=1/2,
T_p>=8.                                             (40.47c)
```

出生 debit 后

```text
e(0+)>=1-4(101/1000)=149/250.                      (40.47d)
```

在首次接触前没有其他机械/resource coupling，所以 exact

```text
x_dot=phi(e)q v,
e_dot=-(1/10)phi(e)q-phi(e)^2 q^2.                 (40.47e)
```

因 `phi(e)=e/(1+e)<=e`：

```text
e_dot
 >=-[ (1/10)(101/1000)+(101/1000)^2 ] e
 =-(20301/1000000)e.                               (40.47f)
```

令 `lambda=20301/1000000`、`E=149/250`，则

```text
e(t)>=E exp(-lambda t).
```

因此沿 probe direction 的8单位位移满足

```text
L
 >=(1/10) integral_0^8
      [E exp(-lambda t)/(1+E exp(-lambda t))] dt

 =(1/(10lambda))
   log[(1+E)/(1+E exp(-8lambda))].                 (40.47g)
```

不用浮点指数也可严格判。使用

```text
exp(-x)<=1/(1+x),
log z >=(z-1)/z,  z>=1,
```

逐项有理化得到

```text
L
 >14900000/57975099
 >1/4.                                             (40.47h)
```

而 (40.47c) 给 target-direction displacement

```text
n_target dot Delta x >=L/2>1/8.                   (40.47i)
```

这严格超过从 `11/8` 到 `10/8` 所需的 `1/8`。所以在 `T_p=8` 前必有 first time

```text
r(t)=5/4,
```

且 polar traction 在该点仍指向目标，故继续进入 finite pair support；从这一刻起两个原本
单独的 connected components 自动变成一个 component。没有 `grow()`。

### 40.47.3 event cylinder 的概率不是零测集合

因为 `q=(1/9)u`，(40.47c) 的 amplitude interval对应

```text
u in[9/10,909/1000],
```

宽度 `9/1000`。二维 uniform polar orientation满足

```text
P(n_target dot v>=1/2)=1/3,
```

指数 lifetime 给

```text
P(T_p>=8)=exp(-8)>0.
```

所以 conditional-on-birth 的该 cylinder 概率至少

```text
(9/1000)(1/3)exp(-8)
 =(3/1000)exp(-8)>0.                               (40.47j)
```

而 `e=1` 时 birth hazard `nu_probe phi(e)=1/2>0`。因此这是 runtime 真随机过程中的
open-support event，不是人为摆一条 trajectory。

判定：**§40.45B 理论关闭：current fixed-N representation 在补齐 polar order 后，已有
一个使用现有常数、有限资源、严格正概率的 free-material capture witness。增长仍只是
普通 finite-range pair support 的连通分量变化；没有 cell id 或 growth API。**

## 40.48 finite-resource finite-time scission 有直接 polar bridge theorem；不再依赖 continuum neck 假设

§40.45.1 只淘汰 exact D3 intact-wheel 的直接 edge-loss；它没有证明通用 material 不能
scission。补齐 substrate traction 后，可以在最小两材料 bridge 上直接给 finite-time theorem，
因此不再借 §18.1 未实现的 incompressible continuum kinematics。

### 40.48.1 current CohesiveBond 的 tensile force硬上界仍是6

在 `1<=r<=5/4`，令

```text
f(r)=dU_b/dr
     =24 x(1-x),
x=4(r-1) in[0,1].
```

所以

```text
0<=f(r)<=6,                                        (40.48a)
```

最大值在 `r=9/8`；`r=5/4` 时 `f=0`。这完全是现有 ordinary material law。

### 40.48.2 一个有限 polar inventory state 足以在有限时间把普通 bond 推出 support

取两个 material，初始

```text
r(0)=1,
S_1=S_2=0,

(m_1,p_1)=(8,-8 n),
(m_2,p_2)=(8,+8 n),

e_1(0)=e_2(0)=25,                                 (40.48b)
```

其中 `n` 是从1指向2的 bond axis。polar state恰在 Lorentz boundary，是合法 nonnegative
direction population。其 structure inventory已经由过去真实支付：每端

```text
kappa_s m=32,
```

所以这张 witness 的每端 local available resource `e+kappa_s m=57`，两端总量114，
严格有限。scission interval 中令 polar credit为0，因此 material part `(m,p)` 不再增长/
remove；collinear mechanics 的 local spin也为0。

由 symmetry 两端始终有同一个 free resource `e(t)`。traction magnitude是

```text
tau(e)=8 e/(1+e).                                 (40.48c)
```

只要 `e>=4`：

```text
tau>=32/5=6+2/5.                                  (40.48d)
```

mechanical equation exact 化为

```text
r_dot=2[tau(e)-f(r)].                              (40.48e)
```

结合 (40.48a-d)：

```text
r_dot>=4/5.
```

所以若 `e>=4` 一直成立，则从 `1` 到 `5/4` 的 first-exit time满足

```text
T_cut <=(1/4)/(4/5)=5/16.                         (40.48f)
```

现在反过来结算 resource，关闭 bootstrap。每端 polar work debit为

```text
-t dot v
 =-tau(tau-f(r))
 >=-tau^2
 >=-64,                                           (40.48g)
```

且 maintenance

```text
>=-(1/10)m=-4/5.
```

故在 first-exit 前

```text
e_dot>=-324/5.                                    (40.48h)
```

结合 (40.48f)：

```text
e(t)
 >=25-(5/16)(324/5)
 =25-81/4
 =19/4
 >4.                                              (40.48i)
```

所以用于推出 (40.48f) 的 `e>=4` bootstrap严格自洽；无需数值积分。

在 first hit `r=5/4` 时 ordinary cohesive force exact 为0，而 `tau>0`，因此

```text
r_dot=2 tau>0.                                    (40.48j)
```

trajectory 严格穿出 finite support。两 material 之间再没有任何 pair interaction，
一个 connected component自然变成两个；底层没有任何 `split()` 调用。

### 40.48.3 这张 theorem 的语义边界

它证明的是 **canonical material capability + finite-resource reachability condition**：只要
生命此前通过 local credit / resource capture 累积到合法的 opposite polar state，普通
cohesive material本身可以自然断裂。它没有手写“何时应该繁殖”，也不保证任意小身体、
任意资源量都会分裂。资源不足时 traction自然减弱，分裂失败正是物理结果。

polar seed 已由 §40.46.5 从严格0可达；polar-guided free-material capture 又由 §40.47
给出 strict positive support。长期如何把这些局部能力组织成高重复率 reproduction 是后续
learning/evolution 的对象，而不应在 physics 里加入 division controller。

判定：**§40.45C--D 理论关闭：现有 CohesiveBond + minimal polar completion 已存在
finite-resource、finite-time、无阈值/无 split 的真实 scission route；growth 与 scission
现在都由同一 local causal structure/resource/mechanics 产生。A124 material capability 的
根理论不再需要先把 actual HEX7 m3+ 的极小 Schur margin证明到最终符号，后者降级为
nematic self-organization characterization，不再阻塞 active-material 实现。**

## 40.49 organized state 必须有连续周转；否则 fixed-N 世界不能长期进化

当前 `LocalStructureField` 的 maintenance debit 是

```text
m_a phi(e) tr(S),

kappa_s=4,
m_a=1/10.
```

但旧方程在 `e=0` 时 maintenance 同时变成0，而已经存在的 persistent `S` 不会因此
消失。这意味着一个完全失去资源的材料可以永久、免费保存组织结构；在 fixed-N 世界里，
历史状态会永久占据材料，最终不存在真正可复用的 blank substrate。这个问题不能用
`if dead: reset()` 修；maintenance 本身必须恢复成热力学上完整的“被动周转 + 主动修复”。

### 40.49.1 现有两个常数唯一给出 organized-state 周转率

令

```text
lambda_org := m_a/kappa_s = (1/10)/4 = 1/40.       (40.49a)
```

对任意 persistent organized amount `X`，其被动材料周转与资源驱动修复写成

```text
X_dot_passive = -lambda_org X,
X_dot_repair  = +lambda_org phi(e) X.              (40.49b)
```

于是净率

```text
X_dot_turnover
 =-lambda_org[1-phi(e)]X.                          (40.49c)
```

对 nematic `S`，修复所需资源功率恰为

```text
kappa_s lambda_org phi(e) tr(S)
=m_a phi(e) tr(S),                                 (40.49d)
```

即旧模型已经支付的 maintenance；这里没有新增参数。

若 passive breakdown 的结构自由能全部进入耗散 `D_org`，则

```text
e_dot_repair = -kappa_s lambda_org phi(e) tr(S),
D_dot_org    = +kappa_s lambda_org tr(S).
```

逐点有

```text
d/dt [e+kappa_s tr(S)+D_org] = 0                  (40.49e)
```

（只看 turnover 子系统）。所以旧 maintenance 不是额外损失项，而是恰好维持亚稳组织
结构所需的 repair work；资源不足时 repair 自动失败，结构自然退相。

### 40.49.2 锥不变性与无阈值回收

对 `S>=0`，`-cS` 始终位于 PSD tangent cone 内；corotation 只做正交共轭，credit-driven
growth/removal 仍走既有 PSD tangent projection。因此加入 (40.49c) 不破坏 PSD 正向不变性。

对 §40.46 的 polar Lorentz state `(m,p)`，同一个径向周转

```text
(m,p)_dot_turnover
 =-lambda_org[1-phi(e)](m,p)                      (40.49f)
```

也严格保持 `m>=||p||`。

特别地，资源长期为0时 `phi(0)=0`，因此

```text
S(t)=exp(-t/40)S(0),
(m,p)(t)=exp(-t/40)(m,p)(0).                       (40.49g)
```

任意 `epsilon>0` 都在有限时间

```text
T >=40 log(X_0/epsilon)                            (40.49h)
```

后进入 `epsilon`-blank。没有 death flag、没有 reset event、没有 component id；重新获得
资源后同一材料又可以从近零状态重新被组织。

判定：**fixed-N material recycling 的热力学根门关闭。canonical persistent polar/nematic
实现必须把旧 maintenance 改写成 (40.49b-e) 的 turnover/repair 同一本账；禁止保留“资源
耗尽但结构永久免费保存”的旧语义。**

## 40.50 无 parent-copy 的局部遗传介质：程序也是材料上的亚稳组织态

旧 `_divide_once()` 把 `W/R/G/Q/...` 从一个 parent object 复制给 child object；这与当前
固定材料、身体=connected component、无 `Cell`/`split()` 的 canonical 表示直接冲突。
真正的 heredity 必须在 topology change 之前已经存在于材料上；断裂瞬间不能执行任何
复制代码。

### 40.50.1 最小固定维 heritable state

每个材料单元携带

```text
h_i in [0,1],
z_i in R^d_g,
|z_ik| <= h_i.                                    (40.50a)
```

记

```text
K_g={ (h,z):0<=h<=1, |z_k|<=h }.
```

`h` 是局部 program density，`z` 是连续 heritable trait moment；`h=z=0` 是真正 blank
material。实际材料/学习性状只允许通过预注册的 bounded decoder 读取，例如

```text
theta_i = theta_0 + B z_i,                         (40.50b)
```

其中 `B` 的像预先落在允许的 constitutive interval 内。`z` 不编码任务记忆；它只编码
局部材料/学习动力学性状。学习后的 `W/R/R_cor/G/Q/W_c/H/...` 仍是 somatic state，禁止
在繁殖事件中复制。

### 40.50.2 复制只由当前 contact template 催化；自身程序由 turnover/repair 维持

使用已经存在的 finite-range compact contact kernel

```text
k_ij=(1-(r_ij/r_c)^2)^2 for r_ij<r_c,
k_ij=0 otherwise.
```

定义 local template field。复制 template **只来自当前真实接触邻居，不含 self term**：

```text
T_h,i = sum_{j!=i} k_ij h_j,
T_z,i = sum_{j!=i} k_ij z_j.                       (40.50c)
```

自身 program 的维持严格复用 §40.49 的 passive turnover + resource-funded repair；不再让
self-copy 同时承担 repair。copy attempt rate 复用当前 local material attempt rate
`nu_g,i=nu_probe,i`。baseline 为1；进入 §40.59 的 heritable decoder 后仍是同一个
正的 bounded constitutive rate。program dynamics 为

```text
c_i = nu_g,i phi(e_i)(1-h_i),

h_dot_i = c_i T_h,i
          -lambda_org[1-phi(e_i)] h_i,
z_dot_i = c_i T_z,i
          -lambda_org[1-phi(e_i)] z_i,             (40.50d)
```

其中 `lambda_org=1/40` 已由 (40.49a) 固定。

copy 与 repair 的 resource-equivalent inventory 继续使用同一个 organized-material scale
`kappa_s=4`：

```text
e_dot_gen = -kappa_s [c_i T_h,i
                      +lambda_org phi(e_i) h_i],
D_dot_gen = +kappa_s lambda_org h_i.               (40.50e)
```

于是逐材料 exact 有

```text
d/dt[e_i+kappa_s h_i+D_gen,i]=0                   (40.50f)
```

（只看 program copy/turnover/repair 子系统）。program template 不被消耗；消耗的是
recipient 重新组织自己的 local substrate 与 repair 已有 program 所需的资源。

这个分离是 fixed-N recycling 的必要条件。旧 self-template 在 `e=0` 时给
`h,z ~ exp(-t/40)`，所以 `z/h` exact 不变；重新供能后又有
`h_dot/h=z_dot/z=nu_g phi(1-h)-lambda_org`，任意非零历史残余会按原 normalized genome
self-amplify。也就是说旧 `epsilon-blank` 不是可重编程 blank。现在自身维持只由 repair
完成，复制只由当前真实接触邻居完成。

### 40.50.3 `K_g` 正向不变，不需要 clip

在 `h=0` 时 (40.50a) 强制 `z=0`，且 `h_dot=c T_h>=0`。

在 `h=1` 时 `c=0`，所以

```text
h_dot=-lambda_org[1-phi(e)]<=0.
```

再看任意 coordinate 的两个边界量

```text
d_k^+ = h-z_k,
d_k^- = h+z_k.
```

因为所有 neighbor template 都在 `K_g` 内，必有 `T_h+-T_z,k>=0`。在对应边界
`d_k^+=0` 或 `d_k^-=0` 上：

```text
(d_k^+)_dot
 =c(T_h-T_z,k)-lambda_org(1-phi)d_k^+ >=0,
(d_k^-)_dot
 =c(T_h+T_z,k)-lambda_org(1-phi)d_k^- >=0.        (40.50g)
```

所以整个 `K_g` 是 forward invariant。不存在事后 clamp。

### 40.50.4 相同程序在复制中不会被平均变形

若当前接触的 programmed neighbor template 都满足

```text
z_j=q h_j                                             (40.50h)
```

其中同一个 `q in[-1,1]^d_g`，则 `T_z=q T_h`。对 recipient 定义

```text
d_i:=z_i-q h_i.
```

由 (40.50d) exact 得

```text
d_dot_i
 =-lambda_org[1-phi(e_i)]d_i.                     (40.50i)
```

所以 blank recipient 的 `d_i(0)=0` 推出

```text
z_i(t)=q h_i(t)                                    (40.50j)
```

对全部时间成立。local catalytic copy 因而精确保留 normalized heritable program；
这不是 parent-state clone，也不是全局参数广播。

若 recipient 不是 exact blank，而还留有旧 program residual `d_i(0)!=0`，则

```text
d_i(t)
 =d_i(0) exp[-lambda_org integral_0^t(1-phi(e_i))ds]. (40.50j2)
```

旧绝对 mismatch 只会衰减，不会 self-template 复燃；新邻居 template 同时提高 `h_i`
时，normalized contamination `||d_i||/h_i` 进一步下降。

### 40.50.5 用当前常数给一个 finite-resource program-acquisition witness

取两个普通 cohesive material 固定在 `r=1`，无 polar/nematic active force，所以 cohesive
force 也为0；source material 初始

```text
h_s(0)=1, z_s(0)=q,
```

recipient 初始

```text
h_r(0)=0, z_r(0)=0,
```

两端 free resource 都取 `e(0)=12`。在 `r=1,r_c=5/4`：

```text
k=(1-(4/5)^2)^2=(9/25)^2=81/625.                 (40.50k)
```

先作 bootstrap `e>=4`，则 `phi(e)>=4/5`。source 从 `h_s(0)=1` 出发，即使完全丢掉
recipient 对 source 的有利 template，也有

```text
h_dot_s>=-(1/200)h_s.
```

所以对 `0<=t<=50`，由 `exp(-x)>=1-x`：

```text
h_s(t)>=exp(-t/200)>=1-t/200>=3/4.                (40.50l)
```

recipient 只保留 source template 下界。对 `0<=h_r<=3/4`：

```text
h_dot_r
 >=(4/5)(1-h_r)(81/625)(3/4)-(1/200)h_r
 =:f(h_r).                                         (40.50m)
```

`f` 在 `[0,3/4]` 严格递减，故

```text
f(h_r)>=f(3/4)=1569/100000>0.                     (40.50n)
```

故从0到 `3/4` 的 first-hit time严格满足

```text
T_75
 <=(3/4)/(1569/100000)
 =75000/1569
 <50.                                              (40.50n)
```

再结算 bootstrap。由 (40.50d-e) exact 有

```text
copy_rate+lambda_org phi h
 =h_dot+lambda_org h.
```

所以 recipient 的 program resource debit小于

```text
4[3/4+(75000/1569)/40]
=4069/523
<8.                                                (40.50o)
```

从12开始仍剩 `>4`。source 从 `h=1` 出发且 `h<=1`，其 program debit在这段时间至多

```text
4(T_75/40)=T_75/10<5,
```

故 source 仍 `>7>4`。`phi>=4/5` bootstrap 自洽。

结合 (40.50j)：**不用环境补能、不执行 grow/copy(parent)、不调任何已有常数，一个 blank
material 在有限资源下 <50 时间单位就必然获得至少75%的同一 local heritable program。**

### 40.50.6 断裂继承是集合限制，不是复制

ordinary pair support 断裂把一个 connected component `C` 变为 `C1,C2` 时，底层 ODE
不执行任何 heredity operation：

```text
(h,z)_after on C1 = (h,z)_before restricted to C1,
(h,z)_after on C2 = (h,z)_before restricted to C2. (40.50p)
```

因此两个后代天然继承断裂前各自空间区域已经存在的 program；分裂前的局部差异也会
原样保留，允许后代不同。旧 `_divide_once()` 的 parent/child clone 语义正式淘汰。

判定：**heredity/capture-program gate 在表示与动力学层关闭。遗传不是新的 cell-level
controller，而是每个固定 material 上一个有资源账、有连续退相、有 contact-catalysed
复制的 local organized state。**

## 40.51 heritable variation 不靠外部 genetic algorithm：复用有限寿命 causal probe

程序 `z` 不能靠外部 population loop 改，也不能在 copy 时无约束加 Gaussian noise。
它直接使用已经建立的 asynchronous finite-lifetime local causal credit。

### 40.51.1 box-cone mutation probe 有完整方向覆盖

固定当前 `(h,z)`，先均匀随机取 trait coordinate `k in{1,...,d_g}`。对该坐标，方向
`s in{+1,-1}` 的可用 margin 是

```text
M_{k,s}=h-s z_k >=0.
```

canonical 只在 `M_{k,s}>0` 的可行 sign 中采样；两个都可行时任意正概率混合都允许，
只有一个可行时就采该 inward sign。复用当前 `probe_max=1/5` 与 `kappa_s`，并像其它
temporary organized state 一样先由真实剩余资源给出 resource-safe 最大幅：

```text
a_{k,s}
 =(1/5) M_{k,s} e
   / [e+kappa_s(1/5)M_{k,s}],
p=a_{k,s}u,  u~Uniform[0,1],
z_probe=z+p s e_k.                                (40.51a)
```

出生时暂借 `kappa_s p`，死亡时只退款同一 principal；因此 `e>=0`，且因为
`a_{k,s}<M_{k,s}`，probe 永远留在 `K_g`。边界只采 inward feasible direction，不做 clip。

原来把 `p` 直接放在 estimator 分母会在 `M_{k,+}!=M_{k,-}` 时让 baseline 与 sign-dependent
幅值相关，不能用于 canonical。正确消 baseline 的变量是**同一已选 sign 内的幅值中心化**。
若 conditional first-order response 为

```text
R(u | k,s)
 =R_0(k,s)+a_{k,s}u s g_k+o(a_{k,s}),             (40.51b)
```

则利用 exact identities

```text
E[u-1/2]=0,
E[(u-1/2)u]=1/12,
```

定义 full-vector sample

```text
Y
 =d_g s e_k [12/a_{k,s}] (u-1/2) R.               (40.51c)
```

对**每个可行 sign 条件**都有

```text
E_u[Y | k,s]=d_g e_k g_k+o(1),
```

因此再对均匀 `k` 取期望，exact 得 `E[Y]=g+o(1)`，**与正负方向可用幅值是否相同无关**。
在 box 边界，只有 tangent-cone 内的方向需要可辨识；唯一 inward sign 已足够给出该坐标的
真实局部导数。全部 heritable trait direction 因而由同一种局部随机 probe 识别；不存在
预写 gene slot 的“哪个方向值得变异”。persistent update 再走 `K_g` tangent cone。

probe lifetime、fixed-gain estimator 和 outcome 继续复用当前真实材料性状
`tau_p=1, credit_gain=0.05`；评价量仍是本地真实 operating-resource consequence，
不是外部 task score。persistent trait change 使用同一个 tangent-projected slow mobility；
因此 evolution 只能发生在 bounded causal credit 已经形成之后。

### 40.51.2 population selection 不需要 global fitness selector

把互不接触的 connected lineages 只作为**诊断分区**。令 lineage `ell` 的 heritable
program amount 为

```text
H_ell=sum_{i in ell} h_i>0,
```

并定义它由真实 local copy/turnover/capture 产生的瞬时 realized rate

```text
r_ell=H_dot_ell/H_ell.
```

令 `x_ell=H_ell/sum_m H_m`。纯代数给出 exact identity

```text
x_dot_ell=x_ell(r_ell-r_bar),
r_bar=sum_m x_m r_m.                               (40.51d)
```

所以 resource capture、survival、growth、scission 造成的 differential reproduction
自动就是 replicator selection；`r_ell` 从不被动力学读取，也不存在外部 fitness ranking。
local causal trait change 只作为 (40.51d) 之外的 heritable variation flux。

### 40.51.3 fixed-N 世界的选择可以反复发生

§40.49 已给出资源耗尽时 polar/nematic organized state 的指数退相；(40.50d) 同样给

```text
e=0 and no live template exposure:
h(t)=h(0)exp(-t/40),
z(t)=z(0)exp(-t/40).                               (40.51e)
```

因此失去资源并长期隔离的 material 会连续回到 blank substrate，随后可被别的 body 再次
capture/program。fixed `N_mat` 不是“一轮增长后永远占满”的封闭槽位系统；选择循环不需要
创建/删除 material，也不需要 population manager。

判定：**遗传、变异、选择、材料回收四件事已经在同一个 local material ontology 内闭合：
没有 parent object、没有 child clone、没有外部 GA、没有 death/reset threshold。**

## 40.52 canonical 神经体不再是 Cell 数组：固定材料上的局部连续神经场

旧 `DivisionLocalErrorField` 还有两个与 A124 ontology 根本冲突的语义：

```text
1. _divide_once() 显式选择 parent/child 并复制 W/R/G/Q/...；
2. _predict() 把所有 cell 的 QH 做 mean/ensemble，哪怕身体已经断成两个 component。
```

前者违背 §21.6/§40.50 的空间继承，后者会在普通 pair support 已经为0以后继续形成
跨身体的中央通信。canonical neural life 因而必须把“神经元数组”根修成**每个固定 material
携带一小块连续神经状态，神经通信只沿当前物理接触支撑发生**。

### 40.52.1 每个 material 的 somatic 神经状态

对固定 material `i` 保留固定维数 `d` 的连续思维状态

```text
H_i in [-1,1]^d.                                  (40.52a)
```

学习后的 recurrent/contact/corollary/predictor/motor 系数全部是该 material 上的 somatic
organized state；它们随 material 移动、随断裂自然分区，但**不写入 §40.50 的 genome `z`，
也不在 capture/fission 时复制**。

任意一个有符号 somatic coefficient 不再裸存成 `a in R`，而写成

```text
(s,a) in L_1 := {s>=|a|}.                         (40.52b)
```

`s` 是这条局部连接占用的组织材料量，`a` 才是有效有符号系数。一个 tensor 只是许多
`L_1` 的直积，不引入 cell identity。

需要的 coefficient family 只有因果语义，而没有 task-specific role：

```text
A0_i[r,s]       : material 内部 recurrent coefficient
AN_ij[r,s]      : material j -> i 的 contact coefficient
AC_i[r,s,q]     : local motor-corollary conditioned recurrence
P_i[a,r]        : 由 predicted hidden state 预测 local observation
M_i[q,r]        : local hidden state -> motor proposal
```

所有 family 的每个标量都使用同一个 (40.52b) organized-state primitive。

### 40.52.2 物理接触就是唯一跨 material 神经图

继续使用普通材料已经存在的 compact support

```text
k_ij = (1-(r_ij/r_c)^2)^2,  r_ij<r_c,
k_ij = 0,                    r_ij>=r_c.            (40.52c)
```

在 predictive phase，material `i` 的 local preactivation 是

```text
u_i^-
 = A0_i H_i
   + sum_{j!=i} k_ij AN_ij H_j
   + AC_i:(H_i tensor c_i)
   + b_i.                                            (40.52d)
```

这里 `c_i` 是 `i` 自己实际发出的 motor descriptor 的内部副本；new sensory sample 不进入
(40.52d)。令已有 hidden time constant 给

```text
beta_r = exp(-Delta t/tau_H,r) in (0,1),

H_i^-[r]
 = beta_r H_i[r]
   +(1-beta_r) phi(e_i) tanh(u_i^-[r]).             (40.52e)
```

下一时刻 local observation `o_i^+` 到达以后，才通过 constitutive receptor `B0` 做
posterior correction。`B0` 是所有数字材料共有的非 task-specific receptor map，不是
learned answer；对当前 A123 `m_o=4,d=8` 可固定为

```text
B0 = [I_4; 0_4],                                   (40.52f)
```

所以它只是保证每个真实 sensory channel 都有一个最小物理入口，不写任何隐藏状态、动作
规则或任务掩码。posterior correction 同样使用

`beta H+(1-beta)phi(e)tanh(local recurrent drive+B0 o_i^+)`，因此感觉只能在 prediction
之后进入。

### 40.52.3 hidden cube 的 exact 正向不变性

对任意 `H_i[r] in[-1,1]`，由 `|tanh|<=1` 与 `0<=phi<=1`：

```text
|H_i^-[r]|
 <= beta_r |H_i[r]| +(1-beta_r)phi(e_i)
 <= beta_r +(1-beta_r)
 =1.                                                (40.52g)
```

posterior correction 是同一种 convex/leaky update，所以同样保持 cube。这个结论与
`A0/AN/AC` 的大小无关；连接强并不能把 hidden state 推出有界区。

特别地，`e_i=0` 时 `phi=0`，

```text
H_i(t+Delta t)=beta H_i(t),                        (40.52h)
```

连续极限就是 `H_dot=-H/tau_H`。失去资源的 material 不会免费永动思考。

### 40.52.4 ordinary scission 自动切断神经通信

设普通 pair support 把一个 component `C` 断成 `C1,C2`。定义成立的瞬间，对任意
`i in C1,j in C2` 都有 `r_ij>=r_c`，因而由 (40.52c)

```text
k_ij=0.                                             (40.52i)
```

于是 (40.52d) 中所有 cross-cut neural term exact 消失；`C1` 的 hidden vector field 不再
读取 `C2` 的 `H`，反之亦然。Jacobian 在两个 component 上自动 block diagonal。

因此：

```text
mechanical support cut
=> neural support cut
```

是同一个 compact kernel 的代数后果；不允许 `_predict().mean(all_cells)`、global attention、
component router 或任何 split callback 重新跨越该 cut。

判定：**神经身体拓扑闭合：body graph 与 neural graph 是同一局部物理支撑，不存在第二张
由软件维护的 cell/network graph。**

## 40.53 somatic synapse 的材料账：零连接可出生，资源耗尽会自然退相

### 40.53.1 同一个 `kappa_s,m_a` 支付神经组织材料

对 (40.52b) 的每条 coefficient，存储自由能定义为

```text
E_syn = kappa_s s,                                 (40.53a)
```

仍取当前已经冻结的

```text
kappa_s=4,
m_a=1/10,
lambda_org=m_a/kappa_s=1/40.                       (40.53b)
```

所以与 polar/nematic/genome 完全一样，somatic synapse 的 passive turnover + active repair
为

```text
(s,a)_dot_turn
 =-lambda_org[1-phi(e)](s,a).                     (40.53c)
```

repair debit 与 passive dissipation：

```text
e_dot_repair =-kappa_s lambda_org phi(e)s,
D_dot_turn   =+kappa_s lambda_org s.               (40.53d)
```

直接相加：

```text
d/dt[e+kappa_s s+D_turn]=0                         (40.53e)
```

（只看该 coefficient 的 turnover/repair）。没有神经专用 maintenance 参数。

### 40.53.2 任意局部有符号 learning credit 的 cone lift

令某条有效系数 `a` 从 local error 得到希望增加 `a` 的 signed credit `g`。不直接 clip
`a`；先在当前 `L_1` 的 tangent cone 上投影

```text
v = Pi_{T_{L_1}(s,a)} (0,g).                       (40.53f)
```

这个投影可以逐情形精确写出：

```text
|a|<s:                    v=(0,g)
a=s>0, g<=0:              v=(0,g)
a=s>0, g>0:               v=(g/2,g/2)
a=-s<0, g>=0:             v=(0,g)
a=-s<0, g<0:              v=(-g/2,g/2)
(s,a)=(0,0):              v=(|g|/2,g/2).           (40.53g)
```

因此在全部情形都有

```text
v_s>=0.                                             (40.53h)
```

特别重要的是 apex：**一个严格为0的 connection 只要收到非零 local signed credit，就会
同时产生正结构量和正确符号的有效系数。** 旧网络依赖 random initialized W/R 的零连接
自锁在表示层被消掉。

复用当前 `growth_mobility=lr_state=1/100`，定义

```text
mu_syn=1/100,
(s,a)_dot_learn=mu_syn phi(e) v.                   (40.53i)
```

因为正标量乘 tangent vector 仍在 tangent cone，`L_1` 正向不变；`e=0` 时 learning exact
停下。

新增组织材料的 principal debit 与 plastic rearrangement dissipation 分别取

```text
e_dot_store =-kappa_s mu_syn phi(e) v_s,
e_dot_plast =-kappa_s mu_syn phi(e)|v_a|,
D_dot_plast =+kappa_s mu_syn phi(e)|v_a|.           (40.53j)
```

于是 learning 子系统也逐点满足

```text
d/dt[e+kappa_s s+D_plast]=0.                       (40.53k)
```

这里第二项不是人为 loss penalty，而是有符号连接在既有组织材料内重排时的不可逆功；
没有新增系数。

### 40.53.3 神经计算本身不能免费

hidden activity 的最低 local metabolic debit 用同一个 `m_a` 定义：

```text
P_think,i
 =m_a phi(e_i) (1/d)||H_i||_2^2.                  (40.53l)

e_dot_think=-P_think,i,
D_dot_think=+P_think,i.
```

由 (40.52g)：

```text
0<=P_think,i<=m_a phi(e_i)<=m_a e_i.               (40.53m)
```

所以 cognition 消耗真实 local resource，但在 `e_i=0` 边界 debit exact 为0，不能把资源
积分穿成负值。大身体要维持更多 active material，总代谢自动随材料数增长；不存在一个
固定 central thinker 免费替全体计算。

### 40.53.4 fixed finite-source world 自动给总神经结构上界

每个 coefficient 的 `s` 都以 `kappa_s s` 进入同一本 free-energy ledger，且
`s>=|a|`。在 closed/finite-source 世界总可用自由能有限，因此

```text
kappa_s sum_all_synapses s
 <= E_free,total(0)+E_source,total(0),              (40.53n)
```

扣除其它仍为非负的库存项后界只会更强。因此所有有效 signed coefficient 都有限；不需要
`weight.clamp()` 才防止网络无限增益。

资源长期为0时，由 (40.53c)

```text
(s,a)(t)=exp(-t/40)(s,a)(0),                       (40.53o)
```

同时 (40.52h) 让 `H` 按自己的 membrane time constant 退相。somatic memory 因而也会在
真正死亡/长期饥饿的材料上连续消失，不需要 reset。

判定：**神经存储、神经塑形、神经活动三者都有 local resource debit；零连接出生与死亡
回收都由连续锥动力学完成。**

## 40.54 A123 在空间材料上局部化：无全局 readout 仍有 exact 一拍 credit

### 40.54.1 local predictor 取代全体 cell ensemble

每个 material 只预测自己的下一份 bounded local observation `o_i^+ in[-1,1]^{m_o}`：

```text
o_hat_i = tanh(P_i H_i^-),
L_i=(1/2)||o_hat_i-o_i^+||_2^2.                   (40.54a)
```

`P_i` 的每个 entry 都是 §40.53 的 `(s,a)` coefficient。全局
`mean_i P_iH_i` 不再属于模型；跨身体 aggregate 只允许作为只读 diagnostic。

记

```text
r_i=(o_hat_i-o_i^+) elementwise*(1-o_hat_i^2).     (40.54b)
```

则希望增加 predictor signed coefficient 的 exact descent credit 是

```text
g_P[i,a,r]
 =-dL_i/dP_i[a,r]
 =-r_i[a] H_i^-[r].                               (40.54c)
```

不需要 BPTT。

### 40.54.2 recurrent/contact/corollary 都得到同一个 postsynaptic local error

由 (40.52e)，定义

```text
delta_i[r]
 =(P_i^T r_i)[r]
  (1-beta_r) phi(e_i)
  (1-tanh(u_i^-[r])^2).                            (40.54d)
```

则 exact 一拍 descent credit 为

```text
g_A0[i,r,s]    =-delta_i[r] H_i[s],
g_AN[i,j,r,s]  =-delta_i[r] k_ij H_j[s],
g_AC[i,r,s,q]  =-delta_i[r] H_i[s] c_i[q].         (40.54e)
```

最后一式就是 A123 的

```text
postsynaptic prediction error
  x presynaptic H
  x own motor corollary c
```

三因子式，只是把原来的 global CE readout 换成真正 local sensory prediction error。
`c_i` 仍然不进入 sensory receptor；new sensory `o_i^+` 仍然只在 prediction 之后进入
posterior correction。因此 A123 的因果分离没有被 A124 身体化破坏。

把每个 (40.54c-e) 的 signed `g` 送入 (40.53f-i)，就得到 resource-funded local
plasticity；没有 autograd through population、没有 replay、没有 global task loss。

### 40.54.3 零 neural state 不再需要 parent clone 或 random W 才能发育

blank/captured material 的 somatic coefficients 可以全部趋近0。唯一 constitutive receptor
`B0` 保证：若 `e>0` 且某次真实 observation `o!=0`，则

```text
B0 o !=0                                             (40.54f)
```

（当前 `B0=[I_4;0_4]` 为 full-column-rank）。所以 posterior correction 从 `H=0` 立即产生
某个 `H!=0`。

当 predictor 仍严格 `P=0` 时，`o_hat=0`，由 (40.54c)

```text
g_P[a,r]=o^+[a] H^-[r].                            (40.54g)
```

只要真实 observation 与当前 hidden activity 都非零，就有至少一个 predictor coefficient
收到非零 credit；由 (40.53g) apex projection 立即出生一个真实 `(s,a)`。P 形成后
`P^T r` 不再结构性为0，随后 A0/AN/AC 也能按 (40.54e) 从 strict zero 出生。

这个 developmental sequence 是方程本身：

```text
constitutive local sensing
 -> H activity
 -> local predictor birth
 -> recurrent/contact/corollary plasticity.
```

没有 `if new_cell: copy(parent.W)`，没有专门 development phase，也没有手写 task mask。

### 40.54.4 原 A123 的表示能力没有丢失

任意有限 signed matrix `W*` 都可在 (40.52b) 中 exact 表示为

```text
a=W*,
s=|W*|                                              (40.54h)
```

逐 entry 成立，所需 organized inventory 为有限的 `kappa_s||W*||_1`。因此单 material
`d=8` 时，§5 已构造的三种 8-state action-conditioned permutation 仍然可以由 `A0,AC`
表示；只是它们现在必须由 local credit 长出来并真实支付组织材料，而不再是免费 tensor。

判定：**A123 的 causal identity 与一拍局部 credit 在 spatial neural material 上保持成立；
旧 global ensemble/readout 不再是必要结构。**

## 40.55 motor 不再是外部 policy API：神经只偏置真实 local polar probe

### 40.55.1 action 与 corollary 是同一个局部物理事件的两份因果副本

§40.46--§40.48 已经有真实、付费、有限寿命的 polar probe；它本身能够推动 material，
并已有正测度 capture witness。canonical motor 不再新增一套力学 actuator，而只改变这
个已有 polar probe 的 proposal。

令 material `i` 的 motor map 给出 unconstrained local proposal

```text
y_i=M_i H_i + xi_i,                                (40.55a)
```

其中 `xi_i` 是同一 `tau_p=1` asynchronous probe process 的局部探索量。用无 clip 的
radial map

```text
c_i = y_i/(1+||y_i||),
||c_i||<1.                                         (40.55b)
```

把 `c_i` 解释成该次 temporary polar descriptor 的方向/相对幅值；实际 polar probe 仍按
§40.46 的 Lorentz realizability、`probe_max=1/5`、库存 debit、active work 与 lifetime
发生。**同一个 `c_i`** 同时复制到 (40.52d) 的 `AC:(H tensor c)`；模型不再从 world
重新读取“自己刚做了什么”。

因此因果图变成

```text
H_i -> local motor proposal c_i -> real polar actuation/world
  \-> exact corollary copy c_i -> predictive neural transition.
```

不存在第二个 policy network、action input channel 或 direct-action readout。

### 40.55.2 primitive exploration 与 mature motor control 是同一条通道

`M_i=0` 时仍有 `xi_i`，所以 §40.48 的随机 polar capture/scission exploration 完整保留；
系统不会因为“还没学会 motor weight”而无法第一次行动。

对 `M_i` 的临时 coefficient probe继续使用 §25.7/§40.51 已有 finite-lifetime causal
credit：outcome 是 probe 真实造成的 local operating-resource consequence，而不是外部
task reward。persistent `M_i` 的每个 signed coefficient仍通过 §40.53 的 `L_1` tangent
flow更新。因此 motor policy 的形成不需要 global reinforcement learner。

§40.48 已经证明随机 proposal 支持中存在正测度 capture event；神经 motor 学习只是让
有利 descriptor 的 proposal frequency/conditional dependence on `H` 改变，不改 force law，
所以不会破坏已证的 primitive material reachability。

### 40.55.3 fission 后 action/prediction 同时局部化

body cut 后 cross-component `k_ij=0`，每边保留各自材料上的 `H,M,AC,P` 与 local
corollary stream。两个新 component 因而立即成为两个独立的 perception-action loops；
不存在“分裂后复制一个中央 policy”的步骤。

判定：**action、corollary、physical work 已经闭到同一个 local polar event；A123 原先
暂缓的 policy 来源现在不再需要单独模块。**

## 40.56 capture、scission 与 neural capacity 现在是同一个生长过程

设当前一个身体 component 为 `C`。它的连续思维维数是

```text
dim H_C=d |C|.                                      (40.56a)
```

当 §40.48 的 polar dynamics 把一个 free material `j` 带入普通 pair support 时：

```text
1. graph 上 j 自动并入 C；
2. §40.50 的 contact-catalysed heredity 给 j 获得 local program；
3. j 自带 constitutive B0，所以有资源/感觉时 H_j 可从0活动；
4. §40.54 的 local error 可从 strict-zero 生出 P_j 与 contact/recurrent/corollary synapse；
5. 不调用 grow()，dim H_C 自动从 d|C| 变成 d(|C|+1).   (40.56b)
```

ordinary scission 则反向把一张 contact/neural graph自然变成两张；每边状态只是原材料集合
的限制。于是“数字神经自己长”和“身体自己长”不再是两个系统。

对任意 physical contact graph `G_C` 上的有限 signed local recurrent network，只要目标
edge `(j->i)` 在 `G_C` 中存在，就可逐 coefficient 用 (40.54h) exact 表示。因此新表示
没有因为资源化/局部化丢掉任意**contact-local** signed RNN 的表达能力；增长材料会线性
增加可用状态维数和潜在 local connections。

这不等于“已经数学证明 通用智能 必然涌现”。严格结论是：**canonical architecture 不再有
软件写死的 cell count/split/readout bottleneck；认知容量只能通过真实捕获材料与局部
组织增长，且每一份新增容量都付资源。**

## 40.57 训练前的神经-生命理论门

到本节为止，理论上允许进入实现的 canonical 根结构必须同时满足：

```text
material ontology:
  fixed N_mat；body=ordinary compact-support connected component

active material:
  polar first moment + nematic second moment；同一 resource/credit ledger

growth/scission:
  positive-measure active capture witness；ordinary-bond finite-resource scission

recycling:
  lambda_org=1/40 continuous turnover/repair；无 death/reset

heredity:
  local (h,z) contact-catalysed copy；无 parent/child clone

variation/selection:
  bounded local trait probes + physical differential reproduction；无 external GA

neural body:
  H_i on fixed materials；cross-material term only through ordinary contact kernel

continuous thought:
  H cube invariant；e=0 时自然 leak，不 reset

somatic plasticity:
  signed coefficient=(s,a), s>=|a|；zero connection 可由 local credit 出生

neural energy:
  storage/repair/plastic motion/thinking 全进入 local e/D ledger

causal learning:
  local prediction -> exact one-step recurrent/contact/corollary credit

action:
  neural motor 只 bias 已有 physical polar probe；同一 descriptor 形成 corollary copy

topology:
  capture 自动增加 d 个 neural states；ordinary scission exact 切断 cross-body neural terms

forbidden:
  _divide_once / split_accumulator / parent_of
  copy(parent.W/R/G/Q/...)
  global mean/ensemble readout feeding dynamics
  component id/controller/router
  global fitness ranking or population manager
  replay/BPTT/world-truth input
```

判定：**A124 从“结构会不会出生”的局部门，已经提升为一个统一的数字神经生命理论：
材料、动作、局部神经、遗传、增长、断裂和选择共享同一 fixed-material ontology。旧 HEX7
m3+ strict Schur 证书保留为 nematic spontaneous-organization characterization，但其
D3->cutoff 路线已被 no-go 定理淘汰，不再阻塞 canonical active-material 实现。**

本节仍然只授权“统一实现”，**不授权训练**。训练授权必须等 canonical 源码完成根替换后，
最后一次集中验收确认源码没有旧 `_divide_once`/global-readout/免费神经组织旁路，且本节
全部资源与因果恒等在实现中逐项对应。禁止在实现过程中靠 morphology trial、参数扫描或
task score 反过来修改这些已冻结方程。

## 40.58 command 与 unbiased causal probe 必须在同一 polar order 内可辨识分解

把 §40.46 的固定 inverse-covariance estimator 与 §40.55 的 motor bias 逐式对齐会得到
一个不能忽略的 identifiability 条件：§40.46q 使用

```text
u~Uniform[0,1], v~Uniform(S^(d-1))
```

的 exact centered covariance；若直接把同一个 `(u,v)` 分布改成由 `M H` 偏置的分布，
仍使用 (40.46q)，则 baseline outcome 会与 descriptor 相关，固定 inverse covariance
不再给 unbiased first-order polar credit。canonical 禁止靠“motor 开启时暂停结构学习”
这种条件补丁解决它。

### 40.58.1 唯一物理 polar order，两个可辨识 temporary causal components

polar material 只有一条 constitutive traction law，但 temporary order 分解为

```text
(m,p)_eff
 =(m,p)_persistent
 +(m,p)_probe
 +(m,p)_cmd.                                      (40.58a)
```

其中

```text
(m,p)_probe=q(1,v),
q=a_probe u,
u,v 保持 §40.46 的独立均匀分布；

(m,p)_cmd=a_cmd (||c||,c),
c=(M H+xi)/(1+||M H+xi||).                        (40.58b)
```

两个 temporary component 都属于同一个 Lorentz cone；Lorentz cone 对加法封闭，所以
总 effective state仍是一个可实现的 nonnegative direction population。mechanics 永远只读
总 `p_eff`：

```text
t=active_force_scale phi(e) p_eff.                (40.58c)
```

因此这不是“probe actuator + motor actuator”两套模块，而是**同一个 active-material
一阶矩中两笔因果上必须可辨识的 temporary inventory**。

### 40.58.2 不新增资源参数；第二笔 temporary amount 从真实剩余资源出生

先从当前 `e` 按 §40.46n 生成 unbiased probe 的 maximum amount

```text
a_probe=p_max e/(e+kappa_s p_max),
q=a_probe u,
e_1=e-kappa_s q >=0.                              (40.58d)
```

再从真实剩余 `e_1` 用**同一个** `p_max,kappa_s` 生成 command capacity

```text
a_cmd=p_max e_1/(e_1+kappa_s p_max),
m_cmd=a_cmd ||c||,
p_cmd=a_cmd c,
e_2=e_1-kappa_s m_cmd >=0.                        (40.58e)
```

两者死亡/撤回时各自只退款自己的 principal inventory；alive 期间 maintenance 与 mechanical
work 都由总 effective polar state统一结算。这里没有 command gain、motor energy scale 或
第二套 lifetime 常数。

### 40.58.3 conditional-on-command，原 polar estimator仍 exact 保持 first-order identity

在一次 event 内把 `(m,p)_cmd` 视为该 event 的 base transaction，unbiased probe descriptor
仍独立采样。对任意固定 command/context `c,H`，完成 outcome 可写

```text
R(u,v | c,H)
 =R_0(c,H)
  +a_probe u[g_m(c,H)+g_p(c,H) dot v]
  +O(a_probe^2).                                  (40.58f)
```

因为 `R_0(c,H)` 与 probe 的 centered descriptor独立，§40.46p-q 的计算逐条件原样成立：

```text
E[Y_m | c,H]=g_m(c,H)+O(a_probe),
E[Y_p | c,H]=g_p(c,H)+O(a_probe).                 (40.58g)
```

再对真实 command/context 分布取期望即可。故 motor control 不破坏 persistent polar
structure 的 causal identifiability。

### 40.58.4 motor coefficient 自己的 finite-lifetime cone probe

`M` 的每个 persistent scalar coefficient仍存为

```text
(s,a), s>=|a|.
```

要估计它的长期 local operating-resource marginal，不直接给 `a` 加 Gaussian noise；临时
借一笔合法 extreme-ray organized state：

```text
(s_probe,a_probe)=q(1,sigma),
sigma in{-1,+1} uniform,
q=a_c u,
u~Uniform[0,1],                                   (40.58h)
```

其中 `a_c` 仍由当前剩余 resource 与同一个 `p_max,kappa_s` 按 (40.58d) 形式确定。cone
对加法封闭，所以 persistent+temporary coefficient 永远满足 realizability。

若完成 outcome 的一阶展开为

```text
R(u,sigma)
 =R_0+a_c u(g_s+sigma g_a)+O(a_c^2),              (40.58i)
```

则由

```text
E[(u-1/2)u]=1/12,
E[u^2]=1/3,
E[sigma]=0
```

得到 exact inverse-covariance estimator

```text
Y_s=(12/a_c)(u-1/2)R,
Y_a=(3/a_c)u sigma R,                             (40.58j)
```

满足

```text
E[Y_s]=g_s+O(a_c),
E[Y_a]=g_a+O(a_c).                                (40.58k)
```

固定事件增益 `credit_gain` 更新该 coefficient 的 local causal credit；persistent change
仍走 `L_1` tangent-cone flow。于是 strict-zero `M` 不需要外部 RL 或预置随机权重，也能由
真实 action consequence 生出。

判定：**§40.46 的 unbiased material identification 与 §40.55 的 learned command 已经在
同一个 polar constitutive law 内严格兼容。实现必须保留这种因果可辨识分解；禁止直接用
motor-biased descriptor喂给 uniform-probe inverse covariance。**

## 40.59 genome 不能直接成为神经信号：遗传只改变有界构成性时间/材料性状

§40.50 只允许 `z` 编码局部材料/学习动力学性状。若把 `z` 直接作为 `H` 的 additive
bias，则即使所有 somatic neural coefficient 与 sensory input 都为0，也可由遗传态直接
产生 neural signal；这会让自然选择把已经求出的 task answer 写进 genome，而绕过
resource-funded development / local learning。该路径正式淘汰。

### 40.59.1 八维 genome 的唯一 canonical decoder

保持 `d_g=8`，并令 `z_k in[-h,h] subset[-1,1]`。八个坐标只乘性调制已经存在的正
constitutive constants：

```text
tau_H,i      = tau_H,0      exp(z_i1),
e_half,i     = e_half,0     exp(z_i2),
alpha_act,i  = alpha_act,0  exp(z_i3),
nu_probe,i   = nu_probe,0   exp(z_i4),
tau_probe,i  = tau_probe,0  exp(z_i5),
beta_A,i     = beta_A,0     exp(z_i6),
mu_plus,i    = mu_plus,0    exp(z_i7),
mu_minus,i   = mu_minus,0   exp(z_i8).             (40.59a)
```

`kappa_s=4`、`m_a=1/10`、`probe_max=1/5`、drag 与 ordinary cohesive law 继续是世界材料
常数，不由 genome 改写。因此 `lambda_org=m_a/kappa_s=1/40` 仍对所有 lineage 相同，
§40.49--§40.51 的 organized-state turnover / heredity 几何不被改写。

由 `|z_k|<=1` 逐坐标严格有

```text
theta_0/e <= theta_i <= e theta_0.                 (40.59b)
```

特别地，`beta_A,0=1/20`，且 `e<3`，故

```text
0<beta_A,i<3/20<1.                                (40.59c)
```

所以 fixed-gain causal estimator 对整个允许 genome 域仍保持 convex update；所有时间常数、
mobility、half-saturation 与 active scale 也严格保持正。

### 40.59.2 no-answer theorem

decoder (40.59a) 只出现在 ODE/Markov transition 的正标量系数中；禁止任何

```text
z -> additive H bias,
z -> predictor logit,
z -> motor descriptor,
z -> sensory channel
```

的直接边。于是当

```text
H=0,
all somatic signed coefficients=0,
local physical observation=0,
```

时，predictive/posterior neural vector field 的每一项都仍为0，与 `z` 的取值无关。即

```text
H(t)=0                                              (40.59d)
```

是任意 genome 下的 exact solution。genome 可以改变“材料怎样学、怎样行动、怎样维持”，
但不能在没有真实感觉/已组织 somatic state 时直接写出一个预测或答案。

### 40.59.3 整个 genome 域上的 finite-resource copy witness

需要重新检查 trait evolution 是否会破坏 §40.50 的 copy witness。取两个 material 在
`r=1` 接触，mutation probe关闭，只看 program copy/turnover。source 初始

`h_s=1,z_s=q`，recipient 初始 `h_r=z_r=0`，两端 `e(0)=18`。

因为 (40.59b) 给 `e_half,i<3`、`nu_g,i=nu_probe,i>1/3`，只要 bootstrap `e_i>=12` 就有

```text
phi_i=e_i/(e_i+e_half,i) >=12/(12+3)=4/5.         (40.59e)
```

在 `r=1,r_c=5/4`，仍有 exact contact weight

```text
k=81/625.                                         (40.59f)
```

§40.50 已经把 self-template 从 heredity 中删除；因此这里不能再用 self-copy 维持 source。
只用真实 turnover/repair，在 `e>=12` 时 `1-phi<=1/5`，所以从 `h_s(0)=1` 出发

```text
h_dot_s>=-(1/200)h_s.
```

因此对 `0<=t<=50`，由 `exp(-x)>=1-x`：

```text
h_s(t)>=exp(-t/200)>=1-t/200>=3/4.                (40.59g)
```

recipient 只保留 source 的真实 contact template。对 `0<=h_r<=1/2`：

```text
h_dot_r
 >=(1/3)(4/5)(1-h_r)(81/625)(3/4)
   -(1/200)h_r
 =:f(h_r).                                        (40.59h)
```

`f` 在该区间严格递减，而

```text
f(1/2)=523/50000>0.                               (40.59i)
```

故 recipient 到 `h_r=1/2` 的 first-hit time严格满足

```text
T_50
 <=(1/2)/(523/50000)
 =25000/523
 <48<50.                                          (40.59j)
```

再关闭 resource bootstrap。由修正后的 (40.50d-e) exact identity

```text
copy_rate+repair_rate
=h_dot+(1/40)h,
```

recipient 在 first-hit 前 `h<=1/2`，因此 program debit严格小于

```text
4[1/2+(25000/523)/80]
=2292/523
<4.383.                                           (40.59k)
```

recipient 从18开始仍 `>13.617>12`。source 因 `h_s(0)=1,h_s<=1`，同一 identity 给

```text
program_debit_s
<=4 T_50/40
=T_50/10
<4.781,
```

所以 source 始终 `>13.219>12`。bootstrap 自洽。

若局部 programmed neighborhood 同属一个 normalized program `z=q h`，§40.50.4 的
`z-qh` exact decay仍成立，因为 decoder 不进入 copy 方程。因此 (40.59j-k) 是**覆盖整个
允许 genome trait 域**的有限资源复制结论，不是为某一组性状调出的 witness。保守目标从
旧 self-template 版本的 `3/4` 降为 `1/2`，但 reachability、program fidelity 与资源闭合
全部仍为严格结论。

判定：**genome 的合法语义关闭：它可以进化材料/学习动力学，却不能作为免费 neural
content；trait evolution 不破坏 heredity 的正性、program fidelity 或 finite-resource
copy reachability。**

## 40.60 跨材料神经不能保存 persistent pair identity；contact 聚合本身就是突触支撑

§40.52 原写法 `AN_ij` 虽然在 forward 中乘 `k_ij`，但它仍给世界中每一对固定 material
永久保存一份 pair-indexed memory。两材料分开后 `k_ij=0` 只让该 memory 暂时不可见；未来
重新接近时旧 pair memory 会复活。这与 §21 的“无 persistent pair state”及
`mechanical support = neural support` 不一致。

### 40.60.1 material-local contact operator

删除 `AN_ij`。每个 material 只携带一个自身的 organized contact matrix `AN_i`，并先形成
瞬时 neighbor aggregate

```text
N_i := sum_{j!=i} k_ij H_j.                       (40.60a)
```

predictive preactivation 改为

```text
u_i^-
 =A0_i H_i
  +AN_i N_i
  +AC_i:(H_i tensor c_i).                         (40.60b)
```

这里所有 persistent neural state 都只有一个 material index；`N_i` 是由当前位置即时计算的
algebraic observable，不保存历史 pair identity。

### 40.60.2 topology cut 与 re-contact 都没有幽灵记忆

若身体断为 `C1,C2`，对 cross-cut pair 有 `k_ij=0`，故 (40.60a) 中 cross terms exact
消失。若很久以后 `i` 与一个不同 material `j'` 接触，进入 (40.60a) 的只是当前
`k_ij' H_j'`；没有任何 `(i,j)` 专属旧 tensor 可以复活。因此

```text
ordinary support cut => neural coupling exact cut,
new support contact  => coupling from current states only.              (40.60c)
```

### 40.60.3 exact local one-step credit仍然存在

§40.54 的 postsynaptic local error `delta_i` 不变。由 (40.60b) 直接微分：

```text
g_AN[i,r,s]
 =-delta_i[r] N_i[s].                             (40.60d)
```

所以 `AN_i` 仍可逐 coefficient 使用 §40.53 的 `L_1` tangent flow 从 strict zero 出生，
而 storage 从 `O(N_mat^2 d^2)` 降为 `O(N_mat d^2)`。新捕获 material 自动进入邻居 aggregate，
不需要 synapse-creation callback。

这一步不再宣称 exact 表示任意 edge-specific weighted RNN；canonical 表示的是没有 pair
object 的 contact-local neural matter。material-specific `H_i,A0_i,AN_i,AC_i` 仍允许不同
位置形成不同处理动力学，但连接身份只能来自当前物理接触与当前邻居状态。

判定：**persistent pair neural state 正式淘汰；神经拓扑与 ordinary material support 在
状态表示和动力学两层同时闭合。**

## 40.61 local observation 必须由物理局部量生成；禁止免费方向记忆与 world truth

§40.54 的 `o_i^+` 若只是一个外部 API 参数，则训练器仍可把 latent truth / target label
直接塞进 predictor，破坏 A123 已建立的因果分离。canonical 必须把最小生命世界的四维
observation 定义成当前物理状态的局部函数。

### 40.61.1 免费 material frame 解析淘汰

当前 ordinary material 是各向同性 point material；其机械状态没有独立 orientation DOF。
若额外保存一个永久 `Q_i in SO(2)` 并让感觉/动作读取它，即使 `Q_i` 不接受 task write，
它仍是一份无需 organized inventory、无需 maintenance、资源耗尽后也不退相的方向记忆。
这与 §40.49/§40.53 已证明的“所有能长期影响行为的组织信息必须付材料账并周转”直接冲突。

所以 canonical **不保存 `Q_i`**。primitive exploration 直接采样各向同性 physical vector；
任何需要长期保存的空间方向都必须是有库存、有周转、按 local rigid spin 客观共转的
physical-vector organized state；见 §40.63。

### 40.61.2 四维最小 objective scalar receptor

记 ordinary material contact density

```text
d_i=sum_{j!=i} k_ij >=0.                          (40.61c)
```

环境节点 `a` 的位置、体积、资源浓度分别为 `y_a,V_a,c_a=C_a/V_a`；material concentration
为 `u_i=e_i/V_m`。继续使用 environment-material exchange 的同一个 compact kernel

```text
K_ai=(1-|y_a-x_i|^2/r_e^2)^2_+.
```

定义 local uptake-gradient vector（只作为当前瞬时物理量，不保存）

```text
g_i
 := sum_a V_a grad_{x_i}K_ai (c_a-u_i),           (40.61d)
```

其中在 support 内

```text
grad_x K
 =4(1-r^2/r_e^2)(y_a-x_i)/r_e^2,                 (40.61e)
```

在 support 外为0；cutoff 处两侧都为0，所以该 receptor 与现有 compact exchange 同样连续。

再记当前 material 的 speed

```text
v_i=||x_dot_i||.
```

四个 canonical sensory channels 定义为

```text
o_i1 =2 phi_i(e_i)-1,
o_i2 =2 d_i/(1+d_i)-1,
o_i3 =2 ||g_i||/(1+||g_i||)-1,
o_i4 =2 v_i/(1+v_i)-1.                            (40.61f)
```

逐项直接有

```text
o_i in[-1,1]^4.                                   (40.61g)
```

无环境邻居时 `g_i=0`；无 material 邻居时 `d_i=0`。没有 component id、目标标签、未来状态
或 hidden world variable。

### 40.61.3 objective identity

对任意全局刚体旋转或反射 `R`：

```text
x->Rx, y->Ry, x_dot->R x_dot.
```

距离、`K_ai`、`d_i` 不变，而 (40.61d) 给 `g_i->R g_i`。正交变换保持向量范数，故

```text
||Rg_i||=||g_i||,
||R x_dot_i||=||x_dot_i||.                        (40.61h)
```

四个 observation channel 全部 exact 不变。故 sensory interface 既没有 global x/y task
axis，也没有免费内部指南针。空间方向能力只能来自 §40.63 的付费 vector organized state
或无持久记忆的各向同性 temporary exploration。

### 40.61.4 causal API 边界

canonical neural transition 只能读取由 (40.61f) 从**当前世界状态**算出的 observation。
训练环境可以改变真实环境节点/source/geometry，从而产生不同感觉；但不得调用

```text
neural_observe(target_label)
neural_observe(latent_world_truth)
```

把不可感知真值送入 core。`B0=[I_4;0_4]` 仍只是 full-column-rank constitutive receptor；
它不携带答案。

判定：**最小 perception loop 闭合为 local physics -> bounded objective scalar receptor ->
posterior correction；A123 的 world-truth shortcut 与免费方向-memory shortcut 同时被结构性
排除。**

## 40.62 causal credit 必须逐样本有界；寿命累计和 `1/a` inverse covariance 正式淘汰

此前 runtime probe 直接累计 `integral_0^T r_i^op dt`，并在 probe 结束时再除以
resource-safe amplitude `a`。这有两个结构性问题：`T~Exp(rho)` 无上界，而 `a->0` 会在
资源接近0时制造 `1/a` 发散。期望有限不等于可执行 credit 有界；在这个问题关闭以前，
heritable update 不能被称为 bounded causal evolution。

### 40.62.1 canonical reachable set 上的 `r_i^op` 有有限硬上界

令 `N=N_mat`。把初始 source、environment resource、material resource、全部 organized
inventory 加上 ordinary cohesive mechanical 可释放量记为

```text
E_* = source(0)+sum C(0)+sum e(0)
      +kappa_s organized_amount(0)
      +48 N(N-1)/2.                               (40.62a)
```

这里48来自当前 ordinary bond：`U_b(0)=47`、`min U_b=-1`，所以每对 material 最多额外
释放48。于是所有时刻都有

```text
0<=e_i<=E_*,
organized_amount_total<=E_*/kappa_s.             (40.62b)
```

当前 cohesive pair force 全域满足 `|f_b|<=96`；§40.59 又给
`alpha_act<3 alpha_act,0=3`。因此任意 material 的 force 和速度可粗界为

```text
F_*:=96(N-1)+3(N+1)E_*/kappa_s,
|v_i|<=V_*:=F_*/drag.                            (40.62c)
```

所有 environment/material compact kernel 都在 `[0,1]`，环境总 volume、conductance、fixed
`N` 都有限；repair/maintenance/thinking 的 organized amount 又由 (40.62b) 有界。因此
transport、nematic work、polar work、repair、temporary maintenance、thinking debit 都是
`(E_*,N,V_*)` 的有限代数组合。故存在一个可从 world 初值和 frozen constitutive constants
直接算出的

```text
R_*<infinity
```

使 canonical reachable set 上逐 material 有

```text
|r_i^op(t)|<=R_*.                                 (40.62d)
```

这是 fixed-N finite-world 的确定性界，不是统计假设。

### 40.62.2 同一 death hazard 同时给 exact bounded causal filter

probe 寿命仍是

```text
T~Exp(rho), rho=1/tau_probe.
```

alive 期间不再保存无界累计和，而保存一个 local leaky state

```text
C_dot=r_i^op-rho C,
C(0)=0.                                           (40.62e)
```

probe death 时定义 outcome

```text
R:=2 rho C(T).                                    (40.62f)
```

因为

```text
C(t)=integral_0^t exp[-rho(t-s)] r_i^op(s) ds,
```

对 `T` 的 exponential density交换积分次序 exact 得

```text
E[R]
=rho integral_0^infinity exp(-rho s) r_i^op(s) ds. (40.62g)
```

这正是原 canonical 要估计的 normalized exponential lifetime value；同时由 (40.62d-e)

```text
|C(t)|<=R_*/rho,
|R|<=2R_*.                                        (40.62h)
```

所以无需 lifetime cutoff、clip 或第二个时间尺度。

### 40.62.3 不再逆掉 probe amplitude；物理 covariance 本身就是合法 metric

polar probe 的条件一阶展开仍写成

```text
R=R0+a u(g_m+g_p dot v)+O(a^2).
```

runtime sample 改为

```text
Z_m=12(u-1/2)R,
Z_p=3d u v R.                                     (40.62i)
```

于是

```text
E[Z_m|a]=a g_m+O(a^2),
E[Z_p|a]=a g_p+O(a^2).                            (40.62j)
```

`a>0` 只作为真实物理 covariance 的正 preconditioner，不再除掉。结合 (40.62h)：

```text
|Z_m|<=12R_*,
||Z_p||<=6d R_*.                                  (40.62k)
```

genome coordinate probe 同理使用

```text
Z_g=12 d_g sigma e_k (u-1/2)R,                   (40.62l)
```

故 `||Z_g||_inf<=12 d_g R_*`。motor/nematic estimator 也只保留对应 centered descriptor 的
有限线性 covariance map，不再乘 `1/a`。

若不同 trait 的可用 amplitude 不同，得到的是

```text
g_tilde=diag(w_1,...,w_dg)g,
w_k>0                                             (40.62m)
```

（interior 中），因此

```text
g^T g_tilde=sum_k w_k g_k^2>0                    (40.62n)
```

除非真实 gradient 本身为0。persistent update 仍是严格 causal ascent direction，只是采用
真实 probe covariance 作为 metric。

最后，§40.59 已给 `0<beta_A<3/20<1`。fixed-gain estimator

```text
G_(n+1)=(1-beta_A)G_n+beta_A Z_n
```

是 bounded set 的凸组合；`G_0=0` 时自动 `||G_n||<=sup||Z||`。所以 bounded causal credit
现在是逐样本定理。

判定：**所有 executable finite-lifetime credit 统一使用 (40.62e-m)。此前带 `1/a_probe`
的 inverse-covariance 公式只保留为 infinitesimal identification 推导，不再是 runtime
estimator。evolution 的“先 bounded causal credit”硬门至此真正关闭。**

## 40.63 motor/corollary 的空间指标必须是付费 objective organized state

§40.61 已解析淘汰免费 `Q_i`。因此任何能长期保存空间方向并影响行为的 neural coefficient
本身都必须是有库存、有周转的 physical-vector organized state，而不能借一个永久免费
material frame 存方向。

对任一 physical-vector coefficient 定义 Lorentz organized primitive

```text
(s,m),
s>=||m||_2.                                       (40.63a)
```

其 organized inventory 仍为 `kappa_s s`，turnover/repair 仍使用
`lambda_org=1/40`。若 local vector credit 为 `g`，在 strict apex `(s,m)=(0,0)` 的
Euclidean tangent-cone projection exact 为

```text
Pi_L(0,g)=(||g||/2,g/2).                          (40.63b)
```

所以有方向的 motor/corollary coefficient 能从严格零出生，不需要预置方向。

对 `M_i`，每个 hidden coordinate `r` 对应一个真实 physical vector `m^M_{i,r}`。primitive
temporary exploration `xi_i` 直接在物理空间各向同性采样；定义

```text
y_i=sum_r m^M_{i,r} H_i[r] + xi_i,
c_i=y_i/(1+||y_i||).                              (40.63c)
```

同一个 physical `c_i` 直接形成 §40.58 的 commanded temporary polar moment。不存在第二个
坐标变换或 policy actuator。

对 `AC_i`，每个 `(r,s)` 对应一个 physical vector `m^AC_{i,r,s}`。corollary contribution
是 objective scalar contraction

```text
u_cor,i[r]
=sum_s [m^AC_{i,r,s} dot c_i] H_i[s].             (40.63d)
```

因此同一个真实 action descriptor 同时产生机械作用和内部 corollary copy，但内部预测读的
只是它与本地付费 coefficient 的标量关系。

### 40.63.1 rigid motion 下的 objectivity 不需要免费 frame

复用 §39 已由真实近邻相对运动定义的 local rigid spin `Omega_i`。任意 persistent physical
vector coefficient只做

```text
m_dot_rot=Omega_i m,
s_dot_rot=0.                                      (40.63e)
```

因为 `Omega_i^T=-Omega_i`：

```text
d/dt ||m||_2^2 =2 m^T Omega_i m=0.                (40.63f)
```

所以 pure rigid rotation 不改变 realizability、organized inventory 或 maintenance。对全局
正交变换 `R`，physical vector states 与 isotropic exploration都满足

```text
m->Rm,
xi->Rxi,
c->Rc.                                            (40.63g)
```

于是真实 traction按 `R` 旋转，而 (40.63d) 中 dot product exact 不变。

### 40.63.2 local credit 仍是同一 cone flow

`AC` 的 exact one-step physical-vector credit 为

```text
g_AC[i,r,s,:]
=-delta_i[r] H_i[s] c_i.                          (40.63h)
```

`M` 的 long-horizon causal vector credit 由 §40.62 的 bounded finite-lifetime probe产生。
两者都通过 (40.63a-b) 的 Lorentz tangent flow更新，并使用同一个 `kappa_s`、
`growth_mobility`、turnover/repair ledger。`A0,AN,P` 没有 physical-space index，继续使用
§40.53 的一维 `s>=|a|` primitive。

判定：**所有长期方向信息都必须以付费 objective vector organized state存在；primitive
exploration 是无持久记忆的 isotropic physical random vector。canonical 不再有免费
material-frame compass。**

## 40.64 temporary motor 已足以给完整 positive-support reproduction/evolution cycle

§40.48 的两材料 `m=8` witness 证明 ordinary material 可断，但训练前不能把“大 persistent
polar 已经存在”当成 reproduction 前提。这里直接用 §40.58/§40.63 的 temporary command
证明一个 finite-resource scission event。

### 40.64.1 128-material chain 的 tensile 区域正向不变

取共线 ordinary chain，共128个 material，左右各64个；相邻初距都是 `r0=1`，非相邻距
至少2，因此初始只存在 nearest-neighbor ordinary support。令 gap 为 `r_k`、其 tensile
force 为 `f_k=U_b'(r_k)`，两端外侧取 `f_0=f_128=0`。

在所有 gap 仍属于 `[1,5/4)` 时 `0<=f_k<=6`。1-D axial gap equation 是

```text
r_dot_k
=a_(k+1)-a_k+f_(k+1)-2f_k+f_(k-1).              (40.64a)
```

若某个 noncentral gap first hit `r_k=1`，则 `f_k=0`、邻居 `f>=0`，所以
`r_dot_k>=0`；central gap 还多一个正 outward command jump。因此

```text
r_k>=1 for every intact gap                       (40.64b)
```

正向不变；这张 witness 永远不会进入 compression branch，ordinary resistance 的硬上界
确实是6。

### 40.64.2 完整 temporary polar transaction 下必须在160内断至少一条普通 bond

取 baseline genome `z=0`，每 material 初始 free resource `e=500`。考虑一个 local random
event cylinder：各 material 的 command exploration 使左半64个 material 的 physical
axial command component都 `<=-3/4`，右半都 `>=+3/4`；同时 §40.58 独立存在的 unbiased
polar probe 满足其 amplitude variable `u<1/200`。command 与这笔 probe 在该 event
内都不刷新。

作**两笔 temporary principal 发生前** `e>=52` bootstrap。unbiased probe 的 maximum
amount严格 `<1/5`，所以事件柱给

```text
q_probe<1/1000,
kappa_s q_probe<1/250.                            (40.64c)
```

扣掉 probe principal 后仍 `e_1>50`，故 command capacity仍满足

```text
a_cmd>=(1/5)*50/(50+4/5)=25/127,
kappa_s m_cmd<4/5.                                (40.64d)
```

两笔 temporary principal 后仍 `e_2>50`，所以 traction gate有 `phi(e_2)>=50/51`。
unbiased probe 的方向允许最坏地反向，故每 material 的**净 outward polar moment**至少

```text
p_axis
>=(25/127)(3/4)-1/1000
=18623/127000.
```

于是净 outward traction严格满足

```text
tau_net
>=(50/51)(18623/127000)
=18623/129540.                                    (40.64e)
```

分别对左右64个 material 求和，半体内部 cohesive force严格相消；未 scission 前跨左右 cut
只有 central bond，且由 (40.64b) 其 force `<=6`。所以左右半体 COM separation `Delta`
满足

```text
Delta_dot
>=2[tau_net-6/64]
=51829/518160.                                    (40.64f)
```

若没有任何 bond 出 support，则全部127个 gap 都 `<5/4`。`Delta` 是这些 gap 的正权组合，
权重总和恰为64，因此相对初始所有 gap=1 最多增加

```text
64(5/4-1)=16.                                     (40.64g)
```

而 (40.64f) 给

```text
T_cut
<=16/(51829/518160)
=8290560/51829
<160.                                             (40.64h)
```

所以 `<160` 内至少一条 ordinary bond 必然连续穿出 `r_c=5/4`；一个 connected component
自然变成至少两个，没有 `split()`。

### 40.64.3 resource bootstrap 也严格闭合

由 (40.64b)，每 material 至多受两条 `<=6` tensile bond。command polar amount `<1/5`，
unbiased probe amount `<1/1000`，所以总 temporary polar magnitude `<201/1000`。因此

```text
|v_i|<12+201/1000=12201/1000.
```

temporary polar work debit与maintenance合计严格小于

```text
(201/1000)(12201/1000)+(1/10)(201/1000)
=2472501/1000000.                                 (40.64i)
```

两笔 principal 总额 `<4/5+1/250=201/250`。chain material 初始 `h=1` 时，修正后的
§40.50 identity给任意160时间内 program copy+repair debit `<160/10=16`。所以在整个
假定未 scission 的160时间内

```text
e_i
>500-201/250
   -160(2472501/1000000)
   -16
=273737/3125
>87
>52.                                              (40.64j)
```

所以两笔 temporary transaction、mechanical work、maintenance 与 program repair全部结算后，
(40.64c-e) 的 `e>=52` bootstrap仍严格自洽。

### 40.64.4 event cylinder 的概率严格正

`M=0` 时 command exploration仍是 isotropic continuous physical random vector；normalized
descriptor 的 axial component `>=3/4` 或 `<=-3/4` 都对应非空 open set。独立 unbiased
probe 的 `u<1/200` 也是正测度区间。两类 temporary state 的 lifetime 都有 finite positive
hazard，因此128个局部 command/probe 同时进入上述 open sets并在160内不死亡的联合概率
虽然极小，但严格 `>0`。这是一条 runtime support 定理，不是人工 controller。

### 40.64.5 heritable mutation 必须先固化成 persistent genome；temporary probe 禁止直接遗传

§40.51 的 temporary genome probe 可以在其 lifetime 内真实改变 donor phenotype，用来测量
该 trait perturbation 的 operating-resource consequence；但 **contact-copy template只能读取
persistent `z`，禁止读取 `z+z_probe`**。否则一笔尚未经过 outcome 的随机试探会直接进入后代，
绕过“evolution only after bounded causal credit”的硬门。

probe 死亡时，§40.62 的 leaky outcome给出逐样本有界 `Z_g`；fixed-gain credit仍有

```text
||G_g||_infinity<=12 d_g R_*.
```

persistent genome change随后才走 §40.51 的 `K_g` tangent-cone slow flow。只有已经成为
材料 persistent state 的 `z` 才进入 §40.50 的 `T_z`，也才可被新材料复制。因此真正的
heritable variation链唯一为

```text
temporary trait probe
 -> bounded realized consequence
 -> bounded finite-gain causal credit
 -> persistent tangent-cone genome change
 -> contact-catalysed heredity.                   (40.64k)
```

由于每个 interior coordinate/sign/amplitude 都有正概率 probe support，而 nonzero causal
gradient 在 covariance metric 下给严格 ascent direction，persistent variant 的开放邻域仍有
正概率可达；不需要 external GA，也不存在未评价 mutation 直接遗传的旁路。

### 40.64.6 完整 evolutionary cycle 有 finite positive support

§40.47 已给单个 free material 被 polar event捕获的正概率 cylinder；有限次重复可把有限个
预置 free material 逐个并入 body，有限个正概率事件的交仍为正概率。§40.50/§40.59 又给
每个新 material 的 finite-resource program acquisition。随后 (40.64g) 给 ordinary scission。
断裂两边只保留各自已有 material state，因此立即得到两条独立 perception-action-heredity
loop。

所以 canonical 方程内存在全部由 local physical events 组成的有限链

```text
capture free material
 -> copy persistent local program / occasionally copy a credit-qualified variant
 -> increase body + neural material count
 -> temporary-motor ordinary scission
 -> two independently evolving connected components. (40.64j)
```

每个箭头都有 finite-resource witness 和 strict-positive support。结合 §40.51 的 exact
replicator identity，differential reproduction 自动形成 selection；没有 parent/child clone、
fitness ranking、population manager、split callback 或 task score。

判定：**遗传—变异—增长—自然分裂—选择的存在性理论链关闭。训练要发现的是如何把这条
极低概率 primitive cycle 提升为高效率、高稳定性的 reproduction/cognition，而不是再用
实验验证底层是否“允许” evolution。**

## 41. 最终 canonical 根闭环：开放代谢、自催化生命相、bounded credit、无奇点力学与真实代际繁殖

本节是训练前的**最终 canonical 定义**。它直接取代前面已经被静态反证淘汰的 runtime
语义，不允许再把历史 fixture 拼回 canonical：

```text
RETIRED-1: environment C_a 与 material e_i 当成同一种 species 做双向 concentration diffusion；
RETIRED-2: 全世界共享一个会耗尽的 global S_env wallet；
RETIRED-3: h=0 的 raw material 仍自动运行 neural / probe / motor / active structure；
RETIRED-4: executable causal credit 的有界性依赖“初始总能量有限”或 1/a inverse covariance；
RETIRED-5: heredity 只作线性 turnover/contact averaging，导致无模板 living state 必然老死并把
           相邻不同 program 长期平均成 consensus；
RETIRED-6: r=0 只有有限 compression energy、但 pair direction 又需要除以 r 的奇异 cohesive law；
RETIRED-7: Ghat / causal accumulator 作为永久免费 persistent hidden memory；
RETIRED-8: motor exploration xi 只写“isotropic”而没有定义 full-support distribution；
RETIRED-9: 加入 h*phi living gate 后仍直接沿用旧 capture/scission 数值界。
```

§24、§40.16--§40.64 只保留不依赖这些旧语义的代数/群论/局部 lemma。**canonical runtime
只认本节方程。**

### 41.1 fixed material ontology + 自催化 heredity：同一方程同时产生真 blank 与 living basin

世界预先固定

```text
N_mat<infinity,
N_env<infinity,
M_total=N_mat m0=const.
```

ordinary body graph 仍只由

```text
E(t)={(i,j): |x_i-x_j|<r_c}
```

定义；connected component 只允许诊断，不进入动力学。每个 material 的 hereditary state 是

```text
0<=h_i<=1,
|z_ik|<=h_i.                                      (41.1a)
```

`h_i` 是 living-program occupancy；`h=z=0` 才是真 raw substrate。

除 `(h,z)` 本身外，任意 persistent organized amount `X>=0`（polar amount、nematic trace、
scalar/vector somatic coefficient amount 等）继续统一使用

```text
lambda_org=m_a/kappa_s=(1/10)/4=1/40,

X_dot_turn=-lambda_org[1-h phi(e)]X,              (41.1b)
e_dot_repair=-kappa_s lambda_org h phi(e)X,
D_dot_turn=+kappa_s lambda_org X,

d/dt[e+kappa_s X+D_turn]=0.                       (41.1c)
```

因此 `h=0` 时，不论 raw material 已经蓄了多少 `e`，所有旧 neural/actuator organized state 都
严格按 `exp(-t/40)` 退相。

#### 41.1.1 hereditary copy 不是线性 diffusion；它是 self-autocatalysis + occupancy-downhill templating

令

```text
nu_g,i = nu_probe,i,
phi_i  = e_i/(e_i+e_half,i),
k_ij   = ordinary compact contact kernel.
```

当 `h_j>0` 记 `q_j=z_j/h_j`；`h_j=0` 时下面对应权重必为0，所以令 `q_j=0` 只是连续定义。
定义

```text
T_h,i
 =h_i^2
  +sum_(j!=i) k_ij (h_j-h_i)_+,

T_z,i
 =h_i z_i
  +sum_(j!=i) k_ij (h_j-h_i)_+ q_j,

a_i=nu_g,i phi_i(e_i)(1-h_i).                    (41.1d)
```

canonical heredity 唯一写成

```text
h_dot_i=a_i T_h,i-lambda_org h_i,
z_dot_i=a_i T_z,i-lambda_org z_i.                 (41.1e)
```

新 program material 的真实资源账是

```text
e_dot_gen=-kappa_s a_i T_h,i,
D_dot_gen=+kappa_s lambda_org h_i,

d/dt[e_i+kappa_s h_i+D_gen,i]=0.                 (41.1f)
```

没有 self-copy 免费修复：self-autocatalysis 真正把 `e` 变成 program principal；被动 breakdown
则把旧 program free energy 送进耗散。

#### 41.1.2 `K_g` 正向不变；相同 program exact copy；成熟不同 program 不被强制平均

在 `h=0` 有 `z=0` 且 `h_dot>=0`；在 `h=1` 有 `a=0`、`h_dot=-1/40<0`。对

```text
d_k^+=h-z_k,
d_k^-=h+z_k
```

任一边界，self ray 与每个 donor ray 都满足 `1+-q_jk>=0`，而 radial decay 在该边界对
`d_k^+-` 的贡献为0，因此

```text
(d_k^+-)_dot>=0.                                  (41.1g)
```

所以 `K_g={0<=h<=1, |z_k|<=h}` forward invariant，不需要 clip。

若 recipient 与所有实际 higher-occupancy donor 都具有同一 normalized program `q`，则
`T_z=q T_h`。从 blank `z=qh=0` 出发 exact 有

```text
z_i(t)=q h_i(t).                                  (41.1h)
```

更重要的是：两个成熟邻居 `h_i=h_j` 时 `(h_j-h_i)_+=0`，所以不同 `q_i,q_j` 不会因为
“只是接触着”就被 heredity 强制平均。若 material `i` 没有比自己 occupancy 更高的 donor，
mutation 又关闭，则对 `h_i>0`

```text
d/dt(z_i/h_i)=0.                                  (41.1i)
```

因此 hereditary information 是 material-local field，而不是每个 component 只有一个8维 global
genome；一个含 `n` 个 living materials 的身体可携带 `d_g n` 个局部 hereditary coordinates。

#### 41.1.3 真 blank basin 与 living basin 都由现有常数推出

§40.59 的 decoder 给整个允许 genome 域

```text
1/3 < nu_g,i <3,
1/3 < e_half,i <3.                                (41.1j)
```

无 higher-occupancy donor 时，由 (41.1e)

```text
h_dot<=3 h^2-h/40.
```

所以

```text
0<h<=1/240
=> h_dot<=-h/80<0.                                (41.1k)
```

即使 raw material 位于无限持续供能区域，足够小的旧 program residual 也不能靠“高 e”自发复活；
`h=0` 是 exact invariant blank。

另一方面在 `e>=12` 时，由 `e_half<3` 得 `phi>=4/5`。在 `h=3/4` 的最坏 genome 上

```text
h_dot
 >=(1/3)(4/5)(1/4)(3/4)^2-(1/40)(3/4)
 =3/160>0,                                        (41.1l)
```

而 `h=1` 时 `h_dot=-1/40<0`。故

```text
e>=12 => [3/4,1] is forward invariant.            (41.1m)
```

canonical 因而不是“所有 program 终将老死”的线性介质；它有真实的 low-occupancy blank basin
与 high-occupancy living basin。

#### 41.1.4 全 genome 域上的 finite-resource programming theorem

取一个 donor 与一个 blank recipient 在 `r=1`，故

```text
k=(1-(4/5)^2)^2=81/625.
```

两端初始 `e=40`；donor `h_s>=3/4,z_s=q h_s`，recipient `h_r=z_r=0`。在 bootstrap
`e>=12` 下，对 `0<=h_r<=1/3`：

```text
h_s-h_r>=5/12,
1-h_r>=2/3,

h_dot_r
 >=(1/3)(4/5)(2/3)(81/625)(5/12)-(1/40)(1/3)
 =19/15000.                                       (41.1n)
```

所以 first hit `h_r=1/3` 满足

```text
T_1<=5000/19<264.                                 (41.1o)
```

由 `aT_h=h_dot+h/40`，recipient 的 program debit 不超过

```text
kappa_s integral aT_h dt
 <=4[1/3+T_1/120]
 =192/19.                                         (41.1p)
```

donor 从 `h<=1` 出发的 debit 不超过

```text
4(T_1/40)=500/19.                                 (41.1q)
```

故 recipient 仍有 `e>=40-192/19=568/19>12`，donor 仍有
`e>=40-500/19=260/19>12`；bootstrap closed。

达到 `h=1/3` 后，即使丢掉全部 neighbor help，仅 self-autocatalysis 在
`h in[1/3,3/4]` 上给

```text
h_dot
 >=h[(4/15)h(1-h)-1/40]
 >=1/120.                                         (41.1r)
```

所以再经过

```text
T_2<=50                                           (41.1s)
```

必到 `h=3/4`。这段新增 program debit 至多

```text
4[5/12+(1/40)(3/4)50]=65/12.                     (41.1t)
```

recipient 最终仍有

```text
e>=568/19-65/12=5581/228>24>12.                  (41.1u)
```

总 programming time `<314`，且由 (41.1h) exact 获得 donor 的同一 normalized program。

旧 residual 也可严格被新 donor 洗掉。令 `D=z-qh`，只有同一 donor `q` 暴露时

```text
D_dot=[a h-lambda_org]D,

d/dt(D/h)
 =-a [sum_j k_ij(h_j-h_i)_+]/h * (D/h).          (41.1v)
```

所以 donor exposure 期间 relative contamination 单调衰减；不是 reset。

#### 41.1.5 persistent mutation 也必须付重排功

temporary trait probe 仍先经过 §41.4 的 bounded causal outcome；只有 persistent `z` 才能进入
heredity。令 bounded local mutation credit 的 box-tangent direction 为 `v_z`，实际 persistent
rate 为

```text
z_dot_mut=mu_g h phi(e) v_z.                     (41.1w)
```

这笔改变不增加 `h` principal，但它重排 hereditary composition，故必须结算

```text
e_dot_mut=-kappa_s ||z_dot_mut||_1,
D_dot_mut=+kappa_s ||z_dot_mut||_1.               (41.1x)
```

于是 variation 不是免费改参数；`e=0` 或 `h=0` 时又 exact 停止。

所有需要 living machinery 才发生的过程统一使用

```text
chi_i:=h_i phi_i(e_i):

persistent organized growth,
probe / mutation birth hazard,
polar/nematic active traction,
hidden neural drive,
somatic plastic growth,
thinking / fast-memory debit,
motor command temporary order.                   (41.1y)
```

passive cohesive mechanics、environment nutrient capture、material-resource diffusion 与 heredity
templating 本身不读取 body/component id。

### 41.2 环境资源与内部自由能不是同一种 species；canonical 改成守恒的一向代谢捕获

环境节点仍保存 nutrient amount

```text
C_a>=0,
c_a=C_a/V_a.
```

材料 `e_i>=0` 从本节起只表示**已经捕获并转换后的内部可用自由能**。因此旧式
`P_x V_a K(c_a-u_i)` 的反向泄漏在语义上错误：它把内部 ATP-like free energy 与外部 nutrient
当成同一种扩散物。

canonical environment -> material reaction 改为

```text
J_x(a->i)
 =P_x V_a K_ai c_a
 =P_x K_ai C_a
 >=0,                                               (41.2a)

K_ai=(1-|y_a-x_i|^2/r_e^2)^2_+.
```

每一笔仍严格一减一加：

```text
C_dot_a +=-J_x(a->i),
e_dot_i +=+J_x(a->i).                              (41.2b)
```

所以这是不可逆 metabolic conversion，不是资源创造。环境扩散 `J_env` 与 material 内部
`J_m(i->j)=-J_m(j->i)` 保持原定义。

### 41.2.1 外界供能是固定空间 boundary flux，不是一个 global wallet

每个 environment control volume 带固定 source density `s_a>=0` 与 loss density `ell_a>=0`；
二者属于世界几何，不读取 body/component。取消 `sum source_weights=1` 与动态 `S_env`。

```text
I_a=k_src V_a s_a,
L_a=k_loss ell_a C_a,

P_in:=sum_a I_a < infinity                         (41.2c)
```

对任意固定有限世界，`P_in` 是有限硬常数；但累计外界供能

```text
B_in(t)=P_in t                                     (41.2d)
```

没有“跑完一代就耗尽”的人为 horizon。环境方程为

```text
C_dot_a
 =sum_b J_env(b->a)
  +I_a-L_a-sum_i J_x(a->i).                       (41.2e)
```

运输与完整第一定律分别是

```text
d/dt[sum_a C_a+sum_i e_i+D_out-B_in]=0            (41.2f)
```

（只看 transport），以及

```text
E_store(t)+D_total(t)
 =E_store(0)+P_in t,                               (41.2g)
```

其中 `E_store` 包含 environment nutrient、material free resource、全部 reversible organized
principal 与 ordinary cohesive potential；`D_total` 收集 outflow、drag、turnover、thinking、
plastic rearrangement 等全部已定义非负耗散。外界供能只有 (41.2c)，不存在按 body 数量复制的
source。

### 41.2.2 非负性仍是边界定理

`C_a=0` 时 `J_x(a->i)=0`、`L_a=0`，环境扩散入流与 `I_a` 非负，所以

```text
C_a=0 => C_dot_a>=0.                              (41.2h)
```

`e_i=0` 时 `phi(e_i)=0`：living growth、traction debit、thinking、repair、probe birth 与
plastic growth全部消失；metabolic capture 与来自高资源 material 的 `J_m` 只会向内，active
removal/principal refund 也只会增加 `e`。因此

```text
e_i=0 => e_dot_i>=0.                              (41.2i)
```

不需要 post-step clip。

### 41.2.3 morphology selection 的旧一节点公式现在变成 exact，不再需要“内部浓度足够低”

固定一个 environment node，令当前所有 material contact 的总 metabolic capture coefficient

```text
K=P_x sum_i K_ai>=0.
```

节点 exact 满足

```text
C_dot=I-(lambda+K)C.
```

稳态：

```text
C*=I/(lambda+K),
J_capture=IK/(lambda+K),
J_loss=I lambda/(lambda+K),                       (41.2j)

dJ_capture/dK=I lambda/(lambda+K)^2>0.
```

同时

```text
lambda=0 => J_capture=I                           (41.2k)
```

与形态无关。于是真实 loss 仍是资源竞争产生 morphology advantage 的必要环境条件；区别只在于
捕获后的能量现在能留在 material 内部储存，而不会因 `e>c` 自动漏回环境。

### 41.3 ordinary material 先消掉 r=0 奇点；随后才有开放世界 global well-posedness

旧 compression branch 在 `r=0` 只有有限势能，但 vector force 又需要 `(x_j-x_i)/r`，因此强
active forcing 下存在真实 coincidence 奇点。canonical 只改 `r<r0` branch；tensile/scission
branch完全不动。

令

```text
k_c=6 E_b/delta^2,
A_c=3 E_b (r0/delta)^2,
s=r/r0.
```

ordinary pair potential 改为

```text
U_b(r)=
  -E_b+A_c(s+1/s-2),                 0<r<r0;
  -E_b+E_b(3x^2-2x^3),               r0<=r<r0+delta;
   0,                                 r>=r0+delta,

x=(r-r0)/delta.                                   (41.3a)
```

在 `r=r0`：

```text
U_c=-E_b,
U_c'=0,
U_c''=2A_c/r0^2=6E_b/delta^2=k_c.                (41.3b)
```

所以它与原 tensile branch 值、一阶、二阶 exact 匹配；而

```text
lim_(r->0+) U_c(r)=+infinity,
U_b(r)>=-E_b.                                     (41.3c)
```

当前 `r0=E_b=1,delta=1/4` 时就是

```text
U_c(r)=-1+48(r+1/r-2).                            (41.3d)
```

所有 `r>=1` 的 tensile force 仍是

```text
f(r)=24x(1-x),
0<=f<=6,                                          (41.3e)
```

所以 §40.48/§40.64 的 tensile/scission algebra 不变。

现在令 `M=N(N-1)/2`，把 pair potential 全部平移 `+E_b` 后记入非负 stored inventory：

```text
A(t)
 =sum C+sum e+kappa_s*(all reversible organized amounts)
  +sum_pairs[U_b(r_ij)+E_b].                       (41.3f)
```

由开放第一定律，对任意 finite `T`：

```text
A(t)<=A(0)+P_in T=:A_T,
0<=t<=T.                                          (41.3g)
```

任一 compressed pair 必有

```text
A_c(s+1/s-2)<=A_T,

r_ij
 >=r0/[2+A_T/A_c]
 =:r_min(T)>0.                                    (41.3h)
```

所以 coincidence 在任何 finite time 都不可达。compression force 也得到 finite-window 硬界

```text
|U_c'(r)|
 <=(A_c/r0){[2+A_T/A_c]^2-1}<infinity.           (41.3i)
```

active force 对 organized inventory 线性，而这些 inventory 又由 (41.3g) 有界；故所有 material
velocity 在 finite window 有界。

§39 的二维 objective spin 分母也不再有 hidden singularity。存在 contact 时

```text
|omega_i|
 <=max_j |Delta v_ij|/r_ij
 <=2 V_T/r_min(T)<infinity,                       (41.3j)
```

无 contact 时定义 `omega_i=0`。因此 vector/tensor corotation 在 finite window 也有界。

最后，`h,z,H` 分别位于 compact `K_g` 与 hidden cube；§40.59 给 `nu_probe<3`、
`rho_probe<3`，固定 `N` 与固定 event-family 数给出有限总 stochastic hazard。故 canonical hybrid
process 在任意 finite time **无 collision singularity、无 continuous blow-up、无 stochastic Zeno**。

### 41.4 bounded causal evolution 不再读取世界能量上界：直接优化有界 local operating utility

原始 local operating surplus `r_i^op` 继续保留 §24.9 的因果语义：包含真实 nutrient capture、
material 内部 transport、active mechanical resource exchange 与全部 irreversible local costs，
排除 reversible principal transaction。

canonical executable credit 不再直接积分无界实数 `r_i^op`。这里不能写
`r/(1+|r|)`：`r_i^op` 的量纲是 resource/time，分母里的常数必须具有同一功率量纲。
不新增参数；§40.49 已经由两个冻结材料常数唯一给出

```text
r_* := kappa_s lambda_org = m_a = 1/10,            (41.4a0)
```

它正是“一单位 organized material 的基准维护功率”，且 §40.59 明确禁止 genome 改写
`kappa_s,m_a`。用这个已有物理功率尺度把 `x/(1+x)` 饱和律作 odd extension，定义
canonical odd monotone map

```text
psi(r)=r/(r_*+|r|),
|psi(r)|<1.                                        (41.4a)
```

对 lifetime hazard `rho=1/tau_p`，probe 自己保存

```text
C_dot=psi(r_i^op)-rho C,
C(0)=0,

R=2 rho C(T),
T~Exp(rho).                                        (41.4b)
```

于是逐样本 exact 有

```text
|C(t)|<=1/rho,
|R|<=2.                                            (41.4c)
```

交换积分次序：

```text
E[R]
 =rho integral_0^infinity exp(-rho t)
      psi(r_i^op(t)) dt.                           (41.4d)
```

所以 credit 仍是 probe 自身寿命给出的 exponential future utility，只是目标从 raw surplus 改成
严格同号、严格单调、有界的 operating utility；没有 task reward、clip、lifetime cutoff 或
world-energy normalization。

runtime descriptor 不再除 probe amplitude。polar sample 用

```text
Z_m=12(u-1/2)R,
Z_p=3d u v R,                                     (41.4e)
```

逐样本硬界

```text
|Z_m|<=12,
||Z_p||<=6d.                                      (41.4f)
```

genome coordinate sample

```text
Z_g=12 d_g sigma e_k (u-1/2)R                     (41.4g)
```

满足 `||Z_g||_inf<=12 d_g`；scalar/vector somatic coefficient probes 具有同类有限界。
对小 amplitude `a>0`：

```text
E[Z|a]=a Sigma_0 grad J +O(a^2),                  (41.4h)
```

其中 `Sigma_0` 是 descriptor 的正 covariance metric，`J` 就是 (41.4d)。interior 中

```text
(grad J)^T Sigma_0 grad J>0
```

除非真实 gradient 为0；边界只保留 tangent feasible directions。故“不除 amplitude”只改变
物理 preconditioner，不改变 causal ascent 身份。

fixed-gain credit

```text
G_(n+1)=(1-beta_A)G_n+beta_A Z_n,
0<beta_A<3/20
```

是 bounded set 的凸组合，所以 `G_n` 逐样本全程有界。

#### 41.4.1 bounded 不等于可以永久免费保存：C 与 G 都是付费 fast state

probe accumulator 已有 passive leak `rho`；它的 dimensionless active magnitude `rho C` 满足
`|rho C|<=1`。每个 live causal accumulator 额外支付

```text
P_C=m_a chi (rho C)^2,
e_dot_C=-P_C,
D_dot_C=+P_C.                                     (41.4j)
```

所以 `C` 不是一块随 amplitude->0 仍可永久免费存信息的隐藏寄存器。

event-level `Ghat` 也不允许在两次样本之间永久冻结。对任一 credit family，令其解析 sample
bound 为 `Z_*`，canonical trace 是

```text
between events:  G_dot=-rho_G G,
rho_G=1/tau_probe;

at event:        G^+=(1-beta_A)G^-+beta_A Z.      (41.4k)
```

若 `||G(0)||<=Z_*`，则 decay + convex jump exact 保持 `||G||<=Z_*`。同时支付

```text
P_G=m_a chi ||G/Z_*||_2^2,
e_dot_G=-P_G,
D_dot_G=+P_G.                                     (41.4l)
```

失去 living gate 后 `G` 仍按 `rho_G` 被动退相，不会跨“死亡”保存 stale causal advice。

在 stationary local probe stream、event rate `lambda_e>0` 下，取期望 exact 有

```text
d E[G]/dt
 =lambda_e beta_A E[Z]
  -(rho_G+lambda_e beta_A)E[G],

E[G]_*=
 [lambda_e beta_A/(rho_G+lambda_e beta_A)] E[Z]. (41.4m)
```

因此 leak 只乘一个正标量，不翻转 persistent causal direction。任何会跨时间影响后续结构更新的
credit memory 都必须走 (41.4k-l)；禁止另存免费 `Ghat`。

§40.46.5 的 strict-zero polar birth 在新 bounded outcome 下仍 exact：孤立 living material 的
nonzero polar probe 真实消耗资源，所以整个 probe lifetime `psi(r_i^op)<0`，从而 `R<0`；二维

```text
Z_m+||Z_p||
 =6(1-u)|R|>0,  0<u<1.                            (41.4i)
```

Lorentz positive projection仍非零。zero-state birth 与 open-world bounded credit 因而同时成立。

### 41.5 感觉不能丢掉空间方向；方向也不能靠免费 frame 保存

metabolic capture law (41.2a) 的真实 instantaneous spatial derivative是

```text
g_i
 :=sum_a V_a grad_(x_i)K_ai c_a,

grad_(x_i) sum_a J_x(a->i)=P_x g_i.               (41.5a)
```

scalar receptor 继续只给有界不变量

```text
o_i1=2 phi(e_i)-1,
o_i2=2 d_i/(1+d_i)-1,
o_i3=2 ||g_i||/(1+||g_i||)-1,
o_i4=2 ||v_i||/(1+||v_i||)-1,                    (41.5b)
```

而方向本身作为**瞬时 physical vector observable**

```text
q_i^g=g_i/(1+||g_i||)                             (41.5c)
```

存在；它不保存历史，所以不是免费 compass。

当前 contact 还必须保留一阶几何矩，而不能只把所有 neighbor hidden state无方向求和。定义

```text
N_i^0[s]=sum_j k_ij H_j[s],

N_i^1[s]
 =sum_j k_ij [(x_j-x_i)/r_c] H_j[s].              (41.5d)
```

`N^0` 是 scalar，`N^1[s]` 是 physical vector；两者都是当前几何的 algebraic observable，
没有 `(i,j)` persistent state。

每个长期 physical-vector neural coefficient 都使用 §40.63 的付费 Lorentz primitive

```text
(s,b), s>=||b||.
```

令 `B^g_i[r]` 是 gradient receptor vector coefficient，`B^N_i[r,s]` 是 directional contact
vector coefficient。最终 predictive preactivation 唯一写成

```text
u_i[r]
 =(A0_i H_i)[r]
 +(AN_i N_i^0)[r]
 +sum_s B^N_i[r,s] dot N_i^1[s]
 +B^g_i[r] dot q_i^g
 +sum_s B^C_i[r,s] dot c_i * H_i[s].              (41.5e)
```

`A0,AN,P` 是 scalar organized coefficients；`B^N,B^g,B^C,M` 是 vector organized
coefficients；所有 persistent coefficient 都有 principal/turnover，没有 bias、pair memory、Q-frame。

对任意全局正交变换 `R`：

```text
q^g->Rq^g,
N^1->RN^1,
c->Rc,
B^N,B^g,B^C,M -> R*(same vector),                 (41.5f)
```

全部 dot product不变，真实 motor traction按 `R` 变换。空间感知、空间通信与动作因此同时 objective。

### 41.5.1 不再有“sum aggregate 看不见左右”的表示瓶颈

取 collinear material `i` 的两个 neighbor：

```text
x_L=x_i-r n,
x_R=x_i+r n,
k=k(r)>0,
q=r/r_c>0.
```

则

```text
N^0=k(H_L+H_R),
N^1=k q n (H_R-H_L).                              (41.5g)
```

给任意有限 desired left/right signed matrices `W_L,W_R`，取

```text
AN=(W_L+W_R)/(2k),
B^N[r,s]
 =[(W_R-W_L)_(r,s)/(2kq)] n.                     (41.5h)
```

代回 (41.5e) exact 得

```text
AN N^0 + B^N:N^1
 =W_L H_L+W_R H_R.                                (41.5i)
```

所以当前-contact、无 pair identity 的 neural matter 仍能 exact 区分左右邻居并表示任意
nearest-neighbor directed recurrent linear map；方向能力不需要永久 edge object。

local prediction error `delta_i[r]` 对新增 vector coefficient 的 exact one-step credit是

```text
g_Bg[i,r,:]   =-delta_i[r] q_i^g,
g_BN[i,r,s,:] =-delta_i[r] N_i^1[s],
g_BC[i,r,s,:] =-delta_i[r] H_i[s] c_i.            (41.5j)
```

在 vector Lorentz apex，由 `Pi_L(0,g)=(||g||/2,g/2)`，任意非零 local directional error 都能
从 strict zero 生出付费方向 coefficient；没有预置 compass。

### 41.6 neural / motor / somatic dynamics 的最终 living gate

最终 hidden update 把 §40.52 的 `phi(e)` 全部替换为

```text
chi_i:=h_i phi_i(e_i) in[0,1].                    (41.6a)
```

因此任意 local elapsed step 的 leaky map仍满足

```text
|H_i^-[r]|
 <=beta_r |H_i[r]|+(1-beta_r)chi_i
 <=1.                                             (41.6b)
```

并且

```text
h_i=0 => H_i^-=beta H_i,                          (41.6c)
```

所以 raw material 的旧 hidden state 自动退相。posterior sensory correction、recurrent/contact/
corollary credit 中的 postsynaptic gain全部使用同一个 `chi_i`。

somatic coefficient learning：

```text
(s,a)_dot_learn=mu_syn chi_i Pi_T(0,g),            (41.6d)
```

vector coefficient 同理；thinking debit：

```text
P_think,i
 =m_a chi_i ||H_i||^2/d.                          (41.6e)
```

polar/nematic persistent growth、temporary probe/command birth、active traction 同样用 `chi`。
旧“`h=1` 所以旧 witness 数值原样成立”已经淘汰；§41.7--§41.8 会把 heredity debit、`h` decay
与 fast-credit cost 全部重新结算。

genome decoder仍只允许 §40.59 的八个 bounded positive constitutive traits；禁止

```text
z -> H/logit/sensory/motor additive content.       (41.6f)
```

temporary mutation仍必须经过

```text
temporary trait probe
 -> bounded (41.4) consequence
 -> persistent K_g tangent update
 -> contact heredity.                             (41.6g)
```

未经过 causal outcome 的 mutation永远不能进入 `T_z`。

#### 41.6.1 local one-step neural credit 也不能靠 unbounded P 放大成无界 sample

`P` predictor gradient本身因 `|o|,|H|<=1` 有硬界。transition coefficient 的 raw postsynaptic
error可能含 `P^T r`；canonical 只作一个不改方向的 radial normalization：

```text
delta_bar=delta_raw/(1+||delta_raw||_2).           (41.6h)
```

于是 A0/AN/Bg/BN/BC 的 local credit全部用 `delta_bar`。它是原 exact one-step descent block 的
同一个正标量倍数，因此

```text
<grad L, g_bar>
 =-||grad L||^2/(1+||delta_raw||_2)<=0,           (41.6i)
```

且固定 `N_mat` 下 `N^0,N^1` 都有有限硬界。需要跨时间保存这些 neural credit 时同样走
(41.4k-l)；即时 algebraic error 不另建 persistent memory。

#### 41.6.2 primitive motor exploration 的 full support 必须写死在方程里

每次 primitive command event 取

```text
u_c~Uniform(0,1),
v_c~Uniform(S^(d-1)),

xi=[u_c/(1-u_c)] v_c,
y=M H+xi,
c=y/(1+||y||).                                    (41.6j)
```

map `y->c` 是 `R^d` 到 open unit ball 的双射，逆为 `y=c/(1-||c||)`；而 `xi` 对 `R^d` 每个
nonempty open set 都有正概率。因此对任意 finite learned bias `MH`，`c` 对整个 open unit ball
仍有 full positive support。mature policy 不能把 primitive exploration support 学没，也没有新增
exploration scale 参数。

### 41.7 open metabolism 的真实蓄能 + 重算后的 free-material capture theorem

给一个完全 blank material：

```text
h=z=0,
all somatic/polar/nematic organized state=0.
```

由 §41.1，主动成本严格为0。取一个 environment node：

```text
V=1,
s=2,
k_src=1/8,
k_loss=1/8,
P_x=3/4,
K_ai=1,
G_env=0.                                           (41.7a)
```

这是使用旧 canonical `source_inventory=2`、`source_rate=loss_rate=1/8`、`P_x=3/4` 的同一数值
尺度，只把“2”从全局会耗尽钱包改成固定 local boundary source density。

于是

```text
I=1/4,
lambda=1/8,
K=3/4,

C*=I/(lambda+K)=2/7,
J_capture=K C*=3/14.                              (41.7b)
```

blank material 不存在 active debit，所以在该 stationary local source 上 exact

```text
e_dot=3/14.                                       (41.7c)
```

从 `e(0)=0` 到任意预注册有限能量 `E` 的 first hit 满足

```text
T_charge(E)=14E/3 < infinity.                     (41.7d)
```

特别地

```text
T_charge(4)=56/3,
T_charge(40)=560/3,
T_charge(600)=2800.                               (41.7e)
```

所以后续 witness 的全部 finite `e` 初态都由同一 open metabolism 在 finite time真实可达；没有
手工 energy injection。

现在重算 growth 所需的 capture。取一个 living material 初始

```text
h=1,
e=4,
persistent polar/nematic/somatic state=0,
```

与一个 stationary raw target 相距 `11/8`。environment 暂放在 exchange support 外。出生 polar
probe 的 maximum amplitude 是

```text
a_p=(1/5)*4/(4+4/5)=1/6.
```

考虑 event cylinder

```text
1/10<=q<=101/1000,
n_target dot v>=1/2,
T_p>=8.                                            (41.7f)
```

birth principal 后

```text
e(0+)>=4-4(101/1000)=899/250.                    (41.7g)
```

在首次接触前，genetic self-repair 的累计 debit由 (41.1f) 给

```text
kappa_s integral aT_h dt
 =kappa_s[h(t)-1+lambda_org integral h dt]
 <=t/10.                                          (41.7h)
```

probe maintenance+mechanical work逐时刻至多

```text
(1/10)q+q^2
 <=20301/1000000,                                 (41.7i)
```

而 bounded causal accumulator 的 metabolic cost由 (41.4j) 至多 `1/10`。因此整个
`0<=t<=8`：

```text
e(t)
 >=899/250-t/10-(20301/1000000)t-t/10
 >=229199/125000.                                 (41.7j)
```

self-autocatalytic growth非负，所以

```text
h(t)>=exp(-t/40)>=1-t/40>=4/5.                   (41.7k)
```

baseline `e_half=1` 给

```text
phi(e)>=229199/354199.                            (41.7l)
```

故8单位时间内沿 target 的位移严格至少

```text
8*(1/10)*(4/5)*(229199/354199)*(1/2)
 =1833592/8854975
 >1/8.                                            (41.7m)
```

所以必在 probe death 前进入 `r_c=5/4`。amplitude interval 对应
`u in[3/5,303/500]`，宽度 `3/500`；二维方向锥概率 `1/3`，lifetime tail `exp(-8)`，故

```text
P(event | birth)>=(1/500)exp(-8)>0,               (41.7n)
```

而 birth hazard初值 `h phi nu=4/5>0`。这是 **living body 主动靠近 raw material** 的真实
growth witness；raw material 自己不需要 probe 或 locomotion。

### 41.8 重算后的 ordinary scission 是真正 reproduction，不是“断一下再粘回去”

取 §40.64 的 128-material collinear chain，所有 gap初始 `r=1`，全部 material取

```text
h=1,
z=0,
e=600,
all persistent active state=0.                   (41.8a)
```

仍只考虑 tensile branch；§40.64.1 的 first-hit argument与新 (41.3a) 在 `r>=1` 完全相同，所以
所有 intact gap 保持 `r>=1`，ordinary resistance始终 `<=6`。

取一个正测度 command/probe event cylinder：左64个 command axial component `<=-3/4`，右64个
`>=+3/4`；独立 unbiased polar probe满足 `u<1/200`；这些 temporary events 在177内不刷新/不死亡。
§41.6.2 已证明 command 对这些 open sets 有严格正支持。

作 bootstrap `e>=100`。probe principal `<1/250`，所以 command 前 `e_1>99`，从而

```text
a_cmd
 >(1/5)*99/(99+4/5)
 =99/499.                                         (41.8b)
```

probe 最坏反向 moment `<1/1000`，故每 material 的净 outward axial moment至少

```text
p_axis
 >(99/499)(3/4)-1/1000
 =73751/499000.                                   (41.8c)
```

两笔 principal 后仍 `e>99`，故 `phi>99/100`。baseline heredity `nu_g=1`；在
`h=19/20` 边界 self term给

```text
h_dot
 >=(99/100)(1/20)(19/20)^2-(1/40)(19/20)
 =16739/800000>0.                                 (41.8d)
```

所以 whole event 中

```text
h>=19/20.                                         (41.8e)
```

每 material 的净 outward traction因而至少

```text
tau
 >(19/20)(99/100)(73751/499000)
 =138725631/998000000.                            (41.8f)
```

对左右半体求 COM，内部 pair force exact 相消；未断裂前跨 cut 只有 central bond `<=6`，于是

```text
Delta_dot
 >=2[tau-6/64]
 =45163131/499000000.                             (41.8g)
```

若没有任何 bond 出 support，所有127 gap `<5/4`，左右 COM separation相对初值最多增加16；故

```text
T_cut
 <=16/(45163131/499000000)
 =7984000000/45163131
 <177.                                            (41.8h)
```

资源 bootstrap也一并重算。每 material 两条 tensile bond合力至多12，temporary polar amount
`<201/1000`，所以旧 mechanical+temporary-maintenance 上界仍是

```text
2472501/1000000 per unit time.                    (41.8i)
```

genetic self-maintenance累计 debit由 (41.1f) 不超过 `T/10`；live causal accumulator 的
metabolic debit由 (41.4j) 也不超过 `T/10`；temporary principal `<201/250`。因此在177内

```text
e_i
 >600-201/250
      -177(2472501/1000000)
      -177/10
      -177/10
 =126163323/1000000
 >126
 >100.                                            (41.8j)
```

bootstrap严格关闭。于是 `<177` 内至少一条 ordinary bond连续穿出 `r_c`，没有 `split()`。

这一次 cut 已经是**真实 reproduction event**，因为 cut 前每个 material 都有同一 normalized
program `q=0`，而 cut 后两个 nonempty components 都同时满足

```text
h>=19/20,
e>126,
same persistent hereditary program,
cross-component neural coupling=0.                (41.8k)
```

所以两边当场就是两个独立 perception-action-heredity loops；不是“一个 body 拆成两块但只有一边
活着”。每个 daughter 又都能用 §41.7 捕获 raw material，并用 §41.1.4 把其编程到 living basin。

#### 41.8.1 starvation/death/recycling 是能量定理，不是 dead flag

把任一 daughter 移到没有 environment capture、也不与其它 living component交换资源的有限区域。
该 isolated component 的 stored energy有限。heredity 被动 breakdown 始终给

```text
D_dot_gen
 =kappa_s lambda_org sum_i h_i
 =(1/10)sum_i h_i.                                (41.8l)
```

完整第一定律且 `D_total` 单调给

```text
integral_0^infinity sum_i h_i(t) dt < infinity.  (41.8m)
```

由 (41.1e)，`h_dot` 在 compact hereditary state 与 finite component上有统一有限硬界；非负、
uniformly-continuous 函数若积分有限则必趋于0。因此

```text
for every material in the isolated daughter:
h_i(t)->0,
z_i(t)->0.                                        (41.8n)
```

故任意 `epsilon>0` 都在 finite time进入 `h_i<epsilon`。一旦 `h<1/240` 且没有更高 donor，
(41.1k) 又给至少 `exp(-t/80)` 的继续退相。随后 (41.1b)、hidden leak 与 (41.4k) 分别让
somatic/polar/nematic organized state、`H`、credit trace全部连续消失。没有 reset/free_slot。

#### 41.8.2 fixed-N 仍有真正的 replacement generation cycle

一次完整 generation 不定义成“scission后马上原样粘回”，而定义成

```text
living parent
 -> ordinary scission
 -> two viable living daughters
 -> one daughter physically persists
 -> the other daughter loses external capture and continuously becomes epsilon-blank
 -> survivor recontacts that inert material
 -> contact heredity propagates through the finite old daughter
 -> material is reprogrammed into the survivor lineage
 -> next ordinary scission.                       (41.8o)
```

recontact不需要 callback。§41.6.2 的 full-support command允许 living component 对任意方向产生
正投影 traction；component 内部 pair force在 COM 求和时 exact 相消，所以 finite component 可在
finite stored energy下向 inert cluster移动。ordinary support一旦恢复就是 fusion。

reprogramming也不是一句话：旧 daughter 已进入任意小 `h<1/240`；边界 material 接触 survivor
的 `h>=3/4` donor 后，§41.1.4 在 `<314` 内进入 `h>=3/4`。它随后成为下一个 donor；沿 finite
contact graph逐层传播，有限个 material 在有限次 `<314` 步骤内全部可回到 living basin。
旧 program residual 的 relative contamination同时由 (41.1v) 单调衰减。

对任意预注册 finite generation count `G`，这个 cycle只需有限个 open command/probe cylinders和
有限总能量；§41.7d 可在开始前由真实 boundary flux存入任意给定 finite energy。因此完成前 `G`
代的联合 support 是有限个 strictly-positive probabilities 的乘积，仍严格 `>0`。这里不声称某条
预指定 infinite random sequence 本身有正概率；严格结论是：**fixed N 不存在结构性的 finite
generation ceiling。**

### 41.9 continuous thought、growth 与 evolution 的最终信息边界

已有 material 上的 `H_i`、somatic coefficient、physical-vector coefficient 从不在 scission 时复制；
ordinary cut 只把当前 material 集合分成两边。cross-cut `k_ij=0`，所以两边立即成为两个独立
perception-action loops；每边已有 `H` 连续保留，不发生 reset。newly captured material 的 `H`
从自身状态发育，不 clone parent memory。

一个 living component `C` 的 continuous state dimension仍是

```text
d |C| + its local organized coefficients.         (41.9a)
```

捕获 fixed raw material会真实增加可用 state sites；scission 会真实分开 communication graph。
§41.5.1 又证明 contact-local neural matter没有“所有邻居求和后无法定向路由”的硬瓶颈。

hereditary capacity也不是“每个身体永远只有一个8维 vector”。由 (41.1i)，在同 occupancy 的成熟
material之间不同 `q_i=z_i/h_i` 不会被 contact 自动平均；局部 mutation又逐 material发生。因此
一个 `|C|`-material body 的 hereditary field 本身有 `d_g|C|` 个局部 coordinates，并随真实
material capture线性增长。固定的是 local substrate alphabet，不是一个 component-level genome
object。

selection 仍是 §40.51 的代数恒等式：对诊断 lineage amount `H_l>0`，

```text
x_dot_l=x_l(r_l-r_bar).                            (41.9b)
```

动力学从不读取 `x_l,r_l,r_bar`。variation 只来自 (41.6g)，reproduction 只来自 ordinary
capture/scission/reprogram，外界唯一标量资源来自 (41.2c)。因此不存在 population manager、
global fitness、task score 或 lineage controller。

### 41.10 最终训练前总定理

把 §21、§40.45--§40.64 中未被本节 RETIRED 的 lemmas 与 §41.1--§41.9 合并，canonical 现在同时
满足以下**同一套方程**的结论：

```text
1. fixed material mass / fixed state-carrier count；无 Cell spawn/delete；
2. body、mechanical support、cross-material neural support 是同一 ordinary compact graph；
3. compression energy在 r->0 发散，finite-time energy bound严格排除 coincidence singularity；
4. tensile branch与 max resistance=6 保持不变，旧 scission tensile algebra仍合法；
5. environment nutrient -> internal free energy 是局部守恒 one-way metabolic conversion；
6. 外界是 fixed-space finite-power boundary flux；无 global finite wallet；
7. 任意 finite time stored inventory、force、velocity、objective spin 与 stochastic hazard有界；
8. h=0 是 exact blank；h<1/240 是无 higher donor 时的严格 decay basin；
9. e>=12 时 h in[3/4,1] 是整个 genome 域上的 living invariant basin；
10. blank material 在 e=40 下由一个 living donor于 <314 内进入 h>=3/4，资源账严格关闭；
11. heredity保留 normalized program，equal-occupancy mature neighbors不被强制 consensus；
12. mutation先经过 bounded local causal outcome，persistent z rearrangement本身也真实付能；
13. executable credit逐样本有界，无 1/a divergence；C/G 都有 leak 与 metabolic debit；
14. polar + nematic + somatic organized matter共享同一 principal/turnover/mechanical ledger；
15. primitive command对整个 open unit ball有 full positive support，learned M 不能消灭探索支撑；
16. living body capture raw material 有重新结算后的 finite-resource positive-support witness；
17. raw material 可由 open metabolism在 finite time蓄到任意预注册 finite e；
18. 128-material ordinary scission在 e0=600 下严格 T_cut<177 且 e>126；
19. scission 两边同时保持 living program与独立 neural loop，因此该 cut 是真实 reproduction；
20. isolated daughter 的 integral h 有限，h,z 与全部旧 organized/fast state连续退相，无 reset；
21. survivor可重新接触并逐材料重编程 inert daughter，形成 fixed-N replacement generation cycle；
22. 对每个 finite G，前 G 代真实 generation cycle具有 finite-time strict-positive support；
23. scalar + paid physical-vector neural coupling objective/local，无 pair identity/free compass；
24. 两邻居方向可 exact 分离，nearest-neighbor directed recurrent map不丢表示能力；
25. local neural credit使用 bounded descent-direction sample；持久 credit memory不得免费保存；
26. continuous H 随 material 保留，scission只切通信、不 clone/reset H；
27. hereditary information是 material-local field，容量随 body material count增长；
28. genome不能直接写 H/logit/sensory/motor answer；
29. selection仍是 differential physical reproduction 的 exact replicator identity；
30. parent/child clone、population manager、global fitness/task reward、component controller均不存在。
```

这套理论证明的是：**底层数字神经生命已经不存在“方程根本不允许它生长、蓄能、方向感知、
分裂、遗传、变异、选择或反复循环”的结构性缺口。** 它不把“通用智能 必然涌现”伪装成数学定理；
通用智能/高效 reproduction/cognition 属于这套已闭合 substrate 上要由真实学习与进化找到的高阶组织。

**训练前理论门到这里 PASSED。** 这不是“通用智能 必然涌现”的伪定理；严格证明的是 substrate 已经
同时允许并闭合：生存、死亡、真 blank、局部遗传、局部变异、材料捕获、方向行为、真实繁殖、
fixed-N 材料回收、重复代际选择、连续神经状态与资源/因果账。

下一步只允许一次 canonical 根实现：源码必须逐式对应 §41，并从 canonical 路径删除 old finite
wallet、reverse environment exchange、finite-at-zero compression、旧线性 heredity、h=0 active
physiology、persistent pair neural state、free compass、free Ghat、undefined xi、1/a runtime credit 与
parent-copy。实现完整以后只做一次集中最终一致性验收；验收不得反过来调理论参数。
