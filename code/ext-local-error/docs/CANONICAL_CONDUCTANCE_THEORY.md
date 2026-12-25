# CANONICAL_CONDUCTANCE_THEORY：H 尺度条件与顺序任务

日期：2026-10-29  
状态：**理论稿；不写代码、不跑实验**

---

## 1. cue identity 不算

cue identity 关电导也能 1.0，说明它不需要电导。  
不能拿它证明电导必要。

---

## 2. H 尺度条件

### 2.1 一步更新

```text
H' = beta H + (1-beta) gate * tanh(W_c V + R H + b)
beta = exp(-dt/tau_H)
```

两个历史 A、B 在 query 的差：

```text
delta_H[i,r] ~= (1-beta) gate_i (1-tanh^2) W_c[i,r] * delta_V[i]
```

明确：`delta_V` 是 A、B 的差，不是绝对幅度。

### 2.2 逐细胞读出

Q 是每个细胞自己的 `[d,z]` 矩阵，Q_i 不能当成全局 Q。

```text
delta_z[i] = Q_i delta_H[i]
```

逐细胞下界：

```text
||delta_z[i]|| >= sigma_min(Q_i) * (1-beta) * min_r|W_c[i,r]| * |delta_V[i]|
```

### 2.3 Q 的夹紧

Q 被 `max_weight` 夹住：

```text
sigma_min(Q_i) <= ||Q_i||_F <= max_weight * sqrt(d*z)
```

上界是白送的；下界 `sigma_min(Q_i)` 必须作为初始化证书检查，不能假设。

### 2.4 softmax margin

C 类，目标概率至少 1-eps：

```text
m0 = ln(C-1) + ln((1-eps)/eps)
```

12 类、eps=0.1：

```text
m0 = ln(11)+ln(9) ~= 4.59
```

### 2.5 条件

```text
min_i [ sigma_min(Q_i) * (1-beta) * min_r|W_c[i,r]| * |delta_V[i]_min| ] >= m0
```

三项都有来源：

```text
m0      类别数 + 目标概率
delta_V 两种历史在 query 的电导差
Q/W_c   结构尺度；Q 的下界由初始化证书给出
tau_H   由 dt 和 1-beta 决定
```

不满足时改结构尺度（W_c 初始化、tau_H、Q 上限），不是试到过。

---

## 3. 顺序任务

### 3.1 任务

4 个 cue，12 个有序对：

```text
A: cue1 -> 等待 d1 -> cue2 -> 等待 d2 -> query(zero)
B: cue2 -> 等待 d1 -> cue1 -> 等待 d2 -> query(zero)
target = 有序对类别（12 类）
```

query 输入都是 zero；A/B 的瞬时输入相同，只有电导历史不同。

### 3.2 main 必须锁死

```text
R = 0
continuous_input_trace = False
input_trace_drive = False
binding_trace_drive = False
conductance_synapse = True
```

原因：输入迹默认是开的，若不锁，加法路径自带历史，main 可能靠迹过关，电导功劳说不清。

### 3.3 无记忆加法不可分

消融 A：

```text
conductance_synapse = False
continuous_input_trace = False
input_trace_drive = False
R = 0
```

query 时 x=0：

```text
H = tanh(W*0 + b) = 常数
```

A/B 完全相同，数学上不可分。

### 3.4 训练 / held-out

```text
12 个有序对
训练 9 个
held-out 3 个
chance = 1/12 = 0.0833
3 seeds
4000 episode / seed
阈值 seen/held-out >= 0.80
```

### 3.5 表示检查（学习前）

query 时刻收集 12 个 V/H：

```text
V 两两最小距离 > 1e-3
rank([V,1]) = 12
H 两两最小距离 > 1e-3
```

表示检查不过，不进入学习验收；先分清是表示/尺度还是读出泛化。

---

## 4. 消融（四个）

### A. 去电导 + 去输入迹

见 3.3。预期顺序不可分，held-out 接近 chance。

### B. 去驱动

```text
conductance_synapse = True
W_c.zero_()
```

预期历史进不了 H，held-out 接近 chance。

### C. 去异质投影

```text
conductance_synapse = True
W_c 的 d 列绑成相同
```

预期 H 的 d 维塌成一维，可分性下降。

### D. 关电导但保留输入迹

```text
conductance_synapse = False
continuous_input_trace = True
input_trace_drive = True
R = 0
```

目的：证明“光有输入迹”也不够，电导仍然必要。  
若 D 也能过，说明任务仍可由迹解决，main 不成立。

### 判据

```text
main held-out >= 0.80（3/3）
每个消融至少 2/3 seeds 下降 >= 0.20
```

---

## 5. 理论闸门

```text
H 尺度：逐细胞不等式（已定义）
main 锁：R=0/输入迹关/binding关（已定义）
顺序任务：无记忆加法不可分（已证）
表示检查：先于学习（已定义）
消融：A/B/C/D 四个（已定义）
```

判定：

```text
理论：通过（条件性）
前提：初始化证书满足第 2.5 节不等式
```

不满足证书，不跑 main。

---

## 6. 不做什么

```text
不用 cue identity 冒充电导必要
不把 O(1) 当条件
不试 W_c/tau_H 到过
不跑未预注册任务
```

---

## 7. 一句话

> 顺序任务在 query 把输入清零，无记忆加法数学上不可分；H 尺度由逐细胞 sigma_min(Q_i)、W_c 最小列、delta_V 和 softmax margin 决定；main 必须锁 R=0、输入迹关、binding 关，并用第四个消融证明光有迹不够。

---

## 8. 证书只证明“可分”，不证明“可训练”

### 8.1 缺失的条件

证书保证了：

```text
rank / margin / 饱和 / Q 稳定性
```

但没有保证：

```text
初始 logits 不饱和
softmax 还有梯度
```

Q=160、H~0.37 时，初始 logit 可能已经很大：

```text
softmax 接近 one-hot
cross-entropy 梯度接近 0
训练几乎不动
```

这能解释：

```text
seen 只到 0.33-0.56
held-out 全 0
```

### 8.2 可训练性条件

必须增加：

```text
max_i || Q_i h_i ||_inf <= Lmax
```

`Lmax` 取 softmax 仍明显有梯度的范围（例如 5）。

但 margin 又要求 Q 不能太小，所以可能出现：

```text
margin 下界 > 可训练上界
```

如果冲突，必须引入读出温度 T：

```text
logits = (Q h) / T
margin 用 Q/T 算
```

温度是结构参数，不是调参；证书必须同时包含：

```text
margin(Q/T) >= m0
max |Qh/T| <= Lmax
```

没有温度或等价归一化，Q=160 的证书不构成可训练性证明。

---

## 9. held-out 任务族不成立

当前：

```text
12 个有序对
训练 9 个
held-out 3 个
```

这 3 个 held-out 对训练集没有共享结构：

```text
线性读出没见过它们的顺序组合
没有理由泛化
```

所以 held-out=0 不能证明：

```text
电导记忆失败
```

只能说明：

```text
任务族划分没有定义泛化规则
```

要证明泛化，held-out 必须共享结构，例如：

```text
留出一个 cue，但保留它在训练中出现过的顺序规则
```

或：

```text
留出一个时间间隔，但保留相同 cue 对
```

当前 9/3 划分不能作为 held-out 判据。

---

## 10. 当前结论

```text
证书：条件性通过
可训练性：未证（Q 初始化 logits 可能饱和）
held-out：任务族无效
训练失败：不能归因于电导机制
```

下一步不是调参，是先把：

```text
温度/归一化后的可训练性条件
有效的 held-out 任务族
```

写进理论，再重新预注册。

---

## 11. 温度救不了 margin/饱和冲突

有人会想用温度 T：

```text
logits = Qh / T
```

但 margin 和饱和都随 Q/T 同比例变化：

```text
margin ∝ Q/T
max |logit| ∝ Q/T
```

所以 T 只是整体缩放，不能同时：

```text
margin 大
初始 logits 小
```

真正的修法是**两阶段**。

---

## 12. 两阶段读出

### 阶段 1：学习

```text
Q 用小初始化 / 行归一化
目标：CE 能下降
不要求 margin
```

可训练条件：

```text
max |Q h| <= Lmax（例如 5）
softmax 有梯度
```

### 阶段 2：放大

学习结束后冻结 Q 方向，加读出增益 g：

```text
logits = g · Qh
```

g 由证书解析算：

```text
g · margin(Qh) >= m0
```

argmax 不变，只改变置信度。  
证书在阶段 2 后检查；训练在阶段 1 进行。

这样：

```text
可训练性：阶段 1 满足
margin：阶段 2 满足
```

不新增模块；用现有 Q + gain。

---

## 13. 有结构的 held-out

当前 9/3 顺序对没有共享规则，held-out 无意义。

改成**因子化任务**：

```text
输入：(a,b) 有序对
标签：first cue a（4 类）
训练：所有 first cue 都出现，但只覆盖部分 second cue
held-out：新的 second cue，first cue 规则相同
```

例：

```text
训练：(0,1)(0,2)(1,0)(1,3)(2,1)(2,3)(3,0)(3,2)
held-out：(0,3)(1,2)(2,0)(3,1)
chance = 1/4 = 0.25
```

这里 held-out 共享：

```text
first cue -> 标签 的规则
```

才叫泛化。  
仍然保留顺序信息：query 时 g 的历史不同。

---

## 14. 闸门

```text
阶段 1 可训练性：logits 不饱和（证书）
阶段 2 margin：增益后 >= m0（证书）
held-out：共享 first-cue 规则
三项都写死才允许训练
```

---

## 15. 修正：CE 梯度不是零

之前写“softmax 饱和 -> 交叉熵梯度接近 0”是错的。

交叉熵对 logits 的梯度：

```text
dL/dz = p - y
```

有界，不是零。  
预测错时梯度接近 -1。

真正的问题是：

```text
1. Q=160 让初始 softmax 饱和
2. per_cell_gain 的置信度加权在饱和时塌到单个细胞
   其余 15 个细胞几乎学不到
3. 初始随机映射又很自信
   纠正它需要很大的权重变化，4000 步不够
```

所以这是**设计问题**，不是电导机制失败，也不是梯度消失。

---

## 16. 证书目标错了：初始可分 vs 可达

原证书要求：

```text
初始 Q 就能产生 margin >= m0
```

这逼着 Q 很大，和“弱突触开始学习”相反。

正确目标：

```text
初始 Q 小（弱突触）
局部规则在有限步内能把 margin 长到 m0
max_weight 只是生长上界
```

这叫**可达性证书**，不是初始可分证书。

### 可达性条件

```text
1. 初始弱：max |Q0 h| <= 1
2. 容量够：max_weight >= Q_required
3. 更新够：eta * steps * h_scale >= Q_required - Q0
4. 读出无置信度塌缩
```

第 3 条是线性化下界，精确可达性由一次预注册训练验收判定。

---

## 17. 去掉置信度加权

`per_cell_gain` 的置信度加权是工程构造：

```text
一个细胞自信 -> 权重 ~1
其他细胞 -> 权重 ~0
```

饱和时直接塌成一个细胞。

canonical 改成：

```text
每个细胞的预测直接相加（或按局部误差加权）
不按 softmax 置信度加权
```

每个细胞都收到同样的输出误差信号，不会因为别的细胞自信而被饿死。

---

## 18. 新闸门

```text
弱突触初始化：通过
可达性条件：写死
无置信度加权：定义
held-out：first-cue 共享规则
```

旧“初始 margin 证书”作废，只作为上界参考。
