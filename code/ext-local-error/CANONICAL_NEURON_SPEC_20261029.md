# CANONICAL_NEURON_SPEC：唯一数字神经元（一页版）

日期：2026-10-29  
状态：**canonical 理论稿；不写代码，先过闸门**  
目标：连续思维，不是 64 类线性分类。

---

## 1. 唯一实现

```text
brain3/local_error_division.py
DivisionLocalErrorField
```

一个类，一套参数；旧版/旧探针/旧理论在 archive，不导入。

---

## 2. 连续 ThinkState

```text
同一模型
同一 checkpoint
同一条 ThinkState 时间线
跨回合不 reset
think(ticks) 内部按 dt 演化
freeze/resume 状态保留
分裂不清空 H
```

验收沿用 `docs/THINKSTATE_ACCEPTANCE.md` A-E。

---

## 3. 电导语义

```text
g_ji <- rho g_ji + (1-rho) w_ji x_i
V_j = sum g_ji E_ji / (1 + sum g_ji)
H_jr <- beta H_jr + (1-beta) gate_j tanh(W_c[j,r] V_j + sum R H + b)
```

`W_c` 异质：V 驱动 d 维 H，不复制成同一维。  
H 有界，V 有界，R=0 时每维独立收敛。

---

## 4. 局部读出（不新增模块）

用这个类里已有的局部预测器：

```text
G：每个细胞预测输入 x
Q：每个细胞预测结果 z
D：固定投影
output：局部预测按 gain 组合
```

不用：

```text
共享线性分类器
topk 稀疏码作为唯一通路
新读出类/新模块
```

学习：

```text
dG = eta * delta_x * h^T
dQ = eta * delta_z * h^T
```

局部误差，无 BPTT。

---

## 5. 生长

```text
唯一入口：mass / split_accumulator / _divide_once
子代复制：W/R/G/Q、mass、g/E/w/V、W_c
```

rank 只做诊断，不是生长门槛，不是理论闸门。

---

## 6. 验收（预注册）

任务族先定死，不按结果改：

```text
训练集：任务族内采样
held-out：同族未见过组合
指标：held-out 提升
消融：去掉电导/W_c/局部读出 -> 变差
连续：checkpoint/freeze/多 turn 保持同一时间线
```

不要求：

```text
任意 64 类线性可分
rank 必须 = 64
```

---

## 7. 理论闸门

```text
唯一实现：是
电导语义：V -> W_c -> d 维 H（定义）
H/V 有界：已证
局部读出：复用 G/Q（定义）
局部学习：delta 规则（定义）
ThinkState：A-E 定义
验收：任务族 + held-out + 消融（已定义）
rank：仅诊断，不入闸门
```

判定：

```text
机制/连续 ThinkState/局部学习：理论通过
容量保证：不宣称
```

---

### 7.1 canonical 读出配置

```text
sparse_readout = False
fixed_readout = False
per_cell_gain = True
context_readout = True
```

含义：

```text
Q 是每个细胞自己的结果预测器
G 是每个细胞自己的输入预测器
D 是固定投影
输出是每细胞预测的 gain 加权组合
```

不新增模块，不共享线性分类器。

### 7.2 已证 / 未证

```text
已证：
  V/H 有界
  电导同和不同比例可分
  局部 delta 更新定义
  连续 ThinkState A-E 通过

未证：
  任意 64 类线性可分
  容量随生长必然达标
```

这些未证项不再是理论闸门；改为任务族 + held-out + 消融验收。

## 8. 不做什么

```text
不新增读出模块/类
不新增第二套生长
不把 rank 当闸门
不追求任意 64 类线性可分
不跑未预注册的任务
```

---

## 9. 历史

rank 长论证已归档：

```text
archive/legacy_docs/RANK_LEDGER.md
```

只作诊断参考，不进主线。
