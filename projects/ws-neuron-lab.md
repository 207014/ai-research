---
id: proj-ws-neuron-lab
title: neuron_lab：向量状态细胞群（vector_field）局部预测学习核与 3 seed 非平稳基准
type: project
status: done
created: 2026-11-01
updated: 2026-11-01
summary: 在 Brain3 运行时之外做的最小神经元级学习核：每个细胞有 D 维内部状态、自己的输入预测器与结果预测器，只用自身预测误差更新（无全局 loss、无共享读出、无群体反传）。scalar 版失败留下负证据，vector 版是可用核心；3 seed 基准读数：静态绑定 1.000/1.000/1.000，四上下文最小 0.697、典型 0.84–0.87，断开保留 1.000，增长 8→192 细胞。
tags: [学习规则, 局部预测, 负结果, 基准, brain3]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/neuron_lab
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "全文读完 neuron_lab/REPORT.md(79 行)；vector_field.py/neuron_field.py/predictive_field.py/benchmark.py 已逐字保留但未读正文；benchmark.json 未读"
deletion_readiness: partial
what_would_be_lost: "①`benchmark.json`(1.2 KB) 里的逐 seed 原始读数（REPORT 只给了汇总）；②4 个 .py 的实现细节没有进正文（副本已留，可运行=可复现，但读卡读不出代码）；③3 个 .pyc 缓存（可重建）。"
references:
  - "REPORT.md:19-32（向量细胞更新公式）"
  - "REPORT.md:40-48（3 seed 基准表）"
  - "REPORT.md:50-59（四条判读：标量不够/replay 必要/固定分组不够/边界诚实）"
  - "REPORT.md:61-79（未接入 Brain3 的六步接入设计）"
salvaged_code:
  - code/ws-neuron-lab/vector_field.py
  - code/ws-neuron-lab/neuron_field.py
  - code/ws-neuron-lab/predictive_field.py
  - code/ws-neuron-lab/benchmark.py
relations:
  - type: depends_on
    target: proj-ws-brain3-research
    evidence: "REPORT.md:5-6「A minimal neuron-level learning core, outside the Brain3 runtime and without touching `checkpoints/brain3.pt`」；:63-67 明确该核未接入 Brain3BlockLM 与唯一 checkpoint"
  - type: evidence_for
    target: exp-ws-brain3-local-credit-cannot-build-conjunction
    evidence: "REPORT.md:52-58 解释四：local prediction works for these controlled tasks, not proof of natural language or real-world learning；:56-57 四上下文最小值仍低于 0.7"
---

## 是什么

`neuron_lab/`：10 文件 / 0.07 MB（`.py`×5、`.pyc`×3、`.json`×1、`.md`×1）。是「把学习规则换成纯局部预测误差」这一假设的最小实验台，**刻意不碰 Brain3 的 checkpoint**。


## ★ 原理（为什么这么做 / 机制是什么）

**为什么标量细胞不够**：单标量无法同时携带「当前输入」与「结果预测」两支状态；改成 D 维内部状态 + 各自预测器后才同时学会绑定/冲突/保留。
**为什么 replay 必要**：没有 replay 时断开的旧映射直接掉到 0 —— 与哺乳动物睡眠重放同构的工程对应。
**为什么强调「局部」**：每个细胞只用自身预测误差更新，**无全局 loss、无共享读出、无群体反传**，以验证纯局部规则能走多远。

## ★ 怎么实现（方法、命令、参数、阈值）

更新规则（REPORT.md:19-32 可照抄）：`H_i(t)=tanh(W_i x + R_i H_i(t-1)+b_i)*gate`；`e_x=x-x_hat`、`e_y=y-y_hat`；`delta=(G e_x + Q e_y)*(1-H^2)`；`W+=lr*delta*x`、`R+=lr*delta*H(t-1)`、`G+=lr*e_x*H`、`Q+=lr*e_y*H`。
基准：3 seed 非平稳任务（`benchmark.py` + `benchmark.json`）。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- REPORT.md:19-32（向量细胞更新公式）
- REPORT.md:40-48（3 seed 基准表）
- REPORT.md:50-59（四条判读：标量不够/replay 必要/固定分组不够/边界诚实）
- REPORT.md:61-79（未接入 Brain3 的六步接入设计）

## ★ 完成了什么（状态 + 可复算读数）

partial。4 个 .py 逐字保留在 `code/ws-neuron-lab/`（36.9 KB）。读数：静态绑定 **1.000/1.000/1.000**；四冲突上下文最小 **0.697**、典型 0.84–0.87；断开后保留 **1.000**；每 seed 从 **8 长到 192** 细胞。**未接入 Brain3**（当前 1.55B checkpoint 载入不了新细胞群）。

## 到哪一步（事实层）

细胞更新规则（REPORT.md:19-32 原文，可直接粘贴）：

```
H_i(t)   = tanh(W_i x(t) + R_i H_i(t-1) + b_i) * gate
x_hat_i  = G_i^T H_i
y_hat_i  = Q_i^T H_i
e_x_i    = x - x_hat_i
e_y_i    = y - y_hat_i
delta_i  = (G_i e_x_i + Q_i e_y_i) * (1 - H_i^2)
W_i     += lr * delta_i x
R_i     += lr * delta_i H_i(t-1)
G_i     += lr * e_x_i H_i
Q_i     += lr * e_y_i H_i
```

3 seed 基准读数（REPORT.md:40-48）：

| 指标 | 结果 |
|---|---|
| 静态绑定 | 1.000 / 1.000 / 1.000 |
| 四个冲突上下文，最小值 | 0.697 |
| 四上下文典型值 | 0.84–0.87 |
| 断开后保留 | 1.000 / 1.000 / 1.000 |
| 增长 | 每 seed 从 8 个细胞长到 192 个 |

## 结论与留下的资产（语义层）

四条判读（REPORT.md:50-59）：

1. **标量神经元状态不够**：`neuron_field.py`（scalar）是失败版本，`predictive_field.py` 作为负证据保留；**向量状态细胞**才是第一个同时学会静态绑定、冲突上下文与保留的版本。
2. **replay 是必要的**：没有 replay 时断开的旧映射直接掉到 0。
3. **固定上下文分组不够**：需要「细胞增长 + replay」才能处理冲突，但四上下文最小值仍低于 0.7。
4. **边界诚实**：局部预测在这些受控任务上有效，**不是**自然语言或真实世界学习的证明。

**接入边界（REPORT.md:61-79）**：该核**没有**接进 `Brain3BlockLM` 或唯一 checkpoint；接入属于架构迁移——当前 1.55B checkpoint 载入不了新的细胞群，替换会毁掉在用模型，需要用户显式决策 + 一轮新训练，不能在后台悄悄改。REPORT 给了 6 步接入设计（先静默诞生、零输出；状态写进唯一 checkpoint 的 extra state；同一体验流驱动；先冻结继承的 F；从 0 开门控并测保留/适应；最后再决定是否替换旧慢权重）。

## 坑与教训

- 「标量细胞」这条路已证伪（REPORT.md:52），不要重走；负证据文件 `predictive_field.py` 刻意保留。
- 单上下文高分（1.000）容易让人误判为「学会了」；真正的判据是**冲突上下文最小值**（0.697）与**断开后保留**。

## 待办 / 可清理项

`cleanup_candidate: false`。`__pycache__/` 里 3 个 .pyc 可删（可重建），但按「先只存不删」不执行，仅记录。