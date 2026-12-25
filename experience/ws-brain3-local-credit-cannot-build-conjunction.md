---
id: exp-ws-brain3-local-credit-cannot-build-conjunction
title: 教训：靠一阶局部相关学不出合取原语——三条独立证据指向同一个瓶颈
type: experience
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 三处独立实验给出同一结论：局部学习规则只看得到自己那一层的一阶相关，无法把「k 阶特征的收益」反传到 k 层权重上。continuous_field 判定实验：无合取原语时 4/6/8 位奇偶最高 0.57，加一个 k 阶乘积特征立刻 1.00，层数从 1 加到 2 几乎不动；neuron_lab 的纯局部预测核在四冲突上下文最小值只有 0.697；Brain3 自己的绑定训练在修正锚点后 trained 0.3038 vs chance 0.3049（什么都没学到）。
tags: [信用分配, 负结果, 学习规则, brain3, 合取原语]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/continuous_field/FINAL.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/neuron_lab/REPORT.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3_review_brief.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3-deepdive/00-项目深读总报告.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 4
  notes: "全文读完 continuous_field/FINAL.md(69) 与 neuron_lab/REPORT.md(79)；brain3_review_brief.md 读前 70/283 行；00-项目深读总报告.md 读前 80/733 行"
deletion_readiness: partial
what_would_be_lost: "①continuous_field 的 `runs/` 8 个运行目录（逐 seed 原始读数与 report.md）只有汇总数字进了本卡；②brain3-deepdive 与 brain3-research 的报告体量巨大（0.43 MB + 大量 md），本卡只读了头部；③若删掉这些报告，本卡能留下结论与表格，但失去逐条复核的原始记录。"
salvaged_code:
  - code/ws-continuous-field/tools/primitive_limit.py
  - code/ws-continuous-field/ctfield/field.py
  - code/ws-neuron-lab/vector_field.py
  - code/ws-continuous-field/run_experiment.py
relations:
  - type: evidence_for
    target: proj-ws-continuous-field
    evidence: "FINAL.md:24-33 判定实验表：4 位 0.450/0.450/1.000、6 位 0.487/0.545/1.000、8 位 0.506/0.572/1.000（列 = 1 层 tanh / 2 层 tanh / 2 层+显式 k 阶乘积）"
  - type: evidence_for
    target: proj-ws-neuron-lab
    evidence: "REPORT.md:56-57「four-context minimum remains below 0.7」与 :58-59「Local prediction works for these controlled tasks, not proof of natural language or real-world learning」"
  - type: led_to
    target: proj-ws-brain3-research
    evidence: "brain3_review_brief.md:13 把 Brain3 的硬门失败归因于「训练时优化的计算和评测时要求的计算不是同一个」；00-项目深读总报告.md:17 记录绑定训练修好锚点后 trained=0.3038 vs chance=0.3049"
---

## 发生了什么

三条独立实验线，指向同一个瓶颈（合取原语 / 远端信用分配）：

| 证据线 | 实验/读数 | 结论 |
|---|---|---|
| `continuous_field`（`FINAL.md:24-33`） | 4/6/8 位奇偶：1 层 tanh 0.450/0.487/0.506，2 层 tanh 0.450/0.545/0.572，**2 层 + 一个显式 k 阶乘积特征 = 1.000** | 深度加一层几乎不动；缺的是合取原语，不是宽度或深度 |
| `neuron_lab`（`REPORT.md:40-59`） | 静态绑定 1.000，但**四冲突上下文最小值 0.697**、典型 0.84–0.87；无 replay 时断开映射掉到 0 | 纯局部预测器能学受控映射，但冲突/保留需要 replay + 细胞增长，且仍未过硬 |
| Brain3 本体（`brain3_review_brief.md:13,43-54`；`00-项目深读总报告.md:17`） | 硬门：连续问答当前 **2/6**（历史最好 4/6）、改口用新值 **0/3**；绑定训练修好 off-by-one 锚点后 trained **0.3038** vs chance **0.3049** | 「训练时优化的计算」与「评测时要求的计算」不是同一个 |

## 根因（不是表象）

**不是「训练量不够」，也不是「实现有 bug」。** 机制层面的根因有两条，且互相独立：

1. **本地规则只有一阶视野**：Oja、归一化 LMS、结构质量相关驱动只改自己那层的局部权重、只选结构。一个 k 阶特征的收益需要被反传到 k 层权重上（远端信用分配），而一阶相关看不到这条链（`FINAL.md:35-43`）。
2. **合取不可约**：奇偶函数需要 k 阶合取，随机权重下的浅层 tanh 叠加里没有能稳定长出它的信号——实验已经证伪「只加层数/宽度就会动」（`FINAL.md:42`）。

## 代价

- 一轮机制方向被判死：`continuous_field` 的第 5 层（原语自生成）确认为负结果，不能再靠「再加玩具」推进。
- Brain3 的 Foundation 阶段在「词频模型必然答错的对照题」上投入了大量训练步，仍未取得可测的绑定能力（`00-项目深读总报告.md:11,17`）。
- 与 `know-ws-theory-gate-tiering` 无关的另一次代价：**历史最好那个 4/6 的 checkpoint 在清理磁盘时被覆盖，不可恢复，只保留评测 JSON**（`brain3_review_brief.md:54`）。

## 下次怎么做

1. **先证明「这个能力不能被词频/局部统计解掉」再投入训练**（Brain3 后来正是加了受控对照题库，`00-项目深读总报告.md:50`）。
2. **给机制加伴随状态而不是加层**：`FINAL.md:45-52` 给出的唯一正确下一步是连续时间 adjoint（`τ_λ dλ/dt = -λ + (∂f/∂s)ᵀ λ + (∂loss/∂s)`，`dK/dt += η · λ ⊗ u`），先在 parity（无合取原语）上验证能否从零合成合取。
3. **负结果必须落盘并保留**：三条线的负读数都被明确写下来，是这次能定位瓶颈的前提；对照 `decision` 卡里的「保留负证据」纪律。
4. **checkpoint 与评测产物分开保护**：4/6 那次被覆盖的教训说明「唯一 checkpoint + 磁盘清理」会直接吃掉最好结果。

## 当时的现场证据

- `continuous_field/FINAL.md:20` 第 5 层读数：`4/6/8 位奇偶最高 0.57；给一个 k 阶乘积特征 → 1.00`
- `continuous_field/FINAL.md:32-33` 原文：`深度从 1 层加到 2 层几乎不动，加一个乘积特征就 100%。这就是"原语不可约"的直接测量。`
- `neuron_lab/REPORT.md:56-57` 原文：`Fixed context groups alone were not enough; cell growth plus replay improved conflict handling, but four-context minimum remains below 0.7.`
- `brain3_review_brief.md:13` 原文：`核心问题不是训练量，而是训练时优化的计算和评测时要求的计算不是同一个。`
- `00-项目深读总报告.md:17` 原文：`修好后在正确锚点上 trained=0.3038 vs chance 0.3049——什么都没学到。`