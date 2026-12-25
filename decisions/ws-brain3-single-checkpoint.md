---
id: dec-ws-brain3-single-checkpoint
title: 决策：Brain3 只允许一个认知体、一个 checkpoint、一个入口、一个版本
type: decision
status: active
created: 2026-11-01
updated: 2026-11-01
summary: Brain3 把「同一个意识体持续成长」写成五条硬约束：一个认知体（禁 MoE/第二答案网络/并列 runtime）、一个 checkpoint（原地推进）、一个入口、版本只由 Git 管（禁 _old/_new/v2/latest 后缀）、WIP=1（施工表 20 条永久规则）。代价是没有回滚点。
tags: [brain3, 架构约束, 决策, 单一真相源, 工程纪律]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3-deepdive/00-项目深读总报告.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3_review_brief.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "00-项目深读总报告.md 读前 80/733 行（§1.1 约束表全文在 30-36 行）；brain3_review_brief.md 读前 70/283 行（:19-24 目标与判定标准）"
deletion_readiness: partial
what_would_be_lost: "约束的权威表述在项目本体（`D:\\贝叶斯大脑` 的 docs/ 与 AGENTS.md）与 `docs/PROJECT_ROADMAP.md`；工作区报告的表述已内联进本卡，但「施工表 20 条永久规则」原文未读。"
relations:
  - type: caused_by
    target: proj-ws-brain3-research
    evidence: "00-项目深读总报告.md:28-36 的约束表全部标注来源为项目文档（`docs/PROJECT_ROADMAP.md:9-30` 等），是工作区报告对项目约束的转述"
  - type: led_to
    target: exp-ws-brain3-local-credit-cannot-build-conjunction
    evidence: "「一个 checkpoint 原地推进」直接导致历史最好 4/6 的 checkpoint 被覆盖后不可恢复（brain3_review_brief.md:54），构成该经验里的代价项之一"
  - type: reused_in
    target: proj-ws-neuron-lab
    evidence: "neuron_lab/REPORT.md:63-67 的接入边界（当前 1.55B checkpoint 载入不了新细胞群、替换会毁掉在用模型、需用户显式决策）正是这条约束在新机制上的直接投影"
---

## 背景

Brain3 的假设是「一个持续存在的连续思维体」。要让「同一个意识体在成长」这句话有物理对应物，就必须排除并行结构——否则任何「这个能力有没有真的学会」的判断都会失效（`00-项目深读总报告.md:32` 给出该理由的原文要点）。

## 可选方案

1. **允许专家分叉**（MoE / 第二答案网络 / 并列 runtime）：短期能力强、模块可独立升级；但主体不再唯一，能力归因失效。
2. **保留多个 checkpoint**（working/latest/best/candidate）：便于回滚与对比；但会立刻出现「哪一个才算它」的定义问题。
3. **单认知体 + 单 checkpoint + 原地推进**：能力只能来自训练，无法绕过；代价是**没有回滚点**。

## 选了什么，为什么

选 **方案 3**，并把它展开成五条硬约束（`00-项目深读总报告.md:28-36`）：

| 约束 | 内容 | 理由（原文要点） |
|---|---|---|
| 一个认知体 | 不允许 MoE / 专家路由 / 第二答案网络 / 并列 runtime；RGB/PCM 只能作为 sensory 输入注入同一个 F | 一旦允许分叉，「同一个意识体在成长」就失去物理对应物，后续能力判断全部失效 |
| 一个 checkpoint | 全项目只有 `checkpoints/brain3.pt`；训练、运行、结构增长都在它上面原地推进 | 能力只能来自训练，无法被绕过；不允许 working/latest/best/candidate 并存 |
| 一个入口 | 运行 `brain3.load_current()`；训练 `train_current.ps1` 的九个动作 | 唯一主线 |
| 版本只由 Git 管 | 代码/文件名禁止 `_old/_new/v2/latest` 后缀；只覆盖同一源文件 | 单一版本、单一名字、单一实现 |
| WIP=1 | 施工表 20 条永久规则：禁止自行加/并/跳/重排任务；每次只推进一个；完成先更新表再提交 | `docs/PROJECT_ROADMAP.md:9-30` |

配套的验收口径也跟着定：**不看普通 LLM benchmark，只看「实体级连续性 + 长程记忆取数」**（`brain3_review_brief.md:24`），评测时**只在现场由实体自己写记忆，不预填未来事实**（`:39`）。

## 代价与放弃的东西

- **放弃回滚点**，代价已经真实发生：历史最好一次 4/6 的完整 checkpoint **在清理磁盘时被覆盖，当前不可恢复，只保留评测 JSON**（`brain3_review_brief.md:54`）。
- 放弃「多版本并行对比」的便利：结构实验只能原地推进，对比靠实验记录而不是靠并存的权重文件。
- 放弃分叉提速：所有模态与能力必须挤进同一个 F 与同一个 ThoughtState。

## 什么情况会让这个决策作废

- 若长期证据证明 **F 本体容量是瓶颈**（而不是知识量），才允许扩容（历史已扩容到 `2×(4096→16384→4096)`；当前 FullExposure 把 cognitive gate 固定为 1.0）——约束里已预留这条证据门禁。
- 若用户决定把新学习核（如 `neuron_lab` 的向量细胞群）接进唯一 checkpoint，则必须走「显式用户决策 + 一轮新训练」的迁移路径，不能在后台改写。