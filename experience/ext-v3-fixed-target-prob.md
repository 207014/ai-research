---
id: exp-ext-v3-fixed-target-prob
title: v3 逐格增益用"固定目标概率 0.5"驱动——bits 从 3.47 炸到 13.05
type: experience
status: falsified
created: 2026-11-01
updated: 2026-11-01
summary: 用固定目标概率 0.5 驱动每格输出增益，实测爆炸：bits 3.47→13.05、logits_std 23.3、early probe 回退 9.81。换成沿各自局部 NLL 梯度后 bits drop 0.937、top1 +0.223、无早期回退。固定目标概率这条目标函数不许再用；集成读出只能用 gain_i × confidence_i 加权。
tags: [负结果, 证伪, 增益校准, 答案泄漏, 局部误差 v3]
source_paths:
  - C:/Users/<user>/.dsh/memory/topics/local-error-v3-per-cell-gain-nll-confidence-readout.md
  - C:/Users/<user>/.dsh/memory/topics/local-error-v3-one-step-copy-pending-calibration-variance.md
  - D:/局部误差/archive/legacy_brain3_system_2026-10-30/reports/v3_sparse_readout_freeze.json
confidence: medium
unread: false
extraction:
  read_level: full
  files_read: 3
  notes: "读两条记忆 topic 全文（17/13 行，含三组实测数字）+ 归档冻结 JSON 的 config 段；**未读**产生这些数字的 v3 训练脚本（在 archive/legacy_tools/ 内，未逐行读）"
deletion_readiness: partial
what_would_be_lost: "若现在删掉 D:/局部误差，会永久失去：(1) `archive/legacy_tools/` 里产生三组对比的 v3 训练/诊断脚本；(2) `archive/legacy_brain3_system_2026-10-30/reports/v3_sparse_readout_probe.json` 等中间产物。机制、数字与结论已在本卡；**原始对比脚本未抢救** ⇒ partial。"
salvaged_code:
  - code/ext-local-error/v5_readout_credit_acceptance.py
relations:
  - type: derived_from
    target: proj-ext-local-error
    evidence: "该失败发生在 D:/局部误差 的 v3 线；凭据归档在 D:/局部误差/archive/legacy_brain3_system_2026-10-30/（其 reports/v3_sparse_readout_freeze.json 的 config 段含 gain_target_prob 键）"
---

## 发生了什么

在 v3 的输出校准里，让**每一格**的输出增益朝一个**固定的目标概率 0.5** 收敛（而不是朝它自己的误差下降方向）。**实测爆炸**：

| 指标 | 固定目标概率 0.5 | 局部 NLL 梯度版 |
|---|---|---|
| bits | **3.47 → 13.05**（爆炸） | drop **0.937** |
| `logits_std` | **23.3** | — |
| early probe | **回退到 9.81** | 无回退 |
| `zero_penalty` | — | 1.138 |
| `top1` | — | **+0.223** |
| 验收项 | — | **5/6 通过** |

（数字取自 `C:/Users/<user>/.dsh/memory/topics/local-error-v3-per-cell-gain-nll-confidence-readout.md:14-15`。）

## 根因（不是表象）

**把"希望每格输出多大置信度"当成了可独立设定的目标，而它与"预测要正确"在梯度上不是同一件事。** 朝固定 0.5 概率推增益，等价于在 logits 尺度上持续放大一个**与正确性无关**的量：`logits_std` 涨到 23.3、bits 随之从 3.47 涨到 13.05 —— 增益校准变成了**把分布推平的对手**。正确的驱动力只能是**每格自己的 NLL 下降**：`gain_i` 沿局部 NLL 梯度调整，并被排除在 CE 梯度之外。

## 代价

- 一整轮 v3 验收被判失败（bits 指标反向），early probe 回退说明它**还伤到了已经学会的东西**。
- **认知代价（更贵）**：这个目标函数"看起来是在做校准"，很有道理，因此不容易被怀疑 —— 只有跑出来才知道它是反的。同期的姊妹教训是：**"数据太整齐/指标太好看"要先怀疑测量**（`exp-ext-t65-guardrails` 教训 D）。

## 下次怎么做

1. **不许用固定目标概率驱动增益**：`gain_i` 只沿**各自的局部 NLL 梯度**走，且**排除在 CE 梯度之外**。
2. **集成读出的权重只能用 `w_i = gain_i × confidence_i`**（confidence = max prob 或 −entropy）；**用 `p_i[target]` 加权就是答案泄漏** —— 因为那等于把目标答案喂进了推理路径。
3. **验收要带"早期探针不回退"这一项**：新机制不许以损伤既有能力为代价（本次正是 early probe 回退暴露了问题）。
4. **中间态不设"看起来合理"的目标**：任何"让输出朝某个理想分布靠"的损失项，必须先证明它与最终指标同向。

## 当时的现场证据

- 三组数字对比与结论：`C:/Users/<user>/.dsh/memory/topics/local-error-v3-per-cell-gain-nll-confidence-readout.md:9-17`（"Fixed target prob 0.5 exploded: bits 3.47→13.05, logits_std 23.3, early probe regressed 9.81"）。
- 同期状态（该失败发生后的整体局面）：`.../local-error-v3-one-step-copy-pending-calibration-variance.md:11-13` —— 7-seed bits-drop 中位 **0.972**、只有 3/7 达 1.0（范围 0.560–1.128）；决策是**不许调 `gain_lr` 或降阈值来强推通过**，也**不许**先加资格迹/吸引子/树突（"remaining blocker is output calibration variance, not missing history"）。
- **后来是怎么解决的**：换成**蘑菇体式稀疏读出**路线后 7 seed 全过（见 `ach-ext-v3-sparse-readout`）。
- 与本失败共存的配置键（**不许推断其是否生效**）：归档冻结 JSON `v3_sparse_readout_freeze.json:25-26` 同时有 `gain_target_prob: 0.5` 与 `output_gain_lr: 0.0`。

## 反例 / 已被证伪的相关说法

- 本卡 status `falsified` = "别再按这条路做增益校准"。现行口径见 `know-ext-v3-nll-gain-not-fixed-prob`（结论相反，边已给证据）。
- **"集成读出可以用 `p_i[target]` 加权"** —— 被判为**答案泄漏**，同样禁止。
- **"先加资格迹/吸引子/树突来解决"** —— 当时被明确拒绝：阻塞点是**输出校准方差**，不是缺历史（`local-error-v3-one-step-copy-pending-calibration-variance.md:13`）。