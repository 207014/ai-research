---
id: know-ext-v3-nll-gain-not-fixed-prob
title: 每格输出增益必须由该格自己的局部 NLL 梯度驱动，不能用固定目标概率
type: knowledge
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 逐格输出校准只能沿每格自己的 NLL 下降走（gain_i 排除在 CE 梯度之外）；用固定目标概率 0.5 驱动会让 bits 从 3.47 炸到 13.05、logits_std 23.3、早期探针回退。集成读出必须按 w_i = gain_i × confidence_i 加权；用 p_i[target] 加权等于答案泄漏。
tags: [增益校准, NLL, 答案泄漏, 集成读出, 局部误差]
source_paths:
  - C:/Users/<user>/.dsh/memory/topics/local-error-v3-per-cell-gain-nll-confidence-readout.md
  - C:/Users/<user>/.dsh/memory/topics/local-error-v3-sparse-readout-frozen-acceptance.md
confidence: medium
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "读两条已核实记忆 topic 全文（含三组实测数字与决策）；**未读**产生数字的训练脚本 ⇒ 结论可信但实现细节未复核，故 read_level 记 full、confidence 记 medium"
deletion_readiness: partial
what_would_be_lost: "若删掉 D:/局部误差，失去产生这些数字的 v3 脚本与中间报告（在 archive/legacy_tools、archive/legacy_brain3_system_2026-10-30/reports/）。本卡承接结论与数字，**实现未抢救** ⇒ partial。"
salvaged_code:
  - code/ext-local-error/v5_readout_credit_acceptance.py
relations:
  - type: contradicts
    target: exp-ext-v3-fixed-target-prob
    evidence: "C:/Users/<user>/.dsh/memory/topics/local-error-v3-per-cell-gain-nll-confidence-readout.md:11-15 —— 本卡的 NLL 口径（bits drop 0.937、zero_penalty 1.138、top1 +0.223、无早期回退）与被证伪的固定目标概率口径（bits 3.47→13.05）结论相反"
  - type: derived_from
    target: proj-ext-local-error
    evidence: "该结论出自 D:/局部误差 v3 线的逐格增益校准实验；其验收状态记录在 memory topics/local-error-v3-*.md 与归档 reports/"
---

## 结论

**逐格输出校准（per-cell output gain）必须沿每格自己的 NLL 下降方向走**：`gain_i` 沿**局部 NLL 梯度**调整，并被**排除在 CE 梯度之外**。

**理由（两组对照实测）**：

| 驱动力 | 结果 |
|---|---|
| 固定目标概率 0.5 | bits **3.47 → 13.05**、`logits_std` **23.3**、early probe 回退到 9.81 |
| 该格局部 NLL 梯度 | bits drop **0.937**、`zero_penalty` **1.138**、`top1` **+0.223**、无早期回退、5/6 验收项通过 |

**集成读出的权重规则**：`w_i = gain_i × confidence_i`，其中 confidence = max prob 或 −entropy。**绝不能用 `p_i[target]` 在推理时加权** —— 那是**答案泄漏**（把目标答案喂进推理路径）。加权读出本身可以保留，被禁止的是"固定目标概率"这个目标函数与 `p[target]` 加权。

## 成立条件与边界

- **适用前提**：读出是**逐格**的（每格有自己的输出与自己的增益），且判定信号是真实的三值验证结果；这套口径在 v3 线里被实测过（3 seed 5/6 项、后续 7-seed 用稀疏读出全过，见 `ach-ext-v3-sparse-readout`）。
- **边界 1：增益不是唯一阻塞点。** 换成 NLL 驱动后仍有校准方差：7-seed bits-drop 中位 **0.972**、只有 **3/7** 达 1.0（范围 0.560–1.128）。当时的决策是**不许调 `gain_lr`、不许降阈值强推通过**，也不许先加资格迹/吸引子/树突 —— "remaining blocker is output calibration variance, not missing history"（`local-error-v3-one-step-copy-pending-calibration-variance.md:11-13`）。
- **边界 2：验收必须带"早期探针不回退"**。本次能发现方向错，靠的就是 early probe 从 9.81 回退；只报单一 bits 指标会看不出损伤。
- **边界 3：历史 certificate 不可迁移**（roadmap 语）：配置/口径变了，旧证书不适用。

## 证据

- 两组对照数字：`C:/Users/<user>/.dsh/memory/topics/local-error-v3-per-cell-gain-nll-confidence-readout.md:9-17`（含 `gain_i` 排除在 CE 梯度之外、`w_i = gain_i × confidence_i`、`p_i[target]` 是泄漏三句原文）。
- 校准方差边界：`C:/Users/<user>/.dsh/memory/topics/local-error-v3-one-step-copy-pending-calibration-variance.md:11-13`。
- 后来通过的路线的最终读数：`C:/Users/<user>/.dsh/memory/topics/local-error-v3-sparse-readout-frozen-acceptance.md:11`（7 seeds 42/42、bits drop 中位 1.680、使用熵 ~8.48/9、~497/512 维被用）。
- 冻结凭据（可复核 sha256 与单 seed 读数）：`D:/局部误差/archive/legacy_brain3_system_2026-10-30/reports/v3_sparse_readout_freeze.json`。

## 反例 / 已被证伪的相关说法

- **"固定目标概率可以当校准目标"** —— 实测爆炸（本卡 `contradicts` 边的 target：`exp-ext-v3-fixed-target-prob`）。
- **"集成读出按 `p_i[target]` 加权"** —— 判为答案泄漏，禁止。
- **"校准失败是因为缺历史/缺机制"** —— 当时否掉：加资格迹/吸引子/树突**不是**本问题的解，阻塞点是**输出校准方差**。