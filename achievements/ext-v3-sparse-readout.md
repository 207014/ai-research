---
id: ach-ext-v3-sparse-readout
title: 局部误差 v3 成果——蘑菇体式稀疏读出把一阶拷贝从 3/7 拉到 7/7 并冻结
type: achievement
status: done
created: 2026-11-01
updated: 2026-11-01
summary: v3 一阶拷贝验收通过：7 seed 全过 42/42（bits drop 中位 1.680），top-32 稀疏码未退化（使用熵 ~8.48/9、约 497/512 维被用）。4,890,269 B 冻结产物已移入 archive/legacy_brain3_system_2026-10-30/artifacts/；未装回 Brain3。
tags: [成果, v3, 稀疏读出, 冻结, 验收, 局部误差]
source_paths:
  - D:/局部误差/archive/legacy_brain3_system_2026-10-30/reports/v3_sparse_readout_freeze.json
  - D:/局部误差/archive/legacy_brain3_system_2026-10-30/artifacts/v3_sparse_readout.pt
  - C:/Users/<user>/.dsh/memory/topics/local-error-v3-sparse-readout-frozen-acceptance.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "直读归档里的 v3_sparse_readout_freeze.json 全文（85 行，含 sha256/完整 config/六项读数）与记忆 topic 全文；实测确认 .pt 产物**在当前 artifacts/ 下已不存在**，实际位于 archive/legacy_brain3_system_2026-10-30/artifacts/"
deletion_readiness: partial
what_would_be_lost: "若现在删掉 D:/局部误差，会永久失去：(1) **冻结权重产物本体** `archive/legacy_brain3_system_2026-10-30/artifacts/v3_sparse_readout.pt`（4,890,269 B，二元大文件，本卡**未**抢救进 code/）；(2) 7-seed 逐 seed 的原始 run 日志与 42 项检查明细（本卡只有记忆转述的汇总数字）；(3) 配套的 `v3_sparse_usage.json` / `v3_sparse_w_diagnosis.json` / `legacy_docs/V3_SPARSE_READOUT.md` 原文。本卡承接了 sha256、完整 config 与汇总读数 ⇒ 可复现**配置**，但**权重本身不可复现**。"
salvaged_code:
  - code/ext-local-error/v5_readout_credit_acceptance.py
relations:
  - type: evidence_for
    target: proj-ext-local-error
    evidence: "D:/局部误差/archive/legacy_brain3_system_2026-10-30/reports/v3_sparse_readout_freeze.json:1-85 —— 这是本项目 v3 线通过一阶拷贝验收的冻结凭据（含 sha256 与六项读数）"
  - type: contradicts
    target: exp-ext-v3-fixed-target-prob
    evidence: "冻结配置里 `output_gain_lr: 0.0`、`per_cell_gain: true`（v3_sparse_readout_freeze.json:15-17,25）＋ 记忆 topic 明写「固定目标概率 0.5 那一版 bits 3.47→13.05 爆炸」；本卡用的是稀疏读出路线，与该被证伪方向结论相反"
---

## 成果是什么

`D:\局部误差` v3 线的**一阶拷贝验收通过并冻结**：把读出改成**蘑菇体式稀疏读出**（固定随机扩张 + ReLU + top-K 稀疏码 + 局部 CE 读出）后，7 个 seed 全部通过。

**记忆层记录的汇总读数**（`C:/Users/<user>/.dsh/memory/topics/local-error-v3-sparse-readout-frozen-acceptance.md:11`，逐字）：

> v3 one-step copy is no longer pending: accepted design is per-cell local learning + fixed random expansion 2048→512 + ReLU + top-32 sparse code + local CE readout W_out. **7 seeds passed 42/42 checks (bits drop median 1.680, min 1.520; top1/zero/early all 7/7).** Top-32 did not degenerate (usage entropy ~8.48/9, ~497/512 dims used). Frozen artifact `artifacts/v3_sparse_readout.pt`, tag `v3-one-step-sparse-readout`, commits `c41aca5`/`5c0e4ff`. Full tests 1002 passed, 2 skipped. Still not installed into Brain3; `architecture_guard training_admitted` remains false.

## 可复算的读数（本卡直读冻结 JSON 原文）

**冻结凭据**：`archive/legacy_brain3_system_2026-10-30/reports/v3_sparse_readout_freeze.json`

| 项 | 值 |
|---|---|
| schema | `v3-freeze-sparse-readout/1` |
| artifact（记录时的路径） | `D:\局部误差\artifacts\v3_sparse_readout.pt` ⚠️ 该路径**现在不存在**（实测） |
| **sha256** | `7bc5673688a5d4c7251cec572f314c62c74f820653c70db6e7b67393004c8578` |
| size_bytes | **4,890,269** |
| `bits_final` | **1.726105** |
| `top1_final` | **0.472** |
| `bits_zero` | 4.337803 |
| `zero_penalty` | 2.611698 |
| `load_advance_maxdiff` | **0.0**（checkpoint 加载精确） |

**冻结 config 关键项**（同文件 `:6-58` 逐字）：`n_cells 256`、`n_cells_init 32`、`state_dim 8`、`input_dim 16`、`output_dim 32`、`output_rank 32`、`output_loss "ce"`、`per_cell_gain true`、`sparse_readout true`、**`sparse_dim 512`、`sparse_k 32`、`sparse_lr 0.1`**、`recurrent_init 0.8`、`init_scale 0.05`、`lr_state 0.01`、`lr_pred 0.01`、`gain_lr 0.01`、`gain_target_prob 0.5`、**`output_gain_lr 0.0`**、`mass_threshold 1.2`、`slot_capacity_fraction 0.8`、`mass_budget_factor 4.0`、`split_rate 0.0002`、`seed 1`。

> **两处必须一起引用的口径**：① 记忆记录的"固定目标概率 0.5"失败变体（`bits 3.47→13.05`、`logits_std 23.3`、early probe 回退 9.81）与**本冻结 config 里仍出现** `gain_target_prob: 0.5` 并存 —— 本卡**不推断**该键在本配置下是否生效（同配置里 `output_gain_lr: 0.0`）；引用时请一并说明。② 记忆记录的 7-seed 明细（42/42、bits drop 中位 1.680）与冻结 JSON 里的**单 seed（seed 1）**六项读数不是同一个口径：JSON 是单 seed 冻结快照，7/7 是验收汇总。

## 交付物位置

- **冻结权重**：`D:/局部误差/archive/legacy_brain3_system_2026-10-30/artifacts/v3_sparse_readout.pt`（4,890,269 B，**二元大文件，本卡未抢救进 code/**）。
- 冻结记录：`archive/legacy_brain3_system_2026-10-30/reports/v3_sparse_readout_freeze.json`；配套 `v3_sparse_usage.json`、`v3_sparse_readout_probe.json`、`v3_sparse_w_diagnosis*.json`、`legacy_docs/V3_SPARSE_READOUT.md`、`legacy_tools/v3_sparse_*.py`。
- 历史源码：`archive/legacy_brain3_system_2026-10-30/`（**按项目规则只作历史证据，不再作为当前定义**）。

## 复现方式

```powershell
# 1) 校验产物本体（若还在原位）
Get-FileHash 'D:\局部误差\archive\legacy_brain3_system_2026-10-30\artifacts\v3_sparse_readout.pt' -Algorithm SHA256
# 期望 7bc5673688a5d4c7251cec572f314c62c74f820653c70db6e7b67393004c8578（4,890,269 B）
# 2) 按冻结 config 重跑（archive/legacy_tools/v3_sparse_readout_probe.py），核对 bits_final / top1_final
# 3) 7-seed 验收须按记忆记录的 42 项检查重跑；本卡无逐 seed 明细
```

## 未被验证的部分

- **本卡没有重跑 v3 验收**：7/7、42/42、bits drop 中位 1.680、使用熵 8.48/9、497/512 维来自记忆 topic（`local-error-v3-sparse-readout-frozen-acceptance.md:11`）；只有单 seed 的六项读数来自冻结 JSON 原文。
- **产物路径已漂移**：JSON 记录的 `D:\局部误差\artifacts\v3_sparse_readout.pt` 在当前盘上**不存在**（实测 `Test-Path` = False），实际在同名 archive 路径下。⇒ **引用路径前必须重新核**（同型问题见 `exp-ext-code-memory-index-id-stale`（见 kb-framework 仓））。
- **tag/commit 未核**：`v3-one-step-sparse-readout`、`c41aca5`/`5c0e4ff` 仅有记忆记录，本卡未跑 git（红线：不在该项目里跑 git）。
- **未装回生产**：`architecture_guard.training_admitted` 仍为 false ⇒ **这是"验收通过的组件"，不是"已生效的能力"**。

> **删除就绪度口径**：本卡的 `deletion_readiness` 只描述**这张卡**；`D:/局部误差` 能否删除以 `proj-ext-local-error` 卡为准（当前 `keep`）。