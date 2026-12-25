---
id: ach-ext-v5-acceptance
title: 局部误差 v5 成果——连续时间核心、跨 turn 状态、绑定迹解码三项验收通过（各 3/3 seed）
type: achievement
status: done
created: 2026-11-01
updated: 2026-11-01
summary: 三份 v5 验收 JSON 直读：跨 turn 状态 3/3（seen/heldout=1.0、reset 0.25、checkpoint diff=0）；连续时间 3/3（斜率 1.026/1.042/1.022、freeze/resume 精确）；绑定迹 3/3（on_top1 ≈1.0、off_top1 全 0.03125，根因 mass 漂移、冻结 mass_lr=0 修复）。
tags: [成果, v5, 连续时间, 跨turn, 绑定迹, 验收读数]
source_paths:
  - D:/局部误差/reports/v5_crossturn_acceptance.json
  - D:/局部误差/reports/v5_continuous_time_validation.json
  - D:/局部误差/reports/v5_neuron_binding_trace_validation.json
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 3
  notes: "三份验收 JSON 全部直读原文（19/29/37 行），读数、命令、checks、interpretation 均逐项抄录；**未重跑**这些脚本"
deletion_readiness: partial
what_would_be_lost: "若现在删掉 D:/局部误差，会永久失去：reports/ 下 55 份 v5 JSON 的**其余部分**（本卡只直读 3 份，另有 v5_reachability / v5_delta_e / v5_perdim_* / v5_neuron_* 等 50 余份含正负两类结果）；以及重跑所需的 tools/v5_*.py 全量实现。本卡承接了三项的完整读数与判据，**但"未通过清单"的原始读数为转述**。"
salvaged_code:
  - code/ext-local-error/v5_canonical_gq_acceptance.py
  - code/ext-local-error/v5_disjoint_precheck.py
  - code/ext-local-error/v5_readout_credit_acceptance.py
  - code/ext-local-error/CANONICAL_NEURON_SPEC.md
  - code/ext-local-error/CANONICAL_CONDUCTANCE_THEORY.md
relations:
  - type: evidence_for
    target: proj-ext-local-error
    evidence: "D:/局部误差/docs/PROJECT_ROADMAP.md:9-10（连续时间线「已证（小任务）」）的证据本体即这三份 JSON；其中连续时间线行逐字引用 v5_crossturn_acceptance.json 的 3/3、seen/heldout=1.0、reset=0.25、checkpoint diff=0"
---

## 成果是什么

`D:\局部误差` v5 线有**三份状态为 `passed` 的验收凭据**，每份都是 3 个 seed 全过、且**自带"这证明了什么 / 没证明什么"的声明**。

## 可复算的读数

### 1) 跨 turn 状态：`reports/v5_crossturn_acceptance.json`（2026-10-30）

```text
command: python -X utf8 tools/v5_crossturn_acceptance.py
status: passed
seed 1: seen 1.0  heldout 1.0  reset_seen 0.25  reset_heldout 0.25  checkpoint_max_abs_diff 0.0
seed 2: seen 1.0  heldout 1.0  reset_seen 0.25  reset_heldout 0.25  checkpoint_max_abs_diff 0.0
seed 3: seen 1.0  heldout 1.0  reset_seen 0.25  reset_heldout 0.25  checkpoint_max_abs_diff 0.0
main_pass true / reset_pass true / checkpoint_pass true
claim: cross-turn no-reset query retains turn1 sequence in H/g/V and is locally learned at turn2;
       reset control falls to chance; checkpoint exact
scope: 4 classes, 50000 episodes/seed, weak Q, direct-sum readout;
       not a claim of general continuous thought or 通用智能
```

⇒ **关键是那条 reset 对照**：不 reset 时 1.0，reset 后掉到 0.25（机会水平附近）⇒ 说明成绩来自**保留在 H/g/V 里的状态**，不是任务本身容易。

### 2) 连续时间核心：`reports/v5_continuous_time_validation.json`（2026-10-29）

```text
command: python -X utf8 tools/v5_continuous_time_validation.py
status: passed        no_training: true
seed 1: subdivision_error [0.012008939869701862, 0.005897204857319593]  slope 1.026005581282268  tau_fit 1.0000001192093038  max_abs_H 0.40490368008613586
seed 2: subdivision_error [0.0068486775271594524, 0.0033259657211601734] slope 1.042052132321334   tau_fit 1.0000001192093038  max_abs_H 0.5011386871337891
seed 3: subdivision_error [0.005732476245611906, 0.0028231835458427668]  slope 1.021835544641007   tau_fit 1.0000001192093038  max_abs_H 0.44491690397262573
checks: subdivision_order_slope_ge_0.9 true / tau_fit_within_10pct true / H_bounded_le_1 true / freeze_resume_exact true
proves: ZOH input trace, exponential Euler H, bounded R!=0, exact freeze/resume
does_not_prove: continuous thought task performance / long continuous delay
```

⇒ 判据本身在跑之前被修正过两次（原文 `corrections_during_validation`）：① **必须用 `R!=0`** —— `R=0` 的指数欧拉对分段常值平衡是**精确的**，测不出阶数；② 指数欧拉对非线性 H 的**全局阶是 1 不是 2**，判据改成 `slope >= 0.9`。**两次修正都发生在最终 run 之前**（这是"读数必须先定判据"的正面样板）。

### 3) 上下文×内容的联合迹可被稠密读出解码：`reports/v5_neuron_binding_trace_validation.json`（2026-10-29）

```text
command: python -X utf8 tools/v5_neuron_binding_validation_v2.py
status: passed   no_tuning: true
config: input_dim 8 / output_dim 32 / context_dim 4 / n_cells 16 / state_dim 2 / mass_lr 0.0 /
        binding_trace_lambda 0.9 / dense_current_readout true / lr_input 0.0 / lr_recurrent 0.0 /
        train_episodes 5000 / eval_episodes 128
seed 1: on_top1 1.0      off_top1 0.03125  on_readout_norm_p99 1.105731233358383
seed 2: on_top1 1.0      off_top1 0.03125  on_readout_norm_p99 1.1033412218093872
seed 3: on_top1 0.96875  off_top1 0.03125  on_readout_norm_p99 1.1289324951171875
root_cause_fixed: mass drift during readout-only training closed some binding dimensions;
                  freezing mass_lr=0 fixed it
proves: 上下文与内容的联合迹可以进入隐藏层并被稠密读出稳定解码
does_not_prove: 突触权重自己学会延迟信用
```

## 交付物位置

- 三份凭据：`D:/局部误差/reports/{v5_crossturn_acceptance,v5_continuous_time_validation,v5_neuron_binding_trace_validation}.json`。
- 复现脚本：`tools/v5_crossturn_acceptance.py`、`tools/v5_continuous_time_validation.py`、`tools/v5_neuron_binding_validation_v2.py`（**未抢救**）。
- 规范：`docs/CANONICAL_NEURON_SPEC.md`、`docs/CANONICAL_CONDUCTANCE_THEORY.md`、`docs/CANONICAL_CROSSTURN_PROTOCOL.md`、`docs/CONTINUOUS_TIME_VALIDATION_PROTOCOL.md`、`docs/BINDING_TRACE_VALIDATION_PROTOCOL_V2.md`（前两份已抢救进 `code/ext-local-error/`）。

## 复现方式

```powershell
cd D:\局部误差
$env:PYTHONPATH="D:\局部误差"
python -X utf8 tools/v5_crossturn_acceptance.py         # 期望 3 seed 全过、reset≈0.25、checkpoint diff=0
python -X utf8 tools/v5_continuous_time_validation.py   # 期望 slope≥0.9、τ 拟合在 10% 内、H≤1、freeze/resume 精确
python -X utf8 tools/v5_neuron_binding_validation_v2.py # 期望 on_top1≥0.8、off_top1≤0.1、readout_norm_p99<10
python -m pytest -q tests
```

## 未被验证的部分（**本项目的价值有一半在这里**）

- **本卡没有重跑**任何一项：读数取自 JSON 原文与 PROJECT_ROADMAP 的引用，不是现场复跑。
- **明确的"未证"清单**（memory topics + roadmap，转述）：高斯 MI 估计器**已作废**（5.31/6.06 bits > log2(5)）；**隐藏层突触资格迹信用在当前结构无法隔离证明必要**（非精确梯度、有状态 off 也学、R=0 时 on 也不够）；24-state learned register lookup 只是**外部基线**、不是 canonical 证据；树突两室 P0 失败（单层 128 维 tanh 已能解 64 类两步组合 ⇒ 树突**不是必要条件**）；有限历史窗口只能解 `k≤H-1`；canonical ΔE **未通过**（`delta_ratio=.2402968<.25`、`sanity_marg=false`）。
- **范围声明**：4 类、2 turn、5 万 episode ⇒ **不是通用连续思维，也不是 通用智能**（JSON 自带的 scope 字段）。
- **未装回生产**：`architecture_guard.training_admitted` 仍为 false。

> **删除就绪度口径**：本卡的 `deletion_readiness` 只描述**这张卡**；`D:/局部误差` 能否删除以 `proj-ext-local-error` 卡为准（当前 `keep`）。