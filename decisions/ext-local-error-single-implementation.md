---
id: dec-ext-local-error-single-implementation
title: 决策：局部误差统一到一个 DivisionLocalErrorField，旧稀疏/资格迹/树突证据须重验或标 non-canonical
type: decision
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 把 v1/v2/v3、sparse/dense、dendritic、conductance 多套变体统一成唯一实现 DivisionLocalErrorField 加一份 canonical config：连续 ThinkState 跨 turn 优先、电导经异质 W_c 驱动 H 保持 d 维、读出用逐格 G/Q 局部预测。代价：旧证据须重验或标 non-canonical。
tags: [决策, 唯一实现, canonical, 架构锁, 局部误差]
source_paths:
  - D:/局部误差/README.md
  - D:/局部误差/AGENTS.md
  - C:/Users/<user>/.dsh/memory/topics/local-error-v5-canonical-single-implementation.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 4
  notes: "读 README.md(81行)、AGENTS.md(48行) 与记忆记录全文；并实读 docs/PROJECT_ROADMAP.md 前 40 行确认 architecture_lock 与"唯一实现"的实际约束；tools/canonical.json 与 architecture_guard.py 已逐字抢救"
deletion_readiness: partial
what_would_be_lost: "若删掉 D:/局部误差，会永久失去执行本决策的**装置**：(1) `brain3/architecture_guard.py`（架构锁与文档/源码同步检查，已抢救 5,170 B 版本）与 `ARCHITECTURE_LOCK.json`；(2) `tools/canonical.json` 与 `tools/canonical_config.py`（已抢救）；(3) 旧变体的归档位置 `archive/v2_credit_binding/`、`archive/legacy_neurons/` 等。决策本身与判据已承接 ⇒ partial。"
salvaged_code:
  - code/ext-local-error/architecture_guard.py
  - code/ext-local-error/CANONICAL_NEURON_SPEC.md
  - code/ext-local-error/CANONICAL_CONDUCTANCE_THEORY.md
  - code/ext-local-error/canonical.json
  - code/ext-local-error/canonical_config.py
relations:
  - type: caused_by
    target: exp-ext-v3-fixed-target-prob
    evidence: "C:/Users/<user>/.dsh/memory/topics/local-error-v3-one-step-copy-pending-calibration-variance.md:13 —— 该失败路线的结论是「不许调 gain_lr 或降阈值强推通过、不许先加资格迹/吸引子/树突」，这正是后来统一到单一实现、把旧变体整体归档的直接动因；归档实体见 D:/局部误差/README.md:29-44"
  - type: derived_from
    target: proj-ext-local-error
    evidence: "D:/局部误差/README.md:16-21（当前代码主线只剩一个 DivisionLocalErrorField）与 :46-55（硬规则含「一个实现、一个名字、一份定义」）"
---

## 背景

`D:\局部误差` 一度存在多套并行形态：**v1 / v2 / v3 平行**、**sparse / dense**、**树突（dendritic）**、**电导（conductance）** 各一套；以及 v2 的信用绑定实验（trace/key/case/vote/working-memory drive）。多套并行会让"哪一套是当前定义"不可判定 —— 该项目自己的硬规则里就有一条 **"一个实现、一个名字、一份定义"**（`README.md:51`、`AGENTS.md:18`）。

## 可选方案

| 方案 | 做法 | 问题 |
|---|---|---|
| A. 保留多套变体，按任务选 | 每套各自演进 | "哪套是当前定义"不可判定；旧证据与旧口径会继续被引用 |
| B. 只删旧变体，不再留痕 | 物理删除 | 违反"历史是资产"；且旧读数失去可追溯路径 |
| C. 统一到一个实现 + 把旧变体整体归档 | 单一 `DivisionLocalErrorField` + 一份 canonical config；旧变体进 `archive/` | 旧证据必须**重验或显式标 non-canonical**（成本） |

## 选了什么，为什么

**选 C**（`README.md:16-21, 29-44` + 记忆记录 `local-error-v5-canonical-single-implementation.md:11`）：

- **唯一实现**：`brain3/local_error_division.py` 的 `DivisionLocalErrorField`（电导突触、连续 H、局部更新、严格 checkpoint）。`per_dim_conductance=True` 时每维有独立电导/膜电位、细胞是多区室单位；**默认关闭保留旧细胞级路径**。
- **一份 canonical config**，而不是并行 v1/v2/v3、sparse/dense、dendritic、conductance 变体。
- **canonical 优先级**（逐条）：**连续 ThinkState 跨 turn 优先**（`dt/tau` 显式、不 reset、freeze/resume 同一时间线）；**电导通过异质 `W_c` 驱动 H，且 H 保持 d 维**；**读出复用逐格 G/Q 局部预测**，不是共享线性分类器；**rank 只是诊断、不是理论门**；生长是 rank-driven、cap 96。
- **旧证据必须重验或显式标 non-canonical**（sparse / eligibility / dendritic 三批）。

**执行证据（本卡实读）**：`README.md:29-44` 列出已归档系统 —— `archive/legacy_brain3_system_2026-10-30/`、`archive/legacy_docs/evolution_prep_2026-10-30/`、`archive/legacy_neurons/`、`archive/legacy_tests/`、`archive/legacy_tools/`、`archive/v2_credit_binding/`，并写明"**这些只作为历史证据，不再维护、不再作为当前定义，也不进当前测试/导入。不要再从归档里捡回旧任务、旧 split、旧接口或旧'下一步'**"。

## 代价与放弃的东西

1. **旧读数失效或需重验**：v2 信用绑定实验整体归档到 `archive/v2_credit_binding`，主树回到 Round 30 基线；旧 sparse/eligibility/dendritic 证据不能直接引用。
2. **架构锁带来的摩擦**：任何改动必须过 `brain3/architecture_guard.py` 与 `ARCHITECTURE_LOCK.json` 的同步检查（文档与源码必须一致），否则测试不过。**这是有意的**：它把"文档说一套、代码做一套"变成可失败。
3. **放弃了"按任务挑变体"的灵活性**：所有任务共用同一个 F、同一条状态时间线。

## 什么情况会让这个决策作废

- 若唯一实现被证明**无法表达某条必要机制**（例如必须的异质 `W_c` 结构在单实现里不可达）⇒ 需要另立实现，但那属于**破契约级变更**，必须升版本并留新的决策记录。
- 若旧变体中被标 non-canonical 的那些被**重验通过**（例如资格迹在带界条件下重新证明必要）⇒ 它们可以回到 canonical，但必须附新证据，不能靠"以前有过"。
- 若项目停止（`D:\局部误差` 归档）⇒ 本条决策转为历史记录，仍须保留 `architecture_guard.py` 与 `canonical.json` 以便读者理解"当时的唯一实现是哪一个"。