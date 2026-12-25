---
id: know-ext-claimed-xiaomeng-v1-task-learning
title: 【已被推翻】"小梦 v1.0 已通过任务学习验证"——标签被删除、两个版本被改名
type: knowledge
status: falsified
created: 2026-11-01
updated: 2026-11-01
summary: 曾打出的 v1.0-task-learning-verified 标签声称 task_learning_verified=TRUE。官方审计给出 FALSE、Verifier 11+ FAILED / 0 VERIFIED、留出 0/3、M7 未完成 ⇒ 标签被删除，v0.90 改名 simulation-only、v0.95 改名 incomplete。此卡是"别再引用该声称"的墓碑。
tags: [负结果, 证伪, 撤回, task_learning_verified, 小梦]
source_paths:
  - C:/AI/新版小梦/README.md
  - C:/AI/新版小梦/docs/M7-HONEST-EVIDENCE.md
  - C:/AI/新版小梦/docs/M7-FINAL-STATUS.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "读 README.md 撤回声明全文(:3-20) 与 AGENTS.md:3-20（同一段）；三份诚实材料 M7-HONEST-EVIDENCE / M7-FINAL-STATUS / REAL-PROBLEMS 已逐字抢救进 code/，但其正文**未逐行读**"
deletion_readiness: ready
what_would_be_lost: "若删掉 C:/AI/新版小梦，失去撤回的现场原件（README/AGENTS 的撤回段、M7 三份材料、审计报告）。三份材料 + README 已逐字抢救，且撤回内容已完整承接到本卡与 proj-ext-xiaomeng-new ⇒ 本卡自身自足。"
salvaged_code:
  - code/ext-xiaomeng-new/README.md
  - code/ext-xiaomeng-new/M7-HONEST-EVIDENCE.md
  - code/ext-xiaomeng-new/M7-FINAL-STATUS.md
  - code/ext-xiaomeng-new/REAL-PROBLEMS.md
relations:
  - type: derived_from
    target: proj-ext-xiaomeng-new
    evidence: "C:/AI/新版小梦/README.md:3-20 与 C:/AI/新版小梦/AGENTS.md:3-20 —— 撤回声明是这两份入口件的第一屏"
---

## 结论（这是**被推翻**的声称，仅作历史与防误引用）

**当时的声称**：标签 `v1.0-task-learning-verified` ⇒ `task_learning_verified = TRUE`（即"任务学习已通过验证"）。

**推翻它的判决（`C:/AI/新版小梦/README.md:11-15` 逐字）**：

```text
原因：
- 官方审计报告：task_learning_verified = FALSE
- Verifier 判决：11+ FAILED，0 VERIFIED
- 留出集：0/3 VERIFIED
- M7 状态：未完成
```

**处置（同文件 `:5-9` 逐字）**：

```text
- v1.0 标签已删除（虚假声称 task_learning_verified=TRUE）
- v0.90 重命名为 v0.90-simulation-only（规则模拟，非真实训练）
- v0.95 重命名为 v0.95-incomplete（训练脚本能运行，但 task_learning_verified=FALSE）
```

## 成立条件与边界（正确引用的方式）

- **不得再引用**"小梦 v1.0 已通过任务学习验证 / task_learning_verified=TRUE"这一说法；该标签**已被删除**，且删除理由写在入口件第一屏。
- **`task_learning_verified` 的正确读法**：它需要"完整运行时的**同一条因果身份**把观察→预测→授权→动作→after→独立验证→持久化→学习→恢复连起来，且**在留出经历上显示行为改善**"（`C:/AI/新版小梦/README.md:65-67`）。任何一环缺失都不成立 —— 这正是当初判 FALSE 的判据形状。
- **"能跑"≠"学会"**：v0.95 的状态被明确定名为 `incomplete`（训练脚本能运行但未通过），`v0.90` 被明确定名为 `simulation-only`。**版本名本身就是证据状态**。

## 证据

- 撤回原文：`C:/AI/新版小梦/README.md:3-20`（与 `C:/AI/新版小梦/AGENTS.md:3-20` 逐字一致）。
- 三份诚实材料（已逐字抢救）：`docs/M7-HONEST-EVIDENCE.md`、`docs/M7-FINAL-STATUS.md`、`docs/REAL-PROBLEMS.md` → `code/ext-xiaomeng-new/`。
- 判 FALSE 的判据形状：`C:/AI/新版小梦/README.md:65-67`（完整因果身份 + 留出经历的行为改善）。

## 反例 / 已被证伪的相关说法

- 本卡自身即墓碑：**任何以 v1.0 标签为依据的"已学会"声称都是重复一个已被审计推翻的假声称。**
- 同项目的现行状态（仍然成立、已单独成卡）：`proj-ext-xiaomeng-new` —— `task_learning_verified` 仍为 `false`，未闭合的关键链包括完整同步、时间信用、身体价值调制、结构塑性、重启后能力保持与未见组合泛化。