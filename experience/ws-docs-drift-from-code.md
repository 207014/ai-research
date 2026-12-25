---
id: exp-ws-docs-drift-from-code
title: 经验：Brain3 的架构/路线图文档在训练数值与 plan 语义上偏离代码，不可单独采信
type: experience
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 深读比对发现文档与 `brain3/pretraining.py` 在四处实质性冲突：①文档 §7.1 说高损失 LR 下限是 nominal×0.8，代码是 **×4.0 → 6e-6**；②「训练器从不重写 plan」是假的（`plan.json` 会被训练器改写）；③文档 §7 仍描述 **32K 词表 CE**，与现行代码不一致；④`guard warn` 其实有触发阈值。纪律：未来 Brain3 工作必须用代码与文档互相交叉核对。
tags: [brain3, 文档漂移, plan.json, 训练, 交叉核对]
source_paths:
  - C:/Users/<user>/.dsh/memory/topics/brain3-training-docs-drift-from-code.md
  - C:/Users/<user>/.dsh/memory/topics/brain3-plan-json-trainer-rewrites.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3-research/PROJECT_MEMORY.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 3
  notes: "两份主题文件全文（18/13 行）读完；PROJECT_MEMORY.md 读前 80/325 行（其 :73-80「已废弃/纠正过的说法（不要再引用）」与此同源）"
deletion_readiness: partial
what_would_be_lost: "两份主题文件在 C:\\Users\\<user>\\.dsh\\memory\\topics\\（**不在本工作区**）；本卡保留了四处冲突与 plan.json 语义，但未逐字保留其原文。"
relations:
  - type: caused_by
    target: know-ws-brain3-param-budget-and-gates
    evidence: "MODEL_WHOLE_PICTURE_20261024.md:3 与 :5 明确「按当前代码 + 当前 checkpoint 实测重写」「历史版本见 MODEL_MAP_20261023.md（已被本文覆盖）」——文档层自身也在互相取代"
  - type: led_to
    target: dec-ws-keep-negative-evidence
    evidence: "PROJECT_MEMORY.md:73-80 列出 6 条「已废弃/纠正过的说法（不要再引用）」，与「撤回结论进 RETRACTED-CONCLUSIONS、禁新增第二份唯一」的纪律同源"
  - type: evidence_for
    target: exp-ws-brain3-negative-eval-readings
    evidence: "两处漂移的对象都是**训练/评测的数值口径**（LR 下限、词表、阈值），与负结果读数的引用纪律是同一类问题"
---

## 发生了什么

对 Brain3 架构/路线图文档与 `brain3/pretraining.py` 的比对，查出四处**实质性冲突**（`brain3-training-docs-drift-from-code.md` 原文清单）：

| # | 文档说法 | 代码事实 |
|---|---|---|
| 1 | §7.1：高损失 LR 下限是 nominal **×0.8** | 代码用 **×4.0 → 6e-6** |
| 2 | 「训练器从不重写 plan」 | **假**（训练器会重写） |
| 3 | §7 仍描述 **32K 词表 CE** | 与现行代码不一致（现为 128k） |
| 4 | `guard warn` 没有触发阈值（文档措辞暗示） | **有**触发阈值 |

**第二条单独成卡**（`brain3-plan-json-trainer-rewrites.md` 原文）：不要把 `plan.json` 当成手工维护的静态契约——**训练器可以改写它**，`validate_plan` 强制必需键与 recovery-only 字段。手工编辑它是主要运维陷阱之一：会被覆盖，或校验失败。变更课程/计划行为应走训练器的受支持路径，不要手动改 JSON。

工作区侧还有一份**同源的「不要再引用」清单**（`PROJECT_MEMORY.md:73-80`，6 条）：①记忆库没建 → 已建 v0/v2；②checkpoint 每 512 步 → 现行 **8192**；③验证 24 块 → 现行 **64**；④16 拍强制配额 50% → 现约 **9–10%**；⑤本地 plan/checkpoint 可当现状 → **本地是历史件**；⑥深度决定没解决 → **机制已解决**。

## 根因（不是表象）

**文档写的是设计意图，代码演化后没人回头改文档**；而 Brain3 是「代码 + checkpoint 为准」的项目（其深读报告自述冲突时以代码与云端 checkpoint 为准）。风险在交接时爆发：新接手的 agent 若先读文档，会拿到过期数值并据此改代码或做判断（第 1 条会直接影响 LR 调度决策）。

## 代价

- 任何按文档数值做的训练参数结论都不可信（LR 下限差 5 倍）。
- 手工维护 `plan.json` 会与训练器互相覆盖，产生「配置看起来对、实际被改写」的静默偏差。
- 旧文档与旧 checkpoint 被当成现状引用（清单第 5 条：**本地 plan/checkpoint 是历史件**）。

## 下次怎么做

1. **交叉核对**：未来 Brain3 工作要把 `brain3/pretraining.py` 与路线图/架构文档互相对照，**不要只信其中一份**。
2. **配置走受支持路径**：课程/计划变更通过训练器路径，不手改 `plan.json`。
3. **维护「已废弃说法」清单**：`PROJECT_MEMORY.md:73-80` 这种「不要再引用」段落应持续更新——它比删掉旧文档更安全。
4. **报告里写 step**：任何 checkpoint 相关结论必须带 `global_step` / `seen_tokens`，因为本地件与云端件差异巨大（本地 `brain3.meta.json` 是 step 339,340 的旧 Foundation 镜像，云端是 step 2,060,988）。

## 当时的现场证据

- `brain3-training-docs-drift-from-code.md` 原文四行清单（含 `§7.1 ... ×0.8 → ×4.0 → 6e-6`、`The trainer never rewrites the plan is false`、`§7 still describes 32K-vocabulary CE`、`guard warn does have trigger thresholds`）。
- `brain3-plan-json-trainer-rewrites.md` 原文：`The Brain3 trainer can rewrite it, and validate_plan enforces required keys and recovery-only fields.`
- 工作区 `PROJECT_MEMORY.md:73-80` 的 6 条废弃说法（其余地可复核）。