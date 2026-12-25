---
id: dec-ext-code-index-optional-clue
title: 决策：把 code_index 当可选线索，绝不把工具输出当证据
type: decision
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 本知识库接收 codebase-memory-mcp 的方式定为：只在卡片里留 repo/project_id/indexed_at 三元的**线索**，并显式写明"取用前先用 list_projects 核验、过期即不可信"；任何结论仍必须回到工作树取文件:行。代价是放弃了"代码符号级关系"这一层的直接可用性。
tags: [决策, 工具边界, 证据纪律, 可选层]
source_paths:
  - D:/知识库/SCHEMA.md
  - C:/AI/小梦2/AGENTS.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 3
  notes: "读 D:/知识库/SCHEMA.md:239-244（契约层）、C:/AI/小梦2/AGENTS.md:56-72（项目层的三条边界原文）、并实跑工具命令验证「id 是运行时产物」"
deletion_readiness: partial
what_would_be_lost: "若删掉 小梦2：失去 `Never evidence / Never in the subject / Disk wins` 三条边界的原文与那次已验证的接线记录（`AGENTS.md:70-72` 记录 2026-09-24 用三个已知答案查询验证过）。本卡已承接决策与理由，但工具后续版本升级必须重新实测 ⇒ partial。"
salvaged_code:
  - code/ext-xiaomeng2/docs/00-唯一入口-项目现状与路线总表.md
relations:
  - type: evidence_for
    target: dec-kb-content-first-over-index
    evidence: "本决策是那条总决策在工具层的实例：索引/投影可重建、不进入「删源后还剩什么」的判据；见 D:/知识库/decisions/kb-content-first-over-index.md:40-43"
---

## 背景

`codebase-memory-mcp` 提供**代码符号级**关系（调用链、搜索、架构概览），对读大文件仓库很有价值（`C:\AI\小梦2\runtime\production.py` 约 16k 行、`neural/growth.py` 约 13k 行）。但它的 `project_id` 是**索引之后才存在**的运行时产物，且索引不在版本控制里 —— 实测：某项目文档写死 id `C-AI-e5b08fe6a2a62`，而 `cli list_projects` 返回 `projects: 0`。

同时它在项目里被明确定为**开发者导航工具，不是主体能力**（`C:/AI/小梦2/AGENTS.md:40-45`：`Code navigation (developer tooling — NOT part of the subject)`）。

## 可选方案

| 方案 | 做法 | 问题 |
|---|---|---|
| A. 把符号关系写进卡片正文 | 把 `trace_path` 的调用链、`get_architecture` 的热点抄成知识 | 一处失配全库失真；节点/边数**同日不同次都会漂移**（实测 686/1402 → 691/1407） |
| B. 只留 `code_index` 指向工具 | 卡片写 `code_index: {repo, project_id, indexed_at}`，其余让 agent 现场查 | 会把"线索"读成"事实"（已实测 id 可消失）⇒ **必须配告诫** |
| C. 完全不要这一层 | 卡片不提工具 | 丢掉一个便宜的深挖入口；对"读大仓"这件事没有替代品 |

## 选了什么，为什么

**选 B，并把它写死成契约条款**（`D:/知识库/SCHEMA.md:239-244`）：

1. `code_index` 是**线索，不是事实**：`project_id` 取用前先用 `cli list_projects` 核验；`indexed_at` 是有效期，过期即不可信；**绝不把 `project_id` 当恒真事实写进卡片当结论**。
2. **绝不 `--persistence true`**：那会在被索引的仓库里写 `.codebase-memory/graph.db.zst`；默认 `false` 才是只读（索引落在工具自己的库）。
3. **框架定位**：可选深挖层，不是骨架 —— 没装它的 agent 读完全部语义信息不受影响。
4. **输出不是证据**：其自身纪律是 `disk wins`；用它检索到的结论写进卡片时，`evidence` 必须写**文件:行**。

选 B 而不是 A 的判据很简单：**A 会把可漂移的运行时读数冻成"知识"**，而本库的价值判据是"删源之后还剩什么"—— 索引是可重建的投影，对这条判据没有贡献。

## 代价与放弃的东西

- 放弃"打开卡片就看到调用链"的便利：读者必须**先跑一次索引**才能深挖。
- 卡片里多了一个**必须核验**的字段（核验成本转嫁给读者）。
- 若工具升级改命令面，本卡与契约都要重新实测（⇒ 本卡 `extraction.read_level: full` 但 `deletion_readiness: partial`）。

## 什么情况会让这个决策作废

- 工具把索引**放进版本控制**（例如索引随仓库提交、或可确定性重建且带内容哈希）⇒ `project_id` 变成可复核的稳定值，告诫可放宽。
- 出现**确定性、可审计**的代码关系层（不依赖后台 daemon）⇒ 方案 A 重新可行（但要解决读数漂移）。
- 若本库最终不再接收任何"指针式"字段，则本决策退化为"卡片一律只写方法、不写 id"。