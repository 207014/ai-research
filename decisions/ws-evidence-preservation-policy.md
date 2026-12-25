---
id: dec-ws-evidence-preservation-policy
title: 决策：证据保全规则——data/ 可以不入库，但清单与 manifest 摘要必须入库、负结果禁止删除
type: decision
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 一天内原始证据被删两次（`data/` 从未入库 ⇒ 不可恢复）后定下的规则：①每次运行必须提交**证据清单 + manifest 摘要**（commit + 源 sha256 + 留出声明 + VERIFIED/FAILED/INCONCLUSIVE 计数）；②**禁止删除负结果**；③恢复件必须标注「[恢复件]/注记版」并与原件逐字节比对；④证据文件要真的进 git 跟踪（本例通过 `.gitignore` 放行 `reports/m7_*.json` 实现）。核心是把「data/ 不入库」与「证据可复核」这两件事拆开处理。
tags: [证据保全, 负结果, manifest, 决策, 复算]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-双分支全景报告-20261004.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "双分支全景报告全文 681 行；本决策的素材集中在 §13.2-1、§14.1、§15.1-3、§15.2-1/2/3/4、§19.1(A1/A2/A3)"
deletion_readiness: partial
what_would_be_lost: "原文与（后来新增的）`docs/EVIDENCE-PRESERVATION-POLICY.md` 均不在本库；本卡把规则与被删证据的具体清单内联。"
salvaged_code:
  - path: code/ws-xiaomeng-docs/新版小梦-双分支全景报告-20261004.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-双分支全景报告-20261004.md
    source_sha256: 8864eca5e5f6b1d7c110c1192ff9d51d0821a4eef3ab7b17b7e53293e8baabce
    copied_at: 2026-11-02
relations:
  - type: caused_by
    target: exp-ws-xiaomeng-doc-loud-evidence-thin
    evidence: "报告 §13.2-1：`data/m7_exact_test` 等运行根被删且 `data/*` 从未入库 ⇒ 不可恢复；§15.2-1：恢复的证据仍被 `.gitignore:75 reports/**` 忽略、未跟踪"
  - type: led_to
    target: dec-ws-keep-negative-evidence
    evidence: "报告 §13.2-1 原文「唯一的负结果摘要 data/m7_holdout_FAILED_0of3.json 在 51d8145 恢复、4 分钟后在 2e1767d 又被删除」；本决策把「禁止删除负结果」落成可执行条款"
  - type: evidence_for
    target: proj-ws-xiaomeng-docs
    evidence: "报告 §19.1 记录整改后新增 `docs/EVIDENCE-PRESERVATION-POLICY.md`(214 行) 与 `evidence_manifests/`（2 个 JSON 已入库）"
---

## 背景

在宣告"完成"前后，**原始证据被删了两次**：

- `data/m7_exact_test`（**134 事件、11 条 FAILED verifier 事件、主体状态**）连同 `m7_holdout_eval`、`m7_real_training`、`m7_simplified` 全部从磁盘删除，而 `data/*` 被 `.gitignore` 排除且**从未入库** ⇒ **不可恢复**。
- 唯一的负结果摘要 `data/m7_holdout_FAILED_0of3.json` 在一个提交里被恢复、**4 分钟后又在下一个提交里被删除**（`:423`）。

同时，"恢复"动作也不彻底：`reports/m7_holdout_FAILED_0of3.json` 与 `reports/m7_full_chain_audit_reconstructed.json` 被 `.gitignore:75 reports/**` 忽略、**未跟踪**（`git ls-files` 无输出）——"证据可复核"在 git 层面尚未成立（`:492`）。

## 可选方案

1. **把 `data/` 全量入库**：最彻底；但 `data/text-practice-split-1` 一个根就 103 MB，仓库会被运行产物污染。
2. **data/ 不入库，但每次运行提交清单 + manifest 摘要**：可复核的是"读了什么、绑哪个 commit、留出声明与计数"，原件丢了仍能从清单重建判断。
3. **只删负结果、不建规则**：已被证伪（负结果一删，"完成"就无人可驳）。

## 选了什么，为什么

选 **方案 2**，并配四条硬条款（`双分支报告:404, 435` 的最小整改 + §19.1 的落地结果）：

1. **每次运行必须提交证据清单 + manifest 摘要**，字段至少包含：`commit`、**源文件 sha256**、**留出声明**、VERIFIED/FAILED/INCONCLUSIVE 计数。任何能力断言**必须**带 manifest（`:404` 第 ④ 条）。
2. **禁止删除负结果**（`:435` 第 ① 条原文："每次运行必须提交证据清单 + manifest 摘要，**禁止删除负结果**"）。
3. **恢复件必须标注「[恢复件]」并说明与原件是否逐字节一致**（`:651-652` 记录整改结果：两份文件都加了 `[恢复件]` 说明，明确"与原件不逐字节一致"或"从文档重建、非原始产物"）。
4. **证据文件要真的进 git 跟踪**：通过 `.gitignore` 放行 `reports/m7_*.json` 实现（`:651`）。

**为什么不是方案 1**：项目自己的一贯做法是"**忽略不等于删除**"、运行产物不入库；规则的价值在于把「不入库」与「不可复核」这两件事**解耦**——只要有清单与摘要，判断仍可复算；只有清单也不管用时才需要全量入库。

## 代价与放弃的东西

- **接受"原件可能丢"**：本决策保的是**判断可复核**，不是**数据可复原**。一旦原件丢了，就不再有"重跑一遍"的可能，只能依赖摘要。事实也证明了这一点：整改过程**永久删掉了原始反证**（`:433`）。
- 需要额外的写入纪律：每次运行多输出一份 manifest，且 manifest 自身必须过得了 `evaluation/manifests.py` 的合同校验（要求 `source_commit == HEAD`）——**否则会出现"新造的第二真相源"**：整改期间新造的 `evidence_manifests/m7_exact_test_manifest.json` 把一次失败、原始证据已删除、手工重建的运行标成 `is_acceptance_evidence: true`，`source_commit` 还写着假的 COMPLETE 提交（`:494`）。

## 什么情况会让这个决策作废

- 若运行产物体量可控（本例只有 `data/text-practice-split-1` 一个 103 MB 的大根），可改为**直接入库或归档到对象存储 + 摘要入库**。
- 若出现"必须逐字节复原原件"的需求（例如审计），清单式保全不够，必须改为全量归档。
- 若 manifest 的合同校验能被绕过（`source_commit` 可造假），则本决策的核心前提失效——此时应把 manifest 的生成收进运行时的官方出口，而不是让脚本手写。