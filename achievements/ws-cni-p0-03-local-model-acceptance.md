---
id: ach-ws-cni-p0-03-local-model-acceptance
title: 成果：本地 Ornith-1.5-35B-A3B 端到端跑通 CNI-X 的 P0-03 合同冻结任务
type: achievement
status: done
created: 2026-11-02
updated: 2026-11-02
summary: 本地 Ornith-1.5-35B-A3B 跑通 CNI-X 的 P0-03 合同冻结：completion 7983 token（finish=stop，未截断）、4896 字符 / 188 行、333.1 秒、23.97 tok/s，五条验收条件全过，还自主发现 causation_id 漏列的设计缺口；产出是候选，4 个设计决策点待人工拍板。
tags: [本地模型, 验收, 合同冻结, event store, 成果, 实测]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/P0-03-实测验收报告.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/cni_p003_output
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "P0-03-实测验收报告.md 全文 110 行；cni_p003_output 的两份模型产出已逐字保留（未读全文）"
deletion_readiness: partial
what_would_be_lost: "报告原文未在 code/ 保留（只有两份模型产出）；若删，将失去 5 条验收条件的逐条判定依据与「4 个人工决策点」的原始表述。"
salvaged_code:
  - path: code/ws-cni/P0-03-EventStore-contract-local-model-output.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/cni_p003_output/P0-03-EventStore-contract-local-model-output.md
    source_sha256: dae66d9b62c5d6bbec9dbf51017b1d769dc87d935861e7233d59ae1c11e92382
    copied_at: 2026-11-02
  - path: code/ws-cni/P0-03-EventStore-contract-full.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/cni_p003_output/P0-03-EventStore-contract-full.md
    source_sha256: 519f948cb33f5bc74d8f73f4d9c0d0b25b3cf89cd372ccf914a45e932da50bc9
    copied_at: 2026-11-02
  - path: code/ws-cni/cni_p003_task.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/cni_p003_task.md
    source_sha256: 9a3af7f135f60824d65cd1cb0052ac7c56b3fa80c0e2f87aea3c831c3f04c719
    copied_at: 2026-11-02
relations:
  - type: caused_by
    target: know-ws-local-llm-40tps-selection
    evidence: "报告:3-4 记录模型/服务/上下文（Ornith-1.5-35B-A3B-APEX-MTP-I-Mini，13.37 GiB，llama-server @ http://127.0.0.1:8080，上下文 262,144，显存 14.86/16 GB）——正是该选型卡的首选模型"
  - type: evidence_for
    target: proj-ws-cni-prompt-kit
    evidence: "报告:11 记录输入的来源（第 6 章 Event Store、第 17.1 节接口、第 18 章事件类型 + 工程铁律 7 条 + P0-03 任务定义），全部来自 CNI-X 项目文档"
---

## 成果是什么

**一个本地模型能否干「合同冻结」这类活」的端到端实测**：给模型三段真实设计文档（第 6 章 Event Store、第 17.1 节接口、第 18 章事件类型）+ 工程铁律 7 条 + P0-03 任务定义，要求产出唯一交付物「事件 schema 和重放合同」。
**边界（报告:5 原文）**：「本项目目录 D:\智能涌现 全程未被改动（git status 干净，3 个原始文件字节数与时间戳未变），全部产出落在工作目录。」

## 可复算的读数

| 指标 | 数值 | 出处 |
|---|---|---|
| prompt | 1272 tokens | 报告:21 |
| completion | **7983 tokens（finish=stop，未截断）** | 报告:22 |
| 产物体量 | 4896 字符 / 188 行 Markdown | 报告:23 |
| 耗时 | 333.1 s | 报告:24 |
| 速度 | **23.97 tok/s**（长文结构化输出） | 报告:25 |
| 六大部分 | 事件 Schema / 哈希合同 / 幂等合同 / 单写者合同 / 重放合同 / 不变量 —— **全部产出** | 报告:26 |
| 补充分档读数 | 短代码任务（thinking 关）**68.6–72.4 tok/s**；长结构化文档（thinking 开）23.97；首轮 16.7–17.1 | 报告:95-100 |

**五条验收条件逐条判定（报告:32-38，验收条件照抄用户项目表）**：

| 验收条件 | 结论 | 证据（原文要点） |
|---|---|---|
| 字段明确 | 通过 | 18 字段表，逐个标注类型/必填/约束/说明，并区分「条件必填」 |
| 哈希明确 | 通过 | `payload_hash` 用 SHA-256 + 规范化 JSON（递归排序键、UTF-8）；`event_id` 用三段式 hex（时间戳+node_id+计数器）保证时间有序+全局唯一 |
| 幂等明确 | 通过 | 作用域 (runtime_id, idempotency_key)；唯一索引；重复请求返回原回执；7 天 grace |
| 单写者明确 | 通过 | fencing token 单调递增、租约丢失立即停止写入 fail-closed、残留写入被 fence 拒绝 |
| 重放失败行为明确 | 通过 | 任何 `replay_error` 立即停止、部分状态整体丢弃、不得静默跳过 |

**12 条可执行不变量（报告:61-77，可直接转成测试）**：I-01 seq 单调递增 ｜ I-02 event_id 全局唯一 ｜ I-03 幂等去重（不存在同 key 不同 seq 的两个已提交事件）｜ I-04 payload_hash 完整性 ｜ I-05 record_hash 完整性 ｜ I-06 因果链有效（seq 递增关系）｜ I-07 单写者（仅最高 fencing token 可写）｜ I-08 幂等回执（重复 append 返回原 seq，事件计数不变）｜ I-09 重放确定性（同流+同 reducer → 同状态）｜ I-10 重放 fail-closed ｜ I-11 快照边界一致（snapshot + replay(after last_seq) == full_replay）｜ I-12 schema_version 与冻结契约兼容。每条都给了可执行判据（如 I-02 直接写成 COUNT 判据）。

## 交付物位置

- 模型产出：`code/ws-cni/P0-03-EventStore-contract-local-model-output.md`(2,988 B) 与 `P0-03-EventStore-contract-full.md`(7,804 B)（已逐字保留）
- 任务定义与提示词：`code/ws-cni/cni_p003_task.md`、`cni_p003_head.md`、`cni_p003_full_prompt.md`、`run_p003.ps1`

## 复现方式

按报告:80-88 起服务（Ornith + mmproj + `-np 1` + KV q8 + MTP），用 `run_p003.ps1` 喂入 `cni_p003_full_prompt.md`，记录 completion token 数与耗时；验收标准照抄报告:13 的五条。

## 未被验证的部分

- 报告:82-89 明确列出 **4 个必须人工拍板的设计决策**，模型产出是「候选」不是「冻结」：① 幂等键派生公式用了 `correlation_id`，而它在很多重试场景会变 → 建议改成只依赖 `(runtime_id, event_type, source_id, payload_hash)`；② `wall_time` 与 `created_at` 是否该合并；③ 7 天 grace 是模型自定规则，项目里没有；④ 契约里出现 `node_id`，但系统是单写者单机部署。
- 报告:107-110 的结论边界：**这份产出按「子代理产出必须验收，读 diff，只看退出码」的标准属于候选**，四个决策点必须由用户拍板。
- 本轮我没有重跑该任务，读数全部转引自报告。