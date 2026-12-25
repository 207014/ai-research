---
id: know-ws-brain3-memory-three-paths
title: Brain3 记忆的三条路径：只有一条是主干，一条已被证伪
type: knowledge
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 环境里同时存在三条「记忆路径」的代码与实验：A 模型内隐藏记忆（recall → 因果 K/V bank → 挂进 ThoughtState → recalled attention + copy 通道）是**唯一训练过的主干**（118/127b 课程，四套 cross 16.7–20%）；B 把事实/整段历史塞进 prompt 的工作记忆实验**四套 0/30，已证伪丢弃**；C entity 运行时无条件召回只是 A 的运行时入口，不是新路径。外部事实库用 SQLite + 词法倒排召回。
tags: [brain3, 记忆, 负结果, 召回, sqlite]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3-research/MODEL_WHOLE_PICTURE_20261024.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "MODEL_WHOLE_PICTURE_20261024.md 读前 90/186 行，其中 :81-90 是三条记忆路径表与外部库说明；未读其后 96 行"
deletion_readiness: partial
what_would_be_lost: "原文未逐字保留；三路径判定表（含各自读数与结论）已内联，但 118/127b 两次课程的细节、124/125 脚本的实现未进库。"
relations:
  - type: led_to
    target: exp-ws-prompt-stuffing-falsified
    evidence: "MODEL_WHOLE_PICTURE_20261024.md:86 表行 B：「四套 0/30；125 被磁盘守卫中止」→ 结论「已证伪，丢弃」"
  - type: evidence_for
    target: proj-ws-brain3-research
    evidence: "该表是本工作区里唯一把三条记忆路径并列判定、并给出各自读数的记录（:83-88）"
  - type: reused_in
    target: know-ws-human-brain-memory-mapping
    evidence: "人脑侧「提取由线索自动触发、控制发生在提取之后」（HUMAN_BRAIN_REVIEW.md:17）与路径 C「无门控自动召回」方向一致，但 Brain3 侧成立的前提是 A 被发现并接进运行时而不仅是接口存在"
---

## 结论

`MODEL_WHOLE_PICTURE_20261024.md:83-88` 的三路径判定表（原文照抄要点）：

| 路径 | 入口 | 现状 | 结论 |
|---|---|---|---|
| **A. 模型内隐藏记忆**（recall → 因果 bank → 挂 ThoughtState → recalled attention + copy 通道） | `memory_interface.recall`(104) / `activate_recall`(124) → `block_lm._effective_memory` | **真实训练过**（118/127b 两轮课程）；四套 cross **16.7–20%**；copy 通道有 pointer 监督 | **唯一主干** |
| **B. prompt-context / 工作记忆实验**（把事实或整段历史塞进 prompt 文本） | 124/125 脚本（**未合入 brain3**） | 四套 **0/30**；125 被磁盘守卫中止 | **已证伪，丢弃** |
| **C. entity 运行时无条件召回**（每轮自动 query，无门控） | `entity.recall`(238) + `reply`(191) | 已实现、有测试；单轮问句能答对，连续轨迹仍复读 | **A 的运行时入口**，不是新路径 |

**外部记忆库**（`:89-90`）：`PersistentMemoryStore`（`persistent_memory.py:273`）保存事实/证据/时间/来源；`candidates`(1004) 做**词法倒排召回**；`scaled_view` 控制预算；写入走 `write_dialogue_facts`（`dialogue_memory.py:82`，抽值/分句条目）。

## 成立条件与边界

- 判定「一条路径成立」的标准不是「接口存在」，而是**被真实训练过 + 有独立读数**。表里 B 路径的接口/脚本都在，但读数是 0/30 —— 所以判死。
- 边界：A 的 16.7–20% 是 cross 类考卷的成绩，**不是**通用记忆能力；C 有测试且单轮可答对，但连续轨迹仍复读。
- 边界：本表来自 2026-10-24 的测绘；之后若有新课程，读数会变（须核对 step）。

## 证据

```text
# MODEL_WHOLE_PICTURE_20261024.md:85-87（表行原文摘要）
A. 模型内隐藏记忆 ... 真实训练过（118/127b）；四套 cross 16.7–20%；copy 通道有 pointer 监督 ... 唯一主干
B. prompt-context/工作记忆实验 ... 四套 0/30；125 被磁盘守卫中止 ... 已证伪，丢弃
C. entity 运行时无条件召回 ... 已实现、有测试；单轮问句能答对，连续轨迹仍复读 ... A 的运行时入口
```

## 反例 / 已被证伪的相关说法

- **「把事实塞进 prompt 就能当记忆用」**：已证伪（四套 0/30），见 `exp-ws-prompt-stuffing-falsified`。
- **「entity 里实现了 recall，就是找到了新记忆路径」**：不是，它是 A 的运行时入口（表行 C）。
- **「copy 通道能精确复述 ⇒ 模型记住了」**：不能等同——原文明确「复制成功 ≠ 理解成功」，必须另测「换事实后回答跟着变、无证据不乱猜、改口后用新值」。