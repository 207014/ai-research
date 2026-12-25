---
id: exp-ws-prompt-stuffing-falsified
title: 负结果：把事实与整段历史塞进 prompt 当记忆用，四套考卷 0/30
type: experience
status: active
created: 2026-11-02
updated: 2026-11-02
summary: Brain3 曾把「prompt-context / 工作记忆」作为独立记忆路径（124/125 脚本，未合入主代码），做法是把事实或整段历史塞进 prompt 文本。结果四套考卷全部 **0/30**，且 125 号实验被磁盘守卫中止。结论：该路径已证伪并丢弃；它不是记忆方案，因为没有任何「写进权重」的通道。
tags: [负结果, brain3, 记忆, prompt, 证伪]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3-research/MODEL_WHOLE_PICTURE_20261024.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "MODEL_WHOLE_PICTURE_20261024.md 读前 90/186 行，其中 :86 是该路径的判定行（入口、读数、结论）；124/125 脚本本体未读"
deletion_readiness: partial
what_would_be_lost: "原文未逐字保留；判定行已内联，但 124/125 脚本（未合入 brain3）的实现与「磁盘守卫中止」的具体表现未进库。"
relations:
  - type: caused_by
    target: know-ws-brain3-memory-three-paths
    evidence: "MODEL_WHOLE_PICTURE_20261024.md:83-88 的三路径表把本路径与「唯一主干」并列判定，本卡只展开被证伪的那一条"
  - type: evidence_for
    target: know-ws-human-brain-memory-mapping
    evidence: "HUMAN_BRAIN_REVIEW.md:18「WM 固定 4 槽左右，槽内是摘要+来源+时间，不是上下文全文」——本路径的失败与该结论一致"
  - type: led_to
    target: exp-ws-brain3-negative-eval-readings
    evidence: "同属 Brain3 的负结果族：本条给出 0/30 的读数，那条给出「引用读数必须先报对照口径」的纪律"
---

## 发生了什么

Brain3 环境里存在一条**独立于模型主干的记忆路径**：把事实或整段历史**写进 prompt 文本**（入口是 124/125 两个脚本，**未合入 brain3 主代码**）。它在三路径判定中被单列，结果是：

| 项 | 值 |
|---|---|
| 四套考卷 | **0 / 30** |
| 终止原因 | **125 被磁盘守卫中止** |
| 判定 | **已证伪，丢弃** |

## 根因（不是表象）

这条路径**没有任何把信息写进权重的通道**：事实只活在当次 prompt 的文本里，模型既没被训练去用它，也没有跨轮持久化的载体。它把「上下文长度」误当成「记忆容量」。

## 代价

- 两个脚本方向（124/125）的实验成本沉没。
- 若不判定死，后续工作会继续在「扩大 prompt」上投入，而真正的主干（路径 A：recall → 因果 bank → 挂 ThoughtState）得不到资源。

## 下次怎么做

1. **区分「读得到」与「记得住」**：prompt 里的内容只影响当次前向；要构成记忆必须有**写入通道**（权重更新或外部库 + 召回训练）。
2. **对照人脑事实 4**：工作记忆是约 4 槽的摘要（含来源与时间），不是历史全文（`know-ws-human-brain-memory-mapping`）。
3. **证伪也要留档**：本条之所以有价值，是因为它把「试过、失败、丢弃」写清楚，避免后人重走。

## 当时的现场证据

```text
# MODEL_WHOLE_PICTURE_20261024.md:86（表行原文摘要）
| B. prompt-context/工作记忆实验（把事实/整段历史塞进 prompt 文本） |
| 124/125 脚本（未合入 brain3） | 四套 0/30；125 被磁盘守卫中止 | 已证伪，丢弃 |
```

同一份测绘里还给了**正向对照**：路径 A（模型内隐藏记忆）「真实训练过（118/127b 课程）；四套 cross **16.7–20%**；copy 通道有 pointer 监督」，判定为**唯一主干**（`:85`）。两条读数放在一起，说明差距来自「有没有训练过的读写通道」，不是 prompt 写法。