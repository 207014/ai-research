---
id: ach-ext-xiaomeng2-live-pilot-13
title: 小梦2 成果——live-pilot-13 上第一次拿到独立 VERIFIED 的动作后果与 4 个被接受的生长代
type: achievement
status: done
created: 2026-11-01
updated: 2026-11-01
summary: live-pilot-13（真实窗口+真实输入）实测：146 次派发中 40 个独立 VERIFIED 后果、4 个被接受的 DN 生长代（目标维留出误差 646→401 与 156→71）、behavior_improved_on_held_out=True、6 次延迟回访、经验跨重启恢复；task_learning_verified 仍 false。
tags: [成果, live-pilot, 独立验证, 生长代, 留出误差, 小梦2]
source_paths:
  - C:/AI/小梦2/docs/architecture/project-operating-laws.md
  - C:/AI/小梦2/data/live-pilot-13
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "读 C:/AI/小梦2/docs/architecture/project-operating-laws.md:101-190 的实测段（该文件全文已逐字抢救）；**未复跑该根**（读数取自项目自己在工程法文件里记录并标明日期的结果）"
deletion_readiness: partial
what_would_be_lost: "若现在删掉 C:/AI/小梦2，会永久失去：`data/live-pilot-13` 这个**真实窗口运行根**（40 个独立 VERIFIED 后果、4 个被接受的生长代、留出误差序列、延迟回访与重启恢复状态的原始凭据）与 `data/text-pilot-5`（263 份 PDF、17,783 语句、220/220 admission、105 FAILED/113 INCONCLUSIVE/2 VERIFIED 的原始台账）。本卡承接了读数与判据，**原始运行根与 PDF 语料不可重建** ⇒ partial。"
salvaged_code:
  - code/ext-xiaomeng2/docs/project-operating-laws.md
  - code/ext-xiaomeng2/report_measurement_protocol.py
relations:
  - type: evidence_for
    target: proj-ext-xiaomeng2
    evidence: "C:/AI/小梦2/docs/architecture/project-operating-laws.md:107-119 是该成果的读数来源（原文注明「2026-09-17 real-machine status (measured on data/live-pilot-13, a real window with real input; sandbox roots can never be accepted)」）"
---

## 成果是什么

在**真实窗口 + 真实输入**的 `data/live-pilot-13` 上，这个主体运行时第一次拿到**独立验证过的动作后果**，并且**有生长代被真正接受**（而不是"图是新生的、什么都没发生"）。

**关键前提**（原文限定，`:108`）："sandbox roots can never be accepted" ⇒ **只有真实窗口的真实输入才算数**。

## 可复算的读数

**live-pilot-13（2026-09-17 及同日后续运行，`:110-119` 逐字要点）**：

| 项 | 读数 |
|---|---|
| 派发 / 独立 VERIFIED 后果 | **146 次派发中 40 个独立 `VERIFIED` 后果**（其余 **103 个诚实记为 `ENVIRONMENT_NO_EFFECT`**） |
| 被接受的 DN 生长代 | **4 个**（每代 **+1 节点、+1..2 条边**） |
| 目标维留出误差 | 例如 **646→401** 与 **156→71** |
| 行为改善 | **`behavior_improved_on_held_out: True`**，动作分布距离 **0.800** |
| 延迟回访 | **6 次** |
| 重启恢复 | **经验跨重启恢复** |
| 门 | **`task_learning_verified` 保持 false，没有门被移动** |

**"第一次"具体指什么**（`:146-151`）：主体在真实屏幕上跑完整回路 —— observe → predict → select → dispatch → observe after → **independent verification** → error into precision/Drive memory → checkpoint → restart；**这是本机第一次把动作后果独立 VERIFIED**（一次运行 7 个；**一次点击改变了 16.3% 的像素**），而且证据是**单一流内严格递增的捕获序列**，不是靠 16 ms 粒度的时钟。

**同时诚实记录的"没落地"部分**（`:152-156`）：学习路径（假设修复与 DN 生长）在真机上跑起来了 —— 一个修复提案到达全部五个真实证据组，然后被**诚实 `REJECTED`**，因为它在 support 上没改善预测；**当时没有任何候选被接受、DN 图仍是创世图、`behavior_improved_on_held_out` 从未为真**（该段描述的是本页上方修正之前的局面；同页 `:110-119` 的修正是当日更晚的运行结果 —— **两段必须一起读**）。

## 负对照：text-pilot-5 文本通道（**不得声称学习**）

同一主体在真实外部语料上（`data/text-pilot-5`，`:121-137`）：

- 语料：**263 份国家课程数学 PDF**、文本层抽取、**13.6M 码位、17,783 条语句**、逐 PDF sha256 清单、**`external` 出处**。
- 权威验收：`status: passed`、`provenance_complete: true`、**admission 220/220**、`verified_episode_count: 2`；人本学习门停在 `insufficient_evidence` / `EXPERIENCE_RETAINED`（`behavior_change_observed: false`、held-out 0、重启未恢复）。
- 环境自己的验证器判：**105 `FAILED` / 113 `INCONCLUSIVE` / 2 `VERIFIED`**（两个都是个位数答案 ⇒ 与猜无异：产出符号在 11 个候选上近乎均匀）。
- ⇒ **"该通道不得声称任何学习。"** 阻塞机制已被定位，而且**不是验证机器的问题**：**成功是 1/11 的猜**，而 `FAILED` 与"答案仍是不完整前缀"**不带 credit** ⇒ 输出策略**没有梯度**；且**约一半派发落在没有当前语句的散文上**。**杠杆是"让读到的东西影响发出的东西（recall）"，不是放松任何门。**

**由该通道产出的强制身体契约**（`:138-144`）：`abandon_in_flight(reason)` 是**必需的**（挂载时 fail-closed 校验）。派发的动作若在效果窗口内没有被观察到转移，就诚实保持 `UNKNOWN` 且无 credit，**但它在途的记账必须被释放** —— 否则一次错过的窗口会把这个主体**锁死在之后所有派发之外**（`data/text-pilot-4`：**194 次拒绝、565 个空转周期**）；**无法释放的身体必须带稳定理由停止运行，而不是空转。**

## 交付物位置

- 读数与判据原文：`C:/AI/小梦2/docs/architecture/project-operating-laws.md:101-190`（已逐字抢救进 `code/ext-xiaomeng2/docs/`）。
- 真实运行根：`C:/AI/小梦2/data/live-pilot-13`、`C:/AI/小梦2/data/text-pilot-5`（**未抢救，且不可重建**）。
- 可复算的尺子：`code/ext-xiaomeng2/report_measurement_protocol.py`（测量协议 v1 的唯一实现，89,703 B，已抢救）。
- 相关回归测试（原仓）：`tests/integration/test_live_input_reauth_recovery.py`（前台可恢复包含授权的重试形状）。

## 复现方式

```powershell
# 1) 真实窗口运行根：需真实前台窗口与真实输入（sandbox 根不被接受）
#    --process/--process-id/--hwnd/--region 显式声明目标身份（"标题只是标签，不是身份"）
#    并按身体声明的 max_actions_per_minute=12 节流
# 2) 独立验证判据：单一流内严格递增的捕获序列（不是 16 ms 粒度的时钟）
# 3) 生长代验收：留出误差必须在被针对的目标维上下降（例 646→401、156→71）
# 4) 测量一律走冻结的 measurement-protocol-v1 尺子（is_acceptance_evidence: false）
```

## 未被验证的部分

- **本卡没有复跑**：读数来自该项目自己在工程法文件里记录的实测（带日期与根名），不是我现场跑出来的。
- **`task_learning_verified` 仍为 false，且没有任何门被移动**（`:119`）⇒ **这是"部件与链路被验证过"的成果，不是"任务学习已成立"的成果。**
- **同页两段口径不同（必须先看修正）**：`live-pilot-13` 早先被记为"DN 图仍是创世图、无候选被接受"，同日更晚的运行把它修正为 40 VERIFIED + 4 个被接受代；`live-pilot-13` 早先的创世图陈述**不再是该根的当前状态**。**引用时必须引用修正后的那一段，并写明日期。**
- **规模/表达力的已知上界**（`:161-167`）：DN 成员的预测幅度比观察小约 **257×** ⇒ 被排除在跨成员比较之外（必须先被长进观察单位）；DN 的前向**在效果上仍是低秩**；Drive 的选择信号才刚刚恢复区分度。
- **真实运行的运行前置条件**（`:168-190`）曾**静默作废**多次早先尝试：目标窗口必须在前台、必须节流到 `max_actions_per_minute`、必须有捕获序列（仅 Pillow 的传输到不了 `VERIFIED`）、目标身份必须显式声明。

> **删除就绪度口径**：本卡的 `deletion_readiness` 只描述**这张卡**；`C:\AI\小梦2` 能否删除以 `proj-ext-xiaomeng2` 卡为准（当前 `keep`）。