---
id: know-ws-xiaomeng-g-ladder-status
title: 新版小梦 G0–G11 阶梯与 M0–M7 施工的真实状态，以及两条结构性断层
type: knowledge
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 项目自己的尺子：能力阶梯 G0–G11 只 G0 闭合，G1–G6 全是「⚠️ 合同闭合但判别力/消费者缺失」，G7 结构可塑性未达成且触发判据**被 blocked 封存**，G8/G11 零正证据；施工 M0/M6 ✅，M1–M5 ⚠️，M7 未跑正式矩阵。两条结构性断层：**断层 A** 读出是双线性型⇒只能表达线性函数（序列/组合类任务正式阴性）；**断层 B** 结构生长替代不了缺失的计算。
tags: [小梦, 能力阶梯, 判据, 读数, 断层, 负结果]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-项目详解-20261003.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-双分支全景报告-20261004.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "项目详解全文 528 行；双分支全景报告全文 681 行。两份原文均已逐字保留在 code/ws-xiaomeng-docs/"
deletion_readiness: partial
what_would_be_lost: "两份原文已逐字保留；本卡内联阶梯与读数，但 §9.6 的开放问题 P1–P8 全文与 §8 的脚本清单细节未搬入。"
salvaged_code:
  - path: code/ws-xiaomeng-docs/新版小梦-项目详解-20261003.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-项目详解-20261003.md
    source_sha256: 4cd44fc99226aa93d729d9f88220247a93e33b19c281653dddabd475fc2775be
    copied_at: 2026-11-02
  - path: code/ws-xiaomeng-docs/新版小梦-双分支全景报告-20261004.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-双分支全景报告-20261004.md
    source_sha256: 8864eca5e5f6b1d7c110c1192ff9d51d0821a4eef3ab7b17b7e53293e8baabce
    copied_at: 2026-11-02
relations:
  - type: caused_by
    target: exp-ws-xiaomeng-doc-loud-evidence-thin
    evidence: "本卡的状态表就取自这两份文档；C 侧 24 个提交 0 行 src 改动却反复宣称完成度，使「查真实状态」必须依赖独立复核而非提交信息"
  - type: depends_on
    target: know-ws-xiaomeng-runtime-architecture
    evidence: "阶梯的每一关都对应接线契约里的一栏（如 G4 判别力 = ActionPreference 栏、G7 = StructuralProposal 栏）"
  - type: led_to
    target: dec-ws-keep-negative-evidence
    evidence: "M5 的 blocked 封存与「重开条件」、以及 M7 文本卷的正式阴性，都是「负结果保留 + 不硬推」的实例"
---

## 结论

**1）能力阶梯 G0–G11（设计阶梯）与施工 M0–M7 的真实状态**（`项目详解:151-179` 原表）：

| 关 | 目标 | 当前 |
|---|---|---|
| G0 | 完整接线合同 | ✅ 闭合 |
| G1 | 内容宽度 | ⚠️ 合同闭合，**表征无判别力** |
| G2 | 稀疏组合 | ⚠️ `SparseExpansion` 已接入；跨模态组合泛化与可塑性消费者未完成 |
| G3 | CTM 非退化（7 门） | ⚠️ 液态多时间常数与真实 dt 已有；**独立同步/工作区验收未完成** |
| G4 | 内容×动作读出 | ⚠️ 能决定派发，但**判别力为 0** |
| G5 | 身体锚定教学 | ⚠️ 方向对、量级已修，**对 pos0 无影响** |
| G6 | 时间信用 | ⚠️ 结构闭合，生产 `tick_budget=1` 下**惰性** |
| G7 | 结构可塑性 | ❌ 未达成（journal/图/applier 力学已落地，**无生产消费者**） |
| G8 | 未见泛化 | ❌ 未达成 |
| G9 | 稳定-可塑平衡 | ❌ 未开始 |
| G10 | 重启连续性 | ❌ 未达成 |
| G11 | 跨环境热插拔 | ❌ 未开始 |

施工侧：**M0 ✅、M6 ✅**；M1–M5 全 ⚠️（M5 部分完成：慢 replay → 结构 credit → 真实 holdout → 结构效果 evaluator → shadow/VERIFIED → 代际原子 `CONNECT` → 结构读出已接入同一 learning runtime，但 `SPLIT/SPECIALIZE/COMPOSE/MERGE/RETIRE` 只有 applier 纯力学分支、**无真实经历驱动的生产消费者**）；**M7 进行中（准入合同闭合，正式矩阵未跑）**。

**2）唯一判据与当前读数**（`项目详解:385-401`）：

> 判据（由 `scripts/report_heldout_generalization.py` 固定，**从未放宽**）：**留出 VERIFIED ≥ 3 且留出判定率 > 2 × 随机基线（1/11 ≈ 0.0909）**，分母必须写清。

| 项 | 值 |
|---|---|
| `task_learning_verified` | **true，仅文件任务线 file-matrix-v1**；数学/结构/M7 文本各守 false |
| 留出 VERIFIED（文件线） | 11（迁移 8/8 + 合规 3/3） |
| 留出判定率（文件迁移） | **1.0**（需 > 0.667） |
| 留出 VERIFIED（数学线） | 0~1（需 ≥3；操作数混淆待 v2） |
| 留出判定率（数学线） | **0.0719**（需 > 0.1818） |
| 位置 0 准确率（真实 runtime，278 episode） | **0.0719**，自身置换零 0.0948，**z = −1.34** |
| 位置 0（充分统计力 A/B，n=250×5 seed） | 哈希 0.085 / 恒等 0.096，置换零 0.1001 |
| 文本 M7 正式卷 | **阴性**：留出 20 判 0、训练 147 判 1、insufficient_sample |

**文件线"点灯"的诚实边界**（`:403-408` 原文四条）：① 只是文件指令遵循**单任务族**（非通用）；② 是 **in-test 手动环**（文件没有 production 路径，runner 即路径）；③ 交付的是**双线性默认读出**（检索未上文件矩阵）；④ 数学线零、M7 文本卷阴性、结构能力/M6 各守其 false——**这盏灯只照文件线**。

**3）两条结构性断层**（`双分支报告:67-69`）：

- **断层 A：读出表达力上限。** 读出是双线性型 ⇒ 只能表达线性函数。关联类（内容→回应）任务线性可分，所以交流线 0→1 能成；序列/组合类（文本、算术）**正式阴性**。
- **断层 B：结构生长替代不了缺失的计算。** G7 结构线在本任务上机制惰性；其作用面只是"给内容向量加固定常数扰动"（`readout.py:280-285`）。

**4）数学线为什么停在随机水平**（`:412-415`）：观察是滑动码位窗口，读出是固定位置双线性型 `W[content ⊗ action]`，无平移不变机制；哈希投影破坏可加性、`tanh` 后 L2 96% 饱和。**试过并实测无效（均已回滚）**：去掉 16× 衰减、解除 tanh、恒等编码、排序编码、置换零、换语料求更大分母。真正原因：三种编码全部停在置换零 0.1001，"从题面解析两个操作数再算答案"**不是这些特征的线性函数**；成对乘积在 `hidden=16` 下无处安放 ⇒ 需要 **G2 稀疏组合层的位置对交互**，这是设计级变更，不是调参。

**5）M5 触发判据 blocked 的封存与解冻条件**（`:417-423`）：五轮压力测试结论是「任何分裂/连接/淘汰判据一加上限就变任意（阈值谁定？爆炸谁管？合并语义？）」，按 blocked 纪律封存（**非放弃**）；重开条件任一成立即解冻——① 可计算触发信号（公式 + 阈值来源 + 误报分析）；② 生物对应物映射到机制（非命名）；③ 小规模试验证明爆炸可控。器官（journal/图/applier/离线工具）休眠保留、测试全绿、无消费者接入。

## 成立条件与边界

- 边界：**这些读数来自 `当前状态.md` 与 verdict JSON，报告作者明确声明"仅项目文档自述、未独立复现"**（`项目详解:457-461`）；文件线两份 verdict JSON 是 UTF-16LE 格式（`:401`）。
- 边界：`corpora/数学练习/` 的 `split.json` 自述 `is_acceptance_evidence: false`、`source_kind: synthetic`，`build_text_practice_corpus.py` docstring 明文"**永远不能当验收证据**" ⇒ 基于该语料的所有留出读数按项目自己的规则不能作验收证据（`:346`）。
- 边界：项目级"完成"定义在 `项目表.md` §4 五条（G0–G11、M1–M5、M7 正式矩阵、跨模态迁移、S7 结构生长、S8 视觉/身体），**两条分支都没满足**（`双分支报告:49`）。

## 证据

- `当前状态.md` §3.2–3.3 定位的"真正的墙"与回滚清单（见上 §4）。
- 一句话总结（`项目详解:528` 原文）："**目前它只在"文件指令遵循"一条窄线上点亮了学习判据**；数学/文字读出仍在随机水平，结构生长的触发判据被明确 blocked，G8–G11 尚未开始。……当前正卡在最硬的那一步——**没有可表达组合结构的计算本体，输出头再教学也学不会**。"

## 反例 / 已被证伪的相关说法

- **「85%/G0–G6 全过」**：经 C 自家审计与外部逐提交核对**不成立**（`双分支报告:20, 95`）。
- **「再加教学量能把数学线救回来」**：被上面的机制分析否掉——瓶颈是特征表达力，不是教学目标量。
- **「多拍已经生产可用」**：live 路径 `tick_budget` 固定为 1（`双分支报告:227`），多拍只在器官/测试层存在。