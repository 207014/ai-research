---
id: proj-ws-xiaomeng-docs
title: 新版小梦文档堆：双分支全景、项目详解、设计回顾、主体任务审计、C 盘代理提示词套件
type: project
status: archived
created: 2026-11-02
updated: 2026-11-02
summary: 工作区根的「新版小梦」（C:/AI/新版小梦 线）文档堆，9 份 / 213.4 KB，含 84 KB 双分支全景报告、46 KB 项目详解、设计回顾、主体核心任务形状审计、C 盘代理提示词套件（两版）、G2 交接包与整改指令。已读设计回顾前 60/148 行并内联其目标/判据/9 个断点/果蝇功能映射；其余 8 份只做体量统计。
tags: [小梦, 文档, 设计, 审计, 交接]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-双分支全景报告-20261004.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-项目详解-20261003.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-设计回顾-20261004.md
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 1
  notes: "新版小梦-设计回顾-20261004.md 读前 60/148 行（目标与判据、9 个断点表、果蝇功能映射表、设计红线）；双分支全景报告(84 KB)/项目详解(46 KB)/主体核心任务形状审计/C 盘代理提示词套件两版/G2 交接包/整改指令均只做体量统计，**未读**"
deletion_readiness: partial
what_would_be_lost: "9 份原文已逐字保留（code/ws-xiaomeng-docs/，213.4 KB），文本不丢；但**8 份未读文档的方法内容没有任何卡解释**——尤其 84 KB 双分支全景报告与 46 KB 项目详解这两份最大文档。"
references:
  - "新版小梦-设计回顾-20261004.md:12-17（主体定义：感觉→内部状态→预测→探索→行动→独立结果→记忆→学习→恢复）"
  - "设计回顾:19-20（能力证据规则：完整 runtime 同一条因果身份 + 留出经历上行为改善；模拟/旁路/接口/单测都不算）"
  - "设计回顾:32-44（旧系统 9 个断点表：观察入口/图结构/动作域/误差方向/自产信号/情境记忆/教学落点/结构生长/验收尺）"
  - "设计回顾:46（根因：没有把世界内容变成可组合可迁移的内部状态；没有独立于好奇误差的教学通路）"
  - "设计回顾:48-58（果蝇功能映射：AL/PN→ContentEncoder、KC→SparseExpansion、MBON→ActionReadout、DAN→ValueModulator、APL→StructuredInhibition…）"
  - "设计回顾:26（设计红线：不做任务/游戏/设备专用行为；不得成为第二主体/事实源；未证明前不得宣称 通用智能/意识/数字生命）"
salvaged_code:
  - path: code/ws-xiaomeng-docs/新版小梦-双分支全景报告-20261004.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-双分支全景报告-20261004.md
    source_sha256: 8864eca5e5f6b1d7c110c1192ff9d51d0821a4eef3ab7b17b7e53293e8baabce
    copied_at: 2026-11-02
  - path: code/ws-xiaomeng-docs/新版小梦-项目详解-20261003.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-项目详解-20261003.md
    source_sha256: 4cd44fc99226aa93d729d9f88220247a93e33b19c281653dddabd475fc2775be
    copied_at: 2026-11-02
  - path: code/ws-xiaomeng-docs/新版小梦-设计回顾-20261004.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-设计回顾-20261004.md
    source_sha256: 2c3fc458ac3447c36a27647f1ac6b26b32061aecaf4af59e7214b15b75df0a82
    copied_at: 2026-11-02
  - path: code/ws-xiaomeng-docs/主体核心任务形状审计-20261003.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/主体核心任务形状审计-20261003.md
    source_sha256: fc07a5a0ac8ebef7bc81f0650a074bc6bbe746d09802190260af0dddc1c1884a
    copied_at: 2026-11-02
  - path: code/ws-xiaomeng-docs/M1-状态分析报告-20261004.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/M1-状态分析报告-20261004.md
    source_sha256: 8f4abb7cf97f3971cd2a3e6389e2500e6c465e795713b7c4e45ffb77632724b3
    copied_at: 2026-11-02
relations:
  - type: depends_on
    target: dec-ws-keep-negative-evidence
    evidence: "设计回顾:20 的「能力证据规则」与防复发控制清单的四性质同源：只有完整 runtime 里同一条因果身份串起 观察→预测→授权→动作→after→独立验证→持久化→学习→恢复 且在留出经历上显示行为改善，才算能力证据"
---

## 是什么

「新版小梦」（`C:/AI/新版小梦`，与 Brain3 同一条研究线的前身/并行工程）在工作区里的**文档堆**：9 份 md、213.4 KB。它是方法论与状态的自述，不是代码。


## ★ 原理（为什么这么做 / 机制是什么）

**为什么做「持续存在的数字主体」而不是更小的 LLM**：语言只是它的一条感觉/动作通道，本体是「经历→预测→行动→被独立验证→沉淀成可保留可回滚可审计的能力」（设计回顾:12-17）。
**为什么能力证据要绑「同一条因果身份 + 留出改善」**：接口存在、节点增长、单测全绿、遥测非空**都不算**（:19-20）—— 这条判据后来成了整个知识库评测卡的口径来源。
**为什么借果蝇功能分工而不抄连接组数量**：要的是「每个器官必须产生可测效果」（:48-58），不是形式上的相似。

## ★ 怎么实现（方法、命令、参数、阈值）

本卡是**文档侧**：9 份 md（213.4 KB）记录目标/判据/断点/映射/审计。**代码在 `C:/AI/新版小梦`（不在本工作区）**，按文档的入口是三个唯一来源：`README.md`（主体定义与证据规则）、`AGENTS.md`（铁律）、`docs/architecture/项目表.md` §4（项目级完成判据五条）。
判据：项目级完成 = G0–G11 阶梯 / M1–M5 / M7 正式矩阵 / 跨模态迁移 / S7 结构生长 / S8 视觉身体 —— 全过才算（设计回顾:23）。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 新版小梦-设计回顾-20261004.md:12-17（主体定义：感觉→内部状态→预测→探索→行动→独立结果→记忆→学习→恢复）
- 设计回顾:19-20（能力证据规则：完整 runtime 同一条因果身份 + 留出经历上行为改善；模拟/旁路/接口/单测都不算）
- 设计回顾:32-44（旧系统 9 个断点表：观察入口/图结构/动作域/误差方向/自产信号/情境记忆/教学落点/结构生长/验收尺）
- 设计回顾:46（根因：没有把世界内容变成可组合可迁移的内部状态；没有独立于好奇误差的教学通路）
- 设计回顾:48-58（果蝇功能映射：AL/PN→ContentEncoder、KC→SparseExpansion、MBON→ActionReadout、DAN→ValueModulator、APL→StructuredInhibition…）
- 设计回顾:26（设计红线：不做任务/游戏/设备专用行为；不得成为第二主体/事实源；未证明前不得宣称 通用智能/意识/数字生命）

## ★ 完成了什么（状态 + 可复算读数）

archived。9 份原文逐字保留在 `code/ws-xiaomeng-docs/`（213.4 KB）。读进度：`设计回顾` **前 60/148 行**；`双分支全景报告`(84 KB) 与 `项目详解`(46 KB) 随后**已全文读**并另立 4 张卡（`know-ws-xiaomeng-runtime-architecture` / `know-ws-xiaomeng-g-ladder-status` / `dec-ws-xiaomeng-two-branches-only-borrow` / `exp-ws-xiaomeng-doc-loud-evidence-thin`）。**未读**：`主体核心任务形状审计`、两版 `C盘-代理提示词套件`、`M1-状态分析报告`（注：M1 报告另有专卡 `know-ws-m1-content-pipeline-status`）、`G2-交接包`、`给C盘代理的整改指令`。

## 到哪一步（事实层）

| 文件 | 体量 | 已读程度 |
|---|---|---|
| `新版小梦-双分支全景报告-20261004.md` | 84,097 B | 未读 |
| `新版小梦-项目详解-20261003.md` | 46,230 B | 未读 |
| `新版小梦-设计回顾-20261004.md` | 11,627 B | **读前 60/148 行** |
| `新版小梦-C盘-代理提示词套件-20261005.md` | 24,662 B | 未读 |
| `新版小梦-C盘-代理提示词套件.md` | 13,358 B | 未读 |
| `主体核心任务形状审计-20261003.md` | 10,616 B | 未读 |
| `M1-状态分析报告-20261004.md` | 18,924 B | 未读（508 行） |
| `G2-交接包-给强模型.md` | 3,308 B | 未读 |
| `给C盘代理的整改指令-可复制.md` | 5,698 B | 未读 |

（本卡引用的是目标工程 `C:/AI/新版小梦` 的文档；工作区只是它们的副本。）

## 结论与留下的资产（语义层）

**已读部分（设计回顾 :8-60）的三条核心口径**：

1. **主体定义（:12-17）**：不是做一个更小的 LLM，而是做一个**持续存在的数字主体**——经历 → 预测 → 行动 → 被独立验证 → 沉淀成可保留、可回滚、可审计的能力；**语言只是它的一条感觉/动作通道，不是本体**。
2. **什么才算能力（:19-20，证据规则原文要点）**：只有**完整 runtime 里的同一条因果身份**把「观察→预测→授权→动作→after→独立验证→持久化→学习→恢复」串起来，并且**在留出经历上显示行为改善**，才叫能力证据。**模拟、旁路脚本、单独模块、接口存在、节点增长、单测全绿、遥测非空——都不算。**
3. **旧系统的 9 个断点（:32-44 表）**：观察入口（按通道均值，有效秩≈1）｜图结构（DAG、深度 2、互惠边 0）｜动作域（文字动作=直接发答案，形成自举死结）｜误差方向（error_signal 是好奇/惊讶，接到偏好会**奖励不确定**而非奖励正确）｜自产信号（只读「我刚产出了什么」）｜情境记忆（按逐行 target_id 聚合，有目标段历史无跨目标表征）｜教学落点（教学/判定/门控/目标分属不同路径）｜结构生长（live 只跑 CREATE/CONNECT/RETIRE）｜验收尺（只落盘「发生过」，无法证明结构让主体变好）。

**根因（:46 原文）**：主体没有把当前世界内容变成可组合、可迁移、能与候选动作交互的内部状态；也没有一条方向正确、独立于好奇误差、落在动作读出侧的教学通路。

**设计取向（:48-58）**：借功能组织而非抄连接组数量——AL/PN 感觉通路→ContentEncoder、KC 蘑菇体→SparseExpansion、MBON→ActionReadout、DAN→ValueModulator（**不走好奇误差**）、APL→StructuredInhibition、中央复合体→RecurrentWorkspace + CTMThoughtState、神经发生→StructuralPlasticity。

**设计红线（:26 要点）**：不做任务/游戏/设备专用行为；任何模块不得成为第二主体、事实源或独立验证者；**不在完整 runtime 证明前宣称 通用智能/意识/数字生命**。

**留下的资产**：9 份原文逐字保留在 `code/ws-xiaomeng-docs/`。

## 坑与教训

- **同一工作区里「文档堆」与「代码」分离**：设计口径全在 md 里，代码在 `C:/AI/新版小梦`——本库若只留文档而不解释，读卡者会以为项目就在工作区。已在 `source_paths` 与本卡正文中反复标明。
- **给定读数与判据的口径很硬**（「模拟、旁路脚本、单独模块、接口存在、节点增长、单测全绿、遥测非空——都不算能力证据」），这类判据是后续所有卡片的验收尺来源。

## 待办 / 可清理项

`deletion_readiness: partial`。优先补读：①`新版小梦-双分支全景报告`(84 KB) 与 ②`项目详解`(46 KB)，把两条分支的定义与项目边界内联；③`M1-状态分析报告`(508 行) 的完成度判定。`cleanup_candidate: false`。