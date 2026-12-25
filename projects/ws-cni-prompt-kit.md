---
id: proj-ws-cni-prompt-kit
title: CNI-X 提示词套件与模型选型（含 P0-03 合同冻结产物）
type: project
status: paused
created: 2026-11-02
updated: 2026-11-02
summary: 工作区里的 CNI-X（外部项目，本体在别处）配套材料：163 KB 的 `CNI-任务提示词模板.md`、两版模型选型文档、P0-03 的任务定义/提示词/运行脚本，以及本地模型跑出的两份 EventStore 合同产物。本卡只做了文件级扫描与间接描述，**模板本体未读**，故不可删。
tags: [cni, 提示词, 模型选型, 合同冻结, event store]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/CNI-任务提示词模板.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/cni_p003_task.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/cni_p003_output
confidence: low
unread: true
extraction:
  read_level: scan-only
  files_read: 0
  notes: "本卡唯一的相关阅读是 P0-03-实测验收报告.md（已在 ach-ws-cni-p0-03-local-model-acceptance 内联），该报告对 CNI-X 的描述是**间接**的；`CNI-任务提示词模板.md`(163,718 B，全库最大 md)、两版选型文档、任务定义与提示词本体均**未读**"
deletion_readiness: not-ready
what_would_be_lost: "若现在删掉：①`CNI-任务提示词模板.md`（**163,718 B**，比全库任何卡都大）的完整内容——它已逐字保留到 code/ws-cni/，文本不丢，但**本库没有任何卡解释它怎么用**；②`CNI-X-模型选型.md`(10,396 B) 与 `CNI-X-模型选型-全面版.md`(11,985 B) 的选型论证；③P0-03 的任务定义与提示词（已保留，未读）；④外部项目 `D:\\智能涌现` 的线索（本卡与 P0-03 报告都提到该目录是 CNI 项目本体，**不在本工作区**）。"
references:
  - "CNI-任务提示词模板.md:1（引导语：下面是一个真实项目的全部三个文件，请严格按项目自己的规则办事）"
  - "模板:8-27（20 条工程铁律）"
  - "模板:54-64（五值状态机；任何时刻最多一个 ACTIVE）"
  - "模板:107-118（10 条任务推进规则）"
  - "模板:120-129（6 条升级条件）"
  - "模板:131-148（12 步施工协议；实现文件是唯一允许范围）"
  - "模板:168-175（P0-03 任务卡五段式样例）"
salvaged_code:
  - path: code/ws-cni/CNI-任务提示词模板.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/CNI-任务提示词模板.md
    source_sha256: 1e5f4f1b956de523214123dc84a93a4b5ff0954556e77dbd48c6a75091cdc55a
    copied_at: 2026-11-02
  - path: code/ws-cni/CNI-X-模型选型.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/CNI-X-模型选型.md
    source_sha256: dd5ab30c619ffe55b6f325dd49bd19839ce7336b58075caeb6e2400c14ee4a00
    copied_at: 2026-11-02
  - path: code/ws-cni/CNI-X-模型选型-全面版.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/CNI-X-模型选型-全面版.md
    source_sha256: c2f7e6d59a1037d9fe6fb97a1ee61da36b0d48babd63978c49be4f2cfe579b05
    copied_at: 2026-11-02
  - path: code/ws-cni/cni_p003_full_prompt.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/cni_p003_full_prompt.md
    source_sha256: 55a920fe58b5e71b6c0ad9fe1d8a523b7129c43a10e20cd8333cb1651dd7e2b5
    copied_at: 2026-11-02
  - path: code/ws-cni/run_p003.ps1
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/run_p003.ps1
    source_sha256: db18140f580028088c80732b9880a622efe112af8e62ce72817baa6527a3709d
    copied_at: 2026-11-02
relations:
  - type: depends_on
    target: know-ws-local-llm-40tps-selection
    evidence: "P0-03-实测验收报告.md:94（实测tok-s报告）要求「用 CNI-X 项目的 P0-03 做第一个真实任务验证」，即该套件的验证任务依赖本地模型选型结论"
  - type: led_to
    target: ach-ws-cni-p0-03-local-model-acceptance
    evidence: "cni_p003_task.md / cni_p003_full_prompt.md / run_p003.ps1 是 P0-03 任务的输入侧，产出见该成果卡"
  - type: supersedes
    target: proj-ws-xiaomeng-docs
    inferred: true
    evidence: null
    note: "两者同属工作区根的「用户自撰文档堆」（CNI 模板 163 KB 与新版小梦系列 213 KB）；`给C盘代理的整改指令-可复制.md` 与 `新版小梦-C盘-代理提示词套件*` 文件名都指向 C 盘代理这条线，疑似同一套方法的两个副本，但未读到内容确认，故标 inferred。"
---

## 是什么

**未读**。从文件与间接描述可确认这是一个「提示词工程 + 本地模型选型 + 合同冻结验收」的套件，围绕一个外部项目 **CNI-X**（P0-03 报告为它做了实测）。


## ★ 原理（为什么这么做 / 机制是什么）

**为什么把治理整体内联给 agent**：模板不是提示词技巧集，而是把「谁说了算」（三个唯一来源 + Git + 任务 ID）、「何时才可停下来问人」（6 条升级条件）、「不许做什么」（每张卡的禁止段）写成硬条款 —— 可复用的是**治理结构**。
**为什么 WIP=1**：一次只推进一个任务，且每个任务只做一次规定验证（通过就停），以保证线性可追溯。

## ★ 怎么实现（方法、命令、参数、阈值）

使用方式：把三份权威文件（工程铁律 / 项目表 / 设计总图）内联进上下文，然后按 12 步施工协议走：读表 → 检查工作区与最近绿色提交 → 改 ACTIVE 并先提交 → 只打开任务卡列出的文件 → 先写源头合同再写唯一实现 → 每接口先写失败路径/边界/幂等/恢复 → 只用任务卡列出的验证命令 → 失败回源头修、成功停验证 → 覆盖唯一文件不建副本 → 读 diff → 改 DONE/REJECTED 并记提交哈希 → 提交并确认工作区干净。
判据：任务卡的验收段（P0-03 例：同一 idempotency_key 只产生一个 seq；哈希链可校验；未知 schema 拒绝启动）。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- CNI-任务提示词模板.md:1（引导语：下面是一个真实项目的全部三个文件，请严格按项目自己的规则办事）
- 模板:8-27（20 条工程铁律）
- 模板:54-64（五值状态机；任何时刻最多一个 ACTIVE）
- 模板:107-118（10 条任务推进规则）
- 模板:120-129（6 条升级条件）
- 模板:131-148（12 步施工协议；实现文件是唯一允许范围）
- 模板:168-175（P0-03 任务卡五段式样例）

## ★ 完成了什么（状态 + 可复算读数）

paused / **not-ready**。9 个文件 / 202 KB 已逐字保留在 `code/ws-cni/`（含 163,718 B 的模板本体）。**读进度：按任务要求抽读 215/3023 行**（铁律 20 条、状态机、推进规则、升级条件、施工协议 12 步、P0-01~P1-02 任务卡）；P1-03 起的全部任务卡未读。

## 到哪一步（事实层）

| 文件 | 体量 | 已知作用 |
|---|---|---|
| `CNI-任务提示词模板.md` | **163,718 B** | 提示词模板（全库最大 md） |
| `CNI-X-模型选型.md` | 10,396 B | 选型结论 |
| `CNI-X-模型选型-全面版.md` | 11,985 B | 选型全量版 |
| `cni_p003_task.md` | 1,772 B | P0-03 任务定义 |
| `cni_p003_head.md` | 976 B | P0-03 提示词开头 |
| `cni_p003_full_prompt.md` | 5,108 B | P0-03 完整提示词 |
| `run_p003.ps1` | 2,091 B | P0-03 运行脚本 |
| `cni_p003_output/*.md` | 2,988 + 7,804 B | 本地模型产出的 EventStore 合同 |

**间接已知**（来自已读的 `P0-03-实测验收报告.md`）：P0-03 的输入是**第 6 章 Event Store、第 17.1 节接口、第 18 章事件类型**三段设计文档 + **工程铁律 7 条** + 任务定义；验收条件是「字段、哈希、幂等、单写者、重放失败行为明确」五条；该报告还记录了「本项目目录 `D:\智能涌现` 全程未被改动（git status 干净）」——即 **CNI 项目本体在工作区之外**。

## 结论与留下的资产（语义层）

**没有语义结论。** 我没有读模板、选型文档、任务定义与提示词本体，因此不能说明：
- 这套模板的写法与结构（163 KB 里是什么）；
- 选型文档的论证与最终选择；
- 工程铁律 7 条的内容（只知道存在）。

**留下的资产**：9 个文件 / 202 KB 逐字保留在 `code/ws-cni/`，含模板本体与两份模型产出。

## 坑与教训

- **文本被救下来 ≠ 知识被留下来**：这批文件已经完整进库，但本库没有任何卡解释它们怎么用、结论是什么。这正是不应把「已逐字保留」当作「可删」的理由 —— `deletion_readiness: not-ready` 的依据在这里：关键是**卡对方法的可复现性**，不是文件的物理存在。

## 待办 / 可清理项

`deletion_readiness: not-ready`。最小抢救动作：①读 `CNI-任务提示词模板.md` 的结构（哪怕只读目录与头部，把模板骨架内联）；②读两版选型文档得出结论并说明两版差异；③读工程铁律 7 条。`cleanup_candidate: false`。