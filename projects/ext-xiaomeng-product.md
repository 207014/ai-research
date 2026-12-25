---
id: proj-ext-xiaomeng-product
references:
  - C:/AI/xiaomeng成品/数字神经生长体：DN-Growth/18_文档清单与哈希_v1.0.md:6
  - C:/AI/xiaomeng成品/数字神经生长体：DN-Growth/18_文档清单与哈希_v1.0.md:4
  - C:/AI/通用智能/项目现状梳理与通用智能路线_20260907.md:4
  - C:/AI/小梦2/docs/reference/historical/dn-growth-specification
  - "外部论文/上游仓库未记录；模型与语料的可重下路径未逐条核实"
title: xiaomeng成品——DN-Growth 路线的唯一权威设计原文（21 份 + 自带哈希清单）
type: project
status: active
created: 2026-11-01
updated: 2026-11-01
summary: DN-Growth 路线的权威设计仓：10,311 文件 / 51.38 GB；根下 `数字神经生长体：DN-Growth` 有 00-20 共 21 份设计（约 600 KB），18 号自带哈希清单并自声明权威路径。实测与小梦2 的历史副本：18/21 逐字节相同，16/18/20 已漂移。
tags: [DN-Growth, 权威原文, 版本锚, 哈希清单, 成品仓]
source_paths:
  - C:/AI/xiaomeng成品
  - C:/AI/xiaomeng成品/数字神经生长体：DN-Growth
  - C:/AI/xiaomeng成品/00_成品结构说明.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 6
  notes: "读 18 号清单全文(122行)、00_总纲 前 42 行、16_唯一索引 前 45 行、00_成品结构说明 存在性、两处目录全清单与逐文件 SHA256 比对；**已整体抢救 `实现/` 下 395 个 py + 小配置（7.6 MB，清单 `_MANIFEST-sha256.tsv`，抽样 12 个双向 MATCH）**；21 份设计中其余 17 份只读了标题与哈希，未读正文 ⇒ full 仅针对权威判定、索引层与实现层抢救"
deletion_readiness: partial
what_would_be_lost: "**设计与实现两层都已在册**：(1) 设计层 = DN-Growth 根下 21 份设计 + `00_成品结构说明`（22 文件 / 637,609 B，逐文件 SHA256 MATCH）；(2) **实现层 = `实现/` 下 395 个 `.py` 及小配置（7,967,920 B = 7.6 MB，逐文件哈希登记在 `code/ext-xiaomeng-product/_MANIFEST-sha256.tsv`，抽样 12 个双向 MATCH）**。**仍然会失去的（非 py 部分，约 659 MB）**：`实现/` 下的**运行数据与日志**目录 —— `demo_logs/`、`long_term_logs/`、`mass_reading_content/`、`memory_persist/`（主体记忆持久化，**唯一状态，不可重建**）、`downloaded_books/`（下载书，**理论上可重新下载但需联网与来源**）、`09_临时/`；以及根下 `图纸/`（V8 施工手册、交付总览、验收报告）、`实验室/`、`工作目录/`、`文档和说明/`、`训练教程/`、`训练数据和日志/`、`checkpoints/`、`teaching_sessions/`（这些**只做了目录级清点，未读未抢救**）。**（3）本轮新读的两处原料（2026-11-02）**：① `训练资料全部/` = `开发资料` **663 文件 / 32.695 GB**、`网文` **640 文件 / 3.02 GB**、`训练资料` **0 文件**（本卡实测）—— 这批与 `C:/本地AI/reports/K4_泛化实测结果.md:119-124` 的语料审计**是同一批**（该表记 开发资料 663/33.5 GB、网文 640/3.09 GB，**文件数逐项一致**），属**可重下/可重算的原料**（完整口径见 `proj-ext-corpus` 的 `reproduce`）；② `模型和资源/` = `models/vad/silero_vad.jit`（2,272,526 B）+ `models/whisper-large-v3/ggml-large-v3.bin`（**3,095,033,483 B = 3.1 GB**，另有 `vulkan-bin/` 的 ggml/whisper dll 与 `whisper-server.exe`）+ `speech/` **8 个自写 py（64,829 B，已逐字抢救）** ⇒ 权重是上游可重下产物，**speech 脚本是自产知识、已入库**（见本卡 `reproduce`）。⇒ **本卡维持 `partial`**：设计层与实现层（395 py）可脱离原仓，但 `memory_persist/`、运行日志、图纸/实验室/文档等仍未抢救。"
salvaged_code:
  - code/ext-xiaomeng-product/dn-growth/00_成品结构说明.md
  - code/ext-xiaomeng-product/dn-growth/00_总纲与目标边界.md
  - code/ext-xiaomeng-product/dn-growth/01_数字神经核心机制.md
  - code/ext-xiaomeng-product/dn-growth/02_事件状态与模块契约.md
  - code/ext-xiaomeng-product/dn-growth/03_持续学习与训练方案.md
  - code/ext-xiaomeng-product/dn-growth/04_身体安全与长期运行方案.md
  - code/ext-xiaomeng-product/dn-growth/05_验收门禁与分阶段施工计划.md
  - code/ext-xiaomeng-product/dn-growth/06_主体连续性身份与承诺协议.md
  - code/ext-xiaomeng-product/dn-growth/07_真实世界模型与因果学习协议.md
  - code/ext-xiaomeng-product/dn-growth/08_目标价值形成与自主性治理协议.md
  - code/ext-xiaomeng-product/dn-growth/09_身体闭环与行动学习协议.md
  - code/ext-xiaomeng-product/dn-growth/10_社会学习语言扎根与关系连续性协议.md
  - code/ext-xiaomeng-product/dn-growth/11_发展型能力与成长度量学.md
  - code/ext-xiaomeng-product/dn-growth/12_开放能力发现与课程生成协议.md
  - code/ext-xiaomeng-product/dn-growth/13_代际演化模块生长与表征迁移协议.md
  - code/ext-xiaomeng-product/dn-growth/14_数字生命主张操作定义与反证标准.md
  - code/ext-xiaomeng-product/dn-growth/15_长期自传记忆遗忘与意义重构协议.md
  - code/ext-xiaomeng-product/dn-growth/16_唯一索引与状态注册表.md
  - code/ext-xiaomeng-product/dn-growth/17_资产审计与处置登记表.md
  - code/ext-xiaomeng-product/dn-growth/18_文档清单与哈希_v1.0.md
  - code/ext-xiaomeng-product/dn-growth/19_P1数字神经核心施工记录.md
  - code/ext-xiaomeng-product/dn-growth/20_P1v2单一预测生命周期账本设计记录.md
  - code/ext-xiaomeng-product/_MANIFEST-sha256.tsv
  - code/ext-xiaomeng-product/实现/
  - code/ext-xiaomeng-product/speech/_MANIFEST-sha256.tsv
  - code/ext-xiaomeng-product/speech/speech_train.py
  - code/ext-xiaomeng-product/speech/speech_features.py
  - code/ext-xiaomeng-product/speech/speech_g2p.py
  - code/ext-xiaomeng-product/speech/speech_vocoder.py
  - code/ext-xiaomeng-product/speech/speech_head.py
  - code/ext-xiaomeng-product/speech/speech_predict.py
  - code/ext-xiaomeng-product/speech/eval_recognize.py
  - code/ext-xiaomeng-product/speech/build_hanzi_structure.py
reproduce: |
  【设计层 / 实现层】
  1) 校验权威性：读 code/ext-xiaomeng-product/dn-growth/18_文档清单与哈希_v1.0.md 的「当前文件清单（2026-09-03 扫描）」段（自排除 18 自身，登记其余 20 份的字节数+SHA256），
     对根目录 21 份逐一 Get-FileHash -Algorithm SHA256 比对；判据：name_set_match=True、documents=20、hash_mismatches=0。
     与副本判优劣：C:/AI/小梦2/docs/reference/historical/dn-growth-specification/ 有同名 21 份 —— 18 份逐字节相同；16/18/20 不同（16: 33,020 vs 30,480；18: 10,171 vs 10,956；20: 69,472 vs 65,476），
     且 18 号清单登记的哈希与成品侧一致 ⇒ **成品为权威，副本是 2026-09-03 快照**。
  2) 实现层：`实现/` 下 395 个 py 与小配置已逐字在册（7,967,920 B），逐文件哈希见 code/ext-xiaomeng-product/_MANIFEST-sha256.tsv；
     复核方式：按 TSV 的 path 逐条 Get-FileHash 与 sha256 列比对（抽样 12 个已 MATCH，含 p1_ledger_core.py 218,012 B / main.py 197,279 B / dn_memory_governance.py 182,147 B）。
  【原料类子目录（按新标准：原料不进库，但要写清怎么拿回来）】
  3) 训练资料全部/：开发资料 663 文件 / 32.695 GB、网文 640 文件 / 3.02 GB、训练资料 0 文件（2026-11-02 实测）。
     - 它=预训练语料的**原始堆放**，与 proj-ext-corpus 及 C:/本地AI/reports/K4_泛化实测结果.md:119-124 是同一批（文件数逐项一致）。
     - **可重下/可重算**：按 proj-ext-corpus 的 reproduce 走（20 个 HF repo + 许可见 _distill_verify.json；整理口径见 _finalize_zh_new.py / _coig_and_zh_audit.py）。
     - **不可重下**：手写语料与人工批准锚点（判 keep，见 proj-ext-corpus）。
  4) 模型和资源/：models/vad/silero_vad.jit(2,272,526 B)、models/whisper-large-v3/ggml-large-v3.bin(3,095,033,483 B)+vulkan-bin(dll/exe)、speech/ 8 个自写 py。
     - 权重来自上游（whisper.cpp 的 ggml 转换、Silero VAD）⇒ **按上游发布渠道重下**；本卡**未记录具体 URL/哈希** ⇒ 属"未核实可重下路径"项。
     - speech/ 的 8 个 py 是自产知识，**已逐字抢救**（64,829 B，见 salvaged_code）；它们才是"怎么做出来的"。
relations:
  - type: reused_in
    target: proj-ext-xiaomeng2
    evidence: "C:/AI/小梦2/docs/reference/historical/dn-growth-specification/ 下 21 份中的 18 份与本仓逐字节相同（SHA256 实测 SAME）；小梦2 的 DN 生长实现以该设计为口径来源"
  - type: derived_from
    target: proj-ext-general-intelligence
    evidence: "C:/AI/通用智能/项目现状梳理与通用智能路线_20260907.md:4 与 :16 —— 该盘点把「权威路线文件仍是 C:\\AI\\xiaomeng成品\\数字神经生长体：DN-Growth\\ 下的 00-20 号文档」写死；本仓是该副本仓指向的母本"
---

## 是什么

`C:\AI\xiaomeng成品` 是 **DN-Growth（数字神经生长体）路线的成品仓**：顶层有 `数字神经生长体：DN-Growth/`（设计与注册表）、`实现/`（生产代码根，mtime 2026-10-14）、`图纸/`、`文档和说明/`、`实验室/`、`工作目录/`、`模型和资源/`、`训练资料全部/`、`训练数据和日志/`、`训练教程/`、`checkpoints/`、`teaching_sessions/`、`09_临时/`、`临时文件和配置/`、`测试脚本和工具/`、`归档/`，以及 7 个 `.pytest_*_tmp` 目录与 `00_成品结构说明.md`（5,809 B）。

**体量（本卡实测）**：**10,311 个文件 / 55,172,650,886 B = 51.38 GB / 184 md / 578 py**。

## 到哪一步（事实层）

`数字神经生长体：DN-Growth/` 根下有 **00–20 共 21 份 Markdown**（+`归档/` 子树）。**每份的职责由 16 号注册表逐条钉死**（`16_唯一索引与状态注册表.md:23-45` 的"真实文件职责"表），例如：00 = 终局目标/开放式成长/边界/权威与变更原则；01 = DN 单元、关系簇、预测、误差、归因、探测、局部修复；05 = **唯一 P0-P9 施工、门禁、责任和回滚计划**；14 = **L0-L5 主张等级、反证、发布措辞和禁止外推**；16 = 文件职责、P0-P9 阶段、对象状态、字段别名与所有权；18 = 方案文件集合、版本锚点与哈希变更检测；19/20 = P1-v1 / P1-v2 的施工与账本设计记录。

**总纲的目标表述**（`00_总纲与目标边界.md:9-36` 要点）：

- 目标**不是**把固定大小的模型包成聊天机器人，而是建设**能在真实反馈中长期生长的通用 通用智能 数字生命人**；"数字生命人"是**工程目标与系统形态描述，不是对当前系统已有意识/主观体验/人格权利/通用智能 能力的事实宣称**（`:9`）。
- **"通用"** = 不能只在固定数据集/提示词/窗口/设备/任务模板内有效；必须能组合已有知识、记忆、技能、规划、工具与真实反馈，面对未见但可理解的新问题，**并在不确定时知道自己不确定、主动获取信息或安全停止**（`:17`）。
- **"数字生命"** = 不是一次性推理函数，而是具有持续运行、状态演化、记忆沉淀、身体接口、资源管理、错误恢复、能力生长与主体连续性的工程实体；**每次变化都必须可追踪、可评估、可回滚**（`:19`）。
- **"人"** 是交互与责任边界上的设计目标：长期理解同一用户的目标/偏好/授权/历史，保持一致的身份与关系连续性，**始终接受用户控制、审计与撤销**；不构成法律人格或道德地位主张（`:21`）。
- **数字神经是大脑主体**：统一管理感知、状态/记忆、世界模型、目标价值计划、结果验证与学习、资源预算/版本谱系/恢复点/权限审计；**LLM、SSM、视觉编码器、语音模型、检索器、规划器、数据库和外部工具都是可替换的器官/子系统/外接身体部件 —— 任何单一器官都不能定义主体，也不能成为唯一的记忆、推理、身份或成长载体**（`:25-36`）。

**权威顺序（16 号 `:10-19`，六层，冲突时必须停止施工）**：① 用户当前明确指令 → ② 安全/用户控制/真实结果验证/审计/回滚硬约束 → ③ 本注册表的编号/状态/字段/阶段口径 → ④ `00_总纲与目标边界.md` 的目标与边界 → ⑤ `01-15` 对应主题的详细协议 → ⑥ 成品实现、图纸、harness 与历史报告里的旧口径**只能作为事实证据或待迁移输入**。**发生冲突时停止受影响施工、登记 `DocConflict`、修正注册表或建立版本化迁移；不得由施工方自行选择一套继续。**

## 结论与留下的资产（语义层）

### ★ 权威判定：**本仓（成品）是权威，小梦2 里那套是 2026-09-03 的历史快照**

依据三条，全部可复核：

1. **自声明**：`18_文档清单与哈希_v1.0.md:6` 原文 —— *"权威路径：`C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\`；归档文件不进入现行文档哈希集合"*；`:7` 用途写明"确认方案目录的文件集合、版本锚点和后续变更检测；**不表示任何设计或 P1 候选已实现/验收通过**"。`16_唯一索引与状态注册表.md:7` 同样声明本路径为权威、"根目录现行文档是唯一权威，`归档\` 只保存明确降级的历史副本"。
2. **18/21 逐字节相同**（本卡 SHA256 实测）：00–15、17、19 在两侧**哈希完全一致** ⇒ 同源。
3. **3 份已漂移，且哈希清单站在成品一侧**（本卡实测两侧摘要）：

| 文件 | 成品（权威） | 小梦2 副本 | 实测 | 清单声明的哈希 |
|---|---|---|---|---|
| `16_唯一索引与状态注册表.md` | 33,020 B / `CDF4686E…8411EF` / mtime **2026-09-07 21:51** | 30,480 B / `CB31FE49…546AE` / mtime **2026-09-03 20:37** | **DIFF** | `18` 号清单 `:88` 登记的正是 **33,020 / CDF4686E…** ⇒ 与成品一致 |
| `18_文档清单与哈希_v1.0.md` | 10,171 B / `E0E14793…6790A` / 2026-09-07 21:56 | 10,956 B / `323D809C…393DF` / 2026-09-03 20:41 | **DIFF** | （自排除，不登记自身） |
| `20_P1v2单一预测生命周期账本设计记录.md` | 69,472 B / `F9F61DDC…B0AF869` / 2026-09-07 21:51 | 65,476 B / `0876F10A…5B6F3B` / 2026-09-03 20:40 | **DIFF** | `18` 号清单 `:91` 登记 **69,472 / F9F61DDC…** ⇒ 与成品一致 |

⇒ **结论**：`C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\` 是**唯一权威原文**；`C:\AI\小梦2\docs\reference\historical\dn-growth-specification\` 是**同一批文档 2026-09-03 的历史副本**（其定位 `reference/historical` 与实测一致），其中 16/18/20 已在 2026-09-07 被成品侧更新过 ⇒ **副本已陈旧，不可作为口径依据**。

### 清单自身的两条工程规则（可复用）

- **自排除**：`18` 不登记自身（避免自引用基线）—— 原文 `:4` 明写"当前清单登记根目录除本文件自身 `18` 外的全部 20 份"。
- **不猜集合**：`:4` "当前根目录实际存在 `00-20` 共 21 份 Markdown，**不以编号范围猜测集合**"；`:68` 登记规则同样写明"只登记根目录 Markdown，排除本文件自身，不登记 `归档\`"。

### 一条实测的"设计 ↔ 实现"分离

`18` 号清单 `:122` 记录：**2026-09-07 当前实现升级为 `p1-ledger-v8`**（严格 `RUNTIME_VERIFIED`、prediction/action/BodyOutcome/verifier/evidence 全绑定、runtime ledger-bound memory admission、统一 ledger/memory/manifest 恢复、跨进程 request 去重、`main.py --mode production-task` 受限真实文件闭环），并明确**登记为 `CANDIDATE/BOUNDED_PRODUCTION_CHAIN`，只证明受限真实文件环境闭环**（详见 `ach-ext-dn-growth-bounded-production-chain`）。

## 坑与教训

1. **"同名文档"有两份，而权威只由自声明 + 哈希清单决定** —— 不许靠目录名（`historical/` 已经很诚实地标了，但很多人仍会默认"更全的就是新的"）。**要判定就必须跑哈希，不能看体量**（本例里 `18` 号副本"更大"恰恰是因为它更旧）。
2. **清单必须自排除**：把 `18` 自身也登记进集合，会让"验证清单"变成自引用基线，永远无法通过。
3. **"文档集"必须按实际扫描登记，不能按编号范围猜**（`:4`）。
4. **权威顺序必须写死，且冲突要"停下并登记 `DocConflict`"**，而不是让施工方挑一套继续 —— 这是"多份真相"的机械护栏。

## 待办 / 可清理项

- 顶层 7 个 `.pytest_*_tmp` 目录与 `09_临时/`、`临时文件和配置/` 看起来是一次性产物（**仅建议**，未核对是否被引用）。
- `归档/` 已由 18/16 明确排除出现行集合 ⇒ **可视为已降级历史副本**（仍不建议删）。
- 未读：**578 个 py**（`实现/`）与 `图纸/`、`实验室/`、`训练数据和日志/`。

## 原料类子目录（2026-11-02 新读，按新标准只留做法）

| 目录 | 实测 | 性质与"能不能拿回来" |
|---|---|---|
| `训练资料全部/开发资料` | **663 文件 / 32.695 GB** | 预训练语料的原始堆放。与 `proj-ext-corpus` 及 `C:/本地AI/reports/K4_泛化实测结果.md:119-124` 的语料审计**是同一批**（该表记 663 文件 / 33.5 GB，**文件数一致**）。**可重下/可重算**，口径见 `proj-ext-corpus` 的 `reproduce` |
| `训练资料全部/网文` | **640 文件 / 3.02 GB** | 同上（该表记 640 文件 / 3.09 GB）；这批是当时**唯一可直接训练的大块纯文本**（同表：开发资料 33.5 GB 里只有 **25.6 MB** 可直接训练） |
| `训练资料全部/训练资料` | **0 文件** | 空目录 |
| `模型和资源/models` | `vad/silero_vad.jit`(2,272,526 B)、`whisper-large-v3/ggml-large-v3.bin`(**3,095,033,483 B = 3.1 GB**) + `vulkan-bin/`(ggml*.dll / whisper.dll / whisper-server.exe) | 上游模型产物 ⇒ **按上游发布渠道重下**；本卡**未记录 URL/哈希**，属"未核实可重下"项 |
| `模型和资源/speech` | **8 个自写 py / 64,829 B**（`speech_train` / `speech_features` / `speech_g2p` / `speech_vocoder` / `speech_head` / `speech_predict` / `eval_recognize` / `build_hanzi_structure`） | **自产知识，已逐字抢救**（`code/ext-xiaomeng-product/speech/`）；它们才是这批里"该进库"的东西 |

⇒ **本卡的教训**：同一棵树里，**权重 3.1 GB 是原料（不必存，写清可重下即可），而 60 KB 的 8 个脚本才是知识**；按新标准，抢救优先级 = **脚本 > 设计文档 > 读数回执 ≫ 权重/语料本体**。

> **删除就绪度口径**：`C:\AI\xiaomeng成品` 能否删除以本卡为准（本项目唯一 project 卡），当前 **`partial`** —— 设计层 22 份 + 实现层 395 py（7.6 MB）+ speech 8 py 均已在册并验哈希；**但 `实现/` 的 `memory_persist/`（唯一状态）、运行日志、`图纸/`、`实验室/`、`文档和说明/`、`checkpoints/` 未抢救**，且权重与语料的可重下路径**未逐条核实**。

## ★ 原理（它为什么这么做 / 机制是什么）

**数字神经是大脑主体，其他一切都是可替换器官**（`00_总纲与目标边界.md:25-36`）：LLM/SSM/视觉编码器/检索器等都不能定义主体，也不能成为唯一的记忆、推理、身份或成长载体；并用 **P0-P9 阶段 + G0-G8 门禁 + L0-L5 主张等级**把"机制存在"与"能力成立"分开，权威顺序六层写在 16 号注册表里。

## ★ 参考了什么

- **权威设计的自锚**：`18_文档清单与哈希_v1.0.md:6` 自声明权威路径，并登记其余 20 份的字节数 + SHA256（自排除规则见 `:4`）—— 它是本卡权威判定的**唯一依据**。
- **上游血缘**：`C:/AI/通用智能/项目现状梳理与通用智能路线_20260907.md:4` 逐字指向本仓；`C:/AI/小梦2/docs/reference/historical/dn-growth-specification/` 是本套 21 份的**陈旧快照**（实测 18/21 逐字节相同，16/18/20 已漂移）。
- **外部论文/上游仓库**：**未记录**（21 份设计全部自持；实现层的 `speech/*.py` 亦无上游声明）。
- **模型与语料**：`模型和资源/models/…ggml-large-v3.bin`(3.1 GB)、`训练资料全部/{开发资料,网文}` 的可重下路径**未逐条核实**（见本卡 `reproduce`）。